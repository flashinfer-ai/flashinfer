/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// SDSA decode attention over an NVFP4 KV cache, Hopper (sm_90a), warp-specialized.
// CTA = (request b, group of G rows of the request, key split), 4 warpgroups:
//   converters: gather the raw NVFP4 K/V of 64-key tiles (16 B cp.async, zero-filled for invalid
//   keys) into a raw
//       ring several tiles ahead and convert each key once to E4M3 (per-scale-byte LUT + prmt) into
//       a 3-stage smem ring: K8 [key][dim] and V8^T [dim][key slot] in wgmma K-major no-swizzle
//       core-matrix layouts.
//   consumers (M = 64 query columns = 2 rows x 32 heads each):
//       S = Q K8^T (wgmma m64n64k32, both operands in smem), online FP32 softmax in registers (quad
//       reductions), P = RN_E4M3(448 p) against the exact running max packed straight into wgmma A
//       fragments, O += P V8 (wgmma m64n128k32 x 2, A = P from registers, B = V8^T from smem).
//   G <= 2: 3 converters (K | V k-step 0 | V k-step 1) and one consumer that takes every tile (it
//   keeps up). G == 4: 2 converters (half of the tile's keys each) and 2 consumers; consumer j
//   holds rows 2j, 2j+1.
// For G >= 2 the tiles are the union of the group's keys (each distinct key converted once) with a
// per-row mask; the union of one split (a range of key positions) is built with per-row smem
// bitmaps. Small batches split keys over CTAs; FP32 partials merge by (max, sum) in a PDL-launched
// second kernel.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../../common.cuh"

#define DEVI __device__ __forceinline__

namespace sdsa {

constexpr int NH = 32, HD = 256, TOPK = 2048, TILE = 64;
constexpr int PAGE_BYTES = 18432, KS_OFF = 8192, VD_OFF = 9216, VS_OFF = 17408;
// warpgroups per CTA: converters + consumers (G == 1: 4 + 1, G == 2: 3 + 1, G == 4: 2 + 2)
template <int G>
constexpr int nconv() {
  return G == 1 ? 4 : (G == 2 ? 3 : 2);
}
template <int G>
constexpr int nthreads() {
  return 128 * (nconv<G>() + (G == 4 ? 2 : 1));
}
// raw stage: row r = key slot n ^ ((n >> 4) & 1) (bank spread for the V reads)
constexpr int R_KD = 0, R_VD = 64 * 144, R_KS = 2 * 64 * 144, R_VS = R_KS + 64 * 16,
              R_TOK = R_VS + 64 * 80, R_MSK = R_TOK + 64, RAW_BYTES = R_MSK + 64;
// converted stage: K8 core matrix (8 keys x 16 dims) (kg, c) at c*1024 + kg*128;
// V8^T element (dim d, slot 32 ks + 16 kc + s') at ks*V_KS + kc*V_LBO + (d/8)*V_SBO + (d%8)*16 + s'
constexpr int C_K = 0, C_V = 16384, V_LBO = 4624, V_SBO = 144, V_KS = 2 * V_LBO,
              C_MSK = C_V + 2 * V_KS, CONV_BYTES = ((C_MSK + 32 + 127) / 128) * 128;
// FP8 K/V (cache rows of 512 B: K then V, E4M3) raw stage: K rows then V rows of the tile's 64 key
// slots, 256 B each, 16 B chunk c of row n at chunk c ^ (n & 7) (conflict-free converter reads),
// then the row masks.
constexpr int F_KD = 0, F_VD = 64 * 256, F_MSK = 2 * 64 * 256, F_RAW_BYTES = F_MSK + 128;
DEVI int swz(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
// Shared memory per G: Q (G == 4: one 16 KB copy per consumer; G <= 2: one copy shared by both) |
// NCV converted stages | NR raw stages (gathers run NR - 1 tiles ahead) | LUT | barriers | key
// table (G <= 2). FP8's larger raw stages take one converted stage less for G >= 2.
template <int G, bool FP8>
struct Lay {
  static constexpr int NCV = FP8 && G >= 2 ? 2 : 3;  // converted ring stages
  static constexpr int NR = FP8 ? 3 : (G == 1 ? 4 : 3), DPF = NR - 1;
  static constexpr int RAW = FP8 ? F_RAW_BYTES : RAW_BYTES, MSK = FP8 ? F_MSK : R_MSK;
  static constexpr int SM_Q = 0, SM_CONV = (G == 4 ? 2 : 1) * 16384,
                       SM_RAW = SM_CONV + NCV * CONV_BYTES, SM_LUT = SM_RAW + NR * RAW,
                       SM_BAR = SM_LUT + 2048, SM_MISC = SM_BAR + 128, SM_KT = SM_MISC + 256;
};
// key table (one entry per key slot of the CTA: (page << 10) | (token << 4) | row mask, 0 = no
// key): smem for G <= 2, global scratch for G == 4
template <int G, bool FP8>
constexpr int smem_bytes() {
  return Lay<G, FP8>::SM_KT + (G <= 2 ? G * TOPK * 4 : 0);
}
static_assert(RAW_BYTES % 128 == 0 && F_RAW_BYTES % 128 == 0, "raw stage alignment");
static_assert(smem_bytes<1, false>() <= 232448 && smem_bytes<2, false>() <= 232448 &&
                  smem_bytes<4, false>() <= 232448,
              "smem");
static_assert(smem_bytes<1, true>() <= 232448 && smem_bytes<2, true>() <= 232448 &&
                  smem_bytes<4, true>() <= 232448,
              "FP8 smem");

struct Params {
  const uint8_t* q;
  const uint8_t* kv;
  const int* pos;
  const int* bt;
  __nv_bfloat16* out;
  float* opart;
  float* mlpart;
  uint32_t* ulist;
  int rows, table_width, ngroups, log2s, range;
  int nh;  // query heads (1-32); the MMA's other heads take a zero query and are not stored
  float c_scale, out_scale;
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// 8 E2M1 codes (element i in nibble i) -> 8 E4M3 bytes via the scale's 8-entry magnitude table (t0,
// t1); the code's sign bit flips the E4M3 sign bit.
DEVI void cvt8(uint32_t w, uint32_t t0, uint32_t t1, uint32_t& lo, uint32_t& hi) {
  const uint32_t m = w & 0x77777777u;
  const uint32_t vl = prmt(t0, t1, m);
  const uint32_t vh = prmt(t0, t1, m >> 16);
  const uint32_t u = w << 4;
  const uint32_t sl = prmt(u, w, 0x5140);
  const uint32_t sh = prmt(u, w, 0x7362);
  lo = vl ^ (sl & 0x80808080u);
  hi = vh ^ (sh & 0x80808080u);
}

// 4x4 byte transpose: x[k].byte[d] -> y[d].byte[k]
DEVI void transpose4(const uint32_t (&x)[4], uint32_t (&y)[4]) {
  const uint32_t t0 = prmt(x[0], x[1], 0x5140);
  const uint32_t t1 = prmt(x[0], x[1], 0x7362);
  const uint32_t t2 = prmt(x[2], x[3], 0x5140);
  const uint32_t t3 = prmt(x[2], x[3], 0x7362);
  y[0] = prmt(t0, t2, 0x5410);
  y[1] = prmt(t0, t2, 0x7632);
  y[2] = prmt(t1, t3, 0x5410);
  y[3] = prmt(t1, t3, 0x7632);
}

DEVI uint32_t cvt2_e4m3(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

// ---- wgmma ----
DEVI uint64_t make_desc(const void* p, uint32_t lbo, uint32_t sbo) {
  // K-major, no swizzle: core matrix = 8 rows x 16 B; LBO = K-direction core-matrix stride, SBO =
  // M/N-direction
  const uint32_t a = smem_u32(p);
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) |
         ((uint64_t)(sbo >> 4) << 32);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
DEVI void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int N>
DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

// generated wgmma wrappers (sm_90a, E4M3 x E4M3 -> F32)
DEVI void wgmma_m64n64k32_ss(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, "
      "%20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void wgmma_m64n128k32_rs(float* d, const uint32_t (&a)[4], uint64_t db, int scale_d) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, "
      "%20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, "
      "%38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, "
      "%56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
        "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]),
        "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(scale_d));
}

// ---- barriers / copies ----
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEVI void mbar_arrive_cnt(uint64_t* bar, uint32_t cnt) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(cnt)
               : "memory");
}
DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t a = smem_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" ::"r"(a),
      "r"(parity),
      "r"(0x989680)  // suspend-time hint: sleep until the phase completes instead of spinning
      : "memory");
}
DEVI void cp16(void* dst, const void* src, uint32_t src_size) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src),
               "r"(src_size)
               : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DEVI void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// non-.aligned: the two consumers reach their shared barrier from different call sites
DEVI void bar_sync(int id, int n) {
  asm volatile("barrier.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
DEVI void bar_arrive(int id, int n) {
  asm volatile("barrier.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
// volatile so the compiler keeps the prefetch where it is written instead of sinking it to the use
DEVI int ldg_nc_pin(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEVI uint32_t ldg_cg_pin(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI uint32_t lds32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// Gather a quarter (gq) of one key (slot gn) of a tile into raw stage st (shared address st32). e =
// (page << 10) | (token << 4) | row mask, 0 = no key (zero-filled). The 4 threads of a key copy 64
// contiguous bytes of its K row, V row and V scales per instruction (whole sectors); the V row sits
// VD_OFF after the K row in both the page and the raw stage, so one base address serves both.
static_assert(R_VD - R_KD == VD_OFF, "raw stage K/V row offset");
DEVI void gather_key(uint8_t* st, uint32_t st32, int gn, int gq, int grow, uint32_t e,
                     const uint8_t* kv) {
  const int tok = (e >> 4) & 63;
  const uint8_t* src = kv + (size_t)(e >> 10) * PAGE_BYTES;
  const uint32_t sz = e ? 16u : 0u;
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      "cp.async.cg.shared.global [%0+64], [%1+64], 16, %2;\n"
      "cp.async.cg.shared.global [%0+9216], [%1+9216], 16, %2;\n"
      "cp.async.cg.shared.global [%0+9280], [%1+9280], 16, %2;\n"
      "cp.async.cg.shared.global [%3], [%4], 16, %2;\n" ::"r"(st32 + R_KD + grow * 144 + 16 * gq),
      "l"(src + tok * 128 + 16 * gq), "r"(sz), "r"(st32 + R_VS + grow * 80 + 16 * gq),
      "l"(src + VS_OFF + (tok >> 2) * 64 + 16 * gq)
      : "memory");
  if (gq == 0) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(st32 + R_KS + grow * 16),
                 "l"(src + KS_OFF + tok * 16), "r"(sz)
                 : "memory");
    st[R_TOK + gn] = (uint8_t)(8 * (tok & 3));
    st[R_MSK + gn] = (uint8_t)(e & 15u);
  }
}

// FP8: the 4 threads of key slot gn copy chunks 4gq .. 4gq+3 of its K row and V row.
DEVI void gather_key_fp8(uint8_t* st, int gn, int gq, uint32_t e, const uint8_t* kv) {
  const uint8_t* src = kv + ((size_t)(e >> 10) * 64 + ((e >> 4) & 63)) * 512;
  const uint32_t sz = e ? 16u : 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 4 * gq + i;
    cp16(st + F_KD + swz(gn, c), src + 16 * c, sz);
    cp16(st + F_VD + swz(gn, c), src + 256 + 16 * c, sz);
  }
  if (gq == 0) st[F_MSK + gn] = (uint8_t)(e & 15u);
}

// FP8 convert_half: the same units and stores, the bytes copied (K) or transposed (V) as they are.
template <int G, bool DO_K = true, bool DO_V = true>
DEVI void copy_half_fp8(const uint8_t* rs, uint8_t* cs, int ct, int ch) {
  const int lane = ct & 31, cw = ct >> 5;
#pragma unroll
  for (int it = 0; it < (DO_K ? 2 : 0); ++it) {
    const int kg = (lane >> 3) + 4 * ch;
    const int pp = cw + 4 * it;
    const int n = 8 * kg + (lane & 7);
    const uint4 o0 = *reinterpret_cast<const uint4*>(rs + F_KD + swz(n, 2 * pp));
    const uint4 o1 = *reinterpret_cast<const uint4*>(rs + F_KD + swz(n, 2 * pp + 1));
    *reinterpret_cast<uint4*>(cs + C_K + (2 * pp) * 1024 + kg * 128 + (n & 7) * 16) = o0;
    *reinterpret_cast<uint4*>(cs + C_K + (2 * pp + 1) * 1024 + kg * 128 + (n & 7) * 16) = o1;
  }
  const int qq = lane & 3, kc = (lane >> 2) & 1, b = lane >> 3;
  if (DO_V) {
    const int ks = ch, ds = cw;
    const int bb = 4 * ds + b;
    const int nb = 32 * ks + 16 * kc + 2 * qq;
    uint32_t x[4][4];  // [4-dim group][key j]
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int n = nb + (jj & 1) + 8 * (jj >> 1);
      const uint4 raw = *reinterpret_cast<const uint4*>(rs + F_VD + swz(n, bb));
      x[0][jj] = raw.x;
      x[1][jj] = raw.y;
      x[2][jj] = raw.z;
      x[3][jj] = raw.w;
    }
    uint8_t* vb = cs + C_V + ks * V_KS + kc * V_LBO + 4 * qq;
#pragma unroll
    for (int dq = 0; dq < 4; ++dq) {
      uint32_t y[4];
      transpose4(x[dq], y);
#pragma unroll
      for (int dd = 0; dd < 4; ++dd) {
        const int d = 16 * bb + 4 * dq + dd;
        *reinterpret_cast<uint32_t*>(vb + (d >> 3) * V_SBO + (d & 7) * 16) = y[dd];
      }
    }
  }
  if (DO_K && cw == 0) {
    const uint32_t m = rs[F_MSK + 32 * ch + lane];
#pragma unroll
    for (int rr = 0; rr < G; ++rr) {
      const uint32_t bal = __ballot_sync(0xffffffffu, (m >> rr) & 1u);
      if (lane == 0) *reinterpret_cast<uint32_t*>(cs + C_MSK + 8 * rr + 4 * ch) = bal;
    }
  }
}

// Convert keys 32ch .. 32ch+31 of raw stage rs into converted stage cs (one converter warpgroup):
// their K rows and row masks (DO_K) and the V8^T k-step ch (DO_V).
template <int G, bool DO_K = true, bool DO_V = true>
DEVI void convert_half(const uint8_t* rs, uint8_t* cs, const uint2* lut, int ct, int ch) {
  const int lane = ct & 31, cw = ct >> 5;
  // ---- K: unit = (key n, dims 32pp..32pp+31); quarter-warp = 8 keys of one core matrix column
  // ----
#pragma unroll
  for (int it = 0; it < (DO_K ? 2 : 0); ++it) {
    const int kg = (lane >> 3) + 4 * ch;
    const int pp = cw + 4 * it;
    const int n = 8 * kg + (lane & 7);
    const int r = n ^ ((n >> 4) & 1);
    const uint4 d = *reinterpret_cast<const uint4*>(rs + R_KD + r * 144 + 16 * pp);
    const uint32_t sc = *reinterpret_cast<const uint16_t*>(rs + R_KS + r * 16 + 2 * pp);
    const uint2 t0 = lut[sc & 0xff];
    const uint2 t1 = lut[sc >> 8];
    uint4 o0, o1;
    cvt8(d.x, t0.x, t0.y, o0.x, o0.y);
    cvt8(d.y, t0.x, t0.y, o0.z, o0.w);
    cvt8(d.z, t1.x, t1.y, o1.x, o1.y);
    cvt8(d.w, t1.x, t1.y, o1.z, o1.w);
    *reinterpret_cast<uint4*>(cs + C_K + (2 * pp) * 1024 + kg * 128 + (n & 7) * 16) = o0;
    *reinterpret_cast<uint4*>(cs + C_K + (2 * pp + 1) * 1024 + kg * 128 + (n & 7) * 16) = o1;
  }
  // ---- V: warp unit = (k-step ks, 64 dims); lane = (slot quad qq, slot chunk kc, 16-dim block b)
  // ----
  const int qq = lane & 3, kc = (lane >> 2) & 1, b = lane >> 3;
  if (DO_V) {
    const int ks = ch, ds = cw;
    const int bb = 4 * ds + b;
    const int nb = 32 * ks + 16 * kc + 2 * qq;
    uint32_t x[4][4];  // [4-dim group][key j]
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int n = nb + (jj & 1) + 8 * (jj >> 1);
      const int r = n ^ ((n >> 4) & 1);
      const uint2 raw = *reinterpret_cast<const uint2*>(rs + R_VD + r * 144 + 8 * bb);
      const uint32_t sw = lds32(rs + R_VS + r * 80 + 4 * bb);
      const uint32_t sh = rs[R_TOK + n];
      const uint2 tb = lut[(sw >> sh) & 0xff];
      cvt8(raw.x, tb.x, tb.y, x[0][jj], x[1][jj]);
      cvt8(raw.y, tb.x, tb.y, x[2][jj], x[3][jj]);
    }
    uint8_t* vb = cs + C_V + ks * V_KS + kc * V_LBO + 4 * qq;
#pragma unroll
    for (int dq = 0; dq < 4; ++dq) {
      uint32_t y[4];
      transpose4(x[dq], y);
#pragma unroll
      for (int dd = 0; dd < 4; ++dd) {
        const int d = 16 * bb + 4 * dq + dd;
        *reinterpret_cast<uint32_t*>(vb + (d >> 3) * V_SBO + (d & 7) * 16) = y[dd];
      }
    }
  }
  // ---- per-row key masks of the tile (64 bits per row) ----
  if (DO_K && cw == 0) {
    const uint32_t m = rs[R_MSK + 32 * ch + lane];
#pragma unroll
    for (int rr = 0; rr < G; ++rr) {
      const uint32_t bal = __ballot_sync(0xffffffffu, (m >> rr) & 1u);
      if (lane == 0) *reinterpret_cast<uint32_t*>(cs + C_MSK + 8 * rr + 4 * ch) = bal;
    }
  }
}

// Write the finished rows (dims 8i + 2q + e, i in [I0, I0 + NI)) of one consumer thread.
template <int I0, int NI>
DEVI void store_rows(const float (&o)[128], const Params& p, bool active, int qrow, int head0,
                     int q, int S, int split, float m0, float m1, float L0, float L1,
                     bool write_ml) {
  if (!active) return;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int head = head0 + 8 * h;
    if (head >= p.nh) continue;
    const float L = h ? L1 : L0;
    if (S == 1) {
      const float sc = p.out_scale / L;
      __nv_bfloat16* dst = p.out + ((size_t)qrow * p.nh + head) * HD + 2 * q;
#pragma unroll
      for (int i = I0; i < I0 + NI; ++i) {
        __nv_bfloat162 v2 = __floats2bfloat162_rn(o[4 * i + 2 * h] * sc, o[4 * i + 2 * h + 1] * sc);
        *reinterpret_cast<__nv_bfloat162*>(dst + 8 * i) = v2;
      }
    } else {
      const size_t slot = (size_t)qrow * S + split;
      float* dst = p.opart + (slot * NH + head) * HD + 2 * q;
#pragma unroll
      for (int i = I0; i < I0 + NI; ++i)
        *reinterpret_cast<float2*>(dst + 8 * i) =
            make_float2(o[4 * i + 2 * h], o[4 * i + 2 * h + 1]);
      if (write_ml && q == 0) {
        p.mlpart[slot * 64 + head] = h ? m1 : m0;
        p.mlpart[slot * 64 + 32 + head] = L;
      }
    }
  }
}

// G == 4 tile schedule: the n2 shared tiles, then class-0 and class-1 tiles alternately. Returns
// the physical tile (key table position / 64) of ring tile k and its class (2 = both consumers, 0 /
// 1 = consumer 0 / 1 only).
DEVI int sched_tile(int k, int n2, int n0, int n1, int& cls) {
  if (k < n2) {
    cls = 2;
    return k;
  }
  const int kk = k - n2, m = min(n0, n1);
  int c, idx;
  if (kk < 2 * m) {
    c = kk & 1;
    idx = kk >> 1;
  } else {
    c = n0 > n1 ? 0 : 1;
    idx = m + (kk - 2 * m);
  }
  cls = c;
  return c == 0 ? n2 + idx : n2 + n0 + idx;
}

// POS (bmm1 scale > 0): maxima on raw scores, the scale folded into exp2's argument by FFMA.
// FP8: E4M3 K/V rows (copied, no conversion), else NVFP4.
template <int G, bool POS, bool FP8>
__global__ void __launch_bounds__(nthreads<G>(), 1) attn_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int NTHR_ = nthreads<G>();
  const int tid = threadIdx.x, lane = tid & 31;
  const int item = blockIdx.x;
  const int log2s = p.log2s, S = 1 << log2s;
  const int split = item & (S - 1);
  const int grp = item >> log2s;
  const int b = grp / p.ngroups, gi = grp - b * p.ngroups;
  const int row0 = b * p.rows + gi * G;
  const int nrows = min(G, p.rows - gi * G);
  using L = Lay<G, FP8>;
  constexpr int NCV = L::NCV, RAW_BYTES = L::RAW;
  constexpr int NR = L::NR, DPF = L::DPF, SM_Q = L::SM_Q, SM_CONV = L::SM_CONV, SM_RAW = L::SM_RAW,
                SM_LUT = L::SM_LUT, SM_BAR = L::SM_BAR, SM_MISC = L::SM_MISC, SM_KT = L::SM_KT;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + SM_BAR);
  uint64_t* empty = full + NCV;
  int* misc = reinterpret_cast<int*>(smem + SM_MISC);
  constexpr int CONS_PER_TILE = (G == 4) ? 2 : 1;
  // G == 1: 4 converter warpgroups (K of keys 0..31 | K of keys 32..63 | V k-step 0 | V k-step 1),
  // G == 2: 3 (K | V k-step 0 | V k-step 1), each with one consumer taking every tile; G == 4: 2
  // converter warpgroups (one half of the tile's keys each) and 2 consumers (one row pair each).
  constexpr int NCONV = nconv<G>();

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NCV; ++s) {
      mbar_init(&full[s], 128 * NCONV);
      mbar_init(&empty[s], 4 * CONS_PER_TILE);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  int ntiles, nkeys = 0;
  bool live_tile = false;
  int tn2 = 0, tn0 = 0, tn1 = 0;  // G == 4: tiles of class 2, 0, 1
  uint32_t* kts = reinterpret_cast<uint32_t*>(smem + SM_KT);
  uint32_t* ktg = p.ulist + (size_t)item * (G * TOPK + 3 * TILE);
  const int* btr = p.bt + (size_t)b * p.table_width;
  if constexpr (G == 1) {
    nkeys = TOPK >> log2s;
    ntiles = nkeys / TILE;
    // key table: all position and block-table loads in flight at once
    constexpr int NE = (TOPK + NTHR_ - 1) / NTHR_;
    const int* prow = p.pos + (size_t)row0 * TOPK + split * nkeys;
    // Rotate the lane that sees the first position of each tile. A thread
    // votes for at most one tile, without an extra position load.
    static_assert(NTHR_ % TILE == 0 && NE <= 32);
    int pv[NE], pg[NE];
#pragma unroll
    for (int k = 0; k < NE; ++k) {
      const int idx = (FP8 ? tid : tid ^ k) + k * NTHR_;
      pv[k] = idx < nkeys ? __ldg(prow + idx) : -1;
      if constexpr (!FP8) live_tile |= idx % TILE == 0 && pv[k] >= 0;
    }
#pragma unroll
    for (int k = 0; k < NE; ++k) pg[k] = pv[k] >= 0 ? __ldg(btr + (pv[k] >> 6)) : 0;
#pragma unroll
    for (int k = 0; k < NE; ++k) {
      const int idx = (FP8 ? tid : tid ^ k) + k * NTHR_;
      if (idx < nkeys)
        kts[idx] = pv[k] >= 0 ? (((uint32_t)pg[k] << 10) | ((uint32_t)(pv[k] & 63) << 4) | 1u) : 0u;
    }
  } else {
    // ---- union of the group's keys in this split's position range [lo, lo + range): one bitmap
    // per row ----
    const int W = p.range >> 5;  // bitmap words per row
    const int lo = split * p.range;
    uint32_t* bm = reinterpret_cast<uint32_t*>(smem + SM_CONV);  // [G][W]
    // key list (pos << 4 | mask) before page resolution: the key table itself (G <= 2) or smem
    // after the bitmaps
    uint32_t* lst = G <= 2 ? kts : bm + G * W;
    for (int i = tid; i < G * W / 4; i += NTHR_)
      reinterpret_cast<uint4*>(bm)[i] = make_uint4(0, 0, 0, 0);
    const int* prow = p.pos + (size_t)row0 * TOPK;
    const int nvec = nrows * (TOPK / 4);
    constexpr int NV = (G * TOPK / 4 + NTHR_ - 1) / NTHR_;  // int4 position vectors per thread
    int4 pv[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) {  // all loads in flight before any insert
      const int i = tid + k * NTHR_;
      pv[k] = i < nvec ? __ldg(reinterpret_cast<const int4*>(prow) + i) : make_int4(-1, -1, -1, -1);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NV; ++k) {
      uint32_t* bmr = bm + ((tid + k * NTHR_) / (TOPK / 4)) * W;
      const int v4[4] = {pv[k].x, pv[k].y, pv[k].z, pv[k].w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t o_ =
            (uint32_t)(v4[c] - lo);  // -1 and out-of-range positions fail the unsigned test
        if (v4[c] >= 0 && o_ < (uint32_t)p.range) atomicOr(bmr + (o_ >> 5), 1u << (o_ & 31));
      }
    }
    __syncthreads();
    // compaction: thread t owns bitmap words [t*CW, t*CW + CW). G == 4: keys are grouped by the
    // consumer warpgroups that need them (class 2: both row pairs, 0: rows {0,1} only, 1: rows
    // {2,3} only), each class padded to whole tiles: [class 2 | class 0 | class 1].
    const int CW = (W + NTHR_ - 1) / NTHR_;
    const int w0 = min(tid * CW, W), w1 = min(w0 + CW, W);
    auto kclass = [](uint32_t mk) -> int { return (mk & 3u) ? ((mk & 12u) ? 2 : 0) : 1; };
    int c01 = 0, c2 = 0;  // c01 = class-0 count | class-1 count << 16
    for (int w = w0; w < w1; ++w) {
      uint32_t m[G], u = 0;
#pragma unroll
      for (int r = 0; r < G; ++r) {
        m[r] = bm[r * W + w];
        u |= m[r];
      }
      if constexpr (G == 4) {
        const uint32_t lo2 = m[0] | m[1], hi2 = m[2] | m[3];
        c2 += __popc(lo2 & hi2);
        c01 += __popc(lo2 & ~hi2) + (__popc(hi2 & ~lo2) << 16);
      } else {
        c2 += __popc(u);
      }
    }
    int i01 = c01, i2 = c2;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v01 = __shfl_up_sync(0xffffffffu, i01, d);
      const int v2 = __shfl_up_sync(0xffffffffu, i2, d);
      if (lane >= d) {
        i01 += v01;
        i2 += v2;
      }
    }
    if (lane == 31) {
      misc[tid >> 5] = i01;
      misc[32 + (tid >> 5)] = i2;
    }
    __syncthreads();
    int off01 = 0, off2 = 0, tot01 = 0, tot2 = 0;
#pragma unroll
    for (int w = 0; w < NTHR_ / 32; ++w) {
      const int v01 = misc[w], v2 = misc[32 + w];
      off01 += (w < (tid >> 5)) ? v01 : 0;
      off2 += (w < (tid >> 5)) ? v2 : 0;
      tot01 += v01;
      tot2 += v2;
    }
    const int n2 = (tot2 + TILE - 1) / TILE, n0 = ((tot01 & 0xffff) + TILE - 1) / TILE,
              n1 = ((tot01 >> 16) + TILE - 1) / TILE;
    const int total = G == 4 ? (n2 + n0 + n1) * TILE : tot2;  // padded key slots
    int o2 = off2 + i2 - c2;
    int o0 = n2 * TILE + (off01 & 0xffff) + (i01 & 0xffff) - (c01 & 0xffff);
    int o1 = (n2 + n0) * TILE + (off01 >> 16) + (i01 >> 16) - (c01 >> 16);
    for (int w = w0; w < w1; ++w) {
      uint32_t m[G], u = 0;
#pragma unroll
      for (int r = 0; r < G; ++r) {
        m[r] = bm[r * W + w];
        u |= m[r];
      }
      while (u) {
        const int bit = __ffs(u) - 1;
        u &= u - 1;
        uint32_t mk = 0;
#pragma unroll
        for (int r = 0; r < G; ++r) mk |= ((m[r] >> bit) & 1u) << r;
        const uint32_t ev = ((uint32_t)(lo + 32 * w + bit) << 4) | mk;
        if (G == 4) {
          const int c = kclass(mk);
          lst[c == 2 ? o2++ : (c == 0 ? o0++ : o1++)] = ev;
        } else {
          lst[o2++] = ev;
        }
      }
    }
    if constexpr (G == 4) {  // zero the tile padding of each class
      for (int i = tid; i < 3 * TILE; i += NTHR_) {
        const int c = i / TILE, k = i % TILE;
        const int beg = c == 0 ? 0 : (c == 1 ? n2 * TILE : (n2 + n0) * TILE);
        const int cntc = c == 0 ? tot2 : (c == 1 ? (tot01 & 0xffff) : (tot01 >> 16));
        const int ntc = c == 0 ? n2 : (c == 1 ? n0 : n1);
        if (cntc + k < ntc * TILE) lst[beg + cntc + k] = 0u;
      }
    }
    __syncthreads();
    // resolve pages: (page << 10) | (token << 4) | mask, all block-table loads of a thread in
    // flight
    {
      constexpr int NR_ = (G * TOPK + 3 * TILE + NTHR_ - 1) / NTHR_;
      uint32_t ev[NR_], pg[NR_];
#pragma unroll
      for (int k = 0; k < NR_; ++k) {
        const int idx = tid + k * NTHR_;
        ev[k] = idx < total ? lst[idx] : 0u;
      }
#pragma unroll
      for (int k = 0; k < NR_; ++k) pg[k] = ev[k] ? (uint32_t)__ldg(btr + (ev[k] >> 10)) : 0u;
      uint32_t* kt = G <= 2 ? kts : ktg;
#pragma unroll
      for (int k = 0; k < NR_; ++k) {
        const int idx = tid + k * NTHR_;
        if (idx < total)
          kt[idx] = ev[k] ? ((pg[k] << 10) | (((ev[k] >> 4) & 63) << 4) | (ev[k] & 15)) : 0u;
      }
    }
    nkeys = total;
    ntiles = (total + TILE - 1) / TILE;
    if constexpr (G == 4) {
      tn2 = n2;
      tn0 = n0;
      tn1 = n1;
    }
    __syncthreads();  // list in global memory before the converters read it; hash table smem free
                      // again
  }

  // ---- role prologue: converters build the LUT, consumers start their Q copy; one CTA-wide
  // barrier ----
  if (!FP8 && tid < 256) {
    // LUT: E4M3 bytes of RN_satfinite(fl(fl(m * sf) * fl(1/6))) for the 8 E2M1 magnitudes m, per
    // scale byte
#pragma unroll
    for (int jj = 0; jj < 1; ++jj) {
      const int bb = tid;
      const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
      __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)bb, __NV_E4M3);
      const float sf = __half2float(__half(hr));
      float v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) v[k] = __fmul_rn(__fmul_rn(mags[k], sf), 1.0f / 6.0f);
      const uint32_t w0 = cvt2_e4m3(v[0], v[1]) | (cvt2_e4m3(v[2], v[3]) << 16);
      const uint32_t w1 = cvt2_e4m3(v[4], v[5]) | (cvt2_e4m3(v[6], v[7]) << 16);
      reinterpret_cast<uint2*>(smem + SM_LUT)[bb] = make_uint2(w0, w1);
    }
  }
  if (tid >= 128 * NCONV) {
    const int j = (tid >> 7) - NCONV;
    const int ctid = tid & 127;
    const int rbase = (G == 4) ? 2 * j : 0;
    // Q -> smem (A operand, K-major core matrices): M row mr = 32 lr + head, (mr, dim) at
    // (dim/16)*1024 + (mr/8)*128 + (mr%8)*16 + dim%16
    uint8_t* qs = smem + SM_Q + (G == 4 ? j * 16384 : 0);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = it * 128 + ctid;
      const int mr = idx & 63, c = idx >> 6;
      const int lr = rbase + (mr >> 5), head = mr & 31;
      const bool v = lr < nrows && head < p.nh;
      const uint8_t* src = v ? p.q + ((size_t)(row0 + lr) * p.nh + head) * HD + 16 * c : p.q;
      cp16(qs + c * 1024 + (mr >> 3) * 128 + (mr & 7) * 16, src, v ? 16u : 0u);
    }
    cp_commit();
  }
  if constexpr (G == 1 && !FP8) {
    // Valid positions precede -1. One vote per tile at the existing prologue
    // barrier keeps both sides of the pipeline in step, even for empty splits.
    ntiles = __shfl_sync(0xffffffff, __syncthreads_count(live_tile), 0);
  } else {
    __syncthreads();
  }

  if (tid < 128 * NCONV) {
    // ================= converter warpgroups: ch converts keys 32ch .. 32ch+31 of every tile
    // =================
    const int ch = tid >> 7, ct = tid & 127;
    const int gn = 32 * ch + (ct >> 2), gq = ct & 3;
    const int grow = gn ^ ((gn >> 4) & 1);
    const uint32_t raw32 = smem_u32(smem + SM_RAW);
    auto gather = [&](int stage, uint32_t e) {
      if constexpr (FP8)
        gather_key_fp8(smem + SM_RAW + stage * RAW_BYTES, gn, gq, e, p.kv);
      else
        gather_key(smem + SM_RAW + stage * RAW_BYTES, raw32 + stage * RAW_BYTES, gn, gq, grow, e,
                   p.kv);
    };
    auto entry = [&](int t) -> uint32_t {
      int cls;
      const int pt = G == 4 ? sched_tile(t, tn2, tn0, tn1, cls) : t;
      const int idx = pt * TILE + gn;
      if (t >= ntiles || idx >= nkeys) return 0u;
      if constexpr (G <= 2)
        return kts[idx];
      else
        return ldg_cg_pin(ktg + idx);
    };
    // G == 4: 256 x 56 + 256 x 200 = 512 x 128; G == 2: 384 x 104 + 128 x 200 = 512 x 128;
    // G == 1: 512 x 64 + 128 x 200 <= 640 x 96
    if constexpr (G == 1)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    else if constexpr (G == 2)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 104;\n" ::: "memory");
    else
      asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    const bool gatherer = ch < 2;  // G <= 2: the other converter warpgroups only convert
    const uint2* lut = reinterpret_cast<const uint2*>(smem + SM_LUT);
    constexpr int PD = 3;  // key entries read PD tiles before their gather
#pragma unroll
    for (int d = 0; d < DPF; ++d) {
      if (gatherer && d < ntiles) gather(d, entry(d));
      cp_commit();
    }
    uint32_t eb[PD];
#pragma unroll
    for (int d = 0; d < PD; ++d) eb[d] = gatherer ? entry(DPF + d) : 0u;
    for (int t = 0; t < ntiles; ++t) {
      cp_wait<DPF - 1>();
      // our gathers of tile t landed; the converters sharing raw stage (t-1) % NR are done reading
      // it
      if constexpr (G <= 2)
        bar_sync(1, 128 * NCONV);
      else
        bar_sync(1 + ch, 128);
      if (gatherer && t + DPF < ntiles) {
        gather((t + DPF) % NR, eb[0]);
      }
      cp_commit();
#pragma unroll
      for (int d = 0; d < PD - 1; ++d) eb[d] = eb[d + 1];
      eb[PD - 1] = gatherer ? entry(t + DPF + PD) : 0u;
      const int s = t % NCV;
      mbar_wait(&empty[s], ((t / NCV) & 1) ^ 1);
      const uint8_t* rs = smem + SM_RAW + (t % NR) * RAW_BYTES;
      uint8_t* cs = smem + SM_CONV + s * CONV_BYTES;
      if constexpr (FP8 && G == 1) {
        if (ch < 2)
          copy_half_fp8<G, true, false>(rs, cs, ct, ch);
        else
          copy_half_fp8<G, false, true>(rs, cs, ct, ch - 2);
      } else if constexpr (FP8 && G == 2) {
        if (ch == 0) {
          copy_half_fp8<G, true, false>(rs, cs, ct, 0);
          copy_half_fp8<G, true, false>(rs, cs, ct, 1);
        } else {
          copy_half_fp8<G, false, true>(rs, cs, ct, ch - 1);
        }
      } else if constexpr (FP8) {
        copy_half_fp8<G>(rs, cs, ct, ch);
      } else if constexpr (G == 1) {
        if (ch < 2)
          convert_half<G, true, false>(rs, cs, lut, ct, ch);
        else
          convert_half<G, false, true>(rs, cs, lut, ct, ch - 2);
      } else if constexpr (G == 2) {
        if (ch == 0) {
          convert_half<G, true, false>(rs, cs, lut, ct, 0);
          convert_half<G, true, false>(rs, cs, lut, ct, 1);
        } else {
          convert_half<G, false, true>(rs, cs, lut, ct, ch - 1);
        }
      } else {
        convert_half<G>(rs, cs, lut, ct, ch);
      }
      fence_proxy_async();
      mbar_arrive(&full[s]);
    }
  } else {
    // ================= consumer warpgroups =================
    const int j = (tid >> 7) - NCONV;
    const int ctid = tid & 127, cw = ctid >> 5;
    const int g = lane >> 2, q = lane & 3;
    const int rbase = (G == 4) ? 2 * j : 0;
    const int rho = rbase + (cw >> 1);
    const bool active = rho < nrows;
    uint8_t* qs = smem + SM_Q + (G == 4 ? j * 16384 : 0);
    asm volatile("setmaxnreg.inc.sync.aligned.u32 200;\n" ::: "memory");
    cp_wait<0>();
    fence_proxy_async();
    if constexpr (G == 4)
      bar_sync(3 + j, 128);
    else
      bar_sync(5, 128);

    const float csc = p.c_scale;
    const uint64_t dq = make_desc(qs, 1024, 128);
    float o[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) o[i] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    // G == 4, tiles both consumers take (class 2, the first tn2 tiles): the consumers take turns
    // issuing their GEMMs (turn barriers 6 = consumer 0, 7 = consumer 1; 128 waiters + 128
    // arrivals), so one's softmax overlaps the other's MMAs instead of both contending for the
    // tensor cores at once. Consumer 1 grants the first turn and skips its last grant, so every
    // barrier phase completes.
    if (G == 4 && j == 1 && tn2 > 0) bar_arrive(6, 256);
    const int tstart = 0, tstep = 1;
    for (int t = tstart; t < ntiles; t += tstep) {
      int cls = 2;
      if constexpr (G == 4) {
        sched_tile(t, tn2, tn0, tn1, cls);
        if (cls != 2 && cls != j) continue;  // the other consumer's tile
      }
      const bool turns = G == 4 && cls == 2;
      const int s = t % NCV;
      mbar_wait(&full[s], (t / NCV) & 1);
      const uint8_t* cs = smem + SM_CONV + s * CONV_BYTES;
      const uint64_t dk = make_desc(cs + C_K, 1024, 128);
      const uint64_t dv = make_desc(cs + C_V, V_LBO, V_SBO);
      float sacc[32];
      if (turns) bar_sync(6 + j, 256);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) wgmma_m64n64k32_ss(sacc, dq + kk * 128, dk + kk * 128, kk);
      wg_commit();
      if (turns) bar_arrive(7 - j, 256);
      wg_wait<0>();
      fence_regs(sacc);

      uint32_t pa[2][4];
      float al0 = 1.f, al1 = 1.f;
      if (active) {
        const uint64_t mask = *reinterpret_cast<const uint64_t*>(cs + C_MSK + 8 * rho);
        if (!POS) {
#pragma unroll
          for (int i = 0; i < 32; ++i) sacc[i] *= csc;
        }
        if (mask != ~0ull) {
#pragma unroll
          for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              if (!((mask >> (8 * i + 2 * q + e)) & 1ull)) {
                sacc[4 * i + e] = -INFINITY;
                sacc[4 * i + 2 + e] = -INFINITY;
              }
            }
        }
        float mx0 = sacc[0], mx1 = sacc[2];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            mx0 = fmaxf(mx0, sacc[4 * i + e]);
            mx1 = fmaxf(mx1, sacc[4 * i + 2 + e]);
          }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, POS ? mx0 * csc : mx0);
        const float mn1 = fmaxf(m1, POS ? mx1 * csc : mx1);
        al0 = exp2f(m0 - mn0);
        al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float pv[32];
        float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float x0 = sacc[4 * i + e], x1 = sacc[4 * i + 2 + e];
            const float p0 = exp2f(POS ? fmaf(x0, csc, -mn0) : x0 - mn0);
            const float p1 = exp2f(POS ? fmaf(x1, csc, -mn1) : x1 - mn1);
            ls0 += p0;
            ls1 += p1;
            pv[4 * i + e] = p0;
            pv[4 * i + 2 + e] = p1;
          }
        l0 = l0 * al0 + ls0;
        l1 = l1 * al1 + ls1;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int b0 = 16 * ks;
          pa[ks][0] = cvt2_e4m3(448.f * pv[b0 + 0], 448.f * pv[b0 + 1]) |
                      (cvt2_e4m3(448.f * pv[b0 + 4], 448.f * pv[b0 + 5]) << 16);
          pa[ks][1] = cvt2_e4m3(448.f * pv[b0 + 2], 448.f * pv[b0 + 3]) |
                      (cvt2_e4m3(448.f * pv[b0 + 6], 448.f * pv[b0 + 7]) << 16);
          pa[ks][2] = cvt2_e4m3(448.f * pv[b0 + 8], 448.f * pv[b0 + 9]) |
                      (cvt2_e4m3(448.f * pv[b0 + 12], 448.f * pv[b0 + 13]) << 16);
          pa[ks][3] = cvt2_e4m3(448.f * pv[b0 + 10], 448.f * pv[b0 + 11]) |
                      (cvt2_e4m3(448.f * pv[b0 + 14], 448.f * pv[b0 + 15]) << 16);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
          for (int r = 0; r < 4; ++r) pa[ks][r] = 0u;
      }
      // rescale only the rows whose running max moved (multiplying by alpha == 1 is the identity)
      if (__any_sync(0xffffffffu, al0 != 1.f)) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          o[4 * i] *= al0;
          o[4 * i + 1] *= al0;
        }
      }
      if (__any_sync(0xffffffffu, al1 != 1.f)) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          o[4 * i + 2] *= al1;
          o[4 * i + 3] *= al1;
        }
      }
      fence_regs(o);
      if (turns) bar_sync(6 + j, 256);
      wg_fence();
      // O[:, 0:128] and O[:, 128:256]: dims 128.. start 16 dim groups (16 * V_SBO bytes) further
      wgmma_m64n128k32_rs(o, pa[0], dv, 1);
      wgmma_m64n128k32_rs(o + 64, pa[0], dv + (16 * V_SBO >> 4), 1);
      wgmma_m64n128k32_rs(o, pa[1], dv + (V_KS >> 4), 1);
      wgmma_m64n128k32_rs(o + 64, pa[1], dv + ((V_KS + 16 * V_SBO) >> 4), 1);
      wg_commit();
      if (turns && !(j == 1 && t == tn2 - 1)) bar_arrive(7 - j, 256);
      wg_wait<0>();
      fence_regs(o);
      if (lane == 0)
        mbar_arrive_cnt(&empty[s],
                        cls == 2 ? 1u : 2u);  // a tile is released by 8 arrivals (G == 4)
    }

    // ---- epilogue ----
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const int qrow = row0 + rho;
    const int head0 = (16 * cw + g) & 31;
    store_rows<0, 32>(o, p, active, qrow, head0, q, S, split, m0, m1, l0, l1, true);
  }
}

// One block per (row, head): 64 threads x 4 dims. Launched with programmatic dependent launch:
// waits for the attention grid, then merges the S split partials by exp2(m_s - M) weights.
template <int S>
__global__ void __launch_bounds__(64)
    merge_kernel(const float* __restrict__ opart, const float* __restrict__ mlpart,
                 __nv_bfloat16* __restrict__ out, float out_scale, int nh) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int head = blockIdx.x % nh, row = blockIdx.x / nh, t = threadIdx.x;
  const size_t base = (size_t)row * S;
  float ms[S], ls[S];
  float4 v[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    ms[s] = mlpart[(base + s) * 64 + head];
    ls[s] = mlpart[(base + s) * 64 + 32 + head];
    v[s] = reinterpret_cast<const float4*>(opart + ((base + s) * NH + head) * HD)[t];
  }
  float M = ms[0];
#pragma unroll
  for (int s = 1; s < S; ++s) M = fmaxf(M, ms[s]);
  float L = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float wgt = exp2f(ms[s] - M);
    L += wgt * ls[s];
    acc.x += wgt * v[s].x;
    acc.y += wgt * v[s].y;
    acc.z += wgt * v[s].z;
    acc.w += wgt * v[s].w;
  }
  const float sc = out_scale / L;
  __nv_bfloat162 a = __floats2bfloat162_rn(acc.x * sc, acc.y * sc);
  __nv_bfloat162 c = __floats2bfloat162_rn(acc.z * sc, acc.w * sc);
  reinterpret_cast<uint2*>(out + ((size_t)row * nh + head) * HD)[t] =
      make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&c));
}

}  // namespace sdsa

struct SdsaPlan {
  int G, ngroups, log2s, items, range;
};

// Words of a row's union bitmap that fit before the barriers (G = 2: from SM_CONV; G = 4: also the
// key list of G * TOPK + 3 * TILE words after the bitmaps). The LUT, built after the union, may be
// overrun.
template <int G, bool FP8>
constexpr long long bitmap_words() {
  using L = sdsa::Lay<G, FP8>;
  return G == 2 ? (L::SM_BAR - L::SM_CONV) / 4 / G
                : ((L::SM_BAR - L::SM_CONV) / 4 - (G * sdsa::TOPK + 3 * sdsa::TILE)) / G;
}
// NVFP4 keeps its campaign values (22416 and 8192 words); they fit.
static_assert(bitmap_words<2, false>() >= 22416 && bitmap_words<4, false>() >= 8192, "bitmaps");
static_assert(bitmap_words<2, true>() >= 21312 && bitmap_words<4, true>() >= 8192, "bitmaps");

static SdsaPlan sdsa_plan(int B, int rows, int table_width, bool fp8) {
  SdsaPlan pl;
  // Rows of a request share keys (G >= 2) only when a batch is large enough for the union's fixed
  // cost; otherwise every row runs on its own keys (G = 1).
  const bool share = rows >= 2 && rows <= 4 && B >= 32 && table_width <= 4096;
  pl.G = share ? (rows == 2 ? 2 : 4) : 1;
  pl.ngroups = (rows + pl.G - 1) / pl.G;
  const int groups = B * pl.ngroups;
  int l2 = 0;
  while (l2 < 5 && groups * (2 << l2) <= 132) ++l2;
  // G >= 2: a split's position range must fit the smem bitmaps (G = 2: 22416 words per row, 21312
  // for FP8; G = 4: 8192)
  const long long ctx = (long long)table_width * 64;
  const long long rmax = pl.G == 2 ? (fp8 ? 21312LL : 22416LL) * 32 : 8192LL * 32;
  auto range_of = [&](int l) {
    return (((ctx + (1LL << l) - 1) >> l) + 127) / 128 * 128;
  };  // 4-word multiple
  while (pl.G > 1 && l2 < 5 && range_of(l2) > rmax) ++l2;
  pl.log2s = l2;
  pl.items = groups << l2;
  pl.range = (int)range_of(l2);
  return pl;
}

// Scratch needed (floats / words) for a call.
size_t sdsa_scratch_words(int R, int B, int table_width, bool fp8) {
  const SdsaPlan pl = sdsa_plan(B, R / B, table_width, fp8);
  size_t n = 0;
  if (pl.log2s > 0) n += (size_t)R * (1 << pl.log2s) * (sdsa::NH * sdsa::HD + 64);
  if (pl.G > 2) n += (size_t)pl.items * (pl.G * sdsa::TOPK + 3 * sdsa::TILE);
  return n;
}

template <int G, bool FP8>
static void launch_attn(const sdsa::Params& p, int items, cudaStream_t stream) {
  using namespace sdsa;
  int device = 0;
  flashinfer::sdsa_nvfp4::CheckCuda(cudaGetDevice(&device), "cudaGetDevice");
  constexpr int smem = smem_bytes<G, FP8>();
  const void* kernel = p.c_scale > 0.f ? reinterpret_cast<const void*>(attn_kernel<G, true, FP8>)
                                       : reinterpret_cast<const void*>(attn_kernel<G, false, FP8>);
  flashinfer::sdsa_nvfp4::SetMaxDynamicSmem(kernel, smem, device);
  if (p.c_scale > 0.f)
    attn_kernel<G, true, FP8><<<items, nthreads<G>(), smem, stream>>>(p);
  else
    attn_kernel<G, false, FP8><<<items, nthreads<G>(), smem, stream>>>(p);
}

template <bool FP8>
static void launch_attn_g(int G, const sdsa::Params& p, int items, cudaStream_t stream) {
  if (G == 1)
    launch_attn<1, FP8>(p, items, stream);
  else if (G == 2)
    launch_attn<2, FP8>(p, items, stream);
  else
    launch_attn<4, FP8>(p, items, stream);
}

void sdsa_launch(const void* q, const void* kv, const int* pos, const int* bt, void* out,
                 uint32_t* scratch, int R, int B, int table_width, int nh, float bmm1, float bmm2,
                 bool fp8, cudaStream_t stream) {
  using namespace sdsa;
  const int rows = R / B;
  const SdsaPlan pl = sdsa_plan(B, rows, table_width, fp8);
  const int S = 1 << pl.log2s;
  Params p;
  p.q = static_cast<const uint8_t*>(q);
  p.kv = static_cast<const uint8_t*>(kv);
  p.pos = pos;
  p.bt = bt;
  p.out = static_cast<__nv_bfloat16*>(out);
  float* fs = reinterpret_cast<float*>(scratch);
  size_t off = 0;
  p.opart = nullptr;
  p.mlpart = nullptr;
  if (S > 1) {
    p.opart = fs;
    p.mlpart = fs + (size_t)R * S * NH * HD;
    off = (size_t)R * S * (NH * HD + 64);
  }
  p.ulist = pl.G > 2 ? scratch + off : nullptr;
  p.rows = rows;
  p.nh = nh;
  p.table_width = table_width;
  p.ngroups = pl.ngroups;
  p.log2s = pl.log2s;
  p.range = pl.range;
  // NVFP4 K/V convert to RN_E4M3(value / 6): the scores and the output take the 6 back
  const float kv_scale = fp8 ? 1.0f : 6.0f;
  p.c_scale = bmm1 * kv_scale * 1.4426950408889634f;
  p.out_scale = bmm2 * kv_scale / 448.0f;
  if (fp8)
    launch_attn_g<true>(pl.G, p, pl.items, stream);
  else
    launch_attn_g<false>(pl.G, p, pl.items, stream);
  // the merge must not run after a failed attention launch; main.cu checks the merge launch
  flashinfer::sdsa_nvfp4::CheckCuda(cudaGetLastError(), "small attention launch");
  if (S > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(R * nh);
    cfg.blockDim = dim3(64);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const float* op = p.opart;
    const float* ml = p.mlpart;
    switch (S) {
      case 2:
        cudaLaunchKernelEx(&cfg, merge_kernel<2>, op, ml, p.out, p.out_scale, nh);
        break;
      case 4:
        cudaLaunchKernelEx(&cfg, merge_kernel<4>, op, ml, p.out, p.out_scale, nh);
        break;
      case 8:
        cudaLaunchKernelEx(&cfg, merge_kernel<8>, op, ml, p.out, p.out_scale, nh);
        break;
      case 16:
        cudaLaunchKernelEx(&cfg, merge_kernel<16>, op, ml, p.out, p.out_scale, nh);
        break;
      default:
        cudaLaunchKernelEx(&cfg, merge_kernel<32>, op, ml, p.out, p.out_scale, nh);
        break;
    }
  }
}
