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
// SDSA decode attention over an NVFP4 KV cache, Hopper (sm_90a): per-row kernel (used for small
// batches). One CTA (one warpgroup, 3 CTAs/SM) = (query row, key split), 64-key tiles. Raw NVFP4
// K/V are gathered into an NSTAGE-deep smem ring, NSTAGE-1 tiles ahead, by 16 B cp.async
// (zero-filled for -1 keys). Each thread converts NVFP4 -> E4M3 in registers (per-scale-byte LUT +
// prmt) straight into wgmma A fragments:
//   S^T[key][head]  = K . Q^T   (wgmma m64n32k32, A = K tile from registers, B = Q from smem)
//   O^T[dim][head] += V^T . P^T (wgmma m64n32k32 x 4 dim blocks, A = transposed V from registers, B
//   = P^T smem)
// Online FP32 softmax over the key (M) dimension, P = RN_E4M3(448 p) against the exact running max.
// Small batches split each row's keys over several CTAs and merge the FP32 partials in a second
// (PDL-launched) kernel.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../../common.cuh"

#define DEVI __device__ __forceinline__

namespace sdsa1 {

constexpr int NH = 32, HD = 256, TOPK = 2048;
constexpr int PAGE_BYTES = 18432, KS_OFF = 8192, VD_OFF = 9216, VS_OFF = 17408;
constexpr int TILE = 64, NSTAGE = 2, NW = 4, NTHR = NW * 32, CTAS_PER_SM = 3;
constexpr int KD_STR = 144, VD_STR = 144, KS_STR = 16, VS_STR = 80;
constexpr int ST_KD = 0;
constexpr int ST_VD = ST_KD + TILE * KD_STR;
constexpr int ST_KS = ST_VD + TILE * VD_STR;
constexpr int ST_VS = ST_KS + TILE * KS_STR;
constexpr int ST_TM4 = ST_VS + TILE * VS_STR;
constexpr int ST_MASK = ST_TM4 + TILE;
constexpr int STAGE_BYTES = ((ST_MASK + 8 + 127) / 128) * 128;
constexpr int SM_Q =
    NSTAGE * STAGE_BYTES;          // Q in wgmma K-major core-matrix layout, 8 k-steps x 1 KB
constexpr int SM_P = SM_Q + 8192;  // P^T, 2 k-steps x 1152 B (padded core-matrix layout)
constexpr int SM_LUT = SM_P + 2304;
constexpr int SM_RED = SM_LUT + 2048;
constexpr int SM_BAR = SM_RED + NW * 32 * 4;
constexpr int SMEM_BYTES = SM_BAR + NSTAGE * 8;
constexpr int FULL_COUNT =
    NTHR + NW;  // one cp.async arrival per thread + one release arrival per warp

struct Params {
  const uint8_t* q;
  const uint8_t* kv;
  const int* pos;
  const int* bt;
  __nv_bfloat16* out;
  float* opart;
  float* mlpart;
  int table_width, rows_per_req, splits, tiles_per_split;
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
DEVI void transpose4(const uint32_t (&x)[4], uint32_t* y) {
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
DEVI uint64_t make_desc(const void* p, uint32_t lbo = 128, uint32_t sbo = 256) {
  // K-major, no swizzle: core matrix = 8 rows x 16 B; LBO = K-direction core-matrix stride, SBO =
  // N-direction stride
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
DEVI void fence_u4(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])::"memory");
}
DEVI void wgmma_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}

// ---- barriers / copies ----
DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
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
DEVI void cp_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar))
               : "memory");
}
// volatile so the compiler keeps the prefetch where it is written instead of sinking it to the use
DEVI int ldg_pin(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

// PV key order: kappa = 16e + 4q + i <-> smem slot pos = 8i + 2q + e inside each 32-key half
DEVI int kappa_of_pos(int pos) {
  const int r = pos & 31;
  return (pos & 32) | (16 * (r & 1) + 4 * ((r >> 1) & 3) + (r >> 3));
}

DEVI void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}

// Warp w gathers key slots 16w..16w+15 of a tile: lane = (slot 16w + lane/2, half h = lane&1).
// Every piece goes by 16 B cp.async (generic proxy), zero-filled for -1 keys, so a -1 key converts
// to +-0; each thread's cp.async.mbarrier.arrive.noinc completes the stage's phase together with
// one release arrival per warp.
DEVI void issue_tile(uint8_t* st, uint64_t* bar, int w, int lane, int pk, int page,
                     const uint8_t* kv) {
  const bool valid = pk >= 0;
  const int slot = 16 * w + (lane >> 1), h = lane & 1;
  const int tok = pk & 63;
  const uint8_t* src = kv + (size_t)page * PAGE_BYTES;
  const uint32_t sz = valid ? 16u : 0u;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    cp16(st + ST_KD + slot * KD_STR + 16 * (4 * h + c), src + tok * 128 + 16 * (4 * h + c), sz);
    cp16(st + ST_VD + slot * VD_STR + 16 * (4 * h + c), src + VD_OFF + tok * 128 + 16 * (4 * h + c),
         sz);
  }
#pragma unroll
  for (int c = 0; c < 2; ++c)
    cp16(st + ST_VS + slot * VS_STR + 16 * (2 * h + c),
         src + VS_OFF + (tok >> 2) * 64 + 16 * (2 * h + c), sz);
  if (h == 0) cp16(st + ST_KS + slot * KS_STR, src + KS_OFF + tok * 16, sz);
  cp_arrive(bar);
  const uint32_t vm = __ballot_sync(0xffffffffu, __shfl_sync(0xffffffffu, valid, (lane & 15) * 2));
  if (h == 0) st[ST_TM4 + kappa_of_pos(slot)] = (uint8_t)((8 * (tok & 3) - 3) & 31);
  if (lane == 0) *reinterpret_cast<uint16_t*>(st + ST_MASK + 2 * w) = (uint16_t)vm;
  __syncwarp();
  if (lane == 0) mbar_arrive(bar);
}

// POS (bmm1 scale > 0): maxima on raw scores, the scale folded into exp2's argument by FFMA.
template <bool POS>
__global__ void __launch_bounds__(NTHR, CTAS_PER_SM) attn_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  const int row = blockIdx.x / p.splits, split = blockIdx.x - row * p.splits;
  const int ntiles = p.tiles_per_split;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + SM_BAR);
  const uint2* lut = reinterpret_cast<const uint2*>(smem + SM_LUT);
  float* red = reinterpret_cast<float*>(smem + SM_RED);
  uint8_t* Ps = smem + SM_P;

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // ---- gather prologue loads first (positions -> pages), before any setup: they head the critical
  // path ----
  const int b = row / p.rows_per_req;
  const int* prow = p.pos + (size_t)row * TOPK + split * ntiles * TILE + 16 * w + (lane >> 1);
  const int* btr = p.bt + (size_t)b * p.table_width;
  int pk[NSTAGE - 1], pg[NSTAGE - 1];
#pragma unroll
  for (int t = 0; t < NSTAGE - 1; ++t) pk[t] = t < ntiles ? __ldg(prow + t * TILE) : -1;
#pragma unroll
  for (int t = 0; t < NSTAGE - 1; ++t) pg[t] = pk[t] >= 0 ? __ldg(btr + (pk[t] >> 6)) : 0;

  if (tid == 0) {
    for (int s = 0; s < NSTAGE; ++s) mbar_init(&full[s], FULL_COUNT);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < NSTAGE - 1; ++t)
    if (t < ntiles) issue_tile(smem + t * STAGE_BYTES, &full[t], w, lane, pk[t], pg[t], p.kv);
  int pk_a = (NSTAGE - 1) < ntiles ? __ldg(prow + (NSTAGE - 1) * TILE) : -1;
  int pk_b = NSTAGE < ntiles ? __ldg(prow + NSTAGE * TILE) : -1;
  int pg_a = pk_a >= 0 ? __ldg(btr + (pk_a >> 6)) : 0;

  // ---- LUT: E4M3 bytes of RN_satfinite(fl(fl(m * sf) * fl(1/6))) for the 8 E2M1 magnitudes m, per
  // scale byte
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int bb = tid + NTHR * j;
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
  // ---- Q -> smem in the wgmma B layout. MMA k (16kh + 4q' + i) of k-step kk <-> dim 64q' + 8kk +
  // 4kh + i.
  {
    const uint32_t* qrow = reinterpret_cast<const uint32_t*>(p.q + (size_t)row * p.nh * HD);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int idx = tid + NTHR * j;  // word index over [32 heads][64 words]
      const int head = idx >> 6, wd = idx & 63;
      const int qq = wd >> 4, kk = (wd >> 1) & 7, kh = wd & 1;
      const uint32_t v = head < p.nh ? __ldg(qrow + idx) : 0u;
      *reinterpret_cast<uint32_t*>(smem + SM_Q + kk * 1024 + (head >> 3) * 256 + kh * 128 +
                                   (head & 7) * 16 + 4 * qq) = v;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();

  float o[4][16];
#pragma unroll
  for (int mb = 0; mb < 4; ++mb)
#pragma unroll
    for (int j = 0; j < 16; ++j) o[mb][j] = 0.f;
  float lrow[8];        // heads 8j + 2q + e, index 2j + e
  float mown = -1e30f;  // running max of head `lane` (each lane owns one head)
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    lrow[r] = 0.f;
  }
  const float csc = p.c_scale;
  const int pos0 = 16 * w + g, pos1 = pos0 + 8;
  const int kap0 = kappa_of_pos(pos0);  // kappa_of_pos(pos1) == kap0 + 1
  // Q: +64 per 1 KB k-step. P^T: LBO 144 / SBO 288 (16 B pad per core-matrix pair keeps the P^T
  // stores conflict-free), +72 per 1152 B k-step
  const uint64_t dq = make_desc(smem + SM_Q), dp = make_desc(Ps, 144, 288);

  for (int t = 0; t < ntiles; ++t) {
    const int s = t % NSTAGE;
    const uint32_t ph = (t / NSTAGE) & 1;
    const int tn = t + NSTAGE - 1;
    const int pk_cur = pk_a, pg_cur = pg_a;
    pk_a = pk_b;
    pg_a = ldg_pin(btr + (pk_a >= 0 ? (pk_a >> 6) : 0));
    {
      const int pv = ldg_pin(prow + ((tn + 2) < ntiles ? (tn + 2) * TILE : 0));
      pk_b = (tn + 2) < ntiles ? pv : -1;
    }

    mbar_wait(&full[s], ph);
    const uint8_t* st = smem + s * STAGE_BYTES;
    const uint64_t mask = *reinterpret_cast<const uint64_t*>(st + ST_MASK);

    // ---- S^T = K Q^T: A rows = key slots 16w + g (+8), lane covers dims 64q .. 64q+63 ----
    float sacc[16];
    {
      const uint4 k0a = *reinterpret_cast<const uint4*>(st + ST_KD + pos0 * KD_STR + 32 * q);
      const uint4 k0b = *reinterpret_cast<const uint4*>(st + ST_KD + pos0 * KD_STR + 32 * q + 16);
      const uint4 k1a = *reinterpret_cast<const uint4*>(st + ST_KD + pos1 * KD_STR + 32 * q);
      const uint4 k1b = *reinterpret_cast<const uint4*>(st + ST_KD + pos1 * KD_STR + 32 * q + 16);
      const uint32_t ks0 = *reinterpret_cast<const uint32_t*>(st + ST_KS + pos0 * KS_STR + 4 * q);
      const uint32_t ks1 = *reinterpret_cast<const uint32_t*>(st + ST_KS + pos1 * KS_STR + 4 * q);
      const uint32_t kw0[8] = {k0a.x, k0a.y, k0a.z, k0a.w, k0b.x, k0b.y, k0b.z, k0b.w};
      const uint32_t kw1[8] = {k1a.x, k1a.y, k1a.z, k1a.w, k1b.x, k1b.y, k1b.z, k1b.w};
      // two batches of 4 k-steps: 16 live A registers per batch, so the 4 wgmmas of a batch can
      // pipeline
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint32_t ka[4][4];
#pragma unroll
        for (int k2 = 0; k2 < 4; k2 += 2) {
          const int kk = 4 * half + k2;
          const uint2 t0 = lut[(ks0 >> (4 * kk)) & 0xff];
          const uint2 t1 = lut[(ks1 >> (4 * kk)) & 0xff];
#pragma unroll
          for (int k3 = 0; k3 < 2; ++k3) {
            cvt8(kw0[kk + k3], t0.x, t0.y, ka[k2 + k3][0], ka[k2 + k3][2]);
            cvt8(kw1[kk + k3], t1.x, t1.y, ka[k2 + k3][1], ka[k2 + k3][3]);
          }
        }
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) fence_u4(ka[k2]);
        wg_fence();
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2)
          wgmma_n32(sacc, ka[k2], dq + (4 * half + k2) * 64, half + k2);
        wg_commit();
        wg_wait<0>();  // (first batch) also retires PV of the previous tile
      }
      fence_regs(sacc);
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) fence_regs(o[mb]);
    }

    // ---- online softmax over keys. sacc[4j + 2h + e] = (key slot pos_h, head 8j + 2q + e) ----
    float xm[8];
    const float sc_in =
        POS ? 1.f : csc;  // scale applied before the max (generic sign) or inside exp2 (POS)
    if (mask == ~0ull) {
      if (!POS) {
#pragma unroll
        for (int i = 0; i < 16; ++i) sacc[i] *= sc_in;
      }
    } else {
      const bool v0 = (mask >> pos0) & 1ull, v1 = (mask >> pos1) & 1ull;
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          sacc[4 * j + e] = v0 ? sacc[4 * j + e] * sc_in : -INFINITY;
          sacc[4 * j + 2 + e] = v1 ? sacc[4 * j + 2 + e] * sc_in : -INFINITY;
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
      xm[r] = fmaxf(sacc[4 * (r >> 1) + (r & 1)], sacc[4 * (r >> 1) + 2 + (r & 1)]);
    // transposed butterfly over the 8 g-lanes: lane ends with the warp max of head index
    // r = 4(g&1) + 2((g>>1)&1) + ((g>>2)&1)
    {
      const bool b0 = g & 1, b1 = (g >> 1) & 1, b2 = (g >> 2) & 1;
      float w1[4], w2[2];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float snd = b0 ? xm[k] : xm[4 + k];
        const float kp = b0 ? xm[4 + k] : xm[k];
        w1[k] = fmaxf(kp, __shfl_xor_sync(0xffffffffu, snd, 4));
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float snd = b1 ? w1[k] : w1[2 + k];
        const float kp = b1 ? w1[2 + k] : w1[k];
        w2[k] = fmaxf(kp, __shfl_xor_sync(0xffffffffu, snd, 8));
      }
      const float snd = b2 ? w2[0] : w2[1];
      const float kp = b2 ? w2[1] : w2[0];
      const float m_ = fmaxf(kp, __shfl_xor_sync(0xffffffffu, snd, 16));
      const int r = 4 * b0 + 2 * b1 + b2;
      red[(8 * (r >> 1) + 2 * q + (r & 1)) * NW + w] = m_;
    }
    bar_sync(1, NTHR);

    // all warps are done with tile t-1 (and its PV wgmmas retired): refill its stage with tile tn
    if (tn < ntiles)
      issue_tile(smem + (tn % NSTAGE) * STAGE_BYTES, &full[tn % NSTAGE], w, lane, pk_cur, pg_cur,
                 p.kv);

    float alpha[8];
    // lane l reduces head l over the 4 warps and updates its running max / alpha; each thread then
    // gathers the new max and alpha of its 8 heads by shuffle
    const float4 rml = *reinterpret_cast<const float4*>(red + lane * NW);
    const float tml = fmaxf(fmaxf(rml.x, rml.y), fmaxf(rml.z, rml.w));
    const float mnl =
        fmaxf(mown, POS ? tml * csc : tml);  // csc > 0: max(csc * s) = csc * max(s) exactly
    const float al = exp2f(mown - mnl);
    mown = mnl;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int r = 2 * j + e;
        const float mn = __shfl_sync(0xffffffffu, mnl, 8 * j + 2 * q + e);
        alpha[r] = __shfl_sync(0xffffffffu, al, 8 * j + 2 * q + e);
        const float p0 = exp2f(POS ? fmaf(sacc[4 * j + e], csc, -mn) : sacc[4 * j + e] - mn);
        const float p1 =
            exp2f(POS ? fmaf(sacc[4 * j + 2 + e], csc, -mn) : sacc[4 * j + 2 + e] - mn);
        lrow[r] = lrow[r] * alpha[r] + (p0 + p1);
        const uint32_t pk = cvt2_e4m3(448.f * p0, 448.f * p1);
        const int kap = kap0;
        *reinterpret_cast<uint16_t*>(Ps + (kap >> 5) * 1152 + j * 288 + ((kap >> 4) & 1) * 144 +
                                     (2 * q + e) * 16 + (kap & 15)) = (uint16_t)pk;
      }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bar_sync(2, NTHR);

    // rescale only when some head's running max moved (al is lane-owned and the same in every warp;
    // multiplying by alpha == 1 is the identity)
    if (__any_sync(0xffffffffu, al != 1.f)) {
#pragma unroll
      for (int mb = 0; mb < 4; ++mb)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 2; ++e) o[mb][4 * j + 2 * h + e] *= alpha[2 * j + e];
    }

    // ---- O^T += V^T P^T. A row (16w + g + 8h) of dim block mb <-> dim 8(8w+g) + 2mb + h ----
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t va[4][4];
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        const uint32_t tmw =
            *reinterpret_cast<const uint32_t*>(st + ST_TM4 + 32 * ks + 16 * grp + 4 * q);
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int pos = 32 * ks + 8 * i + 2 * q + grp;
          const uint32_t raw =
              *reinterpret_cast<const uint32_t*>(st + ST_VD + pos * VD_STR + 32 * w + 4 * g);
          // word (g>>1) of chunk w holds the scales of group 4w + (g>>1) for the block's 4 tokens;
          // byte t&3 is ours. rotr(word, 8 * (t&3) - 3) & 0x7f8 = that byte * 8 = its LUT byte
          // offset
          const uint32_t sw =
              *reinterpret_cast<const uint32_t*>(st + ST_VS + pos * VS_STR + 16 * w + 4 * (g >> 1));
          const uint32_t rot = (tmw >> (8 * i)) & 31;
          const uint32_t off = __funnelshift_r(sw, sw, rot) & 0x7f8u;
          const uint2 tab =
              *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(lut) + off);
          cvt8(raw, tab.x, tab.y, lo[i], hi[i]);
        }
        uint32_t y[8];
        transpose4(lo, y);
        transpose4(hi, y + 4);
#pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
          va[mb][2 * grp] = y[2 * mb];
          va[mb][2 * grp + 1] = y[2 * mb + 1];
        }
      }
      if (ks == 1) wg_wait<0>();  // first PV batch done: its A registers may be reused
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) fence_u4(va[mb]);
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) fence_regs(o[mb]);
      wg_fence();
#pragma unroll
      for (int mb = 0; mb < 4; ++mb) wgmma_n32(o[mb], va[mb], dp + ks * 72, 1);
      wg_commit();
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int mb = 0; mb < 4; ++mb) fence_regs(o[mb]);

  // ---- epilogue ----
  float lt[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float l_ = lrow[r];
    l_ += __shfl_xor_sync(0xffffffffu, l_, 4);
    l_ += __shfl_xor_sync(0xffffffffu, l_, 8);
    l_ += __shfl_xor_sync(0xffffffffu, l_, 16);
    lt[r] = l_;
  }
  if (g == 0) {
#pragma unroll
    for (int r = 0; r < 8; ++r) red[(8 * (r >> 1) + 2 * q + (r & 1)) * NW + w] = lt[r];
  }
  bar_sync(1, NTHR);
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int head = 8 * (r >> 1) + 2 * q + (r & 1);
    const float4 rl = *reinterpret_cast<const float4*>(red + head * NW);
    lt[r] = (rl.x + rl.y) + (rl.z + rl.w);
  }

  // thread holds, per head 8j + 2q + e, dims 8(8w+g) + (2mb + h) = o[mb][4j + 2h + e]
  const int d0 = 8 * (8 * w + g);
  if (p.splits == 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int r = 2 * j + e, head = 8 * j + 2 * q + e;
        if (head >= p.nh) continue;
        const float sc_ = p.out_scale / lt[r];
        uint32_t pk[4];
#pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
          __nv_bfloat162 v2 =
              __floats2bfloat162_rn(o[mb][4 * j + e] * sc_, o[mb][4 * j + 2 + e] * sc_);
          pk[mb] = *reinterpret_cast<uint32_t*>(&v2);
        }
        *reinterpret_cast<uint4*>(p.out + ((size_t)row * p.nh + head) * HD + d0) =
            make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
  } else {
    const size_t slot = (size_t)row * p.splits + split;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int head = 8 * j + 2 * q + e;
        if (head >= p.nh) continue;
        float4* dst = reinterpret_cast<float4*>(p.opart + (slot * NH + head) * HD + d0);
        dst[0] =
            make_float4(o[0][4 * j + e], o[0][4 * j + 2 + e], o[1][4 * j + e], o[1][4 * j + 2 + e]);
        dst[1] =
            make_float4(o[2][4 * j + e], o[2][4 * j + 2 + e], o[3][4 * j + e], o[3][4 * j + 2 + e]);
      }
    if (w == 0) p.mlpart[slot * 64 + lane] = mown;
    if (w == 0 && g == 0) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int head = 8 * (r >> 1) + 2 * q + (r & 1);
        p.mlpart[slot * 64 + 32 + head] = lt[r];
      }
    }
  }
}

// One block per (row, head): 64 threads x 4 dims. Launched with programmatic dependent launch:
// waits for the attention grid, then merges the S split partials by exp2(m_s - M) weights (fully
// unrolled: all loads in flight).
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

}  // namespace sdsa1

static int sdsa1_choose_splits(int R) {
  // ~2 CTAs per SM worth of work items; from R = 8 on at least 2 tiles per CTA (1-tile CTAs are
  // dominated by fixed latency once there are enough of them to fill the GPU)
  const int slots = sdsa1::CTAS_PER_SM * 132;
  const int max_splits = R < 8 ? 32 : 16;
  int splits = 1;
  while (splits < max_splits && R * splits * 2 <= slots) splits *= 2;
  return splits;
}

// Scratch needed (floats) for R rows.
size_t sdsa1_scratch_floats(int R) {
  const int splits = sdsa1_choose_splits(R);
  if (splits == 1) return 0;
  return (size_t)R * splits * (sdsa1::NH * sdsa1::HD + 64);
}

void sdsa1_launch(const void* q, const void* kv, const int* pos, const int* bt, void* out,
                  float* scratch, int R, int B, int table_width, int nh, float bmm1, float bmm2,
                  cudaStream_t stream) {
  using namespace sdsa1;
  int device = 0;
  flashinfer::sdsa_nvfp4::CheckCuda(cudaGetDevice(&device), "cudaGetDevice");
  flashinfer::sdsa_nvfp4::SetMaxDynamicSmem(reinterpret_cast<const void*>(attn_kernel<true>),
                                            SMEM_BYTES, device);
  flashinfer::sdsa_nvfp4::SetMaxDynamicSmem(reinterpret_cast<const void*>(attn_kernel<false>),
                                            SMEM_BYTES, device);
  const int splits = sdsa1_choose_splits(R);
  Params p;
  p.q = static_cast<const uint8_t*>(q);
  p.kv = static_cast<const uint8_t*>(kv);
  p.pos = pos;
  p.bt = bt;
  p.out = static_cast<__nv_bfloat16*>(out);
  p.opart = scratch;
  p.mlpart = scratch ? scratch + (size_t)R * splits * NH * HD : nullptr;
  p.table_width = table_width;
  p.nh = nh;
  p.rows_per_req = R / B;
  p.splits = splits;
  p.tiles_per_split = (TOPK / TILE) / splits;
  p.c_scale = bmm1 * 6.0f * 1.4426950408889634f;
  p.out_scale = bmm2 * 6.0f / 448.0f;
  if (p.c_scale > 0.f)
    attn_kernel<true><<<R * splits, NTHR, SMEM_BYTES, stream>>>(p);
  else
    attn_kernel<false><<<R * splits, NTHR, SMEM_BYTES, stream>>>(p);
  // the merge must not run after a failed attention launch; main.cu checks the merge launch
  flashinfer::sdsa_nvfp4::CheckCuda(cudaGetLastError(), "small attention launch");
  if (splits > 1) {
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
    switch (splits) {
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
