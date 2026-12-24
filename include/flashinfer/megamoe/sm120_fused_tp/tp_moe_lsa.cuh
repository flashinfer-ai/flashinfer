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
// SM120 Track A Unified Low-Latency TP MoE v4 (tp_moe_v4.cuh):
//   - Native W4A4 (mxf4nvf4.m16n8k64) AND Strict W4A8 (mxf8f6f4.m16n8k32) in one template <kAct,
//   kTileN, kNb2>
//   - Zero-stage() direct-pointer forward() AND single-launch fused forward_bf16()
//   - Coalesced uint4 packed route exchange (64 B/token) + 1 release word per peer
//   - 1-flag-per-token arrival (tok_flag[dst][rank][t]) eliminating TOPK*W sparse list releases &
//   O(T^2) scans
//   - Compact active-expert map (n_act <= E) in SMEM (96 B vs 9.2 KB at B=1)
//   - Single end-of-Phase-3 per-CTA __threadfence_system() instead of per-chunk sys fences inside
//   FC2
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tpmoe_v4 {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;      // 256 threads/CTA, 2 CTAs/SM (128 regs, 0 spills)
constexpr int kRowsPerItem = kWarps * 16;  // FC1: 128 weight rows per item at split1=1
constexpr int kTile = 8;
constexpr int kPfAhead = 256;  // 4 K128 blocks ahead for full GDDR7 saturation
constexpr int kPfBytes = 8192;
constexpr int kMaxWorld = 8;
constexpr int kMaxE = 512;
constexpr int kMaxTopk = 8;
constexpr int kMaxTokens = 4096;
constexpr uint64_t kSpinNs = 20000000000ull;
constexpr unsigned long long kEp48Mask = (1ull << 48) - 1;

enum ActDtype : int {
  kMXFP4 = 0,
  kFP8 = 1,
};

// Strict lossless return codec (no FP6 in SM120 Fused-TP)
enum ReturnCodec : int {
  kLosslessBf16 = 0,
  kLosslessInt8 = 1,
};

// Packed 64-byte (4 x uint4) per-token route record for coalesced PCIe BAR1 exchange
struct alignas(16) RouteRec {
  int16_t ids[kMaxTopk];  // 16 B (deduplicated global expert ids, -1 = masked)
  float w[kMaxTopk];      // 32 B
  int n_valid;            // 4 B
  int pad[3];             // 12 B
};
static_assert(sizeof(RouteRec) == 64, "RouteRec must be 64 bytes (4 x uint4)");

__host__ __device__ constexpr size_t pool_row_bytes(int H, int act_dtype) {
  const size_t x_b = (act_dtype == kMXFP4) ? size_t(H / 2) : size_t(H);
  const size_t sf_b = (size_t(H / 32) + 15) & ~size_t(15);
  return (x_b + sf_b + 15) & ~size_t(15);
}

__host__ __device__ constexpr int inter_s_words(int I) { return (((I + 127) / 128) + 3) & ~3; }

constexpr int kErrRouteWait = 1, kErrMapWait = 2, kErrTokWait = 3, kErrL1Wait = 4,
              kErrCombineWait = 5;
constexpr int kCtrQueue = 0, kCtrCtasDone = 1, kCtrErr = 2, kCtrErrCount = 3, kCtrExit = 4,
              kCtrEpoch = 5, kCtrCalls = 6, kCtrMapReady = 8, kCtrMapErr = 9, kCtrLocQueue = 10,
              kCtrRoutePushed = 11, kCtrL1 = 16, kCtrLocL1 = 16 + kMaxE;
constexpr int kCtrInts = kCtrLocL1 + kMaxTopk;

// Compact L2-resident global Map built once per call by CTA 0
struct Map {
  int n_act;          // number of active experts (<= E)
  int ntiles;         // total expert tiles across active experts
  int T_all;          // total tokens across all ranks
  int act_e[kMaxE];   // compact active expert global id
  int act_ne[kMaxE];  // token count per active expert
  int act_tiles_prefix[kMaxE + 1];
  int act_tok_prefix[kMaxE + 1];
  int tw[kMaxWorld];
  int tw_prefix[kMaxWorld + 1];
  int e_to_act[kMaxE];  // global e -> compact act_i (or -1)
  int slot_cnt[kMaxE];  // per-act_i atomic scatter counter (zeroed by CTA 0)
};

struct Peers {
  uint8_t* pool[kMaxWorld];                  // [W][TCAP] rows of pool_row_bytes(H, act_dtype)
  unsigned long long* tok_flag[kMaxWorld];   // [W][TCAP] ep48 arrival flag (1 per token!)
  RouteRec* route[kMaxWorld];                // [2][W][TCAP] double-buffered 64B route records
  unsigned long long* route_hdr[kMaxWorld];  // [2][W] double-buffered (ep32 << 32) | T_w
  __nv_bfloat16* rs[kMaxWorld];              // [2][W][TCAP][H] double-buffered partial rows
  int* rs_flag[kMaxWorld];                   // [W] epoch
};

struct Args {
  // Direct caller pointers (zero stage() copy!)
  const uint8_t* x;             // [T][H/2 or H] pre-quantized (null if x_bf16 != null)
  const uint8_t* x_sf;          // [T][H/32] ue8m0
  const __nv_bfloat16* x_bf16;  // [T][H] BF16 for fused forward_bf16() (null if pre-quantized)
  const int64_t* topk_ids;      // [T][TOPK]
  const float* topk_w;          // [T][TOPK]
  __nv_bfloat16* out;           // [T][H]
  // Weights (this rank's TP slice I)
  const uint8_t* l1;   // [E][2I][H/2] gate/up interleaved per 16 rows
  const uint8_t* l2;   // [E][H][I/2]
  const uint8_t* l1s;  // [E][2I/16][H/128][16]
  const uint8_t* l2s;  // [E][H/16][(I+127)/128][16]
  size_t l1_stride, l2_stride, l1s_stride, l2s_stride;
  // Workspace
  uint8_t* inter;     // [ROWS][I/2 or I]
  uint32_t* inter_s;  // [ROWS][inter_s_words(I)]
  int4* tmeta;        // [ROWS] {wt, weight_bits, n_valid, k}
  int* exp_tok;       // [W*TCAP*TOPK] packed (w << 16) | (t << 3) | k
  float* acc;         // [W*TCAP][H] fp32, zero between calls
  int* tokcnt;        // [W*TCAP][H / kRows2]
  Map* gmap;
  int* ctr;                    // [kCtrInts]
  unsigned long long* stamps;  // optional [grid][16]
  float* f1acc;                // [ksi][f1rows][2I]
  int* f1cnt;                  // [f1rows/8][2I/64]
  int f1rows;
  long long pf_bytes;
  Peers peers;
  int T, H, I_real, I_pad, E, W, TOPK, TCAP, rank;
  int return_codec;
  int split1, ksi, rbmajor, pf_fc2;
  float swiglu_limit;
};

// ---------------- PTX helpers ----------------
__device__ __forceinline__ uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ int ld_acq_sys_i32(const int* p) {
  int v;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acq_gpu_i32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys_i32(int* p, int v) {
  asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_rel_gpu_i32(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acq_sys_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ void red_add_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(a), "f"(b),
               "f"(c), "f"(d)
               : "memory");
}
__device__ __forceinline__ bool wait_ge(const int* p, int v, bool sys) {
  const uint64_t t0 = gtime();
  while (static_cast<int>(static_cast<unsigned>(sys ? ld_acq_sys_i32(p) : ld_acq_gpu_i32(p)) -
                          static_cast<unsigned>(v)) < 0)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ unsigned long long ld_acq_gpu_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ bool wait_u64_eq(const unsigned long long* p,
                                            unsigned long long target) {
  if (ld_acq_sys_u64(p) == target) return true;
  const uint64_t t0 = gtime();
  while (ld_acq_sys_u64(p) != target)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ bool wait_u64_eq_gpu(const unsigned long long* p,
                                                unsigned long long target) {
  if (ld_acq_gpu_u64(p) == target) return true;
  const uint64_t t0 = gtime();
  while (ld_acq_gpu_u64(p) != target)
    if (gtime() - t0 > kSpinNs) return false;
  return true;
}
__device__ __forceinline__ bool wait_hdr_u64(const unsigned long long* p, uint32_t ep32,
                                             unsigned long long& out) {
  unsigned long long v = ld_acq_sys_u64(p);
  if (static_cast<uint32_t>(v >> 32) == ep32) {
    out = v;
    return true;
  }
  const uint64_t t0 = gtime();
  while (true) {
    v = ld_acq_sys_u64(p);
    if (static_cast<uint32_t>(v >> 32) == ep32) {
      out = v;
      return true;
    }
    if (gtime() - t0 > kSpinNs) return false;
  }
}

__device__ __forceinline__ void mma_w4a4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t sid_a, uint32_t sfb,
                                         uint16_t sid_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1."
      "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,0},%12,{%13,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(sid_a),
        "r"(sfb), "h"(sid_b));
}

__device__ __forceinline__ void mma_w4a8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1, uint32_t sfa, uint16_t sid_a, uint32_t sfb,
                                         uint16_t sid_b) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3."
      "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,0},{%12},{%13,0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(sid_a),
        "r"(sfb), "h"(sid_b));
}

__device__ __forceinline__ void quad_transpose(uint32_t (&v)[4], int c) {
#pragma unroll
  for (int m = 2; m >= 1; m >>= 1) {
    const bool hi = (c & m) != 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q & m) continue;
      const uint32_t r = __shfl_xor_sync(0xffffffffu, hi ? v[q] : v[q | m], m);
      if (hi)
        v[q] = r;
      else
        v[q | m] = r;
    }
  }
}

__device__ __forceinline__ uint32_t spread4(uint32_t w, uint32_t half_selector) {
  const uint32_t t = __byte_perm(w, 0u, half_selector);
  return ((t & 0x000F000Fu) << 2) | ((t & 0x00F000F0u) << 6);
}

__device__ __forceinline__ float mul_rn_ieee(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// Exact v10_r14 MXFP4 quantization (per 32 floats -> 4 uint32 = 16 B + 1 UE8M0 byte)
__device__ __forceinline__ uint8_t quant32_mxfp4(const float (&v)[32], uint32_t (&q4)[4]) {
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float av = fabsf(v[i]);
    has_nan |= isnan(v[i]);
    amax = fmaxf(amax, av);
  }
  constexpr float kRcp6 = 0.1666666716337204f;
  const int bits = __float_as_int(mul_rn_ieee(amax, kRcp6));
  int e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
  e = has_nan ? 254 : max(1, min(254, e));
  const float inv = __int_as_float((254 - e) << 23);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    asm volatile(
        "{\n"
        " .reg .b8 t0, t1, t2, t3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t0, %2, %1;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t1, %4, %3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t2, %6, %5;\n"
        " cvt.rn.satfinite.e2m1x2.f32 t3, %8, %7;\n"
        " mov.b32 %0, {t0, t1, t2, t3};\n"
        "}\n"
        : "=r"(q4[w])
        : "f"(mul_rn_ieee(v[w * 8 + 0], inv)), "f"(mul_rn_ieee(v[w * 8 + 1], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 2], inv)), "f"(mul_rn_ieee(v[w * 8 + 3], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 4], inv)), "f"(mul_rn_ieee(v[w * 8 + 5], inv)),
          "f"(mul_rn_ieee(v[w * 8 + 6], inv)), "f"(mul_rn_ieee(v[w * 8 + 7], inv)));
  }
  return uint8_t(e);
}

// Exact v10_r14 MXFP8 quantization (per 32 floats -> 8 uint32 = 32 B + 1 UE8M0 byte)
__device__ __forceinline__ uint8_t quant32_mxfp8_store(const float (&v)[32], uint4* dst4) {
  float amax = 0.f;
  bool has_nan = false;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float av = fabsf(v[i]);
    has_nan |= isnan(v[i]);
    amax = fmaxf(amax, av);
  }
  constexpr float kRcp448 = 0.0022321429569274187f;
  int e = 0;
  if (has_nan) {
    e = 254;
  } else if (amax > 0.f) {
    const int bits = __float_as_int(mul_rn_ieee(amax, kRcp448));
    e = ((bits >> 23) & 255) + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
    e = max(0, min(254, e));
  }
  const float inv = __int_as_float((254 - e) << 23);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    uint32_t q4[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = (half * 4 + w) * 4;
      asm volatile(
          "{\n"
          " .reg .b16 h0, h1;\n"
          " cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n"
          " cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n"
          " mov.b32 %0, {h0, h1};\n"
          "}\n"
          : "=r"(q4[w])
          : "f"(mul_rn_ieee(v[idx + 0], inv)), "f"(mul_rn_ieee(v[idx + 1], inv)),
            "f"(mul_rn_ieee(v[idx + 2], inv)), "f"(mul_rn_ieee(v[idx + 3], inv)));
    }
    dst4[half] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
  }
  return uint8_t(e);
}

// Unified W4A4 / W4A8 block-scaled GEMM over K sub-range [kbeg, kbeg + K) (kbeg % 128 == 0, K % 64
// == 0). Compact register footprint (<= 128 regs/thr, 0 spills -> 2 CTAs/SM) + 4-stage L2 weight
// prefetch.
template <int kAct, int NH, int kNbPerWarp = 1, bool kKeepL2 = false>
__device__ __forceinline__ void item_gemm(float (&acc)[kNbPerWarp][NH][4], const uint8_t* W,
                                          const uint32_t* WS, int nb0, int Ks, int kbeg, int K,
                                          const uint8_t* x_base, size_t x_stride,
                                          const uint8_t* xs_base, size_t xs_stride,
                                          const int (&row_idx)[NH], int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int kq = (Ks + 127) >> 7;
  const int k_half = K >> 1;
  const uint32_t w_row_b = uint32_t(Ks >> 1);
  const uint32_t w_row8_b = w_row_b * 8u;
  const uint8_t* const wbase = W + size_t(nb0 * 16 + g) * w_row_b + (kbeg >> 1);
  const char* const pf =
      reinterpret_cast<const char*>(W) + size_t(nb0 * 16 + (lane & 15)) * w_row_b + (kbeg >> 1);
  const uint32_t* const sp0 = WS + size_t(nb0) * kq * 16 + (kbeg >> 7) * 16 + g + (lane & 1) * 8;
  const uint32_t sp_stride = uint32_t(kq) * 16u;

  const uint8_t* const xb =
      (kAct == kMXFP4) ? (x_base + (kbeg >> 1) + c * 4) : (x_base + kbeg + c * 8);
  const uint8_t* const xsb = xs_base + (kbeg >> 7) * 4;
  constexpr bool kCacheX = (NH <= 2);
  const uint8_t* xp[kCacheX ? NH : 1];
  const uint32_t* xsp[kCacheX ? NH : 1];
  const uint32_t x_stride32 = uint32_t(x_stride);
  const uint32_t xs_stride32 = uint32_t(xs_stride);
  if constexpr (kCacheX) {
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      xp[h] = xb + size_t(row_idx[h]) * x_stride;
      xsp[h] = reinterpret_cast<const uint32_t*>(xsb + size_t(row_idx[h]) * xs_stride);
    }
  }
#pragma unroll
  for (int j = 0; j < kNbPerWarp; ++j)
#pragma unroll
    for (int h = 0; h < NH; ++h) acc[j][h][0] = acc[j][h][1] = acc[j][h][2] = acc[j][h][3] = 0.f;

  auto ld_w128 = [&](int j, int r, int k128) -> uint4 {
    const uint4* ptr =
        reinterpret_cast<const uint4*>(wbase + size_t(j * 2 + r) * w_row8_b + size_t(k128) * 64) +
        c;
    if constexpr (kKeepL2)
      return __ldcg(ptr);
    else
      return __ldcs(ptr);
  };
  auto ld_w64 = [&](const uint2* ptr) -> uint2 {
    if constexpr (kKeepL2)
      return __ldcg(ptr);
    else
      return __ldcs(ptr);
  };
  auto ld_sfa = [&](int j, int k128) -> uint32_t {
    return __ldg(sp0 + size_t(j) * sp_stride + k128 * 16);
  };
  auto ld_xs = [&](int h, int k128) -> uint32_t {
    if constexpr (kCacheX)
      return __ldca(xsp[h] + k128);
    else
      return __ldca(reinterpret_cast<const uint32_t*>(xsb + uint32_t(row_idx[h]) * xs_stride32 +
                                                      uint32_t(k128) * 4u));
  };
  auto ld_x_fp8 = [&](int h, int step) -> uint2 {
    if constexpr (kCacheX)
      return __ldca(reinterpret_cast<const uint2*>(xp[h] + size_t(step) * 32));
    else
      return __ldca(reinterpret_cast<const uint2*>(xb + uint32_t(row_idx[h]) * x_stride32 +
                                                   uint32_t(step) * 32u));
  };
  auto ld_x_fp4 = [&](int h, int k128, int u, int half) -> uint32_t {
    const uint32_t off = uint32_t(k128) * 64u + uint32_t(u) * 32u + uint32_t(half) * 16u;
    if constexpr (kCacheX)
      return __ldca(reinterpret_cast<const uint32_t*>(xp[h] + off));
    else
      return __ldca(
          reinterpret_cast<const uint32_t*>(xb + uint32_t(row_idx[h]) * x_stride32 + off));
  };
  auto pf_l2 = [&](int k128) {
    if (kPfAhead > 0 && lane < 16 && k128 * 64 + kPfAhead < k_half)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + size_t(k128) * 64 + kPfAhead));
  };

  auto mma_k128_step = [&](uint32_t(&w0)[4], uint32_t(&w8)[4], int j, uint32_t sfa,
                           const uint32_t(&sfb)[NH], int k128) {
    if constexpr (kAct == kMXFP4) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint16_t sel = uint16_t(u * 2);
        const uint32_t af[4] = {w0[u * 2], w8[u * 2], w0[u * 2 + 1], w8[u * 2 + 1]};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint32_t b0 = ld_x_fp4(h, k128, u, 0);
          const uint32_t b1 = ld_x_fp4(h, k128, u, 1);
          mma_w4a4(acc[j][h], af, b0, b1, sfa, sel, sfb[h], sel);
        }
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint16_t sel = uint16_t(s);
        const int step = k128 * 4 + s;
        const uint32_t af[4] = {spread4(w0[s], 0x4140u), spread4(w8[s], 0x4140u),
                                spread4(w0[s], 0x4342u), spread4(w8[s], 0x4342u)};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh = ld_x_fp8(h, step);
          mma_w4a8(acc[j][h], af, bh.x, bh.y, sfa, sel, sfb[h], sel);
        }
      }
    }
  };

  auto mma_k128_step2 = [&](uint32_t(&w00)[4], uint32_t(&w08)[4], uint32_t(&w10)[4],
                            uint32_t(&w18)[4], uint32_t sf0, uint32_t sf1, const uint32_t(&sfb)[NH],
                            int k128) {
    if constexpr (kAct == kMXFP4) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint16_t sel = uint16_t(u * 2);
        const uint32_t af0[4] = {w00[u * 2], w08[u * 2], w00[u * 2 + 1], w08[u * 2 + 1]};
        const uint32_t af1[4] = {w10[u * 2], w18[u * 2], w10[u * 2 + 1], w18[u * 2 + 1]};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint32_t b0 = ld_x_fp4(h, k128, u, 0);
          const uint32_t b1 = ld_x_fp4(h, k128, u, 1);
          mma_w4a4(acc[0][h], af0, b0, b1, sf0, sel, sfb[h], sel);
          mma_w4a4(acc[1][h], af1, b0, b1, sf1, sel, sfb[h], sel);
        }
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint16_t sel = uint16_t(s);
        const int step = k128 * 4 + s;
        const uint32_t af0[4] = {spread4(w00[s], 0x4140u), spread4(w08[s], 0x4140u),
                                 spread4(w00[s], 0x4342u), spread4(w08[s], 0x4342u)};
        const uint32_t af1[4] = {spread4(w10[s], 0x4140u), spread4(w18[s], 0x4140u),
                                 spread4(w10[s], 0x4342u), spread4(w18[s], 0x4342u)};
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint2 bh = ld_x_fp8(h, step);
          mma_w4a8(acc[0][h], af0, bh.x, bh.y, sf0, sel, sfb[h], sel);
          mma_w4a8(acc[1][h], af1, bh.x, bh.y, sf1, sel, sfb[h], sel);
        }
      }
    }
  };

  auto run_k64_tail = [&](const uint2(&w0_in)[kNbPerWarp], const uint2(&w8_in)[kNbPerWarp],
                          const uint32_t(&sfa_in)[kNbPerWarp]) {
    const int kc = (k_half >> 5) - 1;
    const int base = lane & ~3;
    uint32_t sfb[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, kc >> 1);
    uint32_t wg0_a[kNbPerWarp], wg8_0_a[kNbPerWarp], wg1_a[kNbPerWarp], wg8_1_a[kNbPerWarp];
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j) {
      const uint2 w0 = w0_in[j];
      const uint2 w8 = w8_in[j];
      const uint32_t w0_x0 = __shfl_sync(0xffffffffu, w0.x, base + (c >> 1));
      const uint32_t w0_y0 = __shfl_sync(0xffffffffu, w0.y, base + (c >> 1));
      const uint32_t w8_x0 = __shfl_sync(0xffffffffu, w8.x, base + (c >> 1));
      const uint32_t w8_y0 = __shfl_sync(0xffffffffu, w8.y, base + (c >> 1));
      wg0_a[j] = (c & 1) ? w0_y0 : w0_x0;
      wg8_0_a[j] = (c & 1) ? w8_y0 : w8_x0;
      const uint32_t w0_x1 = __shfl_sync(0xffffffffu, w0.x, base + 2 + (c >> 1));
      const uint32_t w0_y1 = __shfl_sync(0xffffffffu, w0.y, base + 2 + (c >> 1));
      const uint32_t w8_x1 = __shfl_sync(0xffffffffu, w8.x, base + 2 + (c >> 1));
      const uint32_t w8_y1 = __shfl_sync(0xffffffffu, w8.y, base + 2 + (c >> 1));
      wg1_a[j] = (c & 1) ? w0_y1 : w0_x1;
      wg8_1_a[j] = (c & 1) ? w8_y1 : w8_x1;
    }
    if constexpr (kAct == kMXFP4) {
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint32_t b0 = ld_x_fp4(h, kc >> 1, 0, 0);
        const uint32_t b1 = ld_x_fp4(h, kc >> 1, 0, 1);
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint32_t af[4] = {wg0_a[j], wg8_0_a[j], wg1_a[j], wg8_1_a[j]};
          mma_w4a4(acc[j][h], af, b0, b1, sfa_in[j], 0, sfb[h], 0);
        }
      }
    } else {
      const uint16_t sel0 = uint16_t((kc * 2) & 3);
      const uint16_t sel1 = uint16_t((kc * 2 + 1) & 3);
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint2 bh0 = ld_x_fp8(h, kc * 2);
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint32_t a0[4] = {spread4(wg0_a[j], 0x4140u), spread4(wg8_0_a[j], 0x4140u),
                                  spread4(wg0_a[j], 0x4342u), spread4(wg8_0_a[j], 0x4342u)};
          mma_w4a8(acc[j][h], a0, bh0.x, bh0.y, sfa_in[j], sel0, sfb[h], sel0);
        }
      }
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint2 bh1 = ld_x_fp8(h, kc * 2 + 1);
#pragma unroll
        for (int j = 0; j < kNbPerWarp; ++j) {
          const uint32_t a1[4] = {spread4(wg1_a[j], 0x4140u), spread4(wg8_1_a[j], 0x4140u),
                                  spread4(wg1_a[j], 0x4342u), spread4(wg8_1_a[j], 0x4342u)};
          mma_w4a8(acc[j][h], a1, bh1.x, bh1.y, sfa_in[j], sel1, sfb[h], sel1);
        }
      }
    }
  };

  if constexpr (NH == 1 && kNbPerWarp == 1) {
    // True K256 register double-buffering (width=8 FC1)
    const int k128_full = (k_half >> 6) & ~1;
    if (k128_full > 0) {
      uint32_t wq[2][2][4];
      uint4 wn[2][2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint4 t0 = ld_w128(0, 0, p), t1 = ld_w128(0, 1, p);
        wq[p][0][0] = t0.x;
        wq[p][0][1] = t0.y;
        wq[p][0][2] = t0.z;
        wq[p][0][3] = t0.w;
        wq[p][1][0] = t1.x;
        wq[p][1][1] = t1.y;
        wq[p][1][2] = t1.z;
        wq[p][1][3] = t1.w;
      }
#pragma unroll 1
      for (int k128 = 0; k128 < k128_full; k128 += 2) {
        pf_l2(k128);
        if (k128 + 2 < k128_full) {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            wn[p][0] = ld_w128(0, 0, k128 + 2 + p);
            wn[p][1] = ld_w128(0, 1, k128 + 2 + p);
          }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint32_t sfa = ld_sfa(0, k128 + p);
          uint32_t sfb[1] = {ld_xs(0, k128 + p)};
          quad_transpose(wq[p][0], c);
          quad_transpose(wq[p][1], c);
          mma_k128_step(wq[p][0], wq[p][1], 0, sfa, sfb, k128 + p);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          wq[p][0][0] = wn[p][0].x;
          wq[p][0][1] = wn[p][0].y;
          wq[p][0][2] = wn[p][0].z;
          wq[p][0][3] = wn[p][0].w;
          wq[p][1][0] = wn[p][1].x;
          wq[p][1][1] = wn[p][1].y;
          wq[p][1][2] = wn[p][1].z;
          wq[p][1][3] = wn[p][1].w;
        }
      }
    }
    if ((k_half >> 6) & 1) {
      const int k128 = (k_half >> 6) & ~1;
      const uint4 w0 = ld_w128(0, 0, k128), w8 = ld_w128(0, 1, k128);
      const uint32_t sfa = ld_sfa(0, k128);
      uint32_t sfb[1] = {ld_xs(0, k128)};
      uint2 tw0[1], tw8[1];
      uint32_t tsfa[1];
      const bool do_tail = ((k_half >> 5) & 1) != 0;
      if (do_tail) {
        const int kc = (k_half >> 5) - 1;
        tw0[0] = ld_w64(reinterpret_cast<const uint2*>(wbase + size_t(kc) * 32) + c);
        tw8[0] = ld_w64(reinterpret_cast<const uint2*>(wbase + w_row8_b + size_t(kc) * 32) + c);
        tsfa[0] = ld_sfa(0, kc >> 1);
      }
      uint32_t v0[4] = {w0.x, w0.y, w0.z, w0.w}, v8[4] = {w8.x, w8.y, w8.z, w8.w};
      quad_transpose(v0, c);
      quad_transpose(v8, c);
      mma_k128_step(v0, v8, 0, sfa, sfb, k128);
      if (do_tail) {
        run_k64_tail(tw0, tw8, tsfa);
        return;
      }
    }
  } else if constexpr (NH <= 2 && kNbPerWarp == 2) {
    // True K128 register double-buffering (width=8 & width=16 FC2)
    const int n128 = k_half >> 6;
    if (n128 > 0) {
      uint32_t wq[2][2][4];
      uint4 wn[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint4 t0 = ld_w128(j, 0, 0), t1 = ld_w128(j, 1, 0);
        wq[j][0][0] = t0.x;
        wq[j][0][1] = t0.y;
        wq[j][0][2] = t0.z;
        wq[j][0][3] = t0.w;
        wq[j][1][0] = t1.x;
        wq[j][1][1] = t1.y;
        wq[j][1][2] = t1.z;
        wq[j][1][3] = t1.w;
      }
#pragma unroll 1
      for (int k128 = 0; k128 < n128; ++k128) {
        if ((k128 & 1) == 0) pf_l2(k128);
        if (k128 + 1 < n128) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            wn[j][0] = ld_w128(j, 0, k128 + 1);
            wn[j][1] = ld_w128(j, 1, k128 + 1);
          }
        } else if ((k_half >> 5) & 1) {
          const int kc = (k_half >> 5) - 1;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const uint2 tw0 = ld_w64(
                reinterpret_cast<const uint2*>(wbase + size_t(j * 2) * w_row8_b + size_t(kc) * 32) +
                c);
            const uint2 tw8 = ld_w64(reinterpret_cast<const uint2*>(
                                         wbase + size_t(j * 2 + 1) * w_row8_b + size_t(kc) * 32) +
                                     c);
            wn[j][0].x = tw0.x;
            wn[j][0].y = tw0.y;
            wn[j][0].z = ld_sfa(j, kc >> 1);
            wn[j][1].x = tw8.x;
            wn[j][1].y = tw8.y;
          }
        }
        const uint32_t sf0 = ld_sfa(0, k128), sf1 = ld_sfa(1, k128);
        uint32_t sfb[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          quad_transpose(wq[j][0], c);
          quad_transpose(wq[j][1], c);
        }
        mma_k128_step2(wq[0][0], wq[0][1], wq[1][0], wq[1][1], sf0, sf1, sfb, k128);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          wq[j][0][0] = wn[j][0].x;
          wq[j][0][1] = wn[j][0].y;
          wq[j][0][2] = wn[j][0].z;
          wq[j][0][3] = wn[j][0].w;
          wq[j][1][0] = wn[j][1].x;
          wq[j][1][1] = wn[j][1].y;
          wq[j][1][2] = wn[j][1].z;
          wq[j][1][3] = wn[j][1].w;
        }
      }
      if ((k_half >> 5) & 1) {
        const uint2 tw0[2] = {make_uint2(wq[0][0][0], wq[0][0][1]),
                              make_uint2(wq[1][0][0], wq[1][0][1])};
        const uint2 tw8[2] = {make_uint2(wq[0][1][0], wq[0][1][1]),
                              make_uint2(wq[1][1][0], wq[1][1][1])};
        const uint32_t tsfa[2] = {wq[0][0][2], wq[1][0][2]};
        run_k64_tail(tw0, tw8, tsfa);
        return;
      }
    }
  } else if constexpr (NH <= 2 || kNbPerWarp == 1) {
    // K256 burst schedule (width=16 FC1, width=32 FC1)
    const int k128_full = (k_half >> 6) & ~1;
    if (k128_full > 0) {
#pragma unroll 1
      for (int k128 = 0; k128 < k128_full; k128 += 2) {
        pf_l2(k128);
        uint32_t wq[kNbPerWarp][2][2][4];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) {
            const uint4 t0 = ld_w128(j, 0, k128 + p);
            const uint4 t1 = ld_w128(j, 1, k128 + p);
            wq[j][p][0][0] = t0.x;
            wq[j][p][0][1] = t0.y;
            wq[j][p][0][2] = t0.z;
            wq[j][p][0][3] = t0.w;
            wq[j][p][1][0] = t1.x;
            wq[j][p][1][1] = t1.y;
            wq[j][p][1][2] = t1.z;
            wq[j][p][1][3] = t1.w;
          }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) {
            quad_transpose(wq[j][p][0], c);
            quad_transpose(wq[j][p][1], c);
          }
        uint32_t sfa[kNbPerWarp][2];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j) sfa[j][p] = ld_sfa(j, k128 + p);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t sfb[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128 + p);
#pragma unroll
          for (int j = 0; j < kNbPerWarp; ++j)
            mma_k128_step(wq[j][p][0], wq[j][p][1], j, sfa[j][p], sfb, k128 + p);
        }
      }
    }
    if ((k_half >> 6) & 1) {
      const int k128 = (k_half >> 6) & ~1;
      uint32_t wq[kNbPerWarp][2][4];
      uint32_t sfa[kNbPerWarp];
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        const uint4 t0 = ld_w128(j, 0, k128), t1 = ld_w128(j, 1, k128);
        wq[j][0][0] = t0.x;
        wq[j][0][1] = t0.y;
        wq[j][0][2] = t0.z;
        wq[j][0][3] = t0.w;
        wq[j][1][0] = t1.x;
        wq[j][1][1] = t1.y;
        wq[j][1][2] = t1.z;
        wq[j][1][3] = t1.w;
        sfa[j] = ld_sfa(j, k128);
      }
      uint32_t sfb[NH];
#pragma unroll
      for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128);
#pragma unroll
      for (int j = 0; j < kNbPerWarp; ++j) {
        quad_transpose(wq[j][0], c);
        quad_transpose(wq[j][1], c);
        mma_k128_step(wq[j][0], wq[j][1], j, sfa[j], sfb, k128);
      }
    }
  } else {
    // NH == 4, kNbPerWarp == 2 (width=32 FC2): K128 burst
    const int n128 = k_half >> 6;
    if (n128 > 0) {
#pragma unroll 1
      for (int k128 = 0; k128 < n128; ++k128) {
        if ((k128 & 1) == 0) pf_l2(k128);
        uint32_t wq[2][2][4];
        uint32_t sfa[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint4 t0 = ld_w128(j, 0, k128), t1 = ld_w128(j, 1, k128);
          wq[j][0][0] = t0.x;
          wq[j][0][1] = t0.y;
          wq[j][0][2] = t0.z;
          wq[j][0][3] = t0.w;
          wq[j][1][0] = t1.x;
          wq[j][1][1] = t1.y;
          wq[j][1][2] = t1.z;
          wq[j][1][3] = t1.w;
          sfa[j] = ld_sfa(j, k128);
        }
        uint32_t sfb[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) sfb[h] = ld_xs(h, k128);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          quad_transpose(wq[j][0], c);
          quad_transpose(wq[j][1], c);
        }
        mma_k128_step2(wq[0][0], wq[0][1], wq[1][0], wq[1][1], sfa[0], sfa[1], sfb, k128);
      }
    }
  }

  // Zero-overread K64 tail (when K % 128 == 64, e.g. DSV4.1 4G I_r = 576)
  if ((k_half >> 5) & 1) {
    const int kc = (k_half >> 5) - 1;
    uint2 tw0[kNbPerWarp], tw8[kNbPerWarp];
    uint32_t tsfa[kNbPerWarp];
#pragma unroll
    for (int j = 0; j < kNbPerWarp; ++j) {
      tw0[j] = ld_w64(
          reinterpret_cast<const uint2*>(wbase + size_t(j * 2) * w_row8_b + size_t(kc) * 32) + c);
      tw8[j] = ld_w64(
          reinterpret_cast<const uint2*>(wbase + size_t(j * 2 + 1) * w_row8_b + size_t(kc) * 32) +
          c);
      tsfa[j] = ld_sfa(j, kc >> 1);
    }
    run_k64_tail(tw0, tw8, tsfa);
  }
}

__device__ __forceinline__ int act_idx_of_tile_smem(const int* tiles_prefix, int n_act, int g) {
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (tiles_prefix[mid + 1] <= g)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

#ifndef TPMOE_V4_MIN_BLOCKS
#define TPMOE_V4_MIN_BLOCKS 2
#endif

template <int kAct, int kTileN, int kNb2>
__global__ void __launch_bounds__(kThreads, TPMOE_V4_MIN_BLOCKS) tp_moe_v4_kernel(Args a) {
  constexpr int NH = kTileN / kTile;
  constexpr int kRows2 = kWarps * kNb2 * 16;  // 128 or 256 hidden cols per FC2 item
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int H = a.H, E = a.E, W = a.W, TOPK = a.TOPK, TCAP = a.TCAP;

  __shared__ int s_item, s_ok, s_epoch, s_ndone, s_last;
  int lane_wrote_remote = 0;
  int lane_wrote_local = 0;
  __shared__ unsigned long long s_ep48;
  __shared__ unsigned long long s_st[16];
  __shared__ int s_done[kTileN], s_meta[kTileN];
  __shared__ float s_wk[kTileN];
  __shared__ __align__(16) float s_tile[kTileN][kRows2 < 256 ? 256 : kRows2];

  // Compact active-expert metadata in SMEM (only n_act entries populated!)
  __shared__ int s_act_e[kMaxE];
  __shared__ int s_act_ne[kMaxE];
  __shared__ int s_act_tp[kMaxE + 1];
  __shared__ int s_act_tokp[kMaxE];

  auto stamp_set = [&](int idx) {
    if (a.stamps && threadIdx.x == 0) s_st[idx] = gtime();
  };

  struct KernelCfg {
    int rows1, nblk1, nblk2, grid_x, r_half;
    size_t RX, rs_half;
  };
  __shared__ KernelCfg s_kc;

  if (a.stamps && threadIdx.x < 16) s_st[threadIdx.x] = (threadIdx.x == 0) ? gtime() : 0ull;
  if (threadIdx.x == 0) {
    const int sticky_err = ld_acq_gpu_i32(a.ctr + kCtrErr);
    s_ok = (sticky_err == 0) ? 1 : 0;
    const int ep = static_cast<int>(*reinterpret_cast<volatile unsigned*>(a.ctr + kCtrEpoch) + 1u);
    s_epoch = ep;
    const unsigned long long ep_prev =
        *reinterpret_cast<volatile unsigned long long*>(a.ctr + kCtrCalls);
    const unsigned long long ep_next = (ep_prev + 1ull) & kEp48Mask;
    s_ep48 = ep_next ? ep_next : 1ull;
    const int r1 = kRowsPerItem / a.split1;
    s_kc = {r1,
            2 * a.I_real / r1,
            H / kRows2,
            int(gridDim.x),
            (ep & 1) * W * TCAP,
            pool_row_bytes(H, kAct),
            size_t(ep & 1) * W * TCAP * H};
  }
  __syncthreads();
  if (!s_ok) {
    if (a.out != nullptr && a.T > 0) {
      const size_t total = size_t(a.T) * size_t(H);
      const __nv_bfloat16 qnan = __ushort_as_bfloat16(0x7FC0u);
      for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
           idx += size_t(gridDim.x) * blockDim.x) {
        a.out[idx] = qnan;
      }
    }
    return;
  }

  int* const ctr = a.ctr;
  Map* const gmap = a.gmap;
  const int epoch = s_epoch;
  const unsigned long long ep48 = s_ep48;
  const uint32_t ep32 = (epoch == 0) ? 1u : static_cast<uint32_t>(epoch);
  const bool is_ctrl = (blockIdx.x == 0);
  const bool b1_par_push =
      ((a.pf_fc2 & 16) == 0) && (a.T == 1) && (W > 1) && (s_kc.grid_x >= W + 2);
  const int max_workers = (s_kc.grid_x > 1) ? (s_kc.grid_x - 1) : 1;
  const int raw_push = b1_par_push ? W : ((a.T < 64) ? a.T : 64);
  const int n_push_ctas = (raw_push < max_workers) ? raw_push : max_workers;
  const bool local_first = ((a.pf_fc2 & 8) == 0) && (kTileN == 8) && (a.T == 1) && (W > 1) &&
                           (s_kc.grid_x >= 1 + n_push_ctas + 1);
  const int r_half = s_kc.r_half;
  const int hdr_half = (epoch & 1) * W;

  __shared__ int s_loc_e[kMaxTopk];
  __shared__ float s_loc_w[kMaxTopk];
  __shared__ int s_nloc;
  if (threadIdx.x == 0) s_nloc = 0;
  __syncthreads();
  if constexpr (kTileN == 8) {
    if (local_first) {
      if (threadIdx.x == 0) {
        int64_t raw[kMaxTopk];
        float rw[kMaxTopk];
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          if (k < TOPK) {
            raw[k] = a.topk_ids[k];
            rw[k] = a.topk_w[k];
          } else {
            raw[k] = -1;
            rw[k] = 0.f;
          }
        }
        int nl = 0;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          bool ok = (k < TOPK) && (raw[k] >= 0) && (raw[k] < int64_t(E));
#pragma unroll
          for (int j = 0; j < k; ++j) ok &= (raw[j] != raw[k]);
          if (ok) {
            s_loc_e[nl] = int(raw[k]);
            s_loc_w[nl] = rw[k];
            ++nl;
          }
        }
        s_nloc = nl;
      }
      __syncthreads();
    }
  }
  const bool do_loc_fc2 =
      ((a.pf_fc2 & 2) == 0) && (kTileN == 8) && local_first && (s_nloc > 0) &&
      ((1 + n_push_ctas) + s_nloc * s_kc.nblk1 + s_nloc * s_kc.nblk2 <= s_kc.grid_x);

  // ===========================================================================
  // PHASE 1 & 2 (CONCURRENT):
  //   - CTA 0: Packs local routes into 64B uint4 records, pushes to all W peers,
  //            receives all W peers' routes, builds compact active-expert Map + exp_tok.
  //   - CTAs 1..T: Quantize (if x_bf16) or copy local tokens into SMEM, push uint4s to all W peers,
  //                and write 1 single tok_flag[dst][rank][t] = ep48 per token!
  //   - CTAs T+1..grid-1: Early-exit t=0 L2 weight prefetch of known local experts until Map ready!
  // ===========================================================================
  if (is_ctrl) {
    // 1a. Pack deduplicated local routes into RouteRec in s_tile (fits up to 128 tokens in 8 KB)
    //     or write directly to peers when T > 128.
    const int smem_rec_cap = (kTileN * (kRows2 < 256 ? 256 : kRows2) * 4) / int(sizeof(RouteRec));
    if (a.T == 1) {
      RouteRec* const s_rec = reinterpret_cast<RouteRec*>(&s_tile[0][0]);
      if (warp == 0) {
        if (lane == 0) {
          int64_t raw[kMaxTopk];
          float rw[kMaxTopk];
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            if (k < TOPK) {
              raw[k] = a.topk_ids[k];
              rw[k] = a.topk_w[k];
            } else {
              raw[k] = -1;
              rw[k] = 0.f;
            }
          }
          int nv = 0;
#pragma unroll
          for (int k = 0; k < kMaxTopk; ++k) {
            bool ok = (k < TOPK) && (raw[k] >= 0) && (raw[k] < int64_t(E));
#pragma unroll
            for (int j = 0; j < k; ++j) ok &= (raw[j] != raw[k]);
            s_rec[0].ids[k] = ok ? int16_t(raw[k]) : int16_t(-1);
            s_rec[0].w[k] = ok ? rw[k] : 0.f;
            nv += ok ? 1 : 0;
          }
          s_rec[0].n_valid = nv;
          s_rec[0].pad[0] = s_rec[0].pad[1] = s_rec[0].pad[2] = 0;
        }
        __syncwarp();
        if (lane < W) {
          const uint4* const src4 = reinterpret_cast<const uint4*>(s_rec);
          const int dst = (a.rank + lane) % W;
          uint4* const d4 = reinterpret_cast<uint4*>(a.peers.route[dst] + r_half + a.rank * TCAP);
          d4[0] = src4[0];
          d4[1] = src4[1];
          d4[2] = src4[2];
          d4[3] = src4[3];
          if (dst != a.rank) {
            __threadfence_system();
            const unsigned long long hval =
                (static_cast<unsigned long long>(ep32) << 32) | static_cast<unsigned long long>(1u);
            st_rel_sys_u64(a.peers.route_hdr[dst] + hdr_half + a.rank, hval);
          }
        }
        __syncwarp();
        if (W > 1 && lane == 0) {
          st_rel_gpu_i32(ctr + kCtrRoutePushed, epoch);
        }
      }
    } else if (a.T <= smem_rec_cap) {
      RouteRec* const s_rec = reinterpret_cast<RouteRec*>(&s_tile[0][0]);
      for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
        int64_t raw[kMaxTopk];
        float rw[kMaxTopk];
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          if (k < TOPK) {
            raw[k] = a.topk_ids[size_t(t) * TOPK + k];
            rw[k] = a.topk_w[size_t(t) * TOPK + k];
          } else {
            raw[k] = -1;
            rw[k] = 0.f;
          }
        }
        int nv = 0;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          bool ok = (k < TOPK) && (raw[k] >= 0) && (raw[k] < int64_t(E));
#pragma unroll
          for (int j = 0; j < k; ++j) ok &= (raw[j] != raw[k]);
          s_rec[t].ids[k] = ok ? int16_t(raw[k]) : int16_t(-1);
          s_rec[t].w[k] = ok ? rw[k] : 0.f;
          nv += ok ? 1 : 0;
        }
        s_rec[t].n_valid = nv;
        s_rec[t].pad[0] = s_rec[t].pad[1] = s_rec[t].pad[2] = 0;
      }
      __syncthreads();
      // Coalesced ring-ordered 16-byte uint4 push of RouteRec[0..T-1] to all W peers
      int route_wrote_remote = 0;
      const int nq = a.T * 4;  // 4 uint4s per 64B RouteRec
      const uint4* const src4 = reinterpret_cast<const uint4*>(s_rec);
      for (int u = threadIdx.x; u < W * nq; u += blockDim.x) {
        const int dst = (a.rank + u / nq) % W, q = u % nq;
        uint4* const d4 = reinterpret_cast<uint4*>(a.peers.route[dst] + r_half + a.rank * TCAP);
        d4[q] = src4[q];
        if (dst != a.rank) route_wrote_remote = 1;
      }
      if (route_wrote_remote) __threadfence_system();
    } else {
      int route_wrote_remote = 0;
      for (int t = threadIdx.x; t < a.T; t += blockDim.x) {
        RouteRec rec{};
        int64_t raw[kMaxTopk];
        float rw[kMaxTopk];
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          if (k < TOPK) {
            raw[k] = a.topk_ids[size_t(t) * TOPK + k];
            rw[k] = a.topk_w[size_t(t) * TOPK + k];
          } else {
            raw[k] = -1;
            rw[k] = 0.f;
          }
        }
        int nv = 0;
#pragma unroll
        for (int k = 0; k < kMaxTopk; ++k) {
          bool ok = (k < TOPK) && (raw[k] >= 0) && (raw[k] < int64_t(E));
#pragma unroll
          for (int j = 0; j < k; ++j) ok &= (raw[j] != raw[k]);
          rec.ids[k] = ok ? int16_t(raw[k]) : int16_t(-1);
          rec.w[k] = ok ? rw[k] : 0.f;
          nv += ok ? 1 : 0;
        }
        rec.n_valid = nv;
        const uint4* const s4 = reinterpret_cast<const uint4*>(&rec);
        for (int di = 0; di < W; ++di) {
          const int dst = (a.rank + di) % W;
          uint4* const d4 =
              reinterpret_cast<uint4*>(a.peers.route[dst] + r_half + a.rank * TCAP + t);
          d4[0] = s4[0];
          d4[1] = s4[1];
          d4[2] = s4[2];
          d4[3] = s4[3];
        }
        if (W > 1) route_wrote_remote = 1;
      }
      if (route_wrote_remote) __threadfence_system();
    }
    if (a.T != 1) {
      __syncthreads();
      if (W > 1 && threadIdx.x < W - 1) {
        const int dst = (a.rank + 1 + int(threadIdx.x)) % W;
        const unsigned long long hval = (static_cast<unsigned long long>(ep32) << 32) |
                                        static_cast<unsigned long long>(uint32_t(a.T));
        st_rel_sys_u64(a.peers.route_hdr[dst] + hdr_half + a.rank, hval);
      }
      if (W > 1 && threadIdx.x == 0) {
        st_rel_gpu_i32(ctr + kCtrRoutePushed, epoch);
      }
    }
    stamp_set(8);  // route_push

    // 1b. Receive route_hdr from all W peers concurrently
    __shared__ int s_tw[kMaxWorld];
    __shared__ int s_tpre[kMaxWorld + 1];
    if (threadIdx.x < W) {
      const int src = (a.rank + int(threadIdx.x)) % W;
      if (src == a.rank) {
        s_tw[src] = a.T;
      } else {
        unsigned long long hdr = 0;
        if (!wait_hdr_u64(a.peers.route_hdr[a.rank] + hdr_half + src, ep32, hdr)) {
          atomicExch(&s_ok, 0);
          s_tw[src] = 0;
        } else {
          s_tw[src] = int(hdr & 0xffffffffu);
        }
      }
    }
    __syncthreads();
    if (!s_ok) {
      if (threadIdx.x == 0) {
        atomicExch(ctr + kCtrErr, kErrRouteWait);
        atomicAdd(ctr + kCtrErrCount, 1);
        ctr[kCtrMapErr] = 1;
        __threadfence();
        st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
      }
      goto exit_kernel;
    }
    stamp_set(9);  // route_ok

    // Build compact active-expert Map directly in SMEM + write compact arrays to gmap
    int* const s_hist = reinterpret_cast<int*>(&s_tile[0][0]);  // [E] histogram in SMEM
    for (int e = threadIdx.x; e < E; e += blockDim.x) s_hist[e] = 0;
    if (threadIdx.x == 0) {
      int sum = 0;
      s_tpre[0] = 0;
      gmap->tw_prefix[0] = 0;
      for (int w = 0; w < W; ++w) {
        gmap->tw[w] = s_tw[w];
        sum += s_tw[w];
        s_tpre[w + 1] = sum;
        gmap->tw_prefix[w + 1] = sum;
      }
      gmap->T_all = sum;
    }
    __syncthreads();

    const int T_all = s_tpre[W];
    const RouteRec* const rb = a.peers.route[a.rank] + r_half;
    const bool single_pass = (T_all * TOPK <= blockDim.x);
    int cached_e = -1;
    int cached_pk = 0;
    if (single_pass) {
      const int u = int(threadIdx.x);
      if (u < T_all * TOPK) {
        const int gtok = u / TOPK, k = u % TOPK;
        int w = 0;
        while (gtok >= s_tpre[w + 1]) ++w;
        if (!(local_first && w == a.rank)) {
          const int t = gtok - s_tpre[w];
          const int e = int(rb[w * TCAP + t].ids[k]);
          if (e >= 0) {
            cached_e = e;
            cached_pk = (w << 16) | (t << 3) | k;
            atomicAdd(&s_hist[e], 1);
          }
        }
      }
    } else {
      for (int u = threadIdx.x; u < T_all * TOPK; u += blockDim.x) {
        const int gtok = u / TOPK, k = u % TOPK;
        int w = 0;
        while (gtok >= s_tpre[w + 1]) ++w;
        if (local_first && w == a.rank) continue;
        const int t = gtok - s_tpre[w];
        const int e = int(rb[w * TCAP + t].ids[k]);
        if (e >= 0) atomicAdd(&s_hist[e], 1);
      }
    }
    __syncthreads();

    // Compact active experts via 8-warp parallel prefix scan + SMEM e2a/slot_cnt (zero global
    // atomics)
    static_assert(kMaxE == 512 && kWarps == 8,
                  "8-warp 64-expert scan assumes kMaxE==512, kWarps==8");
    static_assert(sizeof(s_tile) >= (3 * kMaxE + 64) * sizeof(int),
                  "s_tile must hold hist+e2a+slot+warp totals");
    int* const s_e2a = s_hist + kMaxE;
    int* const s_slot = s_hist + 2 * kMaxE;
    int* const s_wbuf =
        s_hist + 3 * kMaxE;  // [0..7]=act, [8..15]=tile, [16..23]=tok, [24..47]=offs
    if (E <= 256) {
      const int e0 = warp * 32 + lane;
      const int n0 = (e0 < E) ? s_hist[e0] : 0;
      const int a0 = (n0 > 0) ? 1 : 0;
      const int t0 = (n0 + kTileN - 1) / kTileN;
      int a0_inc = a0, t0_inc = t0, r0_inc = n0;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int av = __shfl_up_sync(0xffffffffu, a0_inc, o);
        const int tv = __shfl_up_sync(0xffffffffu, t0_inc, o);
        const int rv = __shfl_up_sync(0xffffffffu, r0_inc, o);
        if (lane >= o) {
          a0_inc += av;
          t0_inc += tv;
          r0_inc += rv;
        }
      }
      if (lane == 31) {
        s_wbuf[warp] = a0_inc;
        s_wbuf[8 + warp] = t0_inc;
        s_wbuf[16 + warp] = r0_inc;
      }
      __syncthreads();

      if (warp == 0) {
        const int aw_v = (lane < 8) ? s_wbuf[lane] : 0;
        const int tw_v = (lane < 8) ? s_wbuf[8 + lane] : 0;
        const int rw_v = (lane < 8) ? s_wbuf[16 + lane] : 0;
        int aw_inc = aw_v, tw_inc = tw_v, rw_inc = rw_v;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
          const int av = __shfl_up_sync(0xffffffffu, aw_inc, o);
          const int tv = __shfl_up_sync(0xffffffffu, tw_inc, o);
          const int rv = __shfl_up_sync(0xffffffffu, rw_inc, o);
          if (lane >= o) {
            aw_inc += av;
            tw_inc += tv;
            rw_inc += rv;
          }
        }
        if (lane < 8) {
          s_wbuf[24 + lane] = aw_inc - aw_v;
          s_wbuf[32 + lane] = tw_inc - tw_v;
          s_wbuf[40 + lane] = rw_inc - rw_v;
        }
        if (lane == 7) {
          gmap->n_act = aw_inc;
          gmap->ntiles = tw_inc;
          gmap->act_tiles_prefix[0] = 0;
          gmap->act_tok_prefix[aw_inc] = rw_inc;
        }
      }
      __syncthreads();

      const int a_off = s_wbuf[24 + warp];
      const int t_off = s_wbuf[32 + warp];
      const int r_off = s_wbuf[40 + warp];
      if (e0 < E) {
        if (a0) {
          const int ai = a_off + a0_inc - 1;
          const int tp = r_off + r0_inc - n0;
          s_e2a[e0] = ai;
          s_slot[ai] = 0;
          s_act_tokp[ai] = tp;
          gmap->act_e[ai] = e0;
          gmap->act_ne[ai] = n0;
          gmap->act_tiles_prefix[ai + 1] = t_off + t0_inc;
          gmap->act_tok_prefix[ai] = tp;
        } else {
          s_e2a[e0] = -1;
        }
      }
    } else {
      const int base = warp * 64;
      const int e0 = base + lane;
      const int n0 = (e0 < E) ? s_hist[e0] : 0;
      const int a0 = (n0 > 0) ? 1 : 0;
      const int t0 = (n0 + kTileN - 1) / kTileN;
      int a0_inc = a0, t0_inc = t0, r0_inc = n0;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int av = __shfl_up_sync(0xffffffffu, a0_inc, o);
        const int tv = __shfl_up_sync(0xffffffffu, t0_inc, o);
        const int rv = __shfl_up_sync(0xffffffffu, r0_inc, o);
        if (lane >= o) {
          a0_inc += av;
          t0_inc += tv;
          r0_inc += rv;
        }
      }
      const int a0_tot = __shfl_sync(0xffffffffu, a0_inc, 31);
      const int t0_tot = __shfl_sync(0xffffffffu, t0_inc, 31);
      const int r0_tot = __shfl_sync(0xffffffffu, r0_inc, 31);

      const int e1 = base + 32 + lane;
      const int n1 = (e1 < E) ? s_hist[e1] : 0;
      const int a1 = (n1 > 0) ? 1 : 0;
      const int t1 = (n1 + kTileN - 1) / kTileN;
      int a1_inc = a1, t1_inc = t1, r1_inc = n1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int av = __shfl_up_sync(0xffffffffu, a1_inc, o);
        const int tv = __shfl_up_sync(0xffffffffu, t1_inc, o);
        const int rv = __shfl_up_sync(0xffffffffu, r1_inc, o);
        if (lane >= o) {
          a1_inc += av;
          t1_inc += tv;
          r1_inc += rv;
        }
      }
      if (lane == 31) {
        s_wbuf[warp] = a0_tot + a1_inc;
        s_wbuf[8 + warp] = t0_tot + t1_inc;
        s_wbuf[16 + warp] = r0_tot + r1_inc;
      }
      __syncthreads();

      if (warp == 0) {
        const int aw_v = (lane < 8) ? s_wbuf[lane] : 0;
        const int tw_v = (lane < 8) ? s_wbuf[8 + lane] : 0;
        const int rw_v = (lane < 8) ? s_wbuf[16 + lane] : 0;
        int aw_inc = aw_v, tw_inc = tw_v, rw_inc = rw_v;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
          const int av = __shfl_up_sync(0xffffffffu, aw_inc, o);
          const int tv = __shfl_up_sync(0xffffffffu, tw_inc, o);
          const int rv = __shfl_up_sync(0xffffffffu, rw_inc, o);
          if (lane >= o) {
            aw_inc += av;
            tw_inc += tv;
            rw_inc += rv;
          }
        }
        if (lane < 8) {
          s_wbuf[24 + lane] = aw_inc - aw_v;
          s_wbuf[32 + lane] = tw_inc - tw_v;
          s_wbuf[40 + lane] = rw_inc - rw_v;
        }
        if (lane == 7) {
          gmap->n_act = aw_inc;
          gmap->ntiles = tw_inc;
          gmap->act_tiles_prefix[0] = 0;
          gmap->act_tok_prefix[aw_inc] = rw_inc;
        }
      }
      __syncthreads();

      const int a_off = s_wbuf[24 + warp];
      const int t_off = s_wbuf[32 + warp];
      const int r_off = s_wbuf[40 + warp];
      if (e0 < E) {
        if (a0) {
          const int ai = a_off + a0_inc - 1;
          const int tp = r_off + r0_inc - n0;
          s_e2a[e0] = ai;
          s_slot[ai] = 0;
          s_act_tokp[ai] = tp;
          gmap->act_e[ai] = e0;
          gmap->act_ne[ai] = n0;
          gmap->act_tiles_prefix[ai + 1] = t_off + t0_inc;
          gmap->act_tok_prefix[ai] = tp;
        } else {
          s_e2a[e0] = -1;
        }
      }
      if (e1 < E) {
        if (a1) {
          const int ai = a_off + a0_tot + a1_inc - 1;
          const int tp = r_off + r0_tot + r1_inc - n1;
          s_e2a[e1] = ai;
          s_slot[ai] = 0;
          s_act_tokp[ai] = tp;
          gmap->act_e[ai] = e1;
          gmap->act_ne[ai] = n1;
          gmap->act_tiles_prefix[ai + 1] = t_off + t0_tot + t1_inc;
          gmap->act_tok_prefix[ai] = tp;
        } else {
          s_e2a[e1] = -1;
        }
      }
    }
    __syncthreads();

    // Scatter compact (w << 16 | t << 3 | k) into a.exp_tok[s_act_tokp[ai] + slot] using pure SMEM
    // atomics
    if (single_pass) {
      if (cached_e >= 0) {
        const int ai = s_e2a[cached_e];
        const int slot = atomicAdd(&s_slot[ai], 1);
        a.exp_tok[s_act_tokp[ai] + slot] = cached_pk;
      }
    } else {
      for (int u = threadIdx.x; u < T_all * TOPK; u += blockDim.x) {
        const int gtok = u / TOPK, k = u % TOPK;
        int w = 0;
        while (gtok >= s_tpre[w + 1]) ++w;
        if (local_first && w == a.rank) continue;
        const int t = gtok - s_tpre[w];
        const int e = int(rb[w * TCAP + t].ids[k]);
        if (e >= 0) {
          const int ai = s_e2a[e];
          const int slot = atomicAdd(&s_slot[ai], 1);
          a.exp_tok[s_act_tokp[ai] + slot] = (w << 16) | (t << 3) | k;
        }
      }
    }
    if (threadIdx.x == 0) ctr[kCtrMapErr] = 0;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) st_rel_gpu_i32(ctr + kCtrMapReady, epoch);
    stamp_set(10);  // map ready

    // Handle zero-route tokens (all-masked): push zero BF16 partial to home peer w
    const int h8 = H >> 3;
    for (int gtok = warp; gtok < T_all; gtok += kWarps) {
      int w = 0;
      while (gtok >= s_tpre[w + 1]) ++w;
      if (local_first && w == a.rank) continue;
      const int t = gtok - s_tpre[w];
      if (rb[w * TCAP + t].n_valid != 0) continue;
      if (w != a.rank)
        lane_wrote_remote = 1;
      else
        lane_wrote_local = 1;
      uint4* const dst =
          reinterpret_cast<uint4*>(a.peers.rs[w] + s_kc.rs_half + (size_t(a.rank) * TCAP + t) * H);
      for (int v = lane; v < h8; v += 32) dst[v] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
  } else {
    // Worker CTAs:
    //   - CTAs 1..min(T, 64): push tokens IMMEDIATELY at t=0.0 us (1 token/CTA for all B<=64!)
    //   - Remaining CTAs: bounded early-exit t=0 L2 weight prefetch until Map ready
    const int worker_id = int(blockIdx.x) - 1;
    const int n_workers = int(gridDim.x) - 1;

    if (worker_id < n_push_ctas) {
      uint8_t* const s_q = reinterpret_cast<uint8_t*>(&s_tile[0][0]);
      constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;
      const int x_bytes = H / kXDiv;
      uint8_t* const s_sc = s_q + x_bytes;
      const int n_q16 = x_bytes / 16;
      const int n_sc8 = (H / 32) / 8;  // H % 256 == 0 -> (H/32) % 8 == 0
      const int per = n_q16 + n_sc8;

      const int t_start = b1_par_push ? 0 : worker_id;
      const int t_step = b1_par_push ? 1 : n_push_ctas;
      for (int t = t_start; t < a.T; t += t_step) {
        if (a.x_bf16 != nullptr) {
          // Fused forward_bf16(): 1 thread per 32 elements (H/32 <= 256 -> 1 single parallel wave!)
          const int ng = H >> 5;
          for (int g_i = threadIdx.x; g_i < ng; g_i += blockDim.x) {
            const uint4* const src_b =
                reinterpret_cast<const uint4*>(a.x_bf16 + size_t(t) * H + g_i * 32);
            float v[32];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint4 u = src_b[q];
              const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const float2 f = __bfloat1622float2(b2[r]);
                v[q * 8 + r * 2] = f.x;
                v[q * 8 + r * 2 + 1] = f.y;
              }
            }
            if constexpr (kAct == kMXFP4) {
              uint32_t q4[4];
              s_sc[g_i] = quant32_mxfp4(v, q4);
              reinterpret_cast<uint4*>(s_q)[g_i] = make_uint4(q4[0], q4[1], q4[2], q4[3]);
            } else {
              s_sc[g_i] = quant32_mxfp8_store(v, reinterpret_cast<uint4*>(s_q + g_i * 32));
            }
          }
        } else {
          // Direct-pointer forward(): copy pre-quantized x and x_sf into SMEM
          for (int q = threadIdx.x; q < n_q16; q += blockDim.x)
            reinterpret_cast<uint4*>(s_q)[q] =
                reinterpret_cast<const uint4*>(a.x + size_t(t) * x_bytes)[q];
          for (int q = threadIdx.x; q < n_sc8; q += blockDim.x)
            reinterpret_cast<uint2*>(s_sc)[q] =
                reinterpret_cast<const uint2*>(a.x_sf + size_t(t) * (H >> 5))[q];
        }
        __syncthreads();

        if (b1_par_push) {
          // 1 dedicated CTA per peer (worker_id 0 = local, 1..W-1 = remote peers concurrently from
          // t=0!)
          const int dst = (a.rank + worker_id) % W;
          if (worker_id > 0 && (a.pf_fc2 & 4)) {
            if (threadIdx.x == 0) wait_ge(ctr + kCtrRoutePushed, epoch, false);
            __syncthreads();
          }
          uint8_t* const d_dst = a.peers.pool[dst] + (size_t(a.rank) * TCAP + t) * s_kc.RX;
          for (int q = threadIdx.x; q < per; q += blockDim.x) {
            if (q < n_q16)
              reinterpret_cast<uint4*>(d_dst)[q] = reinterpret_cast<const uint4*>(s_q)[q];
            else
              reinterpret_cast<uint2*>(d_dst + x_bytes)[q - n_q16] =
                  reinterpret_cast<const uint2*>(s_sc)[q - n_q16];
          }
          if (worker_id == 0) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
              st_rel_gpu_u64(a.peers.tok_flag[a.rank] + size_t(a.rank) * TCAP + t, ep48);
          } else {
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0)
              st_rel_sys_u64(a.peers.tok_flag[dst] + size_t(a.rank) * TCAP + t, ep48);
          }
        } else {
          // Local write FIRST (zero sys fence -> unblocks t=0 Local-First Compute CTAs at ~0.3 us!)
          {
            uint8_t* const d_loc = a.peers.pool[a.rank] + (size_t(a.rank) * TCAP + t) * s_kc.RX;
            for (int q = threadIdx.x; q < per; q += blockDim.x) {
              if (q < n_q16)
                reinterpret_cast<uint4*>(d_loc)[q] = reinterpret_cast<const uint4*>(s_q)[q];
              else
                reinterpret_cast<uint2*>(d_loc + x_bytes)[q - n_q16] =
                    reinterpret_cast<const uint2*>(s_sc)[q - n_q16];
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0)
              st_rel_gpu_u64(a.peers.tok_flag[a.rank] + size_t(a.rank) * TCAP + t, ep48);
          }
          // Coalesced ring-ordered push to all REMOTE peers' pool[dst][rank][t] after CTA 0
          // route_push
          if (W > 1) {
            if ((a.T > 1 || (a.pf_fc2 & 4)) && t == worker_id) {
              if (threadIdx.x == 0) wait_ge(ctr + kCtrRoutePushed, epoch, false);
              __syncthreads();
            }
            const uint32_t tx_tok_bytes = uint32_t(x_bytes + (H >> 5));
            if ((tx_tok_bytes & 15u) == 0u) {
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              __syncthreads();
              if (threadIdx.x == 0) {
                const uint32_t s_q_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(s_q));
                for (int di = 0; di < W - 1; ++di) {
                  const int dst = (a.rank + 1 + di) % W;
                  uint8_t* const d = a.peers.pool[dst] + (size_t(a.rank) * TCAP + t) * s_kc.RX;
                  asm volatile(
                      "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(d),
                      "r"(s_q_u32), "r"(tx_tok_bytes)
                      : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
                __threadfence_system();
              }
              __syncthreads();
            } else {
              int lane_tok_remote = 0;
              for (int u = threadIdx.x; u < (W - 1) * per; u += blockDim.x) {
                const int di = u / per, q = u % per;
                const int dst = (a.rank + 1 + di) % W;
                uint8_t* const d = a.peers.pool[dst] + (size_t(a.rank) * TCAP + t) * s_kc.RX;
                if (q < n_q16)
                  reinterpret_cast<uint4*>(d)[q] = reinterpret_cast<const uint4*>(s_q)[q];
                else
                  reinterpret_cast<uint2*>(d + x_bytes)[q - n_q16] =
                      reinterpret_cast<const uint2*>(s_sc)[q - n_q16];
                lane_tok_remote = 1;
              }
              if (lane_tok_remote) __threadfence_system();
              __syncthreads();
            }
            if (threadIdx.x < W - 1) {
              const int dst = (a.rank + 1 + int(threadIdx.x)) % W;
              st_rel_sys_u64(a.peers.tok_flag[dst] + size_t(a.rank) * TCAP + t, ep48);
            }
            __syncthreads();
          }
        }
      }
      stamp_set(1);  // tok_push
    } else if (local_first) {
      // =========================================================================
      // t=0 LOCAL-FIRST FC1-ONLY (kTileN==8, T==1, W>1):
      //   CTAs 2..2+n1_loc-1 immediately compute local token 0's K experts' FC1 at t=0.3us.
      //   ZERO CTAs spin on kCtrLocL1! Local FC2 runs in the unified Phase 3 queue!
      // =========================================================================
      if constexpr (kTileN == 8) {
        const int n_loc = s_nloc;
        const int loc_cta_id = int(blockIdx.x) - (1 + n_push_ctas);
        const int n_loc_ctas = s_kc.grid_x - (1 + n_push_ctas);
        if (n_loc == 0) {
          if (loc_cta_id == 0) {
            const int h8 = H >> 3;
            uint4* const dst = reinterpret_cast<uint4*>(a.peers.rs[a.rank] + s_kc.rs_half +
                                                        size_t(a.rank) * TCAP * H);
            for (int v = threadIdx.x; v < h8; v += blockDim.x) dst[v] = make_uint4(0, 0, 0, 0);
            lane_wrote_local = 1;
            __syncthreads();
          }
        } else {
          const int n1_loc = n_loc * s_kc.nblk1;
          if (loc_cta_id < n1_loc) {
            if (threadIdx.x == 0) {
              if (!wait_u64_eq_gpu(a.peers.tok_flag[a.rank] + size_t(a.rank) * TCAP, ep48)) {
                atomicExch(ctr + kCtrErr, kErrTokWait);
                atomicAdd(ctr + kCtrErrCount, 1);
                s_ok = 0;
              }
            }
            __syncthreads();
            if (!s_ok) goto exit_kernel;

            const int g = lane >> 2, c = lane & 3;
            constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;
            const size_t x_bytes = size_t(H / kXDiv);
            const size_t inter_row_b = size_t(a.I_pad / kXDiv);
            const int loc_wt = a.rank * TCAP;
            for (int it = loc_cta_id; it < n1_loc; it += n_loc_ctas) {
              const int li = it / s_kc.nblk1;
              const int rbk = it % s_kc.nblk1;
              const int e_loc = s_loc_e[li];
              const int wpb = kWarps / a.split1;
              const int blk = warp % wpb, kp = warp / wpb;
              const int Kp = H / a.split1;
              const int nb0 = (rbk * s_kc.rows1) / 16 + blk;
              int row_idx[1] = {loc_wt};
              float acc[1][1][4];
              const uint8_t* const pool = a.peers.pool[a.rank];
              item_gemm<kAct, 1, 1, true>(
                  acc, a.l1 + size_t(e_loc) * a.l1_stride,
                  reinterpret_cast<const uint32_t*>(a.l1s + size_t(e_loc) * a.l1s_stride), nb0, H,
                  kp * Kp, Kp, pool, s_kc.RX, pool + x_bytes, s_kc.RX, row_idx, lane);
              if (a.split1 > 1) {
                float* red = &s_tile[0][0];
                if (kp > 0) {
#pragma unroll
                  for (int q = 0; q < 4; ++q)
                    red[(((kp - 1) * wpb + blk) * 4 + q) * 32 + lane] = acc[0][0][q];
                }
                __syncthreads();
                if (kp == 0) {
                  for (int p = 1; p < a.split1; ++p)
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                      acc[0][0][q] += red[(((p - 1) * wpb + blk) * 4 + q) * 32 + lane];
                }
                __syncthreads();
              }
              const int kItemInter = s_kc.rows1 >> 1;
              const int kGroups = kItemInter >> 5;
              const float lim = a.swiglu_limit;
              if (kp == 0) {
                const int col = blk * 8 + g;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  float gate = acc[0][0][h];
                  float up = acc[0][0][2 + h];
                  if (lim > 0.f) {
                    gate = fminf(gate, lim);
                    up = fminf(fmaxf(up, -lim), lim);
                  }
                  s_tile[2 * c + h][col] = gate / (1.f + __expf(-gate)) * up;
                }
              }
              __syncthreads();
              if (threadIdx.x < kGroups) {
                const int gi = threadIdx.x;
                float v[32];
#pragma unroll
                for (int u = 0; u < 32; ++u) v[u] = s_tile[0][gi * 32 + u];
                const size_t r = size_t(li) * 8;
                const int col0 = rbk * kItemInter + gi * 32;
                uint8_t sc;
                if constexpr (kAct == kMXFP4) {
                  uint32_t q4[4];
                  sc = quant32_mxfp4(v, q4);
                  *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (col0 >> 1)) =
                      make_uint4(q4[0], q4[1], q4[2], q4[3]);
                } else {
                  sc = quant32_mxfp8_store(
                      v, reinterpret_cast<uint4*>(a.inter + r * inter_row_b + col0));
                }
                reinterpret_cast<uint8_t*>(a.inter_s + r * inter_s_words(a.I_pad))[col0 >> 5] = sc;
                if (a.I_pad > a.I_real && rbk == s_kc.nblk1 - 1 && gi == kGroups - 1) {
                  if constexpr (kAct == kMXFP4) {
                    *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (a.I_real >> 1)) =
                        make_uint4(0, 0, 0, 0);
                  } else {
                    uint4* const p4 =
                        reinterpret_cast<uint4*>(a.inter + r * inter_row_b + a.I_real);
                    p4[0] = make_uint4(0, 0, 0, 0);
                    p4[1] = make_uint4(0, 0, 0, 0);
                  }
                  reinterpret_cast<uint8_t*>(a.inter_s +
                                             r * inter_s_words(a.I_pad))[a.I_real >> 5] = 127;
                }
              }
              if (rbk == 0 && threadIdx.x == 0) {
                a.tmeta[size_t(li) * 8] = make_int4(loc_wt, __float_as_int(s_loc_w[li]), n_loc, li);
              }
              __threadfence();
              __syncthreads();
              if (threadIdx.x == 0) atom_add_acq_rel_gpu(ctr + kCtrLocL1 + li, 1);
              __syncthreads();
            }
          } else if (do_loc_fc2 && loc_cta_id < n1_loc + n_loc * s_kc.nblk2) {
            const int l2i = loc_cta_id - n1_loc;
            const int li = l2i / s_kc.nblk2;
            const int rbk = l2i % s_kc.nblk2;
            const int e_loc = s_loc_e[li];
            const size_t w2_blk_b = size_t(kRows2) * size_t(a.I_pad >> 1);
            const size_t w2s_blk_b = size_t(kRows2) * size_t((a.I_pad + 127) >> 7) * 4;
            const uint8_t* const w2_p = a.l2 + size_t(e_loc) * a.l2_stride + size_t(rbk) * w2_blk_b;
            const uint8_t* const w2s_p =
                a.l2s + size_t(e_loc) * a.l2s_stride + size_t(rbk) * w2s_blk_b;
            const int n_w2_cl = int(w2_blk_b >> 7);
            const int n_w2s_cl = int((w2s_blk_b + 127) >> 7);
            for (int cl = threadIdx.x; cl < n_w2_cl; cl += blockDim.x) {
              asm volatile("prefetch.global.L2 [%0];" ::"l"(w2_p + size_t(cl) * 128));
            }
            for (int cl = threadIdx.x; cl < n_w2s_cl; cl += blockDim.x) {
              asm volatile("prefetch.global.L2 [%0];" ::"l"(w2s_p + size_t(cl) * 128));
            }
            if (threadIdx.x == 0) {
              if (!wait_ge(ctr + kCtrLocL1 + li, s_kc.nblk1, false)) {
                atomicExch(ctr + kCtrErr, kErrL1Wait);
                atomicAdd(ctr + kCtrErrCount, 1);
                s_ok = 0;
              }
            }
            __syncthreads();
            if (!s_ok) goto exit_kernel;

            const int g = lane >> 2, c = lane & 3;
            constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;
            const size_t inter_row_b = size_t(a.I_pad / kXDiv);
            const size_t isw_bytes = size_t(inter_s_words(a.I_pad)) * 4;
            const int loc_wt = a.rank * TCAP;
            float acc[kNb2][1][4];
            const int nb0 = (rbk * kRows2) / 16 + warp * kNb2;
            int row_idx[1] = {li * 8};
            item_gemm<kAct, 1, kNb2, true>(
                acc, a.l2 + size_t(e_loc) * a.l2_stride,
                reinterpret_cast<const uint32_t*>(a.l2s + size_t(e_loc) * a.l2s_stride), nb0,
                a.I_pad, 0, a.I_pad, a.inter, inter_row_b,
                reinterpret_cast<const uint8_t*>(a.inter_s), isw_bytes, row_idx, lane);
#pragma unroll
            for (int jb = 0; jb < kNb2; ++jb) {
              const int col = (warp * kNb2 + jb) * 16 + g;
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                s_tile[2 * c + h][col] = acc[jb][0][h];
                s_tile[2 * c + h][col + 8] = acc[jb][0][2 + h];
              }
            }
            if (threadIdx.x == 0) s_ndone = 0;
            __syncthreads();

            const float wk = s_loc_w[li];
            constexpr int kVec = kRows2 / 4;
            for (int q = threadIdx.x; q < kVec; q += blockDim.x) {
              const float* sv = &s_tile[0][q * 4];
              red_add_v4(a.acc + size_t(loc_wt) * H + rbk * kRows2 + q * 4, wk * sv[0], wk * sv[1],
                         wk * sv[2], wk * sv[3]);
            }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
              int* cnt = a.tokcnt + size_t(loc_wt) * s_kc.nblk2 + rbk;
              if (atom_add_acq_rel_gpu(cnt, 1) == n_loc - 1) {
                *cnt = 0;
                s_ndone = 1;
              }
            }
            __syncthreads();
            if (s_ndone) {
              __threadfence();
              constexpr int kV8 = kRows2 / 8;
              for (int v = threadIdx.x; v < kV8; v += blockDim.x) {
                float4* p =
                    reinterpret_cast<float4*>(a.acc + size_t(loc_wt) * H + rbk * kRows2 + v * 8);
                const float4 x0 = __ldcg(p), x1 = __ldcg(p + 1);
                __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
                __stcg(p + 1, make_float4(0.f, 0.f, 0.f, 0.f));
                uint32_t pk[4];
                {
                  const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0.x, x0.y);
                  const __nv_bfloat162 b1 = __floats2bfloat162_rn(x0.z, x0.w);
                  const __nv_bfloat162 b2 = __floats2bfloat162_rn(x1.x, x1.y);
                  const __nv_bfloat162 b3 = __floats2bfloat162_rn(x1.z, x1.w);
                  pk[0] = *reinterpret_cast<const uint32_t*>(&b0);
                  pk[1] = *reinterpret_cast<const uint32_t*>(&b1);
                  pk[2] = *reinterpret_cast<const uint32_t*>(&b2);
                  pk[3] = *reinterpret_cast<const uint32_t*>(&b3);
                }
                __nv_bfloat16* const dp =
                    a.peers.rs[a.rank] + s_kc.rs_half + size_t(a.rank) * TCAP * H + rbk * kRows2;
                reinterpret_cast<uint4*>(dp)[v] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                lane_wrote_local = 1;
              }
            }
            __syncthreads();
          } else if (a.pf_bytes > 0) {
            const int pf_start = n1_loc + (do_loc_fc2 ? n_loc * s_kc.nblk2 : 0);
            const int pf_id = loc_cta_id - pf_start;
            const int n_pf_ctas = max(1, n_loc_ctas - pf_start);
            const bool pf_l2_only = ((a.pf_fc2 & 1) != 0);
            const size_t seg0 = pf_l2_only ? a.l2_stride : a.l1_stride;
            const size_t seg1 = pf_l2_only ? a.l2s_stride : a.l1s_stride;
            const size_t per = (seg0 + seg1) & ~size_t(127);
            const size_t total = size_t(min(static_cast<unsigned long long>(per) * n_loc,
                                            static_cast<unsigned long long>(a.pf_bytes))) >>
                                 7;
            const size_t lpe = per >> 7;
            if (lpe > 0 && total > 0) {
              const size_t step_l = size_t(n_pf_ctas) * blockDim.x;
              const size_t total_w = (total + 31) & ~size_t(31);
              int pf_iter = 0;
              for (size_t l = size_t(pf_id) * blockDim.x + threadIdx.x; l < total_w;
                   l += step_l, ++pf_iter) {
                if ((pf_iter & 3) == 0) {
                  int rdy = 0;
                  if (lane == 0)
                    rdy = (static_cast<int>(
                               static_cast<unsigned>(ld_acq_gpu_i32(ctr + kCtrMapReady)) -
                               static_cast<unsigned>(epoch)) >= 0)
                              ? 1
                              : 0;
                  if (__shfl_sync(0xffffffffu, rdy, 0)) break;
                }
                if (l < total) {
                  const int e = s_loc_e[l / lpe];
                  size_t off = (l % lpe) * 128;
                  const uint8_t* p;
                  if (pf_l2_only) {
                    p = (off < seg0) ? (a.l2 + size_t(e) * a.l2_stride + off)
                                     : (a.l2s + size_t(e) * a.l2s_stride + (off - seg0));
                  } else {
                    p = (off < seg0) ? (a.l1 + size_t(e) * a.l1_stride + off)
                                     : (a.l1s + size_t(e) * a.l1s_stride + (off - seg0));
                  }
                  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
                }
              }
            }
            __syncthreads();
          }
        }
      }
    } else if (a.pf_bytes > 0 && a.T > 0) {
      // Early-exit t=0 L2 weight prefetch of local experts while waiting for Map
      const int pf_id = worker_id - n_push_ctas;
      const int n_pf_ctas = max(1, n_workers - n_push_ctas);
      __shared__ unsigned long long s_known[kMaxE / 64];
      __shared__ int s_nk;
      int* const s_klist = reinterpret_cast<int*>(&s_tile[0][0]);
      if (threadIdx.x < kMaxE / 64) s_known[threadIdx.x] = 0;
      __syncthreads();
      for (int u = threadIdx.x; u < a.T * TOPK; u += blockDim.x) {
        const int64_t id = a.topk_ids[u];
        if (id >= 0 && id < int64_t(E)) atomicOr(&s_known[int(id) >> 6], 1ull << (int(id) & 63));
      }
      __syncthreads();
      for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const unsigned long long wd = s_known[e >> 6];
        if ((wd >> (e & 63)) & 1ull) {
          int pos = __popcll(wd & ((1ull << (e & 63)) - 1ull));
          for (int q = 0; q < (e >> 6); ++q) pos += __popcll(s_known[q]);
          s_klist[pos] = e;
        }
      }
      if (threadIdx.x == 0) {
        int n = 0;
        for (int q = 0; q < (E + 63) / 64; ++q) n += __popcll(s_known[q]);
        s_nk = n;
      }
      __syncthreads();
      const int nk = s_nk;
      if (nk > 0) {
        const size_t seg[4] = {a.l1_stride, a.l1s_stride, (a.pf_fc2 & 1) ? a.l2_stride : 0,
                               (a.pf_fc2 & 1) ? a.l2s_stride : 0};
        const size_t per = (seg[0] + seg[1] + seg[2] + seg[3]) & ~size_t(127);
        const size_t total = size_t(min(static_cast<unsigned long long>(per) * nk,
                                        static_cast<unsigned long long>(a.pf_bytes))) >>
                             7;
        const size_t lpe = per >> 7;
        const size_t step_l = size_t(n_pf_ctas) * blockDim.x;
        const size_t total_w = (total + 31) & ~size_t(31);
        int pf_iter = 0;
        for (size_t l = size_t(pf_id) * blockDim.x + threadIdx.x; l < total_w;
             l += step_l, ++pf_iter) {
          if ((pf_iter & 3) == 0) {
            int rdy = 0;
            if (lane == 0)
              rdy = (static_cast<int>(static_cast<unsigned>(ld_acq_gpu_i32(ctr + kCtrMapReady)) -
                                      static_cast<unsigned>(epoch)) >= 0)
                        ? 1
                        : 0;
            if (__shfl_sync(0xffffffffu, rdy, 0)) break;
          }
          if (l < total) {
            const int e = s_klist[l / lpe];
            size_t off = (l % lpe) * 128;
            const uint8_t* p;
            if (off < seg[0]) {
              p = a.l1 + size_t(e) * a.l1_stride + off;
            } else if ((off -= seg[0]) < seg[1]) {
              p = a.l1s + size_t(e) * a.l1s_stride + off;
            } else if ((off -= seg[1]) < seg[2]) {
              p = a.l2 + size_t(e) * a.l2_stride + off;
            } else {
              off -= seg[2];
              p = a.l2s + size_t(e) * a.l2s_stride + off;
            }
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
          }
        }
      }
      __syncthreads();
    }

    // Wait for Map ready
    if (threadIdx.x == 0) {
      s_ok = wait_ge(ctr + kCtrMapReady, epoch, false) ? 1 : 0;
      if (!s_ok) {
        atomicExch(ctr + kCtrErr, kErrMapWait);
        atomicAdd(ctr + kCtrErrCount, 1);
      } else if (__ldcg(ctr + kCtrMapErr) != 0) {
        s_ok = 0;
      }
    }
    __syncthreads();
    stamp_set(10);
    if (!s_ok) goto exit_kernel;
  }

  // ===========================================================================
  // PHASE 3: PERSISTENT WORK QUEUE (Routed FC1 -> Routed FC2 + Pipelined RS Push)
  // ===========================================================================
  {
    struct P3Cfg {
      int n_act, ntiles, ksi, nk1, n1, n2_loc, n2, total_items, p3_first_item;
    };
    struct ItemDesc {
      int l1, is_loc2, act_i, e, tile, tile_g, rbk, kq, ne, ntok, sp1, rows1, wpb, Kp;
    };
    __shared__ P3Cfg s_p3;
    __shared__ ItemDesc s_cur;

    if (threadIdx.x == 0) {
      const int n_act = __ldcg(&gmap->n_act);
      const int ntiles = __ldcg(&gmap->ntiles);
      const int ksi = (a.ksi > 1 && ntiles * kTileN <= a.f1rows) ? a.ksi : 1;
      const int nk1 = s_kc.nblk1 * ksi;
      const int n1 = ntiles * nk1;
      const int n2_loc = (local_first && !do_loc_fc2) ? (s_nloc * s_kc.nblk2) : 0;
      const int n2 = ntiles * s_kc.nblk2;
      const int loc_busy_end =
          (local_first && s_nloc > 0)
              ? ((1 + n_push_ctas) + s_nloc * s_kc.nblk1 + (do_loc_fc2 ? s_nloc * s_kc.nblk2 : 0))
              : 0;
      const int p3_first_item = (loc_busy_end > 0 && loc_busy_end < s_kc.grid_x)
                                    ? ((int(blockIdx.x) - loc_busy_end + s_kc.grid_x) % s_kc.grid_x)
                                    : int(blockIdx.x);
      s_p3 = {n_act, ntiles, ksi, nk1, n1, n2_loc, n2, n1 + n2_loc + n2, p3_first_item};
    }
    __syncthreads();

    // Load ONLY compact active-expert metadata (<= n_act ints: 96 B at B=1 instead of 9.2 KB!)
    const int n_act = s_p3.n_act;
    for (int i = threadIdx.x; i < n_act; i += blockDim.x) {
      s_act_e[i] = __ldcg(&gmap->act_e[i]);
      s_act_ne[i] = __ldcg(&gmap->act_ne[i]);
      s_act_tp[i] = __ldcg(&gmap->act_tiles_prefix[i]);
      s_act_tokp[i] = __ldcg(&gmap->act_tok_prefix[i]);
    }
    if (threadIdx.x == 0) s_act_tp[n_act] = s_p3.ntiles;
    __syncthreads();

    // Static first-item L2 prefetch
    if (s_p3.p3_first_item < s_p3.n1) {
      const int li = s_p3.p3_first_item;
      const int tile_g = li / s_p3.nk1, rbk = (li % s_p3.nk1) / s_p3.ksi, kq = li % s_p3.ksi;
      const int ai = act_idx_of_tile_smem(s_act_tp, n_act, tile_g);
      const int e_pf = s_act_e[ai];
      const int wpb = kWarps / a.split1;
      const int nb0 = (rbk * s_kc.rows1) / 16 + warp % wpb;
      const int kp = warp / wpb, Kp = H / (a.split1 * s_p3.ksi);
      if (lane < 16) {
        const char* base = reinterpret_cast<const char*>(a.l1 + size_t(e_pf) * a.l1_stride +
                                                         size_t(nb0 * 16 + lane) * (H >> 1) +
                                                         size_t(kq * a.split1 + kp) * (Kp >> 1));
        for (int off = 0; off < min(kPfBytes / 16, Kp >> 1); off += 128)
          asm volatile("prefetch.global.L2 [%0];" ::"l"(base + off));
      }
    }

    const int g = lane >> 2, c = lane & 3;
    const RouteRec* const rb = a.peers.route[a.rank] + r_half;
    constexpr int kXDiv = (kAct == kMXFP4) ? 2 : 1;
    const size_t x_bytes = size_t(H / kXDiv);
    const size_t inter_row_b = size_t(a.I_pad / kXDiv);
    const size_t isw_bytes = size_t(inter_s_words(a.I_pad)) * 4;
    const int loc_tile_off = local_first ? kMaxTopk : 0;
    const int loc_row_off = loc_tile_off * kTileN;
    bool first = true;

    while (true) {
      if (threadIdx.x == 0) {
        const int item = first ? s_p3.p3_first_item : s_kc.grid_x + atomicAdd(ctr + kCtrQueue, 1);
        s_item = item;
        if (item < s_p3.total_items) {
          if (a.stamps) s_st[7] += 1;
          const int l1_i = (item < s_p3.n1) ? 1 : 0;
          if (!l1_i && local_first && item < s_p3.n1 + s_p3.n2_loc) {
            // Unified Local FC2 item (already computed FC1 at t=0.3us!)
            const int l2i = item - s_p3.n1;
            const int li = l2i / s_kc.nblk2;
            const int rbk = l2i % s_kc.nblk2;
            s_cur = {
                0, 1, li, s_loc_e[li], 0,          li - loc_tile_off, rbk,
                0, 1, 1,  a.split1,    s_kc.rows1, kWarps / a.split1, H / (a.split1 * s_p3.ksi)};
          } else {
            int tile_g = 0, rbk = 0, kq = 0;
            if (l1_i) {
              tile_g = item / s_p3.nk1;
              rbk = (item % s_p3.nk1) / s_p3.ksi;
              kq = item % s_p3.ksi;
            } else {
              const int li = item - s_p3.n1 - s_p3.n2_loc;
              if (a.rbmajor) {
                rbk = li / s_p3.ntiles;
                tile_g = li % s_p3.ntiles;
              } else {
                tile_g = li / s_kc.nblk2;
                rbk = li % s_kc.nblk2;
              }
            }
            const int ai = act_idx_of_tile_smem(s_act_tp, n_act, tile_g);
            const int e = s_act_e[ai];
            const int tile = tile_g - s_act_tp[ai];
            const int ne = s_act_ne[ai];
            const int ntok = min(kTileN, ne - tile * kTileN);
            s_cur = {l1_i,
                     0,
                     ai,
                     e,
                     tile,
                     tile_g,
                     rbk,
                     kq,
                     ne,
                     ntok,
                     a.split1,
                     s_kc.rows1,
                     kWarps / a.split1,
                     H / (a.split1 * s_p3.ksi)};
          }
        }
      }
      first = false;
      __syncthreads();
      if (s_item >= s_p3.total_items) break;

      if (s_cur.l1) {
        const unsigned long long tw0 = a.stamps ? gtime() : 0ull;
        int4 tm = make_int4(0, 0, 0, 0);
        if (threadIdx.x < s_cur.ntok) {
          const int packed =
              __ldcg(a.exp_tok + s_act_tokp[s_cur.act_i] + s_cur.tile * kTileN + threadIdx.x);
          const int w = packed >> 16;
          const int t = (packed >> 3) & 0x1fff;
          const int rk = packed & 7;
          if (!((w == a.rank)
                    ? wait_u64_eq_gpu(a.peers.tok_flag[a.rank] + size_t(w) * TCAP + t, ep48)
                    : wait_u64_eq(a.peers.tok_flag[a.rank] + size_t(w) * TCAP + t, ep48))) {
            atomicExch(ctr + kCtrErr, kErrTokWait);
            atomicAdd(ctr + kCtrErrCount, 1);
            s_ok = 0;
          }
          s_meta[threadIdx.x] = w * TCAP + t;
          if (s_cur.rbk == 0 && s_cur.kq == 0) {
            const RouteRec& r = rb[w * TCAP + t];
            tm = make_int4(w * TCAP + t, __float_as_int(r.w[rk]), r.n_valid, rk);
          }
        }
        __syncthreads();
        if (a.stamps && threadIdx.x == 0) {
          s_st[6] += gtime() - tw0;
          if (!s_st[2]) s_st[2] = gtime();
        }
        if (!s_ok) goto exit_kernel;
        if (s_cur.rbk == 0 && s_cur.kq == 0 && threadIdx.x < s_cur.ntok)
          a.tmeta[size_t(s_cur.tile_g + loc_tile_off) * kTileN + threadIdx.x] = tm;

        // FC1 GEMM
        float acc[1][NH][4];
        const int wpb = s_cur.wpb;
        const int blk = warp % wpb, kp = warp / wpb;
        const int Kp = s_cur.Kp;
        const int nb0 = (s_cur.rbk * s_cur.rows1) / 16 + blk;
        int row_idx[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h)
          row_idx[h] = s_meta[(h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0];
        const uint8_t* const pool = a.peers.pool[a.rank];
        item_gemm<kAct, NH, 1>(
            acc, a.l1 + size_t(s_cur.e) * a.l1_stride,
            reinterpret_cast<const uint32_t*>(a.l1s + size_t(s_cur.e) * a.l1s_stride), nb0, H,
            (s_cur.kq * s_cur.sp1 + kp) * Kp, Kp, pool, s_kc.RX, pool + x_bytes, s_kc.RX, row_idx,
            lane);
        if (s_cur.sp1 > 1) {
          float* red = &s_tile[0][0];
          if (kp > 0) {
#pragma unroll
            for (int h = 0; h < NH; ++h)
#pragma unroll
              for (int q = 0; q < 4; ++q)
                red[(((kp - 1) * wpb + blk) * NH * 4 + h * 4 + q) * 32 + lane] = acc[0][h][q];
          }
          __syncthreads();
          if (kp == 0) {
            for (int p = 1; p < s_cur.sp1; ++p)
#pragma unroll
              for (int h = 0; h < NH; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                  acc[0][h][q] += red[(((p - 1) * wpb + blk) * NH * 4 + h * 4 + q) * 32 + lane];
          }
          __syncthreads();
        }
        const size_t row0 = size_t(s_cur.tile_g) * kTileN;
        const size_t inter_row0 = row0 + size_t(loc_row_off);
        if (s_p3.ksi > 1) {
          const size_t slot = size_t(a.f1rows) * (2 * a.I_real);
          float* f1 = a.f1acc + row0 * (2 * a.I_real) + s_cur.rbk * s_cur.rows1 + blk * 16 + g;
          if (kp == 0) {
#pragma unroll
            for (int th = 0; th < NH; ++th)
#pragma unroll
              for (int q = 0; q < 4; ++q)
                __stcg(f1 + s_cur.kq * slot + size_t(th * 8 + 2 * c + (q & 1)) * (2 * a.I_real) +
                           8 * (q >> 1),
                       acc[0][th][q]);
          }
          __threadfence();
          __syncthreads();
          if (threadIdx.x == 0) {
            int* cnt = a.f1cnt + s_cur.tile_g * s_kc.nblk1 + s_cur.rbk;
            s_ndone = atom_add_acq_rel_gpu(cnt, 1) == s_p3.ksi - 1;
            if (s_ndone) *cnt = 0;
          }
          __syncthreads();
          if (!s_ndone) {
            __syncthreads();
            continue;
          }
          __threadfence();
          if (kp == 0) {
#pragma unroll
            for (int th = 0; th < NH; ++th)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const float* p =
                    f1 + size_t(th * 8 + 2 * c + (q & 1)) * (2 * a.I_real) + 8 * (q >> 1);
                float v = __ldcg(p);
                for (int z = 1; z < s_p3.ksi; ++z) v += __ldcg(p + z * slot);
                acc[0][th][q] = v;
              }
          }
        }
        // SwiGLU + quant32 (MXFP4 or MXFP8)
        const int kItemInter = s_cur.rows1 >> 1;
        const int kGroups = kItemInter >> 5;
        const float lim = a.swiglu_limit;
        if (kp == 0) {
          const int col = blk * 8 + g;
#pragma unroll
          for (int th = 0; th < NH; ++th)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float gate = acc[0][th][h];
              float up = acc[0][th][2 + h];
              if (lim > 0.f) {
                gate = fminf(gate, lim);
                up = fminf(fmaxf(up, -lim), lim);
              }
              s_tile[th * 8 + 2 * c + h][col] = gate / (1.f + __expf(-gate)) * up;
            }
        }
        __syncthreads();
        if (threadIdx.x < kTileN * kGroups) {
          const int tk = threadIdx.x / kGroups, gi = threadIdx.x % kGroups;
          if (tk < s_cur.ntok) {
            float v[32];
#pragma unroll
            for (int u = 0; u < 32; ++u) v[u] = s_tile[tk][gi * 32 + u];
            const size_t r = inter_row0 + tk;
            const int col0 = s_cur.rbk * kItemInter + gi * 32;
            uint8_t sc;
            if constexpr (kAct == kMXFP4) {
              uint32_t q4[4];
              sc = quant32_mxfp4(v, q4);
              *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (col0 >> 1)) =
                  make_uint4(q4[0], q4[1], q4[2], q4[3]);
            } else {
              sc = quant32_mxfp8_store(v,
                                       reinterpret_cast<uint4*>(a.inter + r * inter_row_b + col0));
            }
            reinterpret_cast<uint8_t*>(a.inter_s + r * inter_s_words(a.I_pad))[col0 >> 5] = sc;
            if (a.I_pad > a.I_real && s_cur.rbk == s_kc.nblk1 - 1 && gi == kGroups - 1) {
              if constexpr (kAct == kMXFP4) {
                *reinterpret_cast<uint4*>(a.inter + r * inter_row_b + (a.I_real >> 1)) =
                    make_uint4(0, 0, 0, 0);
              } else {
                uint4* const p4 = reinterpret_cast<uint4*>(a.inter + r * inter_row_b + a.I_real);
                p4[0] = make_uint4(0, 0, 0, 0);
                p4[1] = make_uint4(0, 0, 0, 0);
              }
              reinterpret_cast<uint8_t*>(a.inter_s + r * inter_s_words(a.I_pad))[a.I_real >> 5] =
                  127;
            }
          }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atom_add_acq_rel_gpu(ctr + kCtrL1 + s_cur.act_i, 1);
        stamp_set(13);
      } else {
        // FC2 readiness wait on compact act_i
        const unsigned long long tw0 = a.stamps ? gtime() : 0ull;
        if (threadIdx.x == 0) {
          const int need =
              s_cur.is_loc2 ? s_kc.nblk1 : (((s_cur.ne + kTileN - 1) / kTileN) * s_kc.nblk1);
          const int cidx = (s_cur.is_loc2 ? kCtrLocL1 : kCtrL1) + s_cur.act_i;
          if (!wait_ge(ctr + cidx, need, false)) {
            atomicExch(ctr + kCtrErr, kErrL1Wait);
            atomicAdd(ctr + kCtrErrCount, 1);
            s_ok = 0;
          }
        }
        __syncthreads();
        if (a.stamps && threadIdx.x == 0) {
          s_st[6] += gtime() - tw0;
          if (!s_st[14]) s_st[14] = gtime();
        }
        if (!s_ok) goto exit_kernel;

        const int r0_i = (s_cur.tile_g + loc_tile_off) * kTileN;
        if (threadIdx.x < s_cur.ntok) {
          const int4 tm = __ldcg(a.tmeta + r0_i + threadIdx.x);
          s_meta[threadIdx.x] = tm.x;
          s_wk[threadIdx.x] = __int_as_float(tm.y);
          s_done[threadIdx.x] = tm.z;
        }
        float acc[kNb2][NH][4];
        const int nb0 = (s_cur.rbk * kRows2) / 16 + warp * kNb2;
        int row_idx[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h)
          row_idx[h] = r0_i + ((h * 8 + g < s_cur.ntok) ? (h * 8 + g) : 0);
        item_gemm<kAct, NH, kNb2>(
            acc, a.l2 + size_t(s_cur.e) * a.l2_stride,
            reinterpret_cast<const uint32_t*>(a.l2s + size_t(s_cur.e) * a.l2s_stride), nb0, a.I_pad,
            0, a.I_pad, a.inter, inter_row_b, reinterpret_cast<const uint8_t*>(a.inter_s),
            isw_bytes, row_idx, lane);
#pragma unroll
        for (int jb = 0; jb < kNb2; ++jb) {
          const int col = (warp * kNb2 + jb) * 16 + g;
#pragma unroll
          for (int th = 0; th < NH; ++th)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              s_tile[th * 8 + 2 * c + h][col] = acc[jb][th][h];
              s_tile[th * 8 + 2 * c + h][col + 8] = acc[jb][th][2 + h];
            }
        }
        if (threadIdx.x == 0) s_ndone = 0;
        __syncthreads();

        const int ntok = s_cur.ntok;
        const int rbk = s_cur.rbk;
        const int nblk2 = s_kc.nblk2;
        constexpr int kVec = kRows2 / 4;
        for (int u = threadIdx.x; u < ntok * kVec; u += blockDim.x) {
          const int tk = u / kVec, q = u % kVec;
          const float wk = s_wk[tk];
          const float* sv = &s_tile[tk][q * 4];
          red_add_v4(a.acc + size_t(s_meta[tk]) * H + rbk * kRows2 + q * 4, wk * sv[0], wk * sv[1],
                     wk * sv[2], wk * sv[3]);
        }
        __threadfence();
        __syncthreads();
        int routes_tk = 0;
        if (threadIdx.x < ntok) routes_tk = s_done[threadIdx.x];
        __syncthreads();
        if (threadIdx.x < ntok) {
          const int wt = s_meta[threadIdx.x];
          int* cnt = a.tokcnt + size_t(wt) * nblk2 + rbk;
          if (atom_add_acq_rel_gpu(cnt, 1) == routes_tk - 1) {
            *cnt = 0;
            s_done[atomicAdd(&s_ndone, 1)] = wt;
          }
        }
        __syncthreads();
        const int ndone = s_ndone;
        if (ndone) {
          __threadfence();
          constexpr int kV8 = kRows2 / 8;
          for (int u = threadIdx.x; u < ndone * kV8; u += blockDim.x) {
            const int d = u / kV8, v = u % kV8;
            const int wt = s_done[d];
            const int w = wt / TCAP, t = wt % TCAP;
            float4* p = reinterpret_cast<float4*>(a.acc + size_t(wt) * H + rbk * kRows2 + v * 8);
            const float4 x0 = __ldcg(p), x1 = __ldcg(p + 1);
            __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
            __stcg(p + 1, make_float4(0.f, 0.f, 0.f, 0.f));
            uint32_t pk[4];
            {
              const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0.x, x0.y);
              const __nv_bfloat162 b1 = __floats2bfloat162_rn(x0.z, x0.w);
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(x1.x, x1.y);
              const __nv_bfloat162 b3 = __floats2bfloat162_rn(x1.z, x1.w);
              pk[0] = *reinterpret_cast<const uint32_t*>(&b0);
              pk[1] = *reinterpret_cast<const uint32_t*>(&b1);
              pk[2] = *reinterpret_cast<const uint32_t*>(&b2);
              pk[3] = *reinterpret_cast<const uint32_t*>(&b3);
            }
            __nv_bfloat16* const dp =
                a.peers.rs[w] + s_kc.rs_half + (size_t(a.rank) * TCAP + t) * H + rbk * kRows2;
            reinterpret_cast<uint4*>(dp)[v] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            if (w != a.rank)
              lane_wrote_remote = 1;
            else
              lane_wrote_local = 1;
          }
          // ZERO __threadfence_system() inside FC2 loop! Deferred to single exit flush!
          stamp_set(11);
        }
        __syncthreads();
      }
      __syncthreads();
    }
    stamp_set(3);  // work_e
  }

  // Single per-CTA fence for RS stores, then parallel W-lane rs_flag release
  if (lane_wrote_remote && W > 1) {
    __threadfence_system();
  } else if (lane_wrote_local) {
    __threadfence();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    s_last = (atom_add_acq_rel_gpu(ctr + kCtrCtasDone, 1) == s_kc.grid_x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    if (threadIdx.x < W) {
      const int dst = (a.rank + int(threadIdx.x)) % W;
      if (dst == a.rank)
        st_rel_gpu_i32(a.peers.rs_flag[dst] + a.rank, epoch);
      else
        st_rel_sys_i32(a.peers.rs_flag[dst] + a.rank, epoch);
    }
    stamp_set(15);  // rs_rel
  }

  // ===========================================================================
  // PHASE 4: DP REDUCE-SCATTER COMBINE (active CTAs + CTA 0 only, parallel W-lane poll)
  // ===========================================================================
  {
    const size_t nvec = size_t(a.T) * (H >> 3);
    const bool b1_split_comb = (a.T == 1) && (nvec >= 256) && (s_kc.grid_x >= 8);
    const size_t comb_stride = b1_split_comb ? 64u : size_t(blockDim.x);
    const bool do_combine = (a.T > 0) && (size_t(blockIdx.x) * comb_stride < nvec);
    const bool need_rs_wait = do_combine || (blockIdx.x == 0);
    if (need_rs_wait) {
      if (threadIdx.x == 0) s_ok = 1;
      __syncthreads();
      if (threadIdx.x < W) {
        const int src = (a.rank + int(threadIdx.x)) % W;
        if (!wait_ge(a.peers.rs_flag[a.rank] + src, epoch, src != a.rank)) {
          atomicExch(&s_ok, 0);
        }
      }
      __syncthreads();
      if (threadIdx.x == 0 && !s_ok) {
        atomicExch(ctr + kCtrErr, kErrCombineWait);
        atomicAdd(ctr + kCtrErrCount, 1);
      }
      stamp_set(4);  // rs_wait
    }

    if (do_combine && s_ok && (!b1_split_comb || threadIdx.x < 64)) {
      const __nv_bfloat16* const rsb = a.peers.rs[a.rank] + s_kc.rs_half;
      const size_t v_step =
          b1_split_comb ? (size_t(s_kc.grid_x) * 64u) : (size_t(s_kc.grid_x) * blockDim.x);
      for (size_t v = size_t(blockIdx.x) * comb_stride + threadIdx.x; v < nvec; v += v_step) {
        float s[8] = {};
        for (int w = 0; w < W; ++w) {
          const uint4 u = __ldcg(reinterpret_cast<const uint4*>(rsb + size_t(w) * TCAP * H) + v);
          const __nv_bfloat162* const b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float2 f = __bfloat1622float2(b2[r]);
            s[2 * r] += f.x;
            s[2 * r + 1] += f.y;
          }
        }
        uint32_t pk[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[2 * r], s[2 * r + 1]);
          pk[r] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        reinterpret_cast<uint4*>(a.out)[v] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      }
    }
  }

exit_kernel:
  __syncthreads();
  stamp_set(5);  // end
  if (a.stamps && threadIdx.x < 16) a.stamps[blockIdx.x * 16 + threadIdx.x] = s_st[threadIdx.x];
  if (threadIdx.x == 0) {
    __threadfence();
    s_last = (atom_add_acq_rel_gpu(ctr + kCtrExit, 1) == s_kc.grid_x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    const int n_act_clr = __ldcg(&gmap->n_act);
    for (int i = threadIdx.x; i < n_act_clr; i += blockDim.x) ctr[kCtrL1 + i] = 0;
    if (threadIdx.x < kMaxTopk) ctr[kCtrLocL1 + threadIdx.x] = 0;
    if (threadIdx.x == 0) {
      ctr[kCtrEpoch] = s_epoch;
      *reinterpret_cast<unsigned long long*>(ctr + kCtrCalls) = s_ep48;
      ctr[kCtrQueue] = 0;
      ctr[kCtrLocQueue] = 0;
      ctr[kCtrCtasDone] = 0;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) ctr[kCtrExit] = 0;
  }
}

}  // namespace tpmoe_v4
