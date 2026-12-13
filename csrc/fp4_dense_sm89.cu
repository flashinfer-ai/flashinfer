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
// SM89 NVFP4 x NVFP4 dense GEMM on the FP8 tensor cores (experimental, prepared weights only).
// - An E2M1 code c becomes the E4M3 byte ((c & 8) << 4) | ((c & 7) << 2), its value x 2^-6
//   exactly; the epilogue multiplies by alpha x 2^12.
// - Per 16-value K block: d = QMMA(A, B, 0) (m16n8k16 e4m3); acc += d x (s_w[row] x s_a[token]),
//   the UE4M3 scales restored to FP32 exactly.
// - 128 threads (4 warps), CTA tile 128 weight rows x BM tokens (16, 32, 64, 128), K steps of 64
//   in two shared-memory stages; raw words go global -> registers and are decoded into shared
//   memory after the step's MMAs. Output tiles are split over K (stream-K) for the last wave;
//   the last CTA to finish a split tile sums its partials.
// - Weight (prepared, see fp4_dense_sm89.py): the [N, K / 2] NVFP4 words tiled
//   [N / 128][K / 64][128][32 B], their UE4M3 scales [N / 128][K / 64][128][4 B].
// - Activation: mm_fp4's a [M, K / 2] and its 128x4-swizzled scales, as fp4_quantize writes them.
// - With FP4_DENSE_SM89_QUANTIZE_A (a module of its own): mm_fp4_quantize_a takes the BF16
//   activation instead and quantizes it in the 16-token tile's prologue, each K step's 16 x 64
//   values by cvt_warp_fp16_to_fp4 under the 4over6 recipe FP4_DENSE_SM89_4OVER6_E4M3_MAX
//   (FP4_DENSE_SM89_4OVER6_ERR_MODE, FP4_DENSE_SM89_4OVER6_ERR_USE_FAST_MATH), the codes and scales
//   fp4_quantize's SM8x kernel writes for that recipe.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "tvm_ffi_utils.h"
#ifdef FP4_DENSE_SM89_QUANTIZE_A
#include "tensorrt_llm/kernels/quantization_utils.cuh"
#endif
// FP4_DENSE_SM89_QUANTIZE_A_FP8 (a module of its own, experimental): mm_fp4_quantize_a quantizes
// the BF16 activation to FP8 E4M3 values with the NVFP4 scale chain (per-16 UE4M3 block scales
// under a global scale) instead of to NVFP4 codes: block scale e4m3(gs x amax / 448), values e4m3(x
// / (scale / gs)) saturated, gs the A8 encode scale (448 x 448 / calibrated amax)
#ifdef FP4_DENSE_SM89_QUANTIZE_A_FP8
#include <cuda_fp8.h>
#endif
#if defined(FP4_DENSE_SM89_QUANTIZE_A) || defined(FP4_DENSE_SM89_QUANTIZE_A_FP8)
#define FP4_DENSE_SM89_QUANTIZES_A 1
#endif

namespace flashinfer::fp4_dense_sm89 {
constexpr int BN = 128, BK = 64, NT = 128, PB = 2, ROWB = BK;  // 64 B per decoded e4m3 row
// warp grid WN (weights) x WM (tokens), warp tile MI*16 weight rows x NJ*8 tokens; CTA = 128 weight
// rows x BM tokens
// Q: the activation is BF16, quantized in the prologue (FP4_DENSE_SM89_QUANTIZE_A)
template <int MI_, int NJ_, int WN_, int MINB_, bool Q_ = false>
struct Cfg {
  static constexpr int MI = MI_, NJ = NJ_, WN = WN_, WM = 4 / WN_, MINB = MINB_;
  static constexpr bool Q = Q_;
  static constexpr int BM = WM * NJ * 8;
  static constexpr int ACCN = MI * NJ * 4;
  static constexpr int SWS = 2 * MI + (2 * MI == 8 ? 4 : 0), SAS = 2 * NJ + (2 * NJ == 16 ? 4 : 0);
  static constexpr int SWN = WN * 8 * SWS, SAN = WM * 4 * SAS;  // fp32 scale slots per ks
  static constexpr int OPB = (BN + BM) * ROWB;
  static constexpr int STAGE = OPB + 4 * (SWN + SAN) * 4;
  static constexpr int SMEM = PB * STAGE;
  static constexpr int JU = NJ < 4 ? NJ : 4, UN = MI * NJ / JU, UMAX = (UN + 1) / 2;
  static_assert(BN == WN * MI * 16, "weight tile");
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w));
}
__device__ __forceinline__ void sts64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.b32 [%0], {%1,%2};" ::"r"(a), "r"(v.x), "r"(v.y));
}
__device__ __forceinline__ void sts32f(uint32_t a, float v) {
  asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v));
}
__device__ __forceinline__ float4 lds128f(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(a));
  return v;
}
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void qmma(float* d, uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%7,%7,%7,%7};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(b), "f"(0.f));
#else
  d[0] = d[1] = d[2] = d[3] = 0.f;
#endif
}
// 8 packed e2m1 codes (k0..k7, low nibble first) -> 8 e4m3 bytes in k order
__device__ __forceinline__ uint2 dec8(uint32_t u) {
  const uint32_t eL = ((u << 2) & 0x1C1C1C1Cu) | ((u << 4) & 0x80808080u);  // k0,k2,k4,k6
  const uint32_t eH = ((u >> 2) & 0x1C1C1C1Cu) | (u & 0x80808080u);         // k1,k3,k5,k7
  return make_uint2(__byte_perm(eL, eH, 0x5140), __byte_perm(eL, eH, 0x7362));
}
// ue4m3 -> fp32 exact: the code's bits as an fp32 value x 2^-120, then x 2^120 by a mul without
// .ftz, so the subnormal codes (0x01..0x07) survive the module's -use_fast_math
__device__ __forceinline__ float sc(uint32_t w, int j) {
  float f;
  asm("mul.rn.f32 %0, %1, 0f7B800000;"
      : "=f"(f)
      : "f"(__uint_as_float(((w >> (8 * j)) & 0x7Fu) << 20)));
  return f;
}
__device__ __forceinline__ uint32_t swz(int row, int chunk) {
  return row * ROWB + ((chunk ^ ((row >> 1) & 3)) << 4);
}

struct Raw {
  uint4 w0, w1, a0, a1;
  uint32_t wsw, asw;
  uint4 xq;  // Q: 8 BF16 values
  float qs;  // Q: the encode (global) scale
  bool qz;   // Q: the warp's 4 token rows all past M
};
#ifdef FP4_DENSE_SM89_QUANTIZE_A
using Fp4QuantConfig =
    tensorrt_llm::common::NVFP44Over6Config<FP4_DENSE_SM89_4OVER6_E4M3_MAX,
                                            static_cast<tensorrt_llm::common::NVFP44Over6ErrMode>(
                                                FP4_DENSE_SM89_4OVER6_ERR_MODE),
                                            FP4_DENSE_SM89_4OVER6_ERR_USE_FAST_MATH != 0>;
#endif
template <class C>
__device__ __forceinline__ void prefetch(Raw& r, const uint4* __restrict__ Wt,
                                         const uint32_t* __restrict__ WS,
                                         const uint4* __restrict__ X4,
                                         const uint32_t* __restrict__ XS4, int nb, int m0, int kt,
                                         int KT, int M, int K) {
  const int t = threadIdx.x;
  const size_t wi = ((size_t)nb * KT + kt) * BN + t;
  r.w0 = __ldg(Wt + 2 * wi);
  r.w1 = __ldg(Wt + 2 * wi + 1);
  r.wsw = __ldg(WS + wi);
  if constexpr (C::Q) {
    // X4: the BF16 [M, K] rows; thread t loads token m0 + t / 8's values 8 (t % 8).. of the step
    static_assert(C::BM * 8 == NT, "Q: 8 threads a token row");
    const int m = m0 + (t >> 3);
    r.xq = m < M ? __ldg(X4 + (size_t)m * (K >> 3) + kt * 8 + (t & 7)) : make_uint4(0, 0, 0, 0);
    r.qs = __ldg(reinterpret_cast<const float*>(XS4));
    r.qz = m0 + ((t >> 5) << 2) >= M;
  } else if (C::BM == NT || t < C::BM) {
    const int m = m0 + t;
    if (m < M) {
      const uint4* xp = X4 + (size_t)m * (K >> 5) + kt * 2;
      r.a0 = __ldg(xp);
      r.a1 = __ldg(xp + 1);
    } else {
      r.a0 = make_uint4(0, 0, 0, 0);
      r.a1 = r.a0;
    }
    const int q = m & 127;  // 128x4 swizzled SF (padded to 128 rows)
    r.asw = __ldg(XS4 + ((size_t)(m >> 7) * KT + kt) * 128 + (q & 31) * 4 + (q >> 5));
  }
}
// stage layout: [W e4m3 128x64][X e4m3 BMx64][sw fp32 4 x SWN][sa fp32 4 x SAN]
template <class C>
__device__ __forceinline__ void commit(const Raw& r, uint32_t s) {
  const int t = threadIdx.x;
  const uint32_t sB = s + BN * ROWB, sW = s + C::OPB, sS = sW + 4 * C::SWN * 4;
  const uint32_t w[8] = {r.w0.x, r.w0.y, r.w0.z, r.w0.w, r.w1.x, r.w1.y, r.w1.z, r.w1.w};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint2 w0 = dec8(w[2 * c]), w1 = dec8(w[2 * c + 1]);
    sts128(s + swz(t, c), make_uint4(w0.x, w0.y, w1.x, w1.y));
  }
  // weight row t = wn*(MI*16) + i*16 + h*8 + g -> slot wn*8*SWS + g*SWS + i*2 + h
  const int wn = t / (C::MI * 16), rr = t % (C::MI * 16);
  const int pw = wn * 8 * C::SWS + (rr & 7) * C::SWS + (rr >> 4) * 2 + ((rr >> 3) & 1);
#pragma unroll
  for (int j = 0; j < 4; ++j) sts32f(sW + (j * C::SWN + pw) * 4, sc(r.wsw, j));
  if constexpr (C::Q) {
#if defined(FP4_DENSE_SM89_QUANTIZE_A_FP8)
    // token row t / 8, values 8p..8p+7 of the step (p = t % 8): K block p / 2, its lane pair
    // (t, t ^ 1) sharing the block maximum
    const int row = t >> 3, p = t & 7;
    uint2 e = make_uint2(0, 0);
    uint32_t sf = 0;
    if (!r.qz) {  // warp uniform, so every lane pair reaches the shuffle together
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&r.xq);
      float v[8], amax = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      // IEEE divisions (the module builds with -use_fast_math)
      sf = __nv_cvt_float_to_fp8(fminf(__fdiv_rn(r.qs * amax, 448.f), 448.f), __NV_SATFINITE,
                                 __NV_E4M3);
      const float deq = __fdiv_rn(sc(sf, 0), r.qs);
      const float inv = deq == 0.f ? 0.f : __frcp_rn(deq);
      uint32_t wd[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(
            make_float2(v[4 * i] * inv, v[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(
            make_float2(v[4 * i + 2] * inv, v[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
        wd[i] = (lo & 0xFFFFu) | (hi << 16);
      }
      e = make_uint2(wd[0], wd[1]);
    }
    sts64(sB + swz(row, p >> 1) + (p & 1) * 8, e);
    if ((p & 1) == 0) {
      const int wm = row / (C::NJ * 8), cc = row % (C::NJ * 8);
      const int pa = wm * 4 * C::SAS + ((cc & 7) >> 1) * C::SAS + (cc >> 3) * 2 + (cc & 1);
      sts32f(sS + ((p >> 1) * C::SAN + pa) * 4, sc(sf, 0));
    }
#elif defined(FP4_DENSE_SM89_QUANTIZE_A)
    // token row t / 8, values 8p..8p+7 of the step (p = t % 8): K block p / 2, its lane pair
    // (t, t ^ 1) sharing the block maximum and the 4-or-6 choice
    const int row = t >> 3, p = t & 7;
    uint32_t q = 0, sf = 0;
    if (!r.qz) {  // warp uniform, so every lane pair reaches the shuffles together
      tensorrt_llm::kernels::PackedVec<__nv_bfloat16, 8> v;
      static_assert(sizeof(v) == sizeof(r.xq), "8 BF16 values");
      memcpy(&v, &r.xq, sizeof(v));
      uint8_t s8;
      // fast math only (DISABLE_FAST_MATH = false): sm89_mm_fp4_quantize_a refuses the
      // FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH setting fp4_quantize would honor
      q = tensorrt_llm::kernels::cvt_warp_fp16_to_fp4<__nv_bfloat16, 16, 8, false, false,
                                                      Fp4QuantConfig>(v, r.qs, &s8);
      sf = s8;
    }
    const uint2 e = dec8(q);
    sts64(sB + swz(row, p >> 1) + (p & 1) * 8, e);
    if ((p & 1) == 0) {
      const int wm = row / (C::NJ * 8), cc = row % (C::NJ * 8);
      const int pa = wm * 4 * C::SAS + ((cc & 7) >> 1) * C::SAS + (cc >> 3) * 2 + (cc & 1);
      sts32f(sS + ((p >> 1) * C::SAN + pa) * 4, sc(sf, 0));
    }
#endif
  } else if (C::BM == NT || t < C::BM) {
    const uint32_t a[8] = {r.a0.x, r.a0.y, r.a0.z, r.a0.w, r.a1.x, r.a1.y, r.a1.z, r.a1.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 a0 = dec8(a[2 * c]), a1 = dec8(a[2 * c + 1]);
      sts128(sB + swz(t, c), make_uint4(a0.x, a0.y, a1.x, a1.y));
    }
    // token t = wm*(NJ*8) + j*8 + 2*tq + e -> slot wm*4*SAS + tq*SAS + j*2 + e
    const int wm = t / (C::NJ * 8), cc = t % (C::NJ * 8);
    const int pa = wm * 4 * C::SAS + ((cc & 7) >> 1) * C::SAS + (cc >> 3) * 2 + (cc & 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) sts32f(sS + (j * C::SAN + pa) * 4, sc(r.asw, j));
  }
}

template <class C>
__device__ __forceinline__ void mma_step(float (&acc)[C::MI][C::NJ][4], uint32_t s, int wn, int wm,
                                         int arow, int ach, int brow, int bch, int lane) {
  constexpr int MI = C::MI, NJ = C::NJ;
  const uint32_t sB = s + BN * ROWB, sW = s + C::OPB, sS = sW + 4 * C::SWN * 4;
  const int g = lane >> 2, tq = lane & 3, wr = wn * MI * 16, wt = wm * NJ * 8;
  const uint32_t pw = (wn * 8 * C::SWS + g * C::SWS) * 4, pa = (wm * 4 * C::SAS + tq * C::SAS) * 4;
#pragma unroll
  for (int kp = 0; kp < 2; ++kp) {
    uint32_t fa[MI][4], fb[NJ / 2][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) ldsm4(s + swz(wr + i * 16 + arow, 2 * kp + ach), fa[i]);
#pragma unroll
    for (int jp = 0; jp < NJ / 2; ++jp) ldsm4(sB + swz(wt + jp * 16 + brow, 2 * kp + bch), fb[jp]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int ks = 2 * kp + h;
      float sw[2 * MI], sa[2 * NJ];
#pragma unroll
      for (int q = 0; q < MI / 2; ++q) {
        const float4 x = lds128f(sW + ks * C::SWN * 4 + pw + q * 16);
        sw[4 * q] = x.x;
        sw[4 * q + 1] = x.y;
        sw[4 * q + 2] = x.z;
        sw[4 * q + 3] = x.w;
      }
#pragma unroll
      for (int q = 0; q < NJ / 2; ++q) {
        const float4 y = lds128f(sS + ks * C::SAN * 4 + pa + q * 16);
        sa[4 * q] = y.x;
        sa[4 * q + 1] = y.y;
        sa[4 * q + 2] = y.z;
        sa[4 * q + 3] = y.w;
      }
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          float d[4];
          qmma(d, fa[i][2 * h], fa[i][2 * h + 1], fb[j >> 1][(j & 1) * 2 + h]);
          const float w0 = sw[2 * i], w1 = sw[2 * i + 1], v0 = sa[2 * j], v1 = sa[2 * j + 1];
          acc[i][j][0] = fmaf(d[0], w0 * v0, acc[i][j][0]);
          acc[i][j][1] = fmaf(d[1], w0 * v1, acc[i][j][1]);
          acc[i][j][2] = fmaf(d[2], w1 * v0, acc[i][j][2]);
          acc[i][j][3] = fmaf(d[3], w1 * v1, acc[i][j][3]);
        }
    }
  }
}

// the 32-token tile prefetches two stages ahead
__host__ __device__ constexpr bool pd2(int bm) { return bm == 32; }
// prefetch distance 2 step: cur holds tile kt+1 (raw), nxt receives tile kt+2.
template <class C>
__device__ __forceinline__ void kstep2(float (&acc)[C::MI][C::NJ][4], Raw& cur, Raw& nxt,
                                       uint32_t s0, const uint4* __restrict__ Wt,
                                       const uint32_t* __restrict__ WS,
                                       const uint4* __restrict__ X4,
                                       const uint32_t* __restrict__ XS4, int nb, int m0, int KT,
                                       int kt, int kb, int ke, int M, int K, int wn, int wm,
                                       int arow, int ach, int brow, int bch, int lane) {
  const int u = kt - kb;
  if (kt + 2 < ke) prefetch<C>(nxt, Wt, WS, X4, XS4, nb, m0, kt + 2, KT, M, K);
  mma_step<C>(acc, s0 + (u & 1) * C::STAGE, wn, wm, arow, ach, brow, bch, lane);
  if (kt + 1 < ke) {
    commit<C>(cur, s0 + ((u + 1) & 1) * C::STAGE);
    __syncthreads();
  }
}

template <class C>
__device__ __forceinline__ void run(float (&acc)[C::MI][C::NJ][4], uint32_t s0,
                                    const uint4* __restrict__ Wt, const uint32_t* __restrict__ WS,
                                    const uint4* __restrict__ X4, const uint32_t* __restrict__ XS4,
                                    int nb, int m0, int KT, int kb, int ke, int M, int K, int wn,
                                    int wm, int arow, int ach, int brow, int bch, int lane) {
#pragma unroll
  for (int i = 0; i < C::MI; ++i)
#pragma unroll
    for (int j = 0; j < C::NJ; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
  if constexpr (pd2(C::BM)) {
    Raw ra, rb;
    prefetch<C>(ra, Wt, WS, X4, XS4, nb, m0, kb, KT, M, K);
    if (kb + 1 < ke) prefetch<C>(rb, Wt, WS, X4, XS4, nb, m0, kb + 1, KT, M, K);
    __syncthreads();
    commit<C>(ra, s0);
    __syncthreads();
    for (int kt = kb; kt < ke; kt += 2) {
      kstep2<C>(acc, rb, ra, s0, Wt, WS, X4, XS4, nb, m0, KT, kt, kb, ke, M, K, wn, wm, arow, ach,
                brow, bch, lane);
      if (kt + 1 < ke)
        kstep2<C>(acc, ra, rb, s0, Wt, WS, X4, XS4, nb, m0, KT, kt + 1, kb, ke, M, K, wn, wm, arow,
                  ach, brow, bch, lane);
    }
    return;
  }
  Raw r;
  prefetch<C>(r, Wt, WS, X4, XS4, nb, m0, kb, KT, M, K);
  __syncthreads();
  commit<C>(r, s0);
  __syncthreads();
  for (int kt = kb; kt < ke; ++kt) {
    const int u = kt - kb;
    const uint32_t s = s0 + (PB == 2 ? (u & 1) * C::STAGE : 0);
    const bool more = kt + 1 < ke;
    if (more) prefetch<C>(r, Wt, WS, X4, XS4, nb, m0, kt + 1, KT, M, K);
    mma_step<C>(acc, s, wn, wm, arow, ach, brow, bch, lane);
    if (more) {
      if (PB == 1) __syncthreads();
      commit<C>(r, s0 + (PB == 2 ? ((u + 1) & 1) * C::STAGE : 0));
      __syncthreads();
    }
  }
}
template <class C>
__device__ __forceinline__ void store(const float (&acc)[C::MI][C::NJ][4],
                                      __nv_bfloat16* __restrict__ out, float f, int n0, int m0,
                                      int wr, int wt, int lane, int M, int N) {
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int i = 0; i < C::MI; ++i)
#pragma unroll
    for (int j = 0; j < C::NJ; ++j) {
      const int n = n0 + wr + i * 16 + g, m = m0 + wt + j * 8 + 2 * tq;
      if (m < M) {
        out[(size_t)m * N + n] = __float2bfloat16(acc[i][j][0] * f);
        out[(size_t)m * N + n + 8] = __float2bfloat16(acc[i][j][2] * f);
      }
      if (m + 1 < M) {
        out[(size_t)(m + 1) * N + n] = __float2bfloat16(acc[i][j][1] * f);
        out[(size_t)(m + 1) * N + n + 8] = __float2bfloat16(acc[i][j][3] * f);
      }
    }
}
// alpha x 2^12, read where it is applied: read at kernel entry, the multiply waited for the load
// ahead of the first weight prefetch. asm volatile keeps it from being hoisted back there.
// (A8: only the weight codes carry 2^-6, so alpha x 2^6)
template <class C>
__device__ __forceinline__ float out_scale(const float* __restrict__ alpha) {
  float a;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(a) : "l"(alpha));
#ifdef FP4_DENSE_SM89_QUANTIZE_A_FP8
  if constexpr (C::Q) return a * 64.f;
#endif
  return a * 4096.f;
}
__device__ __forceinline__ int sk_owner(long long i, long long I, int G) {
  return (int)(((i + 1) * G - 1) / I);
}
__device__ __forceinline__ void tile(int t, int NB, int MB, int GM, int BM, int& nb, int& m0) {
  const int g = t / (GM * NB), r = t - g * GM * NB, gm = min(GM, MB - g * GM);
  nb = r / gm;
  m0 = (g * GM + r % gm) * BM;
}

// split tile tl (tile t at nb, m0): units [ulo, uhi) summed over the tile's CTAs clo..chi in CTA
// order, the same sum whichever CTA runs it, then written to out. Each thread reads the partial
// column it wrote itself.
template <class C>
__device__ __forceinline__ void reduce_units(const float* __restrict__ wsp,
                                             __nv_bfloat16* __restrict__ out, float f, int ulo,
                                             int uhi, int clo, int chi, int tl, long long I, int G,
                                             int KT, int nb, int m0, int M, int N, int wr, int wt,
                                             int lane, int tid) {
  constexpr int NJ = C::NJ, ACCN = C::ACCN, JU = C::JU, UMAX = C::UMAX;
  const int g = lane >> 2, tq = lane & 3;
  float v[UMAX][JU][4];
#pragma unroll
  for (int uu = 0; uu < UMAX; ++uu)
#pragma unroll
    for (int jj = 0; jj < JU; ++jj)
#pragma unroll
      for (int q = 0; q < 4; ++q) v[uu][jj][q] = 0.f;
  // CB partials are loaded before any is added, so up to CB L2 loads are in flight at once
  // instead of each add waiting on its own load; the adds keep CTA order.
  constexpr int CB = 64 / (UMAX * JU * 4) > 1 ? 64 / (UMAX * JU * 4) : 1;
  for (int c0 = clo; c0 <= chi; c0 += CB) {
    float p[CB][UMAX][JU][4];
#pragma unroll
    for (int b = 0; b < CB; ++b) {
      const int cc = c0 + b;
      if (cc > chi) break;
      const int tcc = (int)(((long long)cc * I / G) / KT);
      const float* src = wsp + (size_t)(2 * cc + (tl == tcc ? 0 : 1)) * (ACCN * NT) +
                         (size_t)ulo * JU * 4 * NT + tid;
#pragma unroll
      for (int uu = 0; uu < UMAX; ++uu)
        if (ulo + uu < uhi)
#pragma unroll
          for (int jj = 0; jj < JU; ++jj)
#pragma unroll
            for (int q = 0; q < 4; ++q)
              p[b][uu][jj][q] = __ldcg(src + (uu * JU * 4 + jj * 4 + q) * NT);
    }
#pragma unroll
    for (int b = 0; b < CB; ++b) {
      if (c0 + b > chi) break;
#pragma unroll
      for (int uu = 0; uu < UMAX; ++uu)
        if (ulo + uu < uhi)
#pragma unroll
          for (int jj = 0; jj < JU; ++jj)
#pragma unroll
            for (int q = 0; q < 4; ++q) v[uu][jj][q] += p[b][uu][jj][q];
    }
  }
#pragma unroll
  for (int uu = 0; uu < UMAX; ++uu) {
    const int u = ulo + uu;
    if (u >= uhi) break;
    const int i = u / (NJ / JU), j0 = (u % (NJ / JU)) * JU, n0 = nb * BN + wr + i * 16 + g;
#pragma unroll
    for (int jj = 0; jj < JU; ++jj) {
      const int m = m0 + wt + (j0 + jj) * 8 + 2 * tq;
      if (m < M) {
        out[(size_t)m * N + n0] = __float2bfloat16(v[uu][jj][0] * f);
        out[(size_t)m * N + n0 + 8] = __float2bfloat16(v[uu][jj][2] * f);
      }
      if (m + 1 < M) {
        out[(size_t)(m + 1) * N + n0] = __float2bfloat16(v[uu][jj][1] * f);
        out[(size_t)(m + 1) * N + n0 + 8] = __float2bfloat16(v[uu][jj][3] * f);
      }
    }
  }
}
// a narrow tile: one warp row (WM 1) and at most 8 tokens past m0, so only token block j = 0 has
// outputs; its CTAs store just that block's partials
template <class C>
__device__ __forceinline__ bool narrow(int m0, int M) {
  return C::WM == 1 && M - m0 <= 8;
}
// reduce_units for a narrow tile: the j = 0 partials of all MI units summed in one pass over the
// CTAs clo..chi, in CTA order as there
template <class C>
__device__ __forceinline__ void reduce_narrow(const float* __restrict__ wsp,
                                              __nv_bfloat16* __restrict__ out, float f, int clo,
                                              int chi, int tl, long long I, int G, int KT, int nb,
                                              int m0, int M, int N, int wr, int lane, int tid) {
  constexpr int MI = C::MI, NJ = C::NJ, ACCN = C::ACCN;
  constexpr int CB = 64 / (MI * 4) > 1 ? 64 / (MI * 4) : 1;
  const int g = lane >> 2, tq = lane & 3;
  float v[MI][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int q = 0; q < 4; ++q) v[i][q] = 0.f;
  for (int c0 = clo; c0 <= chi; c0 += CB) {
    float p[CB][MI][4];
#pragma unroll
    for (int b = 0; b < CB; ++b) {
      const int cc = c0 + b;
      if (cc > chi) break;
      const int tcc = (int)(((long long)cc * I / G) / KT);
      const float* src = wsp + (size_t)(2 * cc + (tl == tcc ? 0 : 1)) * (ACCN * NT) + tid;
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) p[b][i][q] = __ldcg(src + (i * NJ * 4 + q) * NT);
    }
#pragma unroll
    for (int b = 0; b < CB; ++b) {
      if (c0 + b > chi) break;
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) v[i][q] += p[b][i][q];
    }
  }
  const int m = m0 + 2 * tq;
#pragma unroll
  for (int i = 0; i < MI; ++i) {
    const int n0 = nb * BN + wr + i * 16 + g;
    if (m < M) {
      out[(size_t)m * N + n0] = __float2bfloat16(v[i][0] * f);
      out[(size_t)m * N + n0 + 8] = __float2bfloat16(v[i][2] * f);
    }
    if (m + 1 < M) {
      out[(size_t)(m + 1) * N + n0] = __float2bfloat16(v[i][1] * f);
      out[(size_t)(m + 1) * N + n0 + 8] = __float2bfloat16(v[i][3] * f);
    }
  }
}

template <class C>
__global__ void __launch_bounds__(NT, C::MINB)
    kernel(const uint4* __restrict__ Wt, const uint32_t* __restrict__ WS,
           const uint4* __restrict__ X4, const uint32_t* __restrict__ XS4,
           const float* __restrict__ alpha, __nv_bfloat16* __restrict__ out,
           float* __restrict__ wsp, int* __restrict__ cnt, int M, int N, int K, int Tdp, int T,
           int GM) {
  constexpr int MI = C::MI, NJ = C::NJ, BM = C::BM, ACCN = C::ACCN, JU = C::JU, UN = C::UN,
                UMAX = C::UMAX;
  extern __shared__ __align__(128) uint8_t smem[];
  const int G = gridDim.x, c = blockIdx.x, NB = N / BN, KT = K / BK, MB = (M + BM - 1) / BM;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wn = warp % C::WN, wm = warp / C::WN, wr = wn * MI * 16, wt = wm * NJ * 8;
  const int arow = (lane & 7) + ((lane >> 3) & 1) * 8, ach = lane >> 4;
  const int brow = (lane & 7) + (lane >> 4) * 8, bch = (lane >> 3) & 1;
  const uint32_t s0 = smem_u32(smem);
  float acc[MI][NJ][4];
  for (int t = c; t < Tdp; t += G) {
    int nb, m0;
    tile(t, NB, MB, GM, BM, nb, m0);
    run<C>(acc, s0, Wt, WS, X4, XS4, nb, m0, KT, 0, KT, M, K, wn, wm, arow, ach, brow, bch, lane);
    store<C>(acc, out, out_scale<C>(alpha), nb * BN, m0, wr, wt, lane, M, N);
  }
  const long long I = (long long)(T - Tdp) * KT;
  if (I <= 0) return;
  const long long b0 = (long long)c * I / G, e0 = (long long)(c + 1) * I / G;
  __shared__ int s_last;
  // split tiles this CTA arrived at last (at most two: its first and its last K range), summed
  // after the loop
  int pend0 = -1, pend1 = -1;
  const int tl0 = (int)(b0 / KT);
  for (long long b = b0; b < e0;) {
    const int tl = (int)(b / KT), kb = (int)(b - (long long)tl * KT);
    const int ke = (int)min((long long)KT, e0 - (long long)tl * KT);
    const int t = Tdp + tl;
    int nb, m0;
    tile(t, NB, MB, GM, BM, nb, m0);
    run<C>(acc, s0, Wt, WS, X4, XS4, nb, m0, KT, kb, ke, M, K, wn, wm, arow, ach, brow, bch, lane);
    if (kb == 0 && ke == KT) {
      store<C>(acc, out, out_scale<C>(alpha), nb * BN, m0, wr, wt, lane, M, N);
    } else {
      float* my = wsp + (size_t)(2 * c + (tl == tl0 ? 0 : 1)) * (ACCN * NT);
      const bool nar = narrow<C>(m0, M);
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
          if (j == 0 || !nar)
#pragma unroll
            for (int q = 0; q < 4; ++q)
              __stcg(my + ((i * NJ + j) * 4 + q) * NT + tid, acc[i][j][q]);
      __syncthreads();
      // the tile's CTAs clo..chi each hold one K range; the last to arrive sums them all, so no
      // CTA waits on another (no co-residency assumption). The arrival is an acq_rel RMW: it
      // releases this CTA's partials (stored before the barrier) and, for the last CTA, acquires
      // the others' (read after the next barrier).
      const int n =
          sk_owner((long long)tl * KT + KT - 1, I, G) - sk_owner((long long)tl * KT, I, G);
      // The last arrival also returns the count to zero (an atomic store, after which no CTA of
      // this launch touches it), so a caller-owned counter is ready for the next launch ordered
      // after this one.
      if (tid == 0) {
        int prev;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(cnt + tl)
                     : "memory");
        s_last = prev == n;
        if (prev == n)
          asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(cnt + tl) : "memory");
      }
      __syncthreads();
      if (s_last) {
        if (pend0 < 0)
          pend0 = tl;
        else
          pend1 = tl;
      }
    }
    b = (long long)tl * KT + ke;
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int tl = p ? pend1 : pend0, t = Tdp + tl;
    if (tl < 0) continue;
    const int clo = sk_owner((long long)tl * KT, I, G),
              chi = sk_owner((long long)tl * KT + KT - 1, I, G);
    int nb, m0;
    tile(t, NB, MB, GM, BM, nb, m0);
    const float f = out_scale<C>(alpha);
    if (narrow<C>(m0, M)) {
      reduce_narrow<C>(wsp, out, f, clo, chi, tl, I, G, KT, nb, m0, M, N, wr, lane, tid);
      continue;
    }
#pragma unroll
    for (int u0 = 0; u0 < UN; u0 += UMAX)
      reduce_units<C>(wsp, out, f, u0, min(u0 + UMAX, UN), clo, chi, tl, I, G, KT, nb, m0, M, N, wr,
                      wt, lane, tid);
  }
}
using C16 = Cfg<2, 2, 4, pd2(16) ? 3 : 4>;  // 128 x 16
using C32 = Cfg<2, 4, 4, pd2(32) ? 2 : 3>;  // 128 x 32
using C64 = Cfg<4, 4, 2, 3>;                // 128 x 64 (2x2 warps, 64 x 32)
using C128 = Cfg<4, 8, 2, 2>;               // 128 x 128 (large-M tile, = tgf_v1)

int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

bool aligned(const TensorView& t, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) & (a - 1)) == 0;
}

template <class C>
void launch(TensorView a, TensorView a_sf, TensorView w, TensorView w_sf, TensorView alpha,
            TensorView out, int64_t M, int64_t N, int64_t K,
            const tvm::ffi::Optional<TensorView>& workspace,
            const tvm::ffi::Optional<TensorView>& counters) {
  // per-device launch attributes, set up once per device and tile; a failed setup throws and
  // leaves the slot to the next call
  constexpr int kMaxDev = 64;
  struct Attr {
    int nsm, l2b, occ;
  };
  static std::once_flag s_once[kMaxDev];
  static Attr s_attr[kMaxDev];
  const DLDevice dev = a.device();
  TVM_FFI_ICHECK(dev.device_id >= 0 && dev.device_id < kMaxDev) << "device id out of range";
  ffi::CUDADeviceGuard device_guard(dev.device_id);
  const int d = dev.device_id;
  std::call_once(s_once[d], [d] {
    Attr r;
    cudaError_t e = cudaDeviceGetAttribute(&r.nsm, cudaDevAttrMultiProcessorCount, d);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&r.l2b, cudaDevAttrL2CacheSize, d);
    if (e == cudaSuccess)
      e = cudaFuncSetAttribute(kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (e == cudaSuccess)
      e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r.occ, kernel<C>, NT, C::SMEM);
    TVM_FFI_ICHECK(e == cudaSuccess) << "mm_fp4 SM89 setup: " << cudaGetErrorString(e);
    TVM_FFI_ICHECK(r.occ >= 1) << "mm_fp4 SM89: the kernel does not fit on an SM";
    s_attr[d] = r;
  });
  const int nsm = s_attr[d].nsm, l2b = s_attr[d].l2b, occ = s_attr[d].occ;
  const int T = static_cast<int>((N / BN) * cdiv(M, C::BM));
  // one token tile (M <= BM) with R/2 < T < R (R = resident CTAs): one CTA per output tile, no K
  // split, which avoids the split's partial stores, arrivals and reduce. Otherwise, with fewer
  // tiles than resident CTAs every tile is split over K; at most one CTA per K step, so no CTA is
  // left without a K range of its own
  const int G = M <= C::BM && T < nsm * occ && nsm * occ - T < T ? T
                : T < nsm * occ ? static_cast<int>(std::min<int64_t>(nsm * occ, T * (K / BK)))
                                : nsm * occ;
  // token-group raster: as many activation tiles (NVFP4 codes and scales, or BF16 under Q) as a
  // quarter of L2 holds, 1 to 16
  const int64_t arow = static_cast<int64_t>(C::BM) * (C::Q ? K * 2 : K / 2 + K / 16);
  const int gm = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(16, l2b / 4 / arow)));
  const int full = T / G;
  const int Tdp = (T % G == 0) ? T : (full >= 1 ? (full - 1) * G : 0);
  // the split tiles' arrival counts, one per split tile (fewer than 2 G): `counters` when given
  // (contiguous int32 of a's device, zero on entry, left zero by the kernel; the caller's
  // contract), else zeroed in the scratch every call
  const int64_t nsplit = T - Tdp;
  int* cnt = nullptr;
  if (counters.has_value()) {
    const TensorView c = counters.value();
    TVM_FFI_ICHECK(c.device().device_type == dev.device_type &&
                   c.device().device_id == dev.device_id && c.IsContiguous() &&
                   c.dtype().code == kDLInt && c.dtype().bits == 32 && c.dtype().lanes == 1 &&
                   aligned(c, 4) && c.numel() >= nsplit)
        << "counters: contiguous int32 on a's device, at least " << nsplit << " elements";
    cnt = static_cast<int*>(c.data_ptr());
  }
  // per-call scratch (stream-K partial sums, and the counts without `counters`), ordered on the
  // current stream: `workspace` when it is a contiguous byte buffer of a's device, 16 B aligned
  // and large enough, outside a capture (mm_fp4's workspace contract: it belongs to the current
  // stream, no other stream or graph uses it while the call runs, it does not overlap the
  // operands); else the allocator's.
  const int64_t ws_bytes = int64_t{2} * G * C::ACCN * NT * 4;
  const int64_t cnt_bytes = cnt ? 0 : nsplit * 4;
  const int64_t need = ws_bytes + cnt_bytes;
  const cudaStream_t st = get_stream(dev);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  const cudaError_t query = cudaStreamIsCapturing(st, &capture);
  TVM_FFI_ICHECK(query == cudaSuccess)
      << "mm_fp4 SM89: cudaStreamIsCapturing failed: " << cudaGetErrorString(query);
  uint8_t* base = nullptr;
  ffi::Tensor own;
  if (workspace.has_value()) {
    const TensorView ws = workspace.value();
    if (capture == cudaStreamCaptureStatusNone && ws.device().device_type == dev.device_type &&
        ws.device().device_id == dev.device_id && ws.dtype().bits * ws.dtype().lanes == 8 &&
        ws.IsContiguous() && aligned(ws, 16) && ws.numel() >= need)
      base = static_cast<uint8_t*>(ws.data_ptr());
  }
  if (base == nullptr) {
    own = alloc_tensor({need}, dl_uint8, dev);
    base = static_cast<uint8_t*>(own.data_ptr());
  }
  cudaError_t err = cudaSuccess;
  if (cnt == nullptr && cnt_bytes > 0) {
    cnt = reinterpret_cast<int*>(base + ws_bytes);
    err = cudaMemsetAsync(cnt, 0, cnt_bytes, st);
    TVM_FFI_ICHECK(err == cudaSuccess) << "mm_fp4 SM89: " << cudaGetErrorString(err);
  }
  kernel<C><<<G, NT, C::SMEM, st>>>(
      static_cast<const uint4*>(w.data_ptr()), static_cast<const uint32_t*>(w_sf.data_ptr()),
      static_cast<const uint4*>(a.data_ptr()), static_cast<const uint32_t*>(a_sf.data_ptr()),
      static_cast<const float*>(alpha.data_ptr()), static_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<float*>(base), cnt, static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(K), Tdp, T, gm);
  err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "mm_fp4 SM89: " << cudaGetErrorString(err);
}

// out [M, N] BF16 = (a @ W^T) x alpha. a [M, K / 2] NVFP4 (bytes) and a_sf its 128x4-swizzled
// UE4M3 scales (rows padded to 128); w and w_sf the prepared weight; alpha one FP32 value.
// tile: the CTA's token tile, 16, 32, 64 or 128. counters: optional int32 arrival counts the
// caller keeps for one execution context (zero before the first call, left zero by each call,
// not shared with another stream or graph instance and not overlapping the operands or the
// workspace), which spares the per-call zeroing; sm89_mm_fp4_counters sizes them.
void mm_fp4(TensorView a, TensorView a_sf, TensorView w, TensorView w_sf, TensorView alpha,
            TensorView out, int64_t tile, tvm::ffi::Optional<TensorView> workspace,
            tvm::ffi::Optional<TensorView> counters) {
  TVM_FFI_ICHECK(a.ndim() == 2 && a.dtype().bits * a.dtype().lanes == 8 && a.IsContiguous() &&
                 aligned(a, 16))
      << "a: contiguous [M, K / 2] bytes, 16 B aligned";
  TVM_FFI_ICHECK(out.ndim() == 2 && out.IsContiguous() && aligned(out, 16))
      << "out: contiguous [M, N], 16 B aligned";
  const int64_t M = a.size(0), K = a.size(1) * 2, N = out.size(1);
  TVM_FFI_ICHECK(out.size(0) == M) << "out: [M, N]";
  TVM_FFI_ICHECK(N > 0 && K > 0 && N % BN == 0 && K % BK == 0)
      << "positive N % 128 == 0 and K % 64 == 0";
  CHECK_INPUT_AND_TYPE(out, dl_bfloat16);
  TVM_FFI_ICHECK(w.IsContiguous() &&
                 w.numel() * (w.dtype().bits * w.dtype().lanes) / 8 == N * K / 2 && aligned(w, 16))
      << "w: the prepared [N / 128, K / 64, 128, 32 B] weight";
  TVM_FFI_ICHECK(w_sf.IsContiguous() &&
                 w_sf.numel() * (w_sf.dtype().bits * w_sf.dtype().lanes) / 8 == N * K / 16 &&
                 aligned(w_sf, 4))
      << "w_sf: the prepared [N / 128, K / 64, 128, 4] scales";
  TVM_FFI_ICHECK(a_sf.IsContiguous() && a_sf.dtype().bits * a_sf.dtype().lanes == 8 &&
                 a_sf.numel() >= cdiv(M, 128) * 128 * (K / 16) && aligned(a_sf, 4))
      << "a_sf: a's 128x4-swizzled scales, [pad(M, 128), K / 16]";
  TVM_FFI_ICHECK(alpha.numel() == 1) << "alpha: one value";
  CHECK_INPUT_AND_TYPE(alpha, dl_float32);
  for (const TensorView* t : {&a_sf, &w, &w_sf, &alpha, &out})
    TVM_FFI_ICHECK(t->device().device_type == a.device().device_type &&
                   t->device().device_id == a.device().device_id)
        << "operands on one device";
  if (M == 0) return;
  switch (tile) {
    case 16:
      return launch<C16>(a, a_sf, w, w_sf, alpha, out, M, N, K, workspace, counters);
    case 32:
      return launch<C32>(a, a_sf, w, w_sf, alpha, out, M, N, K, workspace, counters);
    case 64:
      return launch<C64>(a, a_sf, w, w_sf, alpha, out, M, N, K, workspace, counters);
    case 128:
      return launch<C128>(a, a_sf, w, w_sf, alpha, out, M, N, K, workspace, counters);
    default:
      TVM_FFI_ICHECK(false) << "tile: 16, 32, 64 or 128; got " << tile;
  }
}

#ifdef FP4_DENSE_SM89_QUANTIZES_A
using C16Q = Cfg<2, 2, 4, 4, true>;  // C16 on a BF16 activation

// out [M, N] BF16 = mm_fp4(fp4_quantize(a, a_global_scale) under Fp4QuantConfig, ...): a
// [M, K] BF16, quantized in the GEMM's prologue (16-token tile); a_global_scale one FP32 value
// (fp4_quantize's global_scale, not inversed); w, w_sf, alpha, workspace, counters as
// mm_fp4.
// out must not overlap a (other CTAs still read a while one writes its tile); default fast-math
// quantization only. The Python wrapper checks both.
void mm_fp4_quantize_a(TensorView a, TensorView a_global_scale, TensorView w, TensorView w_sf,
                       TensorView alpha, TensorView out, tvm::ffi::Optional<TensorView> workspace,
                       tvm::ffi::Optional<TensorView> counters) {
  CHECK_INPUT_AND_TYPE(a, dl_bfloat16);
  TVM_FFI_ICHECK(a.ndim() == 2 && aligned(a, 16)) << "a: contiguous [M, K] BF16, 16 B aligned";
  TVM_FFI_ICHECK(out.ndim() == 2 && out.IsContiguous() && aligned(out, 16))
      << "out: contiguous [M, N], 16 B aligned";
  const int64_t M = a.size(0), K = a.size(1), N = out.size(1);
  TVM_FFI_ICHECK(out.size(0) == M) << "out: [M, N]";
  TVM_FFI_ICHECK(N > 0 && K > 0 && N % BN == 0 && K % BK == 0)
      << "positive N % 128 == 0 and K % 64 == 0";
  CHECK_INPUT_AND_TYPE(out, dl_bfloat16);
  TVM_FFI_ICHECK(w.IsContiguous() &&
                 w.numel() * (w.dtype().bits * w.dtype().lanes) / 8 == N * K / 2 && aligned(w, 16))
      << "w: the prepared [N / 128, K / 64, 128, 32 B] weight";
  TVM_FFI_ICHECK(w_sf.IsContiguous() &&
                 w_sf.numel() * (w_sf.dtype().bits * w_sf.dtype().lanes) / 8 == N * K / 16 &&
                 aligned(w_sf, 4))
      << "w_sf: the prepared [N / 128, K / 64, 128, 4] scales";
  TVM_FFI_ICHECK(a_global_scale.numel() == 1) << "a_global_scale: one value";
  CHECK_INPUT_AND_TYPE(a_global_scale, dl_float32);
  TVM_FFI_ICHECK(alpha.numel() == 1) << "alpha: one value";
  CHECK_INPUT_AND_TYPE(alpha, dl_float32);
  for (const TensorView* t : {&a_global_scale, &w, &w_sf, &alpha, &out})
    TVM_FFI_ICHECK(t->device().device_type == a.device().device_type &&
                   t->device().device_id == a.device().device_id)
        << "operands on one device";
  if (M == 0) return;
  launch<C16Q>(a, a_global_scale, w, w_sf, alpha, out, M, N, K, workspace, counters);
}
#endif
}  // namespace flashinfer::fp4_dense_sm89

TVM_FFI_DLL_EXPORT_TYPED_FUNC(mm_fp4, flashinfer::fp4_dense_sm89::mm_fp4);
#ifdef FP4_DENSE_SM89_QUANTIZES_A
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mm_fp4_quantize_a, flashinfer::fp4_dense_sm89::mm_fp4_quantize_a);
#endif
