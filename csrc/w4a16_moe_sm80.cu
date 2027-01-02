/*
 * Copyright (c) 2025 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Weight-only NVFP4 MoE for SM8x with BF16 activations. NVFP4 weights are repacked once
// (flashinfer.fused_moe.prepare_sm80_nvfp4_weights): per expert, 128 columns x 128 k as E2M1 codes
// in MMA fragment order (kWBytes), then block scales (kSBytes: the E4M3 magnitude as a 5-bit
// exponent and 3-bit mantissa, the sign moves into the codes); a K tail of at most 64 k takes
// kTailRec. Products carry e2m1 x scale x 2^-7; the per-expert global scale x 2^7 scales the fp32
// accumulator.
// A forward is prep (routing -> blocks of R rows), GEMM1 (+ activation), GEMM2, finalize. prep
// places entry f = token * top_k + slot at its rank among its expert's entries, so placement and
// every fp32 sum order repeat bit for bit.
// R 8, 16, 32: 8 warps of 16 columns; R 64: 4 warps of 32 columns, swizzled activation rows,
// multi-CTA prep; R 96, kW64s, kG2W64x, kG2W64v: two weight tiles per CTA; kX96, kQ12: R 96 at 2
// stages. One CTA per output tile. sm_86/87/89 run sm_80 code; all configs but R 96 at 3 stages fit
// their 99 KB shared memory.
// W4A4: prep also restores the E2M1 x E4M3 input to BF16; GEMM1 with FQ quantizes its activation to
// NVFP4 (as CUTLASS SM80's doActivation) and writes code x scale in BF16. Both exact; the global
// scales go to the GEMM alphas.
// W4A16_SM80_F16 runs all of it in FP16: codes e2m1 x 2^-14, U5 scales s x 2^7 (same 2^-7
// products), exact for U5 f >= 6 (every NVFP4 scale; MXFP4 blocks within 24 binades of their
// expert's largest); smaller MXFP4 blocks round to FP16 subnormals, BF16 keeps all 30 binades.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "cute/arch/mma_sm80.hpp"
#include "cutlass/fast_math.h"
#include "flashinfer/cp_async.cuh"
#include "flashinfer/math.cuh"
#include "flashinfer/vec_dtypes.cuh"
#include "tensorrt_llm/kernels/quantization_utils.cuh"
#include "tvm_ffi_utils.h"

namespace flashinfer::w4a16_moe_sm80 {

constexpr int kTileN = 128, kTileK = 128;
constexpr int kSliceTailDen = 48;   // gemm_fp4_sk_on: slices may add 1/48 CTA slots of one launch
constexpr int kSliceMinTiles = 16;  // gemm_fp4_sk_on: row tiles from which the N slices apply
// partial sums a tile keeps in the grouped split (gemm_ow SK 2, 3): a CTA covers under 2 tiles'
// share
constexpr int kSkSlots = 3;
constexpr int kWBytes = kTileN * kTileK / 2;   // 8192
constexpr int kSBytes = kTileN * kTileK / 16;  // 1024
constexpr int kRec = kWBytes + kSBytes;        // 9216
constexpr int kHalfW = kWBytes / 2;            // 4096: k 0..63 of a tile, all warps
constexpr int kTailRec = kHalfW + kSBytes;     // 5120: a K tail of at most 64
constexpr int kActPitch = 272;                 // 256 B row + 16 B against ldmatrix conflicts
constexpr int kF8WBytes = kTileN * kTileK;     // 16384: a k-step's FP8 weights (F8)
// Smallest per-block shared memory limit of SM8x (sm_86, sm_89).
constexpr int kSmemLimit = 99 * 1024;
// The R < 64 prep zeroes kFinCnt counters (column chunks, H <= 2048) of the GEMM2's top-k sum.
constexpr int kFinCnt = 16;

template <int R, int NC = 1>
struct Cfg {
  static constexpr int kABytes = R * kActPitch;
  static constexpr int kStageBytes = NC * kRec + kABytes;
};
// A stage's bytes. F8: the 128 weight rows (128 B each), then the activation (MX: then the weights'
// E8M0 atom and R activation words; GW: the weights' scale, at 16 B the R activation scales).
template <int R, int NC, int F8, bool MX, bool GW>
constexpr int stage_bytes() {
  return F8 ? kF8WBytes + R * 256 + (MX || GW ? ((MX ? 512 : 16) + R * 4 + 127) / 128 * 128 : 0)
            : Cfg<R, NC>::kStageBytes;
}

__device__ __forceinline__ void cp16z(uint32_t s, const void* g, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(g),
               "r"(valid ? 16 : 0));
}
// As cp16z, also asking L2 to fetch the whole 128B line (the next stage reads its other half).
__device__ __forceinline__ void cp16z_l2(uint32_t s, const void* g, bool valid) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" ::"r"(s), "l"(g),
               "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp4(uint32_t s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s), "l"(g));
}
// Volatile shared loads: ptxas does not merge them into wider loads.
__device__ __forceinline__ void lds32v(uint32_t* d, uint32_t a) {
  asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(d[0]) : "r"(a));
}
// gt / d for d = 1 + __expf(-gt), bit-identical to the IEEE division (checked over all 2^32 fp32 gt
// on sm_80): its MUFU.RCP + 4 FFMA fast path, the cases its FCHK sends to the slow path as selects,
// no branch.
__device__ __forceinline__ float div_fast(float n, float d) {
  float r = flashinfer::math::ptx_rcp(d);
  const float t = fmaf(-d, r, 1.f);
  r = fmaf(r, t, r);
  const float q0 = fmaf(n, r, 0.f);
  const float e = fmaf(-d, q0, n);
  return fmaf(r, e, q0);
}
__device__ __forceinline__ float silu_div(float n, float d) {
  const float inf = __int_as_float(0x7f800000);
  const float s = d >= 0x1p126f ? 0x1p-24f : 1.f;
  float q = div_fast(n, d * s) * s;
  q = d == inf ? n * 0.f : q;
  q = (n == 0.f || n == inf) ? n : q;
  return q;
}
// W4A16_SM80_F16: FP16 where the others run BF16 (activations, MMA, restored and intermediate rows,
// outputs); bias, LoRA delta, routing weights and activation output keep their types. XT: that
// type, XT2 two of it.
#ifdef W4A16_SM80_F16
constexpr bool kF16 = true;
#define W4A16_SM80_FMA_X2 "fma.rn.f16x2"
#define W4A16_SM80_X(bf16, f16) f16
#ifdef W4A16_SM80_F16_ACC
// W4A16_SM80_F16_ACC (with W4A16_SM80_F16): the dense OW NVFP4 GEMM sums each k128 in FP16 (HMMA at
// its FP16-accumulate rate) and adds it to the FP32 sums; weights c s 2^-14 are exact and a k128
// stays under 65504 (6 x 448 x 2^-14 x 2688). Price: products and partial sums near or under the
// FP16 subnormal range (2^-24) are lost (measured +0.5 codes under equal block scales of 2^-6 or
// less).
constexpr bool kF16Acc = true;
#else
constexpr bool kF16Acc = false;
#endif
#else
constexpr bool kF16 = false;
constexpr bool kF16Acc = false;
#define W4A16_SM80_FMA_X2 "fma.rn.bf16x2"
#define W4A16_SM80_X(bf16, f16) bf16
#endif
// W4A16_SM80_WIDE_SCALE (a BF16 module): a U5 scale byte is the BF16 exponent u of the block scale
// 2^(u - 127), u in [128, 254] (127 binades; the 5-bit f of the narrow encoding spans 30), and each
// expert's weights end in kWidePad bytes, so the weights' per-expert size tells the encodings
// apart.
#ifdef W4A16_SM80_WIDE_SCALE
static_assert(!kF16, "W4A16_SM80_WIDE_SCALE is a BF16 module's: FP16 has 5 exponent bits");
constexpr bool kWide = true;
constexpr int kWidePad = 128;  // keeps each expert's weights on 128 B lines
#else
constexpr bool kWide = false;
constexpr int kWidePad = 0;
#endif
using XT = W4A16_SM80_X(__nv_bfloat16, __half);
using XT2 = W4A16_SM80_X(__nv_bfloat162, __half2);
constexpr DLDataType kXdl = kF16 ? dl_float16 : dl_bfloat16;
__device__ __forceinline__ XT to_x(float v) {
  return W4A16_SM80_X(__float2bfloat16_rn, __float2half_rn)(v);
}
__device__ __forceinline__ XT2 to_x2(float lo, float hi) {
  return W4A16_SM80_X(__floats2bfloat162_rn, __floats2half2_rn)(lo, hi);
}
__device__ __forceinline__ XT2 to_x2(float v) {
  return W4A16_SM80_X(__float2bfloat162_rn, __float2half2_rn)(v);
}
__device__ __forceinline__ float2 x2_f(XT2 v) {
  return W4A16_SM80_X(__bfloat1622float2, __half22float2)(v);
}
__device__ __forceinline__ float x_round(float v) { return static_cast<float>(to_x(v)); }
// W4A16_SM80_OUT_F16, W4A16_SM80_OUT_F32 (a BF16 module): GEMM2 alone (no finalize, no row scales)
// writes FP16 or FP32, rounded once from FP32. OT: GEMM2's output type.
// W4A16_SM80_IO_BF16 (an FP16-accumulate module): the dense mm_fp4 takes a BF16 a (quantized by the
// dense prep, then restored to FP16) and writes BF16, rounded once from FP32.
#if defined(W4A16_SM80_OUT_F16) || defined(W4A16_SM80_OUT_F32)
static_assert(!kF16, "W4A16_SM80_OUT_F16 and W4A16_SM80_OUT_F32 are a BF16 module's");
constexpr bool kOutOnly = true;
constexpr bool kInBf16 = false;
#elif defined(W4A16_SM80_IO_BF16)
static_assert(kF16Acc, "W4A16_SM80_IO_BF16 is an FP16-accumulate module's");
constexpr bool kOutOnly = true;
constexpr bool kInBf16 = true;
#else
constexpr bool kOutOnly = false;
constexpr bool kInBf16 = false;
#endif
// The dense prep's 16-bit input type.
constexpr DLDataType kAdl = kInBf16 ? dl_bfloat16 : kXdl;
#if defined(W4A16_SM80_IO_BF16)
using OT = __nv_bfloat16;
__device__ __forceinline__ OT to_o(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ __nv_bfloat162 to_o2(float lo, float hi) {
  return __floats2bfloat162_rn(lo, hi);
}
constexpr DLDataType kOdl = dl_bfloat16;
#elif defined(W4A16_SM80_OUT_F16)
using OT = __half;
__device__ __forceinline__ OT to_o(float v) { return __float2half_rn(v); }
__device__ __forceinline__ __half2 to_o2(float lo, float hi) { return __floats2half2_rn(lo, hi); }
constexpr DLDataType kOdl = dl_float16;
#elif defined(W4A16_SM80_OUT_F32)
using OT = float;
__device__ __forceinline__ OT to_o(float v) { return v; }
__device__ __forceinline__ XT2 to_o2(float lo, float hi) { return to_x2(lo, hi); }  // 2 B OT only
constexpr DLDataType kOdl = dl_float32;
#else
using OT = XT;
__device__ __forceinline__ OT to_o(float v) { return to_x(v); }
__device__ __forceinline__ XT2 to_o2(float lo, float hi) { return to_x2(lo, hi); }
constexpr DLDataType kOdl = kXdl;
#endif

__device__ __forceinline__ void lds64v(uint32_t* d, uint32_t a) {
  asm volatile("ld.volatile.shared.v2.u32 {%0, %1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ void lds128(uint32_t* d, uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* d, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* d, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(a));
}
__device__ __forceinline__ void mma_x(float* d, uint32_t const* a, uint32_t const* b) {
  using Mma = std::conditional_t<kF16, cute::SM80_16x8x16_F32F16F16F32_TN,
                                 cute::SM80_16x8x16_F32BF16BF16F32_TN>;
  Mma::fma(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1], d[0], d[1], d[2], d[3]);
}
// FP16 m16n8k16 with FP16 sums: d[0] the f16x2 of rows g (float d[0], d[1]), d[1] rows g + 8
__device__ __forceinline__ void mma_h(uint32_t* d, uint32_t const* a, uint32_t const* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, "
      "{%0, %1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// a x {lo(s2), lo(s2)} and a x {hi(s2), hi(s2)}, exact (FP16: for U5 f >= 6); the broadcast
// is built inside the asm so ptxas can fold it into HFMA2's operand swizzle.
__device__ __forceinline__ uint32_t mul_lo(uint32_t a, uint32_t s2) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, "
      "l};\n" W4A16_SM80_FMA_X2 " %0, %1, b, %3;\n}\n"
      : "=r"(r)
      : "r"(a), "r"(s2), "r"(0x80008000u));
  return r;
}
__device__ __forceinline__ uint32_t mul_hi(uint32_t a, uint32_t s2) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, "
      "h};\n" W4A16_SM80_FMA_X2 " %0, %1, b, %3;\n}\n"
      : "=r"(r)
      : "r"(a), "r"(s2), "r"(0x80008000u));
  return r;
}

// 3+1 layout -> four bf16x2 registers of e2m1 x 2^-126 (kF16: f16x2, e2m1 x 2^-14: m0, e0, e1 to
// bits 9 to 11, the sign to 15).
template <bool SHF = false>
__device__ __forceinline__ void cvt31(uint32_t w, uint32_t* d) {
  if constexpr (kF16) {
    constexpr uint32_t M = 0x0E000E00u, S = 0x80008000u;
    d[0] = ((w << 9) & M) | ((w << 6) & S);
    d[1] = ((w << 6) & M) | ((w << 3) & S);
    d[2] = ((w << 3) & M) | (w & S);
    d[3] = (w & 0x0C000C00u) | ((w >> 4) & 0x02000200u) | ((w << 1) & S);
    return;
  }
  d[0] = (w << 6) & 0x81C081C0u;
  d[1] = (w << 3) & 0x81C081C0u;
  d[2] = w & 0x81C081C0u;
  // m has bits only in {10, 11, 13, 26, 27, 29} and 0x22000000 = 2^29 + 2^25, so __umulhi(m,
  // 0x22000000) = (m >> 3) + (m >> 7), bit-disjoint. SHF: shifts in place of the IMAD.HI.
  const uint32_t m = w & 0x2C002C00u;
  const uint32_t x = SHF ? (m >> 3) | (m >> 7) : __umulhi(m, 0x22000000u);
  d[3] = (x & 0x01C001C0u) | ((w & 0x40004000u) << 1);
}
// Two U5 scale pairs of one word: even j (bytes 0, 2) and odd j (bytes 1, 3),
// as s x 2^119 (kF16: the FP16 bits u << 7, s x 2^7; kWide: the BF16 bits u << 7, s = 2^(u - 127)).
__device__ __forceinline__ uint32_t u5_even(uint32_t q) {
  if constexpr (kF16 || kWide) return (q << 7) & 0x7F807F80u;
  return ((q << 4) & 0x0FF00FF0u) | 0x70007000u;
}
__device__ __forceinline__ uint32_t u5_odd(uint32_t q) {
  if constexpr (kF16 || kWide) return (q >> 1) & 0x7F807F80u;
  return ((q >> 4) & 0x0FF00FF0u) | 0x70007000u;
}
// The MMA A fragment of one 3+1 word w times the scale pair s2.
template <bool SHF = false>
__device__ __forceinline__ void dq4(uint32_t w, uint32_t s2, uint32_t* a) {
  uint32_t d[4];
  cvt31<SHF>(w, d);
  a[0] = mul_lo(d[0], s2);
  a[1] = mul_hi(d[1], s2);
  a[2] = mul_lo(d[2], s2);
  a[3] = mul_hi(d[3], s2);
}
// OW: nibbles 2i and 2i + 1 of w as a bf16x2 of e2m1 x 2^-126 (w4 = w << 4).
template <int I>
__device__ __forceinline__ uint32_t nib2(uint32_t w, uint32_t w4) {
  const uint32_t q = __byte_perm(w4, w, (I << 4) | ((4 + I) << 12));
  return (q & 0x80008000u) | ((q >> 6) & 0x01C001C0u);
}
// OW: nibbles A and A + 4 of w (A 0, 1; nibbles 2, 6 and 3, 7 from w >> 8) as nib2's bf16x2: a
// multiply by 2^(6 - 4 A) + 2^(12 - 4 A) puts the magnitude at bits 6..8 and the sign at 15 of each
// half, the rest masked off (in place of nib2's byte permute and shift).
template <int A>
__device__ __forceinline__ uint32_t nib_pair(uint32_t w) {
  static_assert(A == 0 || A == 1, "nib_pair: nibbles 0, 4 or 1, 5");
  if constexpr (kF16) {  // f16x2 of e2m1 x 2^-14: magnitude bits to 9..11, the sign to 15
    return ((w << (9 - 4 * A)) & 0x0E000E00u) | ((w << (12 - 4 * A)) & 0x80008000u);
  }
  constexpr uint32_t SM = 0x000F000Fu << (4 * A), k = 0x1040u >> (4 * A);
  return ((w & SM) * k) & 0x81C081C0u;
}
// OW MX: acc + RN(d 2^(ea + eb - BIAS)) for the E8M0 bytes ea, eb (255: NaN) in two power-of-two
// steps, the first exact, so a subnormal or overflowing product is rounded once. MXFP4: <247, -109,
// 117> (sh: GemmParamsMx's); MXFP8 (F8): E4M3 weights <246, -100, 112>, E5M2 <254, -94, 90>.
template <int BIAS, int LO, int HI>
__device__ __forceinline__ float mx_slow(float acc, float d, uint32_t ea, uint32_t eb, int sh = 0) {
  const int e = static_cast<int>(ea + eb) + sh - BIAS;
  const int e1 = min(max(e, LO), HI), e2 = min(max(e - e1, -149), 127);
  const float s1 = __uint_as_float((e1 + 127) << 23);
  const float s2 = __uint_as_float(e2 >= -126 ? (e2 + 127) << 23 : 1u << (e2 + 149));
  const float r = __fmul_rn(__fmul_rn(d, s1), s2);
  return ea == 255 || eb == 255 ? __int_as_float(0x7fffffff) : __fadd_rn(acc, r);
}
// OW: the E4M3 bytes sel picks from {b, a} (prmt, its bytes 1 and 3 the sign of bytes 0 and 2,
// replicated) as a bf16x2 of s x 2^119, as the packed weights' scale pairs; E4M3 NaN stays NaN (one
// exponent step up).
__device__ __forceinline__ uint32_t e4m3x2(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t y, r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(sel));
  if constexpr (kF16) {
    // kF16: f16x2 of s x 2^7 (the FP16 bits of s x 2^-8, exact, then times 2^15; kF16Acc: s x 2^0,
    // times 2^8); E4M3 NaN is not kept (a finite 1.875 x 2^7)
    const uint32_t x = (y << 7) & 0x3F803F80u;
    constexpr uint32_t kUp = kF16Acc ? 0x5C005C00u : 0x78007800u;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(kUp), "r"(0x80008000u));
    return r;
  }
  const uint32_t x = (y << 4) & 0x87F087F0u;  // the sign at 15 (from byte 1), magnitude at 4..10
  // x is s x 2^-120 (E4M3 subnormals too): times 2^120, then 2^119
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(0x7B807B80u), "r"(0x80008000u));
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(r), "r"(0x7B007B00u), "r"(0x80008000u));
  return r + (((x + 0x00100010u) & 0x08000800u) >> 4);
}
// F8 (F8 1, 3: E4M3, 2: E5M2): bit 7 of each byte of v set where the byte is Inf or NaN
template <int F8>
__device__ __forceinline__ uint32_t f8_special(uint32_t v) {
  return ((v & (F8 != 2 ? 0x7F7F7F7Fu : 0x7C7C7C7Cu)) + (F8 != 2 ? 0x01010101u : 0x04040404u)) &
         0x80808080u;
}
// F8: the FP8 bytes 0..3 of v as the bf16x2 pairs lo (bytes 0, 2) and hi (1, 3), each w x 2^-120
// (E4M3) or w x 2^-112 (E5M2), exact; SPEC: an Inf or NaN byte keeps its sign and mantissa under an
// all-ones exponent.
template <int F8, bool SPEC>
__device__ __forceinline__ void f8_bf16x2(uint32_t v, uint32_t& lo, uint32_t& hi) {
  constexpr int s = F8 == 1 ? 4 : 5;
  constexpr uint32_t m = F8 == 1 ? 0x07F007F0u : 0x0FE00FE0u;
  lo = ((v << s) & m) | ((v << 8) & 0x80008000u);
  hi = ((v >> (8 - s)) & m) | (v & 0x80008000u);
  if constexpr (SPEC) {
    const uint32_t x = f8_special<F8>(v);
    lo |= (x & 0x00800080u) * 0xFFu;
    hi |= ((x >> 8) & 0x00800080u) * 0xFFu;
  }
}
// F8 3 (A16: E4M3 weights against the raw 16-bit activation): f8_bf16x2's pairs as the weights
// themselves, exact in either type (subnormals too): BF16 w 2^-120 times 2^120, FP16 the byte's
// exponent and mantissa at bits 7..13 (w 2^-8) times 2^8; SPEC: a NaN byte stays NaN.
template <int F8, bool SPEC>
__device__ __forceinline__ void f8_w(uint32_t v, uint32_t& lo, uint32_t& hi) {
  if constexpr (F8 != 3) {
    f8_bf16x2<F8, SPEC>(v, lo, hi);
  } else {
    if constexpr (kF16) {
      lo = ((v << 7) & 0x3F803F80u) | ((v << 8) & 0x80008000u);
      hi = ((v >> 1) & 0x3F803F80u) | (v & 0x80008000u);
      if constexpr (SPEC) {
        const uint32_t x = f8_special<3>(v);
        lo |= (x & 0x00800080u) * 0xF8u;
        hi |= ((x >> 8) & 0x00800080u) * 0xF8u;
      }
    } else {
      f8_bf16x2<1, SPEC>(v, lo, hi);
    }
    constexpr uint32_t s = kF16 ? 0x5C005C00u : 0x7B807B80u;
    asm(W4A16_SM80_FMA_X2 " %0, %1, %2, %3;" : "=r"(lo) : "r"(lo), "r"(s), "r"(0x80008000u));
    asm(W4A16_SM80_FMA_X2 " %0, %1, %2, %3;" : "=r"(hi) : "r"(hi), "r"(s), "r"(0x80008000u));
  }
}

// Epilogue extensions, a module each W4A16_SM80_ACT (gen_w4a16_moe_sm80_module): GEMM1's activation
// is W4A16_SM80_ACT, an ActivationType (gated ones on ACT 1, the others on ACT 2), of the sum times
// alpha plus the bias and the LoRA delta (FQ: on the BF16-rounded product, as CUTLASS's
// doActivation), under per-expert parameters; GEMM1's output may take its row's routing weight;
// GEMM2 adds its bias before the top-k sum.
struct GemmExt {
  const float* ap[3];  // the activation's parameters: [E] or [1] (bit i of ap_one), null: as[i];
  float as[3];         // bit i of ap_alpha: times alpha[e] (accumulator units)
  int ap_one, ap_alpha;
  const void* bias;  // [E][Nout] (gated GEMM1: [E][2 Nout], linear then gate) of bias_t: 0 FP32,
  int bias_t;        // 1 BF16, 2 FP16; bias_alpha: times alpha[e] (accumulator units)
  bool bias_alpha;
  const __nv_bfloat16* lora;  // gated GEMM1: [tokens x top_k][2 Nout], linear then gate
  const void* rw;             // GEMM1: [tokens x top_k] routing weights, XT if rw16
  bool rw16;
  __nv_bfloat16* act_out;  // GEMM1: [tokens x top_k][Nout] the activation (before rw), or null
  const float* up;         // gated GEMM1: [E] the linear half's own alpha, or null (alpha's)
};
#ifdef W4A16_SM80_ACT
constexpr int kAct = W4A16_SM80_ACT;
#else
constexpr int kAct = -1;  // silu(gate) x up (ACT 1), relu(x)^2 (ACT 2), no extension
#endif
constexpr bool kExt = kAct >= 0;
// W4A16_SM80_ACT's GEMM1 mode: 1 gated (gate and linear halves), 2 not
constexpr int kExtMode =
    kAct == 3 || kAct == 4 || kAct == 5 || kAct == 7 || kAct == 8 || kAct == 10 || kAct == 13 ? 1
                                                                                              : 2;

struct GemmParams {
  const uint8_t* w;    // packed weights [E][chunks][S]: 9216 B each, the last 5120 B for kr <= 64
  const float* alpha;  // [E] per-expert global dequant scale
  const XT* act;       // GEMM1: hidden [tokens][K]; GEMM2: blocked intermediate [nb][R][K]
  const int* nblocks;  // device scalar
  const int* block_expert;      // [nb]
  const int* block_rows;        // [nb]
  const int* rowmap;            // [nb][R]: token * top_k + slot, or -1
  XT* out;                      // GEMM1: [nb][R][Nout] (blocked); GEMM2: [tokens*top_k][Nout]
  float* ws;                    // PT: GEMM1 token scales [tokens], GEMM2 row scales [nb][R]
  int* cnt;                     // FQ GEMM2: [chunks] arrival counts, zeroed by prep
  int top_k, N, K;              // N: packed columns, a multiple of 128 (gated: 2 x I padded to 64)
  int Nout;                     // output columns (gated: I)
  int id_end;                   // the top-k sum: ids outside [0, id_end) have no row
  cutlass::FastDivmod topk_dm;  // f / top_k (G1 only); appended to preserve layout
#ifdef W4A16_SM80_ACT
  GemmExt x;
#endif
};

// FQ GEMM1: GemmParams and the FC2 global scale num / den (den null or zero: num), each [E] (stride
// 1) or one value. FQ GEMM2 (R 8, decode): sum_out [tokens][Nout] = out's top-k sum with fin_w
// (float or XT) and fin_ids, as finalize.
struct GemmParamsFq : GemmParams {
  const float* fq_num;
  const float* fq_den;
  int fq_num_stride, fq_den_stride;
  const void* fin_w;
  const int* fin_ids;
  XT* sum_out;
  int tokens;
  bool fin16;
};
// OW (the dense mm_fp4): w is the weights [N][K / 2] themselves, sf their 128x4-swizzled E4M3
// scales [pad(N, 128)][4 nka], nka = ceil(K / 64); MXFP4 (MX): E8M0, nka = ceil(K / 128).
struct GemmParamsOw : GemmParams {
  const uint8_t* sf;
  int nka;
  bool alpha_rows;  // alpha [M] per row (the per-token alpha) in place of alpha[0]
};
// MX: GemmParamsOw and asf, the activation's E8M0 scales [pad(M, 128)][4 nka], 128x4 too. asf_off
// (groups, block_expert e the group): row t's scales at row t + asf_off[e], the weights' at e
// [pad(N, 128)][4 nka]; null: one group. sh: the activation restored at 2^(119 - sh) (an E5M2 one
// at 2^112: 7), its exponent added back per k32 group.
struct GemmParamsMx : GemmParamsOw {
  const uint8_t* asf;
  const int* asf_off;
  int sh;
};
// F8 (the dense mm_fp8 / bmm_fp8): w the FP8 weights, byte (b, n, k) at b batch_stride + n
// row_stride + (k / 128) kstep_stride + k % 128, b the block's expert (its batch); act prep's BF16
// activation [rows][kp] (kp = pad(K, 32)); the sum times alpha[0], times bs[0] (bmm's B scale;
// null: 1) first; block_expert indexes no alpha. MX (MXFP8): sf the weights' E8M0 scales (128x4,
// batch b at b sf_bstride), asf the activation's, rows stacked over the batches (128x4, or 8x4 with
// a8x4), alpha[0] 1. GW (groupwise FP8): FP32 scales per k-step, gsa's of activation row t at (t /
// gm) sa_r + k sa_k, gsb's of batch b and weight rows 128 c .. at b sf_bstride + c sb_n + k sb_k,
// alpha[0] 1.
struct GemmParamsF8 : GemmParamsOw {
  long row_stride, kstep_stride, batch_stride;
  const float* bs;
  int kp;
  const uint8_t* asf;
  long sf_bstride;
  bool a8x4;
  const float* gsa;
  const float* gsb;
  long sa_r, sa_k, sb_n, sb_k;
  int gm;
  const XT* bias;  // F8 3: [Nout] (null: none), added to the FP32 result
};
template <bool FQ, bool OW = false, bool MX = false, int F8 = 0>
using GemmParamsT = std::conditional_t<
    FQ, GemmParamsFq,
    std::conditional_t<
        F8 != 0, GemmParamsF8,
        std::conditional_t<OW, std::conditional_t<MX, GemmParamsMx, GemmParamsOw>, GemmParams>>>;

// out[t][8 c, 8 c + 8) = sum_j w[t][j] y[t top_k + j][...], fp32 in slot order over the ids in
// [0, id_end) (the others have no row).
// U > 1 loads the ids, weights and rows of U slots at once (y and w hold every slot, so the unused
// ones stay in range), then sums the valid ones. WT: the routing weights' type, float or BF16.
template <typename WT, int U>
__device__ __forceinline__ void fin_sum(const XT* __restrict__ y, const WT* __restrict__ w,
                                        const int* __restrict__ ids, XT* __restrict__ out, int t,
                                        int c, int top_k, int H, unsigned id_end) {
  const int h8 = H / 8;
  float a[8] = {};
  if constexpr (U == 1) {
    for (int j = 0; j < top_k; ++j) {
      if (static_cast<unsigned>(ids[t * top_k + j]) >= id_end) continue;
      const float wj = static_cast<float>(w[t * top_k + j]);
      const uint4 v =
          __ldg(reinterpret_cast<const uint4*>(y + (static_cast<long>(t) * top_k + j) * H + c * 8));
      const XT2* b2 = reinterpret_cast<const XT2*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = x2_f(b2[i]);
        a[2 * i] += wj * f.x;
        a[2 * i + 1] += wj * f.y;
      }
    }
  } else {
    for (int j0 = 0; j0 < top_k; j0 += U) {
      const long f = static_cast<long>(t) * top_k + j0;
      const uint4* r = reinterpret_cast<const uint4*>(y + f * H + c * 8);
      int e[U];
      float wj[U];
      uint4 v[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        e[u] = j0 + u < top_k ? __ldg(ids + f + u) : -1;
        if (j0 + u < top_k) {
          wj[u] = static_cast<float>(w[f + u]);
          v[u] = __ldg(r + static_cast<long>(u) * h8);
        }
      }
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if (static_cast<unsigned>(e[u]) >= id_end) continue;
        const XT2* b2 = reinterpret_cast<const XT2*>(&v[u]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = x2_f(b2[i]);
          a[2 * i] += wj[u] * f.x;
          a[2 * i + 1] += wj[u] * f.y;
        }
      }
    }
  }
  uint4 o;
  XT2* o2 = reinterpret_cast<XT2*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) o2[i] = to_x2(a[2 * i], a[2 * i + 1]);
  *reinterpret_cast<uint4*>(out + static_cast<long>(t) * H + c * 8) = o;
}

// FQ GEMM2: the last CTA of column chunk c (CW columns) to count itself in p.cnt[c], once every CTA
// has stored its tile, writes the chunk's columns of sum_out. Thread 0's acq_rel add, after the
// barrier, releases this CTA's stores and acquires the others' (all adds to p.cnt[c] form one
// release sequence); the barrier after it orders the other threads' loads. nb 0: no tile, the first
// CTAs write the (zero) sums. fin_sum's sums go a stage of whole tokens at a time: the CTA stages
// their rows of y (through L2), weights and ids in the ring (RING bytes: free after the last k
// step, no copy pending; the host bounds top_k by one token's stage), then a thread per token and 8
// columns adds the slots in order.
template <int NT, int CW, int RING>
__device__ __forceinline__ void fin_chunk(GemmParamsFq const& p, int c, int nb) {
  constexpr int G = CW / 8;  // 8-column groups
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int last;
  __syncthreads();
  if (threadIdx.x == 0) {
    int old = -1;
    if (nb > 0)
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                   : "=r"(old)
                   : "l"(p.cnt + c)
                   : "memory");
    last = old == nb - 1;
  }
  __syncthreads();
  if (!last) return;
  const int top_k = p.top_k, H = p.Nout, ng = min(CW, H - c * CW) / 8, g = threadIdx.x % G;
  const int ts = RING / (top_k * (G * 16 + 8));  // tokens per stage
  static_assert(RING / (G * 16 + 8) <= NT, "a stage's rows: one weight and id a thread");
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  for (int t0 = 0; t0 < p.tokens; t0 += ts) {
    const int nr = min(ts, p.tokens - t0) * top_k;  // rows: entries t0 top_k + [0, nr)
    const long f0 = static_cast<long>(t0) * top_k;
    uint4* ys = reinterpret_cast<uint4*>(smem);         // [nr][G]
    float* wl = reinterpret_cast<float*>(ys + nr * G);  // [nr]
    int* il = reinterpret_cast<int*>(wl + nr);          // [nr]
    if (t0 > 0) __syncthreads();                        // the last stage's reads
    for (int i0 = threadIdx.x; i0 < nr * G; i0 += 4 * NT) {
      // every load ahead of the stores; the first round also stages row i0's weight and id
      const bool row = i0 < nr;
      int e = 0;
      float wv = 0.f;
      if (row) {
        e = __ldg(p.fin_ids + f0 + i0);
        wv = p.fin16 ? static_cast<float>(static_cast<const XT*>(p.fin_w)[f0 + i0])
                     : static_cast<const float*>(p.fin_w)[f0 + i0];
      }
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int i = i0 + u * NT;
        const bool in = i < nr * G && i % G < ng;
        v[u] = __ldcg(reinterpret_cast<const uint4*>(
            in ? p.out + (f0 + i / G) * H + (c * G + i % G) * 8 : p.out));
      }
      if (row) {
        il[i0] = e;
        wl[i0] = wv;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int i = i0 + u * NT;
        if (i < nr * G && i % G < ng) ys[i] = v[u];
      }
    }
    __syncthreads();
    if (g >= ng) continue;
    const uint32_t sw = sb + nr * G * 16, si = sw + nr * 4;
    for (int t = threadIdx.x / G; t * top_k < nr; t += NT / G) {
      float a[8] = {};
      for (int j0 = 0; j0 < top_k; j0 += 4) {
        uint32_t e[4], wj[4], v[4][4];
        // four slots' loads ahead of their tests (volatile: not sunk)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int r = t * top_k + min(j0 + u, top_k - 1);
          lds32v(e + u, si + r * 4);
          lds32v(wj + u, sw + r * 4);
          lds128(v[u], sb + (r * G + g) * 16);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (j0 + u >= top_k || e[u] >= static_cast<uint32_t>(p.id_end)) continue;
          const float w = __uint_as_float(wj[u]);
          const XT2* b2 = reinterpret_cast<const XT2*>(v[u]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = x2_f(b2[i]);
            a[2 * i] += w * f.x;
            a[2 * i + 1] += w * f.y;
          }
        }
      }
      uint4 o;
      XT2* o2 = reinterpret_cast<XT2*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) o2[i] = to_x2(a[2 * i], a[2 * i + 1]);
      *reinterpret_cast<uint4*>(p.sum_out + static_cast<long>(t0 + t) * H + (c * G + g) * 8) = o;
    }
  }
}

// 8 E2M1 codes (cvt_warp_fp16_to_fp4 order) times the E4M3 scale sf, as 8 exact BF16 (4 words): the
// CUTLASS path's restoreNvfp4x8. SW: the scale's value is the quantizer's
// e4m3_to_fp32_sw, the same float without the cast's half emulation. The R > 8 GEMM epilogues keep
// the cast: with SW, ptxas reallocates their main loops (fewer CTAs, a spill).
template <bool SW = true>
__device__ __forceinline__ void restore_nvfp4x8(uint32_t codes, uint8_t sf, uint32_t* out) {
  __nv_fp8_e4m3 scale;
  scale.__x = sf;
  const XT2 s2 = to_x2(SW ? tensorrt_llm::kernels::e4m3_to_fp32_sw(sf) : static_cast<float>(scale));
  flashinfer::e2m1x8_to_16bx8<XT>(codes, out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    XT2& v = reinterpret_cast<XT2&>(out[i]);
    v = __hmul2(v, s2);
  }
}

// 8 16-bit values k 0..7 (4 words) as the pairs (k, k + 4): the OW NVFP4 step's activation order,
// that of the weights' nibble pairs (nib_pair), stored so by its producers.
__device__ __forceinline__ void pair_k4(uint32_t* o) {
  const uint32_t a = o[0], b = o[1], c = o[2], d = o[3];
  o[0] = __byte_perm(a, c, 0x5410);
  o[1] = __byte_perm(a, c, 0x7632);
  o[2] = __byte_perm(b, d, 0x5410);
  o[3] = __byte_perm(b, d, 0x7632);
}

// OT pair, lo in the low 16 bits.
__device__ __forceinline__ uint32_t pack_o2(float lo, float hi) {
  auto h = to_o2(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Per-token NVFP4 (PT): the reference's FP32 products as its -use_fast_math modules run
// them (FTZ), and its relu2, CUTLASS's ReLu (max.NaN: NaN propagates) then the square.
__device__ __forceinline__ float mul_ftz(float a, float b) {
  return tensorrt_llm::kernels::nvfp4_quantize_mul(a, b);
}
__device__ __forceinline__ float relu2_nan(float y) {
  float x;
  asm("max.NaN.f32 %0, %1, 0f00000000;" : "=f"(x) : "f"(y));
  return mul_ftz(x, x);
}

// The activation quantizer's NVFP4 recipe, a module each (gen_w4a16_moe_sm80_module): 4over6 with
// W4A16_SM80_4OVER6_E4M3_MAX (W4A16_SM80_4OVER6_ERR_MODE, W4A16_SM80_4OVER6_ERR_USE_FAST_MATH),
// without fast math with W4A16_SM80_DISABLE_FP4_QUANT_FAST_MATH
// (FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH); neither: the standard recipe.
#ifdef W4A16_SM80_4OVER6_E4M3_MAX
using Recipe =
    tensorrt_llm::common::NVFP44Over6Config<W4A16_SM80_4OVER6_E4M3_MAX,
                                            static_cast<tensorrt_llm::common::NVFP44Over6ErrMode>(
                                                W4A16_SM80_4OVER6_ERR_MODE),
                                            W4A16_SM80_4OVER6_ERR_USE_FAST_MATH != 0>;
constexpr float kE4M3Max = W4A16_SM80_4OVER6_E4M3_MAX;
#else
using Recipe = std::false_type;
constexpr float kE4M3Max = 448.f;
#endif
#ifdef W4A16_SM80_DISABLE_FP4_QUANT_FAST_MATH
constexpr bool kExact = true;
#else
constexpr bool kExact = false;
#endif
constexpr bool k4over6 = !std::is_same_v<Recipe, std::false_type>;

// cvt_warp_fp16_to_fp4 under the recipe: N values a thread (8: a lane pair a block, the lower
// lane its first 8), enc the encode scale, the block scale to sf; per token row_amax the row's
// maximum |x|.
template <typename T, int N>
__device__ __forceinline__ auto fp4_cvt(tensorrt_llm::kernels::PackedVec<T, N>& v, float enc,
                                        uint8_t* sf, float row_amax = 0.f) {
  return tensorrt_llm::kernels::cvt_warp_fp16_to_fp4<T, 16, N, false, kExact, Recipe>(v, enc, sf,
                                                                                      row_amax);
}

// Per token, as nvfp4QuantAndPerTokenScaleKernel (FTZ, -use_fast_math) for the recipe: a row of
// maximum |x| m under the base inverse scale gs, its token scale (x) and encode scale (y).
__device__ __forceinline__ float2 pt_scales(float m, float gs) {
  if constexpr (kExact) {
    auto div = [](float a, float b) {
      float r;
      asm("div.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
      return r;
    };
    float enc = m != 0.f ? fminf(div(div(1.f, gs), m), FLT_MAX) : k4over6 ? 0.f : FLT_MAX;
    if (m != 0.f && enc == 0.f) enc = 1.f;
    return make_float2(enc != 0.f ? div(1.f, enc) : 0.f, enc);
  } else {
    const float s = mul_ftz(m, gs);
    return make_float2(s, s != 0.f ? tensorrt_llm::kernels::reciprocal_approximate_ftz(s) : 0.f);
  }
}

// Per-row FP8 E4M3 as SM90's Humming path (computeSafeFP8QuantScale, -use_fast_math: div.full,
// rcp.approx): a row of maximum |x| m (0: q 1) takes q = 448 / m; its 16 values v times q go to
// E4M3 (RN, satfinite) and back, exactly, to dst[0..1]. Returns the dequant scale 1 / q.
__device__ __forceinline__ float fp8_row(tensorrt_llm::kernels::PackedVec<XT, 16> const& v, float m,
                                         uint4* dst) {
  namespace tk = tensorrt_llm::kernels;
  float q = 1.f;
  if (m > 0.f)
    asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(448.f), "f"(fmaxf(m, 448.f / FLT_MAX)));
  uint4 o[2];
  XT2* o2 = reinterpret_cast<XT2*>(o);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float2 f = x2_f(v.elts[k]);
    o2[k] = to_x2(tk::e4m3_to_fp32_sw(tk::fp32_to_e4m3_sw(f.x * q)),
                  tk::e4m3_to_fp32_sw(tk::fp32_to_e4m3_sw(f.y * q)));
  }
  dst[0] = o[0];
  dst[1] = o[1];
  return tk::reciprocal_approximate_ftz(q);
}

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// tanh z as 2 sigmoid(2 z) - 1, as CUTLASS's SiTU (tanh.approx's error grows with the scales)
__device__ __forceinline__ float tanh_sg(float z) { return 2.f * sigm(2.f * z) - 1.f; }

// W4A16_SM80_ACT of gate g and linear u (GATED) or of g, under its expert's parameters q (ap 0..2).
template <bool GATED>
__device__ __forceinline__ float act_ext(float g, float u, float3 q) {
  const float uc = fmaxf(fminf(u, q.z), -q.z);  // the linear branch clamped to the limit
  if constexpr (!GATED) {
    if constexpr (kAct == 0) return 0.5f * g * (1.f + erff(g * 0.70710678f));  // GELU
    if constexpr (kAct == 1) return fmaxf(g, 0.f);
    if constexpr (kAct == 2) return g * sigm(g);
    if constexpr (kAct == 9) return g;
    const float r = fmaxf(kAct == 12 ? q.z * tanhf(g / q.z) : g, 0.f);  // ReLU2 (clamped: limit)
    return r * r;
  } else {
    if constexpr (kAct == 4 || kAct == 8) {  // GeGLU (erf or tanh GELU): alpha, beta
      const float z = q.x * g;
      const float c =
          kAct == 4 ? erff(z * 0.70710678f) : tanhf(0.7978845608f * (z + 0.044715f * z * z * z));
      return 0.5f * g * (1.f + c) * (u + q.y);
    }
    if constexpr (kAct == 7) return fminf(g * sigm(g), q.z) * uc;  // SwiGLU step: limit
    if constexpr (kAct == 13) {                                    // PowLU: m, limit
      const float s = sigm(g);
      return fminf(g > 0.f ? __powf(g, q.x / (sqrtf(g) + 1.f)) * s : g * s, q.z) * uc;
    }
    const float gc = fminf(g, q.z);
    if constexpr (kAct == 10)  // SiTU: gate scale, linear scale (inf: none), limit
      return q.x * tanh_sg(gc / q.x) * sigm(gc) * (isinf(q.y) ? uc : q.y * tanh_sg(uc / q.y));
    return gc * sigm(q.x * gc) * (uc + q.y);  // SwiGLU: alpha, beta, limit
  }
}

// GemmExt's parameters of expert e, and its bias at o (0 without one).
__device__ __forceinline__ float3 ext_q(GemmExt const& x, const float* alpha, int e) {
  float q[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    q[i] = x.as[i];
    if (x.ap[i]) q[i] = x.ap[i][x.ap_one >> i & 1 ? 0 : e] * (x.ap_alpha >> i & 1 ? alpha[e] : 1.f);
  }
  return make_float3(q[0], q[1], q[2]);
}
// p as an expression dependent on b's type: GemmExt (p.x) is there under W4A16_SM80_ACT only.
template <class P, class B>
__device__ __forceinline__ P const& ext_dep(P const& p, B) {
  return p;
}
__device__ __forceinline__ float ext_bias(GemmExt const& x, const float* alpha, int e, long o) {
  if (!x.bias) return 0.f;
  const float b = x.bias_t == 0   ? static_cast<const float*>(x.bias)[o]
                  : x.bias_t == 1 ? __bfloat162float(static_cast<const __nv_bfloat16*>(x.bias)[o])
                                  : __half2float(static_cast<const __half*>(x.bias)[o]);
  return x.bias_alpha ? b * alpha[e] : b;
}

// 8 x 8 b16 transpose across the warp (movmatrix, sm_75+): lane l reads row l / 4, columns
// 2 (l % 4) and + 1 of the piece and gets the same positions of the transposed piece.
__device__ __forceinline__ uint32_t movm_trans(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}

// Stored row of row n of a 32-row block in TRT-LLM's epilogue-tile-128 shuffle.
__device__ __forceinline__ int shuffled_row(int n) {
  return (n & ~31) | (n & 3) << 3 | (n >> 2 & 7);
}

// ACT: 0 none (GEMM2), 1 silu(gate) * up (GEMM1, gated), 2 relu(x)^2 (GEMM1, not gated). KT: K %
// 128 != 0 (a tail k-step per chunk). G1E, Q12F: the R 96 2-stage paths of kX96 and kQ12. VS: the
// scale load of kG2W64v. FQ (GEMM1): the activation quantized to NVFP4, written as BF16 code x
// scale; (R 8 GEMM2) fin_chunk. PT (per-token NVFP4): GEMM1 (relu2) scales a row by alpha
// s_t of its token (p.ws), GEMM2 by its row scale p.ws[b R + r], both on the FP32 sum as the
// reference's epilogue. OW (gemm_ow, the dense mm_fp4): weights in their own layout (GemmParamsOw)
// read with ldmatrix, the BF16 activation as the k permutation of their nibbles, the sum times 2^7
// then alpha. SH (OW, NVFP4 or E4M3): weights (and NVFP4 scales) in TRT-LLM's epilogue-tile-128 row
// shuffle (shuffle_matrix_a, shuffle_matrix_sf_a), each row read from where it is stored. F8 (OW;
// 1: E4M3, 2: E5M2; gemm_fp8, the dense mm_fp8 / bmm_fp8): FP8 weights (GemmParamsF8), each word as
// two bf16x2 of w 2^-120 / 2^-112; the activation (prep, x 2^112) in the matching k order, rows
// gathered by rowmap. GW (F8): each k-step's sum times its FP32 scales.
template <int R, int WC, int NW, int ACT, int STAGES, bool KT, int NC = 1, bool G1E = false,
          bool Q12F = false, bool VS = false, bool FQ = false, bool PT = false, bool OW = false,
          bool MX = false, bool SH = false, int F8 = 0, bool GW = false, int SK = 0,
          bool USW = false>
__device__ __forceinline__ void gemm_body(GemmParamsT<FQ, OW, MX, F8> const& p) {
  static_assert(!FQ || ACT != 0 || R == 8, "FQ: a GEMM1 epilogue or the R 8 GEMM2 sum");
  static_assert(!SK || (OW && !KT && !FQ && !PT && F8 == 0), "SK: OW, whole k-steps");
  static_assert(!USW || (OW && R == 64 && !KT && !MX && !SH && F8 == 0 && !GW),
                "USW: R 64 NVFP4 OW, a k loop unswitched on nq >= Q");
  static_assert(SK < 2 || (R == 64 && NC == 1 && !MX && !SH && !GW), "SK 2, 3: R 64 NVFP4 weights");
  static_assert(!MX || OW, "MX: OW");
  static_assert(!SH || (OW && (!MX || F8)), "SH: OW, not MXFP4");
  static_assert(!F8 || OW, "F8: OW");
  static_assert(!GW || (F8 && !MX && !SH), "GW: F8, not MX or shuffled");
  static_assert(F8 != 3 || (!MX && !SH && !GW), "F8 3: plain E4M3 weights");
  using C = Cfg<R, NC>;
  constexpr int NT = NW * 32;
  constexpr int SC = 8 * NC / WC, WT = NW / WC, TW = R / WT, G = TW / 8;
  static_assert(!PT || (NC == 1 && SC < 4 && !G1E && !Q12F && !VS && (!FQ || !ACT)),
                "PT: the kBase GEMM1 or GEMM2");
  static_assert(!OW || (ACT == 0 && NC == 1 && SC < 4 && !G1E && !Q12F && !VS && !FQ && !PT &&
                        (!kF16 || F8 == 3 || (F8 == 0 && !MX && !SH)) && !kExt),
                "OW: the kBase GEMM2 on BF16 (FP16: F8 3, or NVFP4 unshuffled)");
  constexpr int RP = NT / 16;  // activation rows per pass: 16 threads x 16 B per 256 B row
  constexpr int WP = kWBytes / (NT * 16);  // weight cp16 per thread and tile
  static_assert((WC == 4 || WC == 8) && NW % WC == 0 && (R % RP == 0 || RP % R == 0) && TW % 8 == 0,
                "warp tile");
  static_assert(kWBytes % (NT * 16) == 0 && kHalfW % (NT * 16) == 0 && kSBytes / 16 <= NT, "issue");
  // At R 64 with 4 warps the activation rows sit at a 256 B pitch, the 16 B chunk q of row r at
  // chunk q ^ (r & 7) (inside the chunk's 128 B half), in place of the 272 B padded pitch. The
  // cp.async writes and the ldmatrix reads take the same mapping; the stage keeps its R x 272 B.
  constexpr bool SWZ = R >= 64;
  // OW: 256 B rows at every R, chunk q of row r at q ^ X(r), X(r) = (r & 7) ^ ((r & 1) << 2)
  // (rows 2i and 2i + 1 in opposite 128 B halves: the LDS.128 of chunk 4 j + tq conflict-free)
  constexpr int AP = SWZ || OW ? 256 : kActPitch;
  static_assert(!SWZ || (RP % 8 == 0 && TW % 8 == 0),
                "swizzle: r & 7 is fixed per thread and per lane");
  constexpr uint32_t kActOff = F8 ? kF8WBytes : NC * kRec;
  constexpr uint32_t kSfOff = F8 ? kF8WBytes + R * 256 : kWBytes;
  constexpr uint32_t kStage = stage_bytes<R, NC, F8, MX, GW>();
  constexpr uint32_t kRing = STAGES * kStage;
  extern __shared__ __align__(128) uint8_t smem[];
  const int nb = *p.nblocks;
  const int K = p.K;
  const int weight_chunks = OW ? (p.N + kTileN - 1) / kTileN : p.N / kTileN;
  const int chunks = (weight_chunks + NC - 1) / NC;
  const int S = KT ? (K + kTileK - 1) / kTileK : K / kTileK;
  const int kr = K - (S - 1) * kTileK;
  const bool half = KT && kr <= kTileK / 2;
  // F8: the activation's row pitch and k-tail (pad(K, 32), zeros past K)
  int ka = K, kra = kr;
  if constexpr (F8 != 0) {
    ka = p.kp;
    kra = ka - (S - 1) * kTileK;
  }
  const long cbytes = static_cast<long>(S - 1) * kRec + (half ? kTailRec : kRec);
  if constexpr (SK >= 2) {  // the CTAs are the group slots, not the tiles (launch_gemm_ow)
    // T tiles on gridDim.x CTAs: P / 2 < T <= P (SK 2: after whole waves of P tiles, the T of its
    // tail), P / 2 < T <= 2 P (SK 3): a tile on at most kSkSlots CTAs
    const int tiles = nb * chunks, ctas = gridDim.x;
    const int tail = SK == 2 ? tiles - (tiles - 1) / ctas * ctas : tiles;
    if (2 * tail <= ctas || tail > (SK == 2 ? ctas : 2 * ctas)) __trap();
  } else if (blockIdx.x >= nb * chunks) {
    if constexpr (FQ && ACT == 0)
      if (nb == 0 && blockIdx.x < chunks) fin_chunk<NT, NC * kTileN, kRing>(p, blockIdx.x, 0);
    return;
  }
  const int upb = weight_chunks * S;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, tq = lane & 3;
  const int wc = warp % WC, wt = warp / WC;
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  int ib = SK >= 2 ? 0 : blockIdx.x / chunks;
  int iw = SK >= 2 ? 0 : (blockIdx.x % chunks) * NC * S;
  int iks = 0;
  uint32_t islot = 0;
  // SK (split-K): CTA y of gridDim.y runs the tile's k-steps kb .. kb + nk - 1
  int nk = S;
  if constexpr (SK == 1) {
    const int y = blockIdx.y, spl = gridDim.y;
    iks = y * S / spl;
    nk = (y + 1) * S / spl - iks;
  }
  const uint8_t* gws[NC];
  bool valid_chunk[NC];
  constexpr int RJ = R > RP ? R / RP : 1;
  // Linear GEMM2 (ACT 0) at R 64, 2 stages: the RJ activation-row source pointers differ only by a
  // constant RP * K, so keep one and rebuild the rest from it to free registers. Other ACT/R/STAGES
  // keep gact[RJ].
  constexpr bool kLinSingle = ACT == 0 && R == 64 && STAGES == 2 && !F8;
  constexpr int GJ = kLinSingle ? 1 : RJ;
  const XT* gact[GJ];
  bool avalid[RJ];
  // SC 4: the rows as indices (-1: absent), the source formed at each issue
  constexpr bool kRowIndex = SC == 4 && ACT != 0;
  int arow[kRowIndex ? RJ : 1];
#pragma unroll
  for (int j = 0; j < RJ; ++j) avalid[j] = true;
  const int ar = tid >> 4, aq = tid & 15;
  const bool has_act = R >= RP || tid < R * 16;
  const bool has_s = tid < kSBytes / 16;
  const uint32_t sw_i = sbase + tid * 16;
  // rows ar + RP j share ar & 7 (RP % 8 == 0), so the swizzled chunk is one
  // constant per thread
  const uint32_t sa_i = sbase + kActOff + (has_act ? ar : 0) * AP +
                        (OW    ? aq ^ (ar & 7) ^ ((ar & 1) << 2)
                         : SWZ ? (aq ^ (ar & 7))
                               : aq) *
                            16;
  // OW: this thread's weight rows c 128 + tid / 4 + q NT / 4 below N (as their count past
  // tid / 4) and its scale source (threads 0..63: 16 B of the k-step's two 512 B atoms)
  [[maybe_unused]] int ow_rows = 0;
  [[maybe_unused]] const uint8_t* gsf = nullptr;
  // OW, whole k-steps: row q's source and whether it is below N, fixed over the k loop (a row
  // past N: row 0's, not read), and the thread's swizzled chunk
  [[maybe_unused]] const uint8_t* gwq[OW && !F8 && !KT ? WP : 1];
  [[maybe_unused]] bool inq[OW && !F8 && !KT ? WP : 1];
  [[maybe_unused]] const uint32_t ow_dst =
      sbase + (tid >> 2) * 64 + ((tid & 3) ^ ((tid >> 3) & 3)) * 16;
  [[maybe_unused]] const uint8_t* gasf = nullptr;
  [[maybe_unused]] const float* gsa = nullptr;  // GW: row tid's scale, the tile's
  [[maybe_unused]] const float* gsb = nullptr;
  // PT GEMM1: the s_t of this thread's rows (aq 0) and alpha, stored past the ring as row scales
  [[maybe_unused]] float pt_s[PT && ACT ? RJ : 1];
  [[maybe_unused]] float pt_a = 0.f;
  auto load_block = [&]() {
    const long e = p.block_expert[ib];
    if constexpr (PT && ACT) pt_a = p.alpha[e];
    const int brows = ACT == 0 ? p.block_rows[ib] : R;
#pragma unroll
    for (int rec = 0; rec < NC; ++rec) {
      const int c = iw / S + rec;
      valid_chunk[rec] = NC == 1 || c < weight_chunks;
      if constexpr (F8 != 0) {
        ow_rows = p.N - (c * kTileN + (tid >> 3));
        gws[rec] = p.w + e * p.batch_stride + (c * kTileN + (SH ? 0 : tid >> 3)) * p.row_stride +
                   iks * p.kstep_stride + (tid & 7) * 16;
        if constexpr (MX)  // threads 0..31: 16 B of the k-step's 512 B atom (SH: the stored row's)
          gsf = p.sf + e * p.sf_bstride + (static_cast<long>(c) * p.nka + iks) * 512 +
                (SH ? shuffled_row(tid & 31) : tid & 31) * 16;
        if constexpr (GW) gsb = p.gsb + e * p.sf_bstride + c * p.sb_n + iks * p.sb_k;
      } else if constexpr (OW) {
        ow_rows = p.N - (c * kTileN + (tid >> 2));
        gws[rec] = p.w +
                   (e * p.N + c * kTileN + (SH ? shuffled_row(tid >> 2) : tid >> 2)) * (K / 2) +
                   iks * (kTileK / 2) + (tid & 3) * 16;
        gsf = MX ? p.sf + ((e * ((p.N + 127) / 128) + c) * p.nka + iks) * 512 + (tid & 31) * 16
                 : p.sf + ((e * ((p.N + 127) / 128) + c) * p.nka + 2 * iks) * 512 +
                       (SH ? shuffled_row(tid) : tid) * 16;
        if constexpr (!KT) {
#pragma unroll
          for (int q = 0; q < WP; ++q) {
            inq[q] = q * (NT / 4) < ow_rows;
            gwq[q] = inq[q] ? gws[rec] + static_cast<long>(q) * (NT / 4) * (K / 2)
                            : p.w + iks * (kTileK / 2);
          }
        }
      } else if constexpr (KT) {
        gws[rec] =
            p.w + static_cast<long>(e) * kWidePad + (e * weight_chunks + c) * cbytes + tid * 16;
      } else {
        gws[rec] =
            p.w + static_cast<long>(e) * kWidePad + (e * upb + iw + rec * S) * kRec + tid * 16;
      }
    }
    if constexpr (MX) {  // row tid's E8M0 word of k-step iks (a padding row: the last real row's)
      int t = p.rowmap[ib * R + min(tid, brows - 1)];
      bool a8x4 = false;  // F8: the trtllm 8x4 activation layout
      if constexpr (F8 != 0)
        a8x4 = p.a8x4;
      else if (p.asf_off)
        t += p.asf_off[e];
      gasf = a8x4 ? p.asf + ((static_cast<long>(t) >> 3) * p.nka + iks) * 32 + (t & 7) * 4
                  : p.asf + ((static_cast<long>(t) >> 7) * p.nka + iks) * 512 + (t & 31) * 16 +
                        ((t >> 5) & 3) * 4;
    }
    if constexpr (GW) {  // row tid's scale (a padding row: the last real row's)
      const int t = p.rowmap[ib * R + min(tid, brows - 1)];
      gsa = p.gsa + t / p.gm * p.sa_r + iks * p.sa_k;
    }
#pragma unroll
    for (int j = 0; j < RJ; ++j) {
      const int r = ar + RP * j;
      long row = 0;
      if (has_act) {
        if constexpr (ACT != 0 || F8) {  // F8: row f of the activation itself
          const int f = p.rowmap[ib * R + r];
          avalid[j] = f >= 0;
          row = avalid[j] ? (F8 ? f : p.topk_dm.div(f)) : 0;
        } else {
          row = static_cast<long>(ib) * R + r;
          avalid[j] = r < brows;  // a padding row of the intermediate:
                                  // zero-filled, not read
        }
      }
      if constexpr (kLinSingle) {
        if (j == 0) gact[0] = p.act + row * K + aq * 8 + iks * kTileK;
      } else {
        gact[j] = p.act + row * ka + aq * 8 + iks * kTileK;
      }
      if constexpr (kRowIndex) arow[j] = avalid[j] ? static_cast<int>(row) : -1;
      if constexpr (PT && ACT) pt_s[j] = has_act && aq == 0 && avalid[j] ? __ldg(p.ws + row) : 0.f;
    }
  };
  if constexpr (SK < 2) load_block();  // SK 2, 3: at each segment
  auto issue = [&]() {
    bool tl = false, hf = false;
    if constexpr (KT) {
      tl = iks == S - 1;
      hf = tl && half;
    }
    if constexpr (F8 != 0) {
      // row tid / 8 + q NT / 8 of the 128 rows (128 B each; SH: read from its stored row), its 16 B
      // chunk tid & 7 (k 16 (tid & 7) .. + 15) at chunk (tid & 7) ^ (row & 7); zero past N and K
      const uint32_t dst = sbase + islot + (tid >> 3) * 128 + ((tid & 7) ^ ((tid >> 3) & 7)) * 16;
      const bool kin = !tl || (tid & 7) * 16 < kr;
#pragma unroll
      for (int q = 0; q < kF8WBytes / (NT * 16); ++q) {
        const bool in = kin && q * (NT / 8) < ow_rows;
        const int r = SH ? shuffled_row((tid >> 3) + q * (NT / 8)) : q * (NT / 8);
        cp16z(dst + q * NT * 16, in ? gws[0] + r * p.row_stride : p.w, in);
      }
      if constexpr (MX) {  // the weights' E8M0 atom of the k-step, then R activation words
        if (tid < 32) cp16z(sw_i + islot + kSfOff, gsf, true);
        if (tid < R) cp4(sbase + islot + kSfOff + 512 + tid * 4, gasf);
      }
      if constexpr (GW) {
        if (tid == NT - 1) cp4(sbase + islot + kSfOff, gsb);
        if (tid < R) cp4(sbase + islot + kSfOff + 16 + tid * 4, gsa);
      }
    } else if constexpr (OW) {
      // row tid / 4 + q NT / 4 of the tile's 128 rows (64 B each), its 16 B chunk tid & 3 (k
      // 32 (tid & 3) .. + 31) at chunk (tid & 3) ^ ((row >> 1) & 3); zero past N and K
      const uint32_t dst = ow_dst + islot;
      const bool kin = !tl || (tid & 3) * 32 < kr;
#pragma unroll
      for (int q = 0; q < WP; ++q) {
        if constexpr (KT) {
          const bool in = kin && q * (NT / 4) < ow_rows;
          cp16z_l2(dst + q * NT * 16, in ? gws[0] + static_cast<long>(q) * (NT / 4) * (K / 2) : p.w,
                   in);
        } else {
          cp16z_l2(dst + q * NT * 16, gwq[q], inq[q]);
        }
      }
      if constexpr (MX) {
        if (tid < 32) cp16z(sw_i + islot + kWBytes, gsf, true);
        if (tid < R) cp4(sbase + islot + kWBytes + 512 + tid * 4, gasf);
      } else if (has_s) {  // atom 1 (k 64..127) is past K in a tail of at most 64
        const bool in = !KT || 2 * iks + (tid >> 5) < p.nka;
        cp16z(sw_i + islot + kWBytes, in ? gsf : p.sf, in);
      }
    } else {
#pragma unroll
      for (int rec = 0; rec < NC; ++rec) {
        const uint32_t dst = sw_i + islot + rec * kRec;
        const uint8_t* src = valid_chunk[rec] ? gws[rec] : p.w;
#pragma unroll
        for (int q = 0; q < WP; ++q) {
          const int o = q * NT * 16;
          if (!hf || o < kHalfW) cp16z(dst + o, src + o, valid_chunk[rec]);
        }
        if (has_s) cp16z(dst + kWBytes, src + (hf ? kHalfW : kWBytes), valid_chunk[rec]);
      }
    }
#pragma unroll
    for (int j = 0; j < RJ; ++j) {
      if (!has_act) continue;
      const uint32_t sa = sa_i + j * RP * AP + islot;
      if constexpr (kRowIndex) {
        const bool av = arow[j] >= 0;
        const XT* ga = p.act + static_cast<long>(av ? arow[j] : 0) * K + aq * 8 + iks * kTileK;
        if constexpr (KT) {
          const bool in = !tl || aq * 8 < kr;
          if (!hf || aq < 8) cp16z(sa, in ? ga : p.act, av && in);
        } else {
          cp16z(sa, ga, av);
        }
      } else if constexpr (kLinSingle) {
        const XT* gj = gact[0] + static_cast<long>(j) * RP * K;
        if constexpr (KT) {
          const bool in = !tl || aq * 8 < kr;
          if (!hf || aq < 8) cp16z(sa, in ? gj : p.act, avalid[j] && in);
        } else {
          cp16z(sa, gj, avalid[j]);
        }
      } else if constexpr (KT) {
        const bool in = !tl || aq * 8 < kra;
        if (!hf || aq < 8) cp16z(sa, in ? gact[j] : p.act, avalid[j] && in);
      } else {
        cp16z(sa, gact[j], avalid[j]);
      }
    }
    islot = islot + kStage == kRing ? 0u : islot + kStage;
    if constexpr (F8 != 0) {
      gws[0] += p.kstep_stride;
      if constexpr (MX) {
        gsf += 512;
        gasf += p.a8x4 ? 32 : 512;
      }
      if constexpr (GW) {
        gsa += p.sa_k;
        gsb += p.sb_k;
      }
    } else if constexpr (OW) {
      if constexpr (KT) {
        gws[0] += kTileK / 2;
      } else {
#pragma unroll
        for (int q = 0; q < WP; ++q) gwq[q] += kTileK / 2;
      }
      gsf += MX ? 512 : kSBytes;
      if constexpr (MX) gasf += 512;
    } else {
#pragma unroll
      for (int rec = 0; rec < NC; ++rec) gws[rec] += hf ? kTailRec : kRec;
    }
    if constexpr (kLinSingle) {
      gact[0] += kTileK;
    } else {
#pragma unroll
      for (int j = 0; j < RJ; ++j) gact[j] += kTileK;
    }
    ++iks;
  };

  // Epilogue extensions (kExt; generic, so only their callers instantiate them): GEMM2's bias of
  // block b at column n (0 past Nout); GEMM1's activation of block b's row r, column i < Nout, of
  // gate g (gated) and linear u with the bias, the LoRA delta and the routing weight, q its
  // expert's parameters.
  [[maybe_unused]] auto ext_b2 = [&](auto b, int n) {
    const int e = p.block_expert[b];
    return n < p.Nout ? ext_bias(ext_dep(p, b).x, p.alpha, e, static_cast<long>(e) * p.Nout + n)
                      : 0.f;
  };
  [[maybe_unused]] auto ext_act = [&](auto b, float3 q, int r, int i, float g, float u) {
    const GemmExt& x = ext_dep(p, b).x;
    const int e = p.block_expert[b], n = p.Nout, f = p.rowmap[b * R + r];
    if constexpr (ACT == 1) {  // u under the linear half's own alpha (ext_up), as its bias
      g += ext_bias(x, p.alpha, e, (2L * e + 1) * n + i);
      u += ext_bias(x, x.up ? x.up : p.alpha, e, 2L * e * n + i);
      if (x.lora && f >= 0) {
        g += __bfloat162float(x.lora[(2L * f + 1) * n + i]);
        u += __bfloat162float(x.lora[2L * f * n + i]);
      }
    } else {
      g += ext_bias(x, p.alpha, e, static_cast<long>(e) * n + i);
    }
    float y = act_ext<(ACT == 1)>(g, u, q);
    if (x.act_out && f >= 0) x.act_out[static_cast<long>(f) * n + i] = __float2bfloat16_rn(y);
    if (x.rw)  // the 16-bit activation times the row's routing weight
      y = x_round(y) * (f < 0    ? 0.f
                        : x.rw16 ? static_cast<float>(static_cast<const XT*>(x.rw)[f])
                                 : static_cast<const float*>(x.rw)[f]);
    return y;
  };
  [[maybe_unused]] auto ext_q_of = [&](auto b) {
    return ext_q(ext_dep(p, b).x, p.alpha, p.block_expert[b]);
  };
  // Gated: the linear half's alpha, applied from the first product (a gate alpha far above it
  // would overflow the half's products before any ratio of the two).
  [[maybe_unused]] auto ext_up = [&](auto b) {
    const GemmExt& x = ext_dep(p, b).x;
    const int e = p.block_expert[b];
    return x.up ? x.up[e] : p.alpha[e];
  };

  // Writes one tile from per-lane fp32 values v[SC][G][4] (summed over k); gemm's mapping with tile
  // warp slot ws = wc SC + s in place of the warp and rows offset by wt TW.
  auto write_tile = [&](int b, int c, float(*v)[G][4]) {
    float a;
    if constexpr (F8 != 0)  // the scales' product first, as cuBLAS
      a = p.bs ? p.alpha[0] * p.bs[0] : p.alpha[0];
    else
      a = p.alpha[p.block_expert[b]] * (OW ? 1.f : 128.f);  // products carry 2^-7
    const int Nout = p.Nout;
    [[maybe_unused]] float3 prm{};  // kExt GEMM1: the activation's parameters
    if constexpr (kExt && ACT != 0) prm = ext_q_of(b);
    // kExt gated: the halves' own alphas (per token the row scales hold s_t alone)
    [[maybe_unused]] float ga = 0.f, ua = 0.f;
    if constexpr (kExt && ACT == 1) {
      ga = p.alpha[p.block_expert[b]];
      ua = ext_up(b);
    }
    // R 8 GEMM1 with SiLU or relu2 on SM8x: rows at or past the block's row
    // count are padding that GEMM2 zero-fills on load, so they are not stored.
    constexpr bool kSkipPad = R == 8 && ACT != 0;
    [[maybe_unused]] const int prows = kSkipPad ? p.block_rows[b] : R;
    if constexpr (ACT == 0 && sizeof(OT) == 2 &&
                  (SC == 4 || (G1E && R == 96 && STAGES == 2 && !KT))) {
      // v[s][gi][2 hh + h] is column ws 16 + 8 hh + g8, row gi 8 + 2 tq + h: per (s, gi, hh) an 8 x
      // 8 piece, columns x rows, one bf16 pair (rows 2 tq, 2 tq + 1) per lane. Transposed, lane
      // (g8, tq) holds row gi 8 + g8, columns 8 hh + 2 tq and + 1: one 4 B store (Nout even, out 4
      // B aligned).
      if ((Nout & 1) == 0 && (reinterpret_cast<uintptr_t>(p.out) & 3) == 0) {
        const int rows = p.block_rows[b];
        int drow[G];
#pragma unroll
        for (int gi = 0; gi < G; ++gi) drow[gi] = p.rowmap[b * R + wt * TW + gi * 8 + g8];
#pragma unroll
        for (int gi = 0; gi < G; ++gi)
          if (wt * TW + gi * 8 + g8 >= rows) drow[gi] = -1;
        const int n0 = c * NC * kTileN + wc * SC * 16 + 2 * tq;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
          uint32_t t[SC][2];
#pragma unroll
          for (int s = 0; s < SC; ++s)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              float lo = v[s][gi][2 * hh] * a, hi = v[s][gi][2 * hh + 1] * a;
              if constexpr (kExt) {  // column n0 - 2 tq + s 16 + hh 8 + g8 of both rows
                const float bb = ext_b2(b, n0 - 2 * tq + s * 16 + hh * 8 + g8);
                lo += bb;
                hi += bb;
              }
              t[s][hh] = movm_trans(pack_o2(lo, hi));
            }
          if (drow[gi] >= 0) {
            OT* o = reinterpret_cast<OT*>(p.out) + static_cast<long>(drow[gi]) * Nout + n0;
#pragma unroll
            for (int s = 0; s < SC; ++s)
#pragma unroll
              for (int hh = 0; hh < 2; ++hh)
                if (n0 + s * 16 + hh * 8 < Nout)
                  *reinterpret_cast<uint32_t*>(o + s * 16 + hh * 8) = t[s][hh];
          }
        }
        return;
      }
    }
    // GEMM2 scatters rows: every destination row is loaded first (independent loads within the
    // block), so no load waits behind the stores before it; -1 marks a padding row.
    int dst[G][2];
    [[maybe_unused]] float2 rs2[G];  // PT GEMM2: rows 2 tq and 2 tq + 1's scales
    if constexpr (ACT == 0) {
      const int rows = p.block_rows[b];
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = wt * TW + gi * 8 + 2 * tq + h;
          dst[gi][h] = p.rowmap[b * R + r];
        }
      if constexpr (PT)
#pragma unroll
        for (int gi = 0; gi < G; ++gi)
          rs2[gi] = *reinterpret_cast<const float2*>(p.ws + b * R + wt * TW + gi * 8 + 2 * tq);
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (wt * TW + gi * 8 + 2 * tq + h >= rows) dst[gi][h] = -1;
    }
#pragma unroll
    for (int s = 0; s < SC; ++s) {
      const int ws = wc * SC + s;
#pragma unroll
      for (int gi = 0; gi < G; ++gi) {
        const int r0 = wt * TW + gi * 8 + 2 * tq;
        if constexpr (ACT == 1) {
          const int i = c * NC * 64 + ws * 8 + g8;
          [[maybe_unused]] float2 rs;  // PT: rows r0 and r0 + 1's alpha s_t (kExt: s_t)
          if constexpr (PT) rs = reinterpret_cast<const float2*>(smem + kRing)[r0 / 2];
          if (i < Nout) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              if (kSkipPad && r0 + h >= prows) continue;
              float gt = v[s][gi][h] * a, up = v[s][gi][2 + h] * (kExt ? ua * 128.f : a);
              if constexpr (PT) {  // the reference's BF16 GEMM1 outputs, as relu2's below
                const float st = h ? rs.y : rs.x;
                gt = x_round(mul_ftz(v[s][gi][h] * 128.f, kExt ? mul_ftz(ga, st) : st));
                up = x_round(mul_ftz(v[s][gi][2 + h] * 128.f, kExt ? mul_ftz(ua, st) : st));
              }
              float y;
              if constexpr (kExt)
                y = ext_act(b, prm, r0 + h, i, gt, up);
              else if constexpr (SC == 4 || (G1E && R == 96 && STAGES == 2 && !KT))
                y = silu_div(gt, 1.f + __expf(-gt)) * up;
              else
                y = gt / (1.f + __expf(-gt)) * up;
              p.out[(static_cast<long>(b) * R + r0 + h) * Nout + i] = to_x(y);
            }
          }
        } else if constexpr (ACT == 2) {
          const int n = c * NC * kTileN + ws * 16 + g8;
          [[maybe_unused]] float2 rs;  // PT: rows r0 and r0 + 1's alpha s_t
          if constexpr (PT) rs = reinterpret_cast<const float2*>(smem + kRing)[r0 / 2];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int nn = n + (q >> 1) * 8;
            if (kSkipPad && r0 + (q & 1) >= prows) continue;
            if (nn < Nout) {
              if constexpr (kExt) {
                const float x = PT ? x_round(mul_ftz(v[s][gi][q] * 128.f, q & 1 ? rs.y : rs.x))
                                   : v[s][gi][q] * a;
                p.out[(static_cast<long>(b) * R + r0 + (q & 1)) * Nout + nn] =
                    to_x(ext_act(b, prm, r0 + (q & 1), nn, x, 0.f));
              } else if constexpr (PT) {
                // the reference's BF16 GEMM1 output (the sum times the row scale), then relu2
                const float y = x_round(mul_ftz(v[s][gi][q] * 128.f, q & 1 ? rs.y : rs.x));
                p.out[(static_cast<long>(b) * R + r0 + (q & 1)) * Nout + nn] = to_x(relu2_nan(y));
              } else {
                const float x = fmaxf(v[s][gi][q] * a, 0.f);
                p.out[(static_cast<long>(b) * R + r0 + (q & 1)) * Nout + nn] = to_x(x * x);
              }
            }
          }
        } else {
          const int n = c * NC * kTileN + ws * 16 + g8;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (dst[gi][h] >= 0) {
              const long f = dst[gi][h];
              if constexpr (kExt) {  // as below, plus the bias
                const float r = PT ? (h ? rs2[gi].y : rs2[gi].x) : 0.f;
                const float y0 = PT ? mul_ftz(v[s][gi][h] * 128.f, r) : v[s][gi][h] * a;
                const float y1 = PT ? mul_ftz(v[s][gi][2 + h] * 128.f, r) : v[s][gi][2 + h] * a;
                if (n < Nout) reinterpret_cast<OT*>(p.out)[f * Nout + n] = to_o(y0 + ext_b2(b, n));
                if (n + 8 < Nout)
                  reinterpret_cast<OT*>(p.out)[f * Nout + n + 8] = to_o(y1 + ext_b2(b, n + 8));
              } else if constexpr (PT) {  // the sum times the row's scale (alpha folded in), as
                                          // reference
                const float r = h ? rs2[gi].y : rs2[gi].x;
                if (n < Nout)
                  reinterpret_cast<OT*>(p.out)[f * Nout + n] =
                      to_o(mul_ftz(v[s][gi][h] * 128.f, r));
                if (n + 8 < Nout)
                  reinterpret_cast<OT*>(p.out)[f * Nout + n + 8] =
                      to_o(mul_ftz(v[s][gi][2 + h] * 128.f, r));
              } else if constexpr (OW) {  // the sum (times 2^7, exact; F8: 2^8 E4M3, 1) times alpha
                constexpr float kSum = MX || GW  ? 1.f
                                       : F8 == 1 ? 256.f
                                       : F8      ? 1.f
                                       : kF16Acc ? 16384.f
                                                 : 128.f;
                const float r = p.alpha_rows ? p.alpha[f] : a;
                const auto fin = [&](int c, float x) {  // F8 3: the bias in FP32, one rounding
                  if constexpr (F8 == 3) {
                    if (p.bias) x += static_cast<float>(p.bias[c]);
                  }
                  return to_o(x);
                };
                if (n < Nout)
                  reinterpret_cast<OT*>(p.out)[f * Nout + n] = fin(n, v[s][gi][h] * kSum * r);
                if (n + 8 < Nout)
                  reinterpret_cast<OT*>(p.out)[f * Nout + n + 8] =
                      fin(n + 8, v[s][gi][2 + h] * kSum * r);
              } else {
                if (n < Nout) reinterpret_cast<OT*>(p.out)[f * Nout + n] = to_o(v[s][gi][h] * a);
                if (n + 8 < Nout)
                  reinterpret_cast<OT*>(p.out)[f * Nout + n + 8] = to_o(v[s][gi][2 + h] * a);
              }
            }
          }
        }
      }
    }
  };

  // FQ: the tile's activation (write_tile's, of BF16-rounded GEMM1 outputs as the CUTLASS path's
  // activation reads them; zero past Nout) staged as BF16 in the ring, free once every warp is past
  // its last step; then two threads per 16-column block quantize it with cvt_warp_fp16_to_fp4 (the
  // CUTLASS path's NVFP4 quantizer, fp4_cvt) and store code x scale. Rows past the block's count
  // are not stored (GEMM2 zero-fills them on load).
  [[maybe_unused]] auto write_tile_fq = [&](int b, int c, float(*v)[G][4], uint32_t slot) {
    if constexpr (FQ && ACT != 0) {
      constexpr int FC = ACT == 1 ? 64 * NC : kTileN * NC;  // the tile's output columns
      constexpr int YP = FC * 2 + 16;                       // staging row pitch (bytes)
      constexpr int UPR = FC / 8, U = R * UPR;              // 16 B units: per row, per tile
      static_assert(R * YP <= static_cast<int>(kRing) && U % 32 == 0 && UPR % 2 == 0, "FQ tile");
      const int e = p.block_expert[b];
      const float a = p.alpha[e] * 128.f;  // products carry 2^-7
      const int Nout = p.Nout, col0 = c * FC;
      [[maybe_unused]] float3 prm{};  // kExt: the activation's parameters
      if constexpr (kExt) prm = ext_q_of(b);
      [[maybe_unused]] float au = a;  // kExt gated: the linear half's own, as write_tile's
      if constexpr (kExt && ACT == 1) au = ext_up(b) * 128.f;
      // Loaded ahead of the barriers, which they would otherwise follow.
      const float num = p.fq_num[e * p.fq_num_stride];
      const float den = p.fq_den ? p.fq_den[e * p.fq_den_stride] : 1.f;
      const float gs = den == 0.f ? num : num / den;
      const int rows = p.block_rows[b];
      // 4over6 ranks a block's 16 values: they stay staged.
      constexpr bool kReg = !k4over6 && ACT == 1 && R == 8 && SC == 1 && G == 1 && !KT;
      if constexpr (kReg) {
        // lane (g8, tq) of warp wc: column wc 8 + g8, rows 2 tq + h; a 16-column block is warps
        // (2k, 2k+1). After an 8 x 8 transpose a lane holds row g8, columns 2 tq, 2 tq + 1: elts[0]
        // of cvt_warp_fp16_to_fp4, whose x / y |max| (over elts, then lane tq ^ 1) gets the pair
        // maxima of lanes tq ^ 2 and of the partner warp in elts[1..3] (64-thread barrier, free
        // slot). KT keeps the staged path: its k-loop allocates worse with this one.
        const int i = wc * 8 + g8;
        XT2 yb;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float gt = x_round(v[0][0][h] * a), up = x_round(v[0][0][2 + h] * au);
          float y;
          if constexpr (kExt)
            y = col0 + i < Nout ? ext_act(b, prm, 2 * tq + h, col0 + i, gt, up) : 0.f;
          else
            y = gt / (1.f + __expf(-gt)) * up;
          (h ? yb.y : yb.x) = to_x(col0 + i < Nout ? y : 0.f);
        }
        tensorrt_llm::kernels::PackedVec<XT, 8> vec;
        uint32_t m = movm_trans(*reinterpret_cast<uint32_t*>(&yb));
        vec.elts[0] = *reinterpret_cast<XT2*>(&m);
        auto mx = [](uint32_t x, uint32_t y) {
          const XT2 r = __hmax2(*reinterpret_cast<XT2*>(&x), *reinterpret_cast<XT2*>(&y));
          return *reinterpret_cast<const uint32_t*>(&r);
        };
        m &= 0x7FFF7FFFu;  // __habs2
        m = mx(__shfl_xor_sync(0xffffffffu, m, 2), m);
        uint32_t* xs = reinterpret_cast<uint32_t*>(smem + slot);
        if (tq < 2) xs[i * 2 + tq] = m;
        asm volatile("bar.sync %0, 64;" ::"r"(1 + (wc >> 1)) : "memory");
        m = mx(xs[((wc ^ 1) * 8 + g8) * 2 + (tq & 1)], m);
        vec.elts[1] = vec.elts[2] = vec.elts[3] = *reinterpret_cast<XT2*>(&m);
        uint8_t sf = 0;
        const uint32_t cc = fp4_cvt(vec, gs, &sf);
        uint32_t o[4];
        restore_nvfp4x8<true>(cc & 0xFFu, sf, o);  // o[0]: byte 0, elts[0]
        const int n0 = col0 + wc * 8;
        if (g8 < rows && n0 < Nout)
          *reinterpret_cast<uint32_t*>(p.out + (static_cast<long>(b) * R + g8) * Nout + n0 +
                                       2 * tq) = o[0];
        return;
      }
      // R 8: the ring slot after the last k step (cslot) was last read STAGES steps earlier, behind
      // the loop's last barrier, and no copy targets it: the tile is staged there without a
      // barrier.
      constexpr bool kFree = R == 8;
      static_assert(!kFree || R * YP <= static_cast<int>(kStage), "FQ tile in one stage");
      const uint32_t sl = kFree ? slot : 0u;
      flashinfer::cp_async::wait_group<0>();
      if constexpr (!kFree) __syncthreads();
      XT* ys = reinterpret_cast<XT*>(smem + sl);
#pragma unroll
      for (int s = 0; s < SC; ++s) {
        const int ws = wc * SC + s;
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
          const int r0 = wt * TW + gi * 8 + 2 * tq;
          if constexpr (ACT == 1) {
            const int i = ws * 8 + g8;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float gt = x_round(v[s][gi][h] * a), up = x_round(v[s][gi][2 + h] * au);
              float y;
              if constexpr (kExt)
                y = col0 + i < Nout ? ext_act(b, prm, r0 + h, col0 + i, gt, up) : 0.f;
              else if constexpr (SC == 4 || (G1E && R == 96 && STAGES == 2 && !KT))
                y = silu_div(gt, 1.f + __expf(-gt)) * up;
              else
                y = gt / (1.f + __expf(-gt)) * up;
              ys[(r0 + h) * (YP / 2) + i] = to_x(col0 + i < Nout ? y : 0.f);
            }
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const int n = ws * 16 + g8 + (q >> 1) * 8;
              if constexpr (kExt) {
                const float x = x_round(v[s][gi][q] * a);
                ys[(r0 + (q & 1)) * (YP / 2) + n] =
                    to_x(col0 + n < Nout ? ext_act(b, prm, r0 + (q & 1), col0 + n, x, 0.f) : 0.f);
              } else {
                const float x = fmaxf(x_round(v[s][gi][q] * a), 0.f);
                ys[(r0 + (q & 1)) * (YP / 2) + n] = to_x(col0 + n < Nout ? x * x : 0.f);
              }
            }
          }
        }
      }
      __syncthreads();
      // U and NT are multiples of 32: every lane of a warp reaches the shuffles of a block pair
      for (int u = tid; u < U; u += NT) {
        const int r = u / UPR, q8 = u % UPR;
        tensorrt_llm::kernels::PackedVec<XT, 8> vec;
        lds128(reinterpret_cast<uint32_t*>(&vec), sbase + sl + r * YP + q8 * 16);
        uint8_t sf = 0;
        const uint32_t codes = fp4_cvt(vec, gs, &sf);
        uint4 o;
        restore_nvfp4x8<R == 8>(codes, sf, reinterpret_cast<uint32_t*>(&o));
        const int n = col0 + q8 * 8;
        if (r < rows && n < Nout)
          *reinterpret_cast<uint4*>(p.out + (static_cast<long>(b) * R + r) * Nout + n) = o;
      }
    }
  };

  const uint32_t sw_c = sbase + (wc * SC / 8) * kRec + (wc * SC % 8) * 512 + lane * 16;
  const uint32_t ss_c = sbase + (wc * SC / 8) * kRec + kWBytes + (wc * SC % 8) * 128 + g8 * 16;
  const uint32_t sa_c = sbase + NC * kRec + (wt * TW + (lane & 7)) * kActPitch + (lane >> 3) * 16;
  // Swizzled: a lane's ldmatrix rows wt TW + gi 8 + (lane & 7) share r & 7 =
  // lane & 7, and step j2 reads logical chunk (lane >> 3) + 4 j2: j2 even sits
  // at sa_s0 + (j2 >> 1) 128 and j2 odd (chunk bit 2 set, which the XOR flips)
  // at sa_s1 + (j2 >> 1) 128
  const uint32_t sa_s0 =
      sbase + NC * kRec + (wt * TW + (lane & 7)) * AP + (((lane >> 3)) ^ (lane & 7)) * 16;
  const uint32_t sa_s1 =
      sbase + NC * kRec + (wt * TW + (lane & 7)) * AP + (((lane >> 3) + 4) ^ (lane & 7)) * 16;
  // R 96 at 2 stages with G1E: the row part of the half-fragment address
  const uint32_t sa_base_hf = sbase + NC * kRec + (wt * TW + (lane & 7)) * AP;
  // OW: ldmatrix x4 m = lane >> 3 reads weight row ws 16 + (m & 1) 8 + (lane & 7), chunk m >> 1
  // (sw_o: k32 groups 0, 1) or 2 + (m >> 1) (sw_o2: groups 2, 3), so word t of group j holds k
  // 8t .. 8t + 7 of rows g and g + 8. The activation's matching 16 B, chunk 4 j + tq of row
  // wt TW + gi 8 + g8, sits at physical chunk (4 j + tq) ^ X(g8): sa_o0 + (j >> 1) 128 for even
  // j, sa_o1 + (j >> 1) 128 for odd j. selE and selO pick scale byte 2 (j & 1) + (tq >> 1) (k
  // group 16 of k 32 j + 8 tq) of rows g and g + 8, prmt's sign mode filling bytes 1 and 3.
  [[maybe_unused]] const uint32_t sw_o =
      OW ? sbase + (wc * SC * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * 64 +
               ((lane >> 4) ^ ((lane >> 1) & 3)) * 16
         : 0u;
  [[maybe_unused]] const uint32_t sw_o2 =
      OW ? sbase + (wc * SC * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * 64 +
               (((lane >> 4) + 2) ^ ((lane >> 1) & 3)) * 16
         : 0u;
  [[maybe_unused]] const int ow_x = g8 ^ ((g8 & 1) << 2);
  [[maybe_unused]] const uint32_t sa_o0 =
      OW ? sbase + kActOff + (wt * TW + g8) * 256 + (4 * ((ow_x >> 2) & 1) + (tq ^ (ow_x & 3))) * 16
         : 0u;
  [[maybe_unused]] const uint32_t sa_o1 =
      OW ? sbase + kActOff + (wt * TW + g8) * 256 +
               (4 * (((ow_x >> 2) & 1) ^ 1) + (tq ^ (ow_x & 3))) * 16
         : 0u;
  // F8: ldmatrix x4 m = lane >> 3 reads weight row ws 16 + (m & 1) 8 + (lane & 7), chunk m >> 1 of
  // k32 group 0 (group j: the address ^ (j << 5), chunk 2 j + (m >> 1)), so word t of matrix m
  // holds k 16 (m >> 1) + 4 t .. + 3 of row g (m even) or g + 8
  [[maybe_unused]] const uint32_t sw_f =  // past sbase
      F8 ? (wc * SC * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * 128 +
               ((lane >> 4) ^ (lane & 7)) * 16
         : 0u;
  [[maybe_unused]] const uint32_t selE = (tq >> 1) * 0x1111u + 0xC480u, selO = selE + 0x2222u;
  // MX: the k32 groups of the current k-step (fewer in the K tail)
  [[maybe_unused]] int mx_nj = 4;
  float acc[SC][G][4];
#pragma unroll
  for (int s = 0; s < SC; ++s)
#pragma unroll
    for (int gi = 0; gi < G; ++gi)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[s][gi][q] = 0.f;

  // Rows past the block's count are padding: zero activations whose results are dropped. A warp
  // runs the ldmatrix and MMA of its 8-row groups only up to its last real row, in quarters of its
  // G groups, so the group count is a constant in each copy of the step and acc stays in registers.
  constexpr int Q = (Q12F && R == 96 && STAGES == 2 && !KT && (ACT == 0 || ACT == 1)) ? 12
                    : R == 96                                                         ? 6
                              : (SC > 1 && G % 4 == 0 ? 4 : 1);
  auto step = [&](auto ngc, uint32_t sb, bool hf) {
    constexpr int NG = decltype(ngc)::value;
    // F8: slot s's k128 weight words w[4 j + m] (ldmatrix m of group j), their Inf / NaN into sp
    [[maybe_unused]] auto ld_f8 = [&](auto* w, int s, uint32_t& sp) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ldsm_x4(w + 4 * j, sbase + (sw_f ^ (j << 5)) + sb + s * 2048);
#pragma unroll
        for (int i = 0; i < 4; ++i) sp |= f8_special<F8>(w[4 * j + i]);
      }
    };
    if constexpr (OW && MX) {
      // Each k32 group j: d = the exact MMA sum of the weights times the activation, then acc +=
      // RN(d 2^(ea + eb - B)): one FFMA when the warp's scale bytes keep the power of two normal
      // (weights 96..159, activations 64..191) and, F8, its weights hold no Inf / NaN. MXFP4: the
      // weights e2m1 2^-126, the activation 2^(119 - sh), B = 247 - sh. MXFP8: the weights x 2^-120
      // E4M3, 2^-112 E5M2 (the F8 words below), the activation x 2^112 (prep), B = 246, 254.
      // mx_rows: the tile's real weight rows; sa_mx: the activation scale words of rows
      // wt TW + 2 tq (+ 1, + gi 8)
      [[maybe_unused]] uint32_t sh = 0;
      if constexpr (F8 == 0) sh = p.sh;
      constexpr uint32_t kOff = F8 == 1 ? 119u : F8 ? 127u : 120u;  // B - 127 (F8), 120 - sh
      const int mx_rows = p.N - (blockIdx.x % chunks) * kTileN;
      const uint32_t sa_mx = sbase + kSfOff + 512 + (wt * TW + 2 * tq) * 4;
      uint32_t wq[SC][F8 ? 16 : 8], sq[SC][2], aq2[NG][2];
      [[maybe_unused]] uint32_t sp = 0;
#pragma unroll
      for (int s = 0; s < SC; ++s) {
        const int ws = wc * SC + s;
        const uint32_t ss = sbase + kSfOff + sb + ((ws & 1) * 16 + g8) * 16 + (ws >> 1) * 4;
        if constexpr (F8 != 0) {
          ld_f8(wq[s], s, sp);
        } else {
          ldsm_x4(wq[s], sw_o + sb + s * 1024);
          ldsm_x4(wq[s] + 4, sw_o2 + sb + s * 1024);
        }
        lds32v(sq[s], ss);
        lds32v(sq[s] + 1, ss + 128);
      }
#pragma unroll
      for (int gi = 0; gi < NG; ++gi) lds64v(aq2[gi], sa_mx + sb + gi * 32);
      // bytes outside K and rows past N do not vote
      const uint32_t vm = KT && mx_nj < 4 ? (1u << 8 * mx_nj) - 1 : ~0u;
      uint32_t m7 = ~0u, m6 = 0u;
#pragma unroll
      for (int s = 0; s < SC; ++s)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t mk = (wc * SC + s) * 16 + h * 8 + g8 < mx_rows ? vm : 0u;
          const uint32_t x = sq[s][h] ^ (sq[s][h] << 1);
          m7 &= x | ~mk;
          m6 |= x & mk;
        }
#pragma unroll
      for (int gi = 0; gi < NG; ++gi)
#pragma unroll
        for (int t = 0; t < 2; ++t) m7 &= (aq2[gi][t] ^ (aq2[gi][t] << 1)) | ~vm;
      const bool fast =
          __all_sync(~0u, sp == 0 && (m7 & 0x80808080u) == 0x80808080u && !(m6 & 0x40404040u));
      auto blocks = [&](auto fast_c) {
        constexpr bool FAST = decltype(fast_c)::value;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (KT && j >= mx_nj) break;
          // a group's d is consumed at once: hold one 8-row group's activation fragment
          uint32_t a[SC][2][4];
#pragma unroll
          for (int s = 0; s < SC; ++s) {
            if constexpr (F8 != 0) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                f8_bf16x2<F8, !FAST>(wq[s][4 * j + 2 * h], a[s][h][0], a[s][h][2]);
                f8_bf16x2<F8, !FAST>(wq[s][4 * j + 2 * h + 1], a[s][h][1], a[s][h][3]);
              }
            } else {
              const uint32_t wg = wq[s][2 * j], wg8 = wq[s][2 * j + 1], w4 = wg << 4,
                             w48 = wg8 << 4;
              a[s][0][0] = nib2<0>(wg, w4);
              a[s][0][1] = nib2<0>(wg8, w48);
              a[s][0][2] = nib2<1>(wg, w4);
              a[s][0][3] = nib2<1>(wg8, w48);
              a[s][1][0] = nib2<2>(wg, w4);
              a[s][1][1] = nib2<2>(wg8, w48);
              a[s][1][2] = nib2<3>(wg, w4);
              a[s][1][3] = nib2<3>(wg8, w48);
            }
          }
#pragma unroll
          for (int gi = 0; gi < NG; ++gi) {
            uint32_t bf[4];
            lds128(bf, ((j & 1) ? sa_o1 : sa_o0) + sb + gi * 8 * 256 + (j >> 1) * 128);
#pragma unroll
            for (int s = 0; s < SC; ++s) {
              float d[4] = {0.f, 0.f, 0.f, 0.f};
              mma_x(d, a[s][0], bf);
              mma_x(d, a[s][1], bf + 2);
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                const uint32_t ea = (sq[s][q >> 1] >> 8 * j) & 255u;
                const uint32_t eb = (aq2[gi][q & 1] >> 8 * j) & 255u;
                float& c = acc[s][gi][q];
                if constexpr (FAST)
                  c = __fmaf_rn(d[q], __uint_as_float((ea + eb + sh - kOff) << 23), c);
                else if constexpr (F8 == 0)
                  c = mx_slow<247, -109, 117>(c, d[q], ea, eb, p.sh);
                else if constexpr (F8 == 1)
                  c = mx_slow<246, -100, 112>(c, d[q], ea, eb);
                else
                  c = mx_slow<254, -94, 90>(c, d[q], ea, eb);
              }
            }
          }
        }
      };
      if (fast)
        blocks(std::true_type{});
      else
        blocks(std::false_type{});
    } else if constexpr (F8 != 0) {
      // per slot: the k128's weight words wq[s][4 j + m] (ldmatrix m of group j). A word's bytes
      // k .. k + 3 give the bf16x2 pairs (k, k + 2) and (k + 1, k + 3): MMA k 2 tq, + 1 (a[0],
      // a[1]) and 2 tq + 8, + 9 (a[2], a[3]), the activation's stored order (prep). Inf / NaN bytes
      // take the slow conversion, the whole warp's k-step (rows past N and k past K are zeros).
      uint32_t wq[SC][16];
      uint32_t sp = 0;
#pragma unroll
      for (int s = 0; s < SC; ++s) ld_f8(wq[s], s, sp);
      // GW: the k-step's scale of activation rows wt TW + gi 8 + 2 tq (+ 1) times the tile's
      // (E4M3 products carry 2^-8: alpha restores it after the sum)
      [[maybe_unused]] float gs[GW ? NG : 1][2];
      if constexpr (GW) {
        uint32_t v[2];
        lds32v(v, sbase + kSfOff + sb);
        const float sw = __uint_as_float(v[0]);
#pragma unroll
        for (int gi = 0; gi < NG; ++gi) {
          lds64v(v, sbase + kSfOff + 16 + sb + (wt * TW + gi * 8 + 2 * tq) * 4);
          gs[gi][0] = __uint_as_float(v[0]) * sw;
          gs[gi][1] = __uint_as_float(v[1]) * sw;
        }
      }
      auto run = [&](auto spec) {
        constexpr bool SPEC = decltype(spec)::value;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (KT && j == 2 && hf) break;  // a tail of at most 64: k 0..63 only
          uint32_t bf[NG][4];
#pragma unroll
          for (int gi = 0; gi < NG; ++gi)
            lds128(bf[gi], ((j & 1) ? sa_o1 : sa_o0) + sb + gi * 8 * 256 + (j >> 1) * 128);
#pragma unroll
          for (int s = 0; s < SC; ++s) {
            if constexpr (GW) {  // group j's exact sum d, then acc += RN(d scale), as MXFP8
              uint32_t a[2][4];
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                f8_w<F8, SPEC>(wq[s][4 * j + 2 * h], a[h][0], a[h][2]);
                f8_w<F8, SPEC>(wq[s][4 * j + 2 * h + 1], a[h][1], a[h][3]);
              }
#pragma unroll
              for (int gi = 0; gi < NG; ++gi) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                mma_x(d, a[0], bf[gi]);
                mma_x(d, a[1], bf[gi] + 2);
#pragma unroll
                for (int q = 0; q < 4; ++q)
                  acc[s][gi][q] = __fmaf_rn(d[q], gs[gi][q & 1], acc[s][gi][q]);
              }
            } else {
#pragma unroll
              for (int h = 0; h < 2; ++h) {  // chunk 2 j + h: words of rows g (m = 2 h), g + 8
                uint32_t a[4];
                f8_w<F8, SPEC>(wq[s][4 * j + 2 * h], a[0], a[2]);
                f8_w<F8, SPEC>(wq[s][4 * j + 2 * h + 1], a[1], a[3]);
#pragma unroll
                for (int gi = 0; gi < NG; ++gi) mma_x(acc[s][gi], a, bf[gi] + 2 * h);
              }
            }
          }
        }
      };
      if (__any_sync(~0u, sp != 0))
        run(std::true_type{});
      else
        run(std::false_type{});
    } else if constexpr (OW) {
      // per slot: the k128's weight words (wq[s][2 j], [2 j + 1]: rows g, g + 8 of k32 group j)
      // and the scale words of rows g, g + 8 in atoms 0 and 1 (sq[s][2 a + 0, 1])
      uint32_t wq[SC][8], sq[SC][4];
#pragma unroll
      for (int s = 0; s < SC; ++s) {
        const int ws = wc * SC + s;
        const uint32_t ss = sbase + kWBytes + sb + ((ws & 1) * 16 + g8) * 16 + (ws >> 1) * 4;
        ldsm_x4(wq[s], sw_o + sb + s * 1024);
        ldsm_x4(wq[s] + 4, sw_o2 + sb + s * 1024);
#pragma unroll
        for (int i = 0; i < 4; ++i) lds32v(sq[s] + i, ss + (i & 1) * 128 + (i >> 1) * 512);
      }
      uint32_t hacc[SC][NG][2];  // kF16Acc: the k128's FP16 sums
      if constexpr (kF16Acc) {
#pragma unroll
        for (int s = 0; s < SC; ++s)
#pragma unroll
          for (int gi = 0; gi < NG; ++gi) hacc[s][gi][0] = hacc[s][gi][1] = 0u;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (KT && j == 2 && hf) break;  // a tail of at most 64: k 0..63 only
        // the lane's k 8 tq..8 tq + 7 as bf16 pairs (k, k + 4), the weights' nibble pairs: the
        // activation's producers store each 8 values in that order (pair_k4)
        uint32_t bf[NG][4];
#pragma unroll
        for (int gi = 0; gi < NG; ++gi)
          lds128(bf[gi], ((j & 1) ? sa_o1 : sa_o0) + sb + gi * 8 * 256 + (j >> 1) * 128);
#pragma unroll
        for (int s = 0; s < SC; ++s) {
          const uint32_t wg = wq[s][2 * j], wg8 = wq[s][2 * j + 1], wh = wg >> 8, wh8 = wg8 >> 8;
          const uint32_t s2 =
              e4m3x2(sq[s][2 * (j >> 1)], sq[s][2 * (j >> 1) + 1], (j & 1) ? selO : selE);
          uint32_t a[4] = {mul_lo(nib_pair<0>(wg), s2), mul_hi(nib_pair<0>(wg8), s2),
                           mul_lo(nib_pair<1>(wg), s2), mul_hi(nib_pair<1>(wg8), s2)};
#pragma unroll
          for (int gi = 0; gi < NG; ++gi) {
            if constexpr (kF16Acc)
              mma_h(hacc[s][gi], a, bf[gi]);
            else
              mma_x(acc[s][gi], a, bf[gi]);
          }
          a[0] = mul_lo(nib_pair<0>(wh), s2);
          a[1] = mul_hi(nib_pair<0>(wh8), s2);
          a[2] = mul_lo(nib_pair<1>(wh), s2);
          a[3] = mul_hi(nib_pair<1>(wh8), s2);
#pragma unroll
          for (int gi = 0; gi < NG; ++gi) {
            if constexpr (kF16Acc)
              mma_h(hacc[s][gi], a, bf[gi] + 2);
            else
              mma_x(acc[s][gi], a, bf[gi] + 2);
          }
        }
      }
      if constexpr (kF16Acc) {  // the k128's FP16 sums into the FP32 sums
#pragma unroll
        for (int s = 0; s < SC; ++s)
#pragma unroll
          for (int gi = 0; gi < NG; ++gi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hacc[s][gi][h]));
              acc[s][gi][2 * h] += f.x;
              acc[s][gi][2 * h + 1] += f.y;
            }
      }
    } else if constexpr (SC == 4) {
      // Four 16-column slots per warp (128 fp32 accumulators): a slot's weights (8 B) and scales (4
      // B) of one k32 are read one k32 ahead, not the whole k128 up front. Same operands, same MMA
      // order.
      static_assert(G <= 8 && R == 64 && STAGES == 2,
                    "SC 4 step: the k16 activation fragments of R 64, 2 stages");
      // VS (GEMM2 without a K tail): a slot's four scale words of the k128 are read
      // with one 16 B load, not one 4 B load per k32.
      constexpr bool kVS = ACT == 0 && !KT && VS;
      uint32_t wn[SC][2], sn[SC];
      uint32_t sc[SC][4];
      if constexpr (kVS) {
#pragma unroll
        for (int s = 0; s < SC; ++s) lds128(sc[s], ss_c + sb + s * 128);
      }
      auto load_ws = [&](int j2) {
#pragma unroll
        for (int s = 0; s < SC; ++s) {
          lds64v(wn[s], sw_c + sb + s * 512 + (j2 >> 1) * kHalfW + (j2 & 1) * 8);
          if constexpr (!kVS) lds32v(sn + s, ss_c + sb + s * 128 + j2 * 4);
        }
      };
      load_ws(0);
#pragma unroll
      for (int j2 = 0; j2 < 4; ++j2) {
        if (KT && j2 == 2 && hf) break;  // a 5120 B tail tile: k 0..63 only
        uint32_t wq[SC][2], sq[SC];
#pragma unroll
        for (int s = 0; s < SC; ++s) {
          wq[s][0] = wn[s][0];
          wq[s][1] = wn[s][1];
          if constexpr (!kVS) sq[s] = sn[s];
        }
        if (j2 < 3 && !(KT && j2 == 1 && hf)) load_ws(j2 + 1);
        // One ldmatrix x4 per 8-row group and k32: chunks 4 j2 .. 4 j2 + 3 of the row (both k16
        // halves; bf[gi] + 2 h is half h), in place of one x2 per half. Same fragments and MMA
        // order, half the ldmatrix instructions.
        uint32_t bf[NG][4];
#pragma unroll
        for (int gi = 0; gi < NG; ++gi)
          ldsm_x4(bf[gi], ((j2 & 1) ? sa_s1 : sa_s0) + sb + gi * 8 * AP + (j2 >> 1) * 128);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int s = 0; s < SC; ++s) {
            const uint32_t sw = kVS ? sc[s][j2] : sq[s];
            uint32_t a[4];
            dq4(wq[s][h], h ? u5_odd(sw) : u5_even(sw), a);
#pragma unroll
            for (int gi = 0; gi < NG; ++gi) mma_x(acc[s][gi], a, bf[gi] + 2 * h);
          }
        }
      }
    } else {
      uint32_t wq[SC][8], sq[SC][4];
#pragma unroll
      for (int s = 0; s < SC; ++s) {
        lds128(wq[s], sw_c + sb + s * 512);
        lds128(wq[s] + 4, sw_c + sb + s * 512 + kHalfW);
        lds128(sq[s], ss_c + sb + s * 128);
      }
#pragma unroll
      for (int j2 = 0; j2 < 4; ++j2) {
        if (KT && j2 == 2 && hf) break;  // a 5120 B tail tile: k 0..63 only
        constexpr bool half_fragment = G > 8 || (R == 64 && STAGES == 2);
        uint32_t bf[NG][half_fragment ? 2 : 4];
        auto load_activation = [&](int h) {
#pragma unroll
          for (int gi = 0; gi < NG; ++gi) {
            if constexpr (half_fragment) {
              const uint32_t address =
                  (R == 96 && STAGES == 2 && G1E
                       ? sa_base_hf + gi * 8 * AP
                       : sbase + NC * kRec + (wt * TW + gi * 8 + (lane & 7)) * AP) +
                  (((((lane >> 3) & 1) + 2 * h + 4 * j2) ^ (lane & 7)) * 16);
              ldsm_x2(bf[gi], address + sb);
            } else if constexpr (SWZ) {
              ldsm_x4(bf[gi], ((j2 & 1) ? sa_s1 : sa_s0) + sb + gi * 8 * AP + (j2 >> 1) * 128);
            } else {
              ldsm_x4(bf[gi], sa_c + sb + gi * 8 * kActPitch + j2 * 64);
            }
          }
        };
        if constexpr (!half_fragment) load_activation(0);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if constexpr (half_fragment) load_activation(h);
#pragma unroll
          for (int s = 0; s < SC; ++s) {
            uint32_t a[4];
            dq4<R == 96 && STAGES == 2 && G1E>(wq[s][j2 * 2 + h],
                                               h ? u5_odd(sq[s][j2]) : u5_even(sq[s][j2]), a);
#pragma unroll
            for (int gi = 0; gi < NG; ++gi)
              mma_x(acc[s][gi], a, bf[gi] + (half_fragment ? 0 : 2 * h));
          }
        }
      }
    }
  };

  if constexpr (SK >= 2) {
    // Grouped split-K (launch_gemm_ow): a group of gt consecutive tiles is gt S k-steps over c CTAs
    // (2 gt - 1, or all of them for one group of every tile); CTA jc runs steps
    // [ceil(jc gt S / c), ceil((jc + 1) gt S / c)) (a lone tile 2 CTAs, steps halved), segment by
    // segment over the tiles it crosses. Tile t's partial sums go
    // to ws [tile - tbase][slot][SC G][NT] (float4), slot = CTA - the first CTA of the tile (at
    // most 3); the tile's last CTA to arrive adds them in slot (k) order, resets cnt[tile], writes
    // the tile. No CTA waits for another, so the CTAs need not be resident together.
    constexpr int kSlots = kSkSlots;
    // T tiles on P = gridDim.x CTAs. SK 2: W = (T - 1) / P whole waves, the tiles [0, W P) one a
    // CTA (tile = wave P + CTA, no partial sums), then the T' = T - W P of the tail (P / 2 < T' <=
    // P) as mode 1: ng = 2 T' - P groups of g tiles on 2 g - 1 CTAs. SK 3: one group of every tile
    // on all P, T <= 2 P
    const int T = nb * chunks, P = gridDim.x;
    const int W = SK == 2 ? (T - 1) / P : 0;
    const int tbase = W * P, Tt = T - tbase;  // the tail's first tile, its tiles
    const int ng = SK == 2 ? 2 * Tt - P : 1;
    const int gt = SK == 2 ? min(Tt / ng, 3) : Tt;
    const int cg = SK == 2 ? 2 * gt - 1 : P;
#pragma unroll 1
    for (int wave = 0; wave <= W; ++wave) {
      int c = 2, tg = 1, jc = 0, tile0 = 0, x = blockIdx.x;
      if (wave < W) {  // a whole tile: one CTA, all its k-steps
        c = 1;
        tile0 = wave * P + x;
      } else if (x < ng * cg) {
        c = cg;
        tg = gt;
        tile0 = tbase + x / cg * gt;
        jc = x % cg;
      } else {
        x -= ng * cg;
        tile0 = tbase + ng * gt + x / 2;
        jc = x & 1;
      }
      const int GU = tg * S;
      int u0 = (jc * GU + c - 1) / c;
      const int u1 = ((jc + 1) * GU + c - 1) / c;
      while (u0 < u1) {
        const int t = u0 / S, tile = tile0 + t;
        iks = u0 - t * S;
        nk = min(u1 - t * S, S) - iks;
        ib = tile / chunks;
        iw = (tile % chunks) * S;
        islot = 0;
        load_block();
#pragma unroll
        for (int s = 0; s < SC; ++s)
#pragma unroll
          for (int gi = 0; gi < G; ++gi)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[s][gi][q] = 0.f;
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) {
          if (i < nk) issue();
          flashinfer::cp_async::commit_group();
        }
        uint32_t cslot = 0;
        const int nq = SC == 1 ? 1 : min(Q, (max(0, p.block_rows[ib] - wt * TW) * Q + TW - 1) / TW);
        if constexpr (USW) {
          // the k loop once for a whole tile (nq >= Q: every step is G groups) and once as below,
          // so the nq switch is not taken a k-step
          auto kloop = [&](auto full) {
            for (int u = 0; u < nk; ++u) {
              flashinfer::cp_async::wait_group<STAGES - 2>();
              __syncthreads();
              if (u + STAGES - 1 < nk) issue();
              flashinfer::cp_async::commit_group();
              const uint32_t sb = cslot;
              cslot = cslot + kStage == kRing ? 0u : cslot + kStage;
              if constexpr (decltype(full)::value) {
                step(std::integral_constant<int, G>{}, sb, false);
              } else {
                // clang-format off
#define W4A16_STEP(n) case n: if constexpr (n < Q) { \
              step(std::integral_constant<int, n * G / Q>{}, sb, false); break; } [[fallthrough]];
              switch (nq) {
                case 0: break;
                W4A16_STEP(1) W4A16_STEP(2) W4A16_STEP(3) W4A16_STEP(4) W4A16_STEP(5) W4A16_STEP(6)
                W4A16_STEP(7) W4A16_STEP(8) W4A16_STEP(9) W4A16_STEP(10) W4A16_STEP(11)
                default: step(std::integral_constant<int, G>{}, sb, false);
              }
#undef W4A16_STEP
                // clang-format on
              }
            }
          };
          if (nq >= Q)
            kloop(std::true_type{});
          else
            kloop(std::false_type{});
        } else {
          for (int u = 0; u < nk; ++u) {
            flashinfer::cp_async::wait_group<STAGES - 2>();
            __syncthreads();
            if (u + STAGES - 1 < nk) issue();
            flashinfer::cp_async::commit_group();
            const uint32_t sb = cslot;
            cslot = cslot + kStage == kRing ? 0u : cslot + kStage;
            // clang-format off
#define W4A16_STEP(n) case n: if constexpr (n < Q) { \
        step(std::integral_constant<int, n * G / Q>{}, sb, false); break; } [[fallthrough]];
        switch (nq) {
          case 0: break;
          W4A16_STEP(1) W4A16_STEP(2) W4A16_STEP(3) W4A16_STEP(4) W4A16_STEP(5) W4A16_STEP(6)
          W4A16_STEP(7) W4A16_STEP(8) W4A16_STEP(9) W4A16_STEP(10) W4A16_STEP(11)
          default: step(std::integral_constant<int, G>{}, sb, false);
        }
#undef W4A16_STEP
            // clang-format on
          }
        }
        const int first = t * S * c / GU, last = ((t + 1) * S - 1) * c / GU;
        const int nct = last - first + 1, slot = jc - first;
        // the tail's tiles only (tile >= tbase) are split: a whole tile forms no ws pointer
        float4* ws4 = nct == 1 ? nullptr
                               : reinterpret_cast<float4*>(p.ws) +
                                     static_cast<long>(tile - tbase) * kSlots * SC * G * NT;
        bool fin = nct == 1;  // the tile's only CTA: its sum is the tile, no partial sums
        if (fin) {
#pragma unroll
          for (int s = 0; s < SC; ++s)
#pragma unroll
            for (int gi = 0; gi < G; ++gi)
#pragma unroll
              for (int k = 0; k < 4; ++k) acc[s][gi][k] += 0.f;  // 0 + the slot's sum, as below
        } else {
#pragma unroll
          for (int s = 0; s < SC; ++s)
#pragma unroll
            for (int gi = 0; gi < G; ++gi)
              __stcg(ws4 + (static_cast<long>(slot) * SC * G + s * G + gi) * NT + tid,
                     make_float4(acc[s][gi][0], acc[s][gi][1], acc[s][gi][2], acc[s][gi][3]));
          __syncthreads();
          int arrived = 0;
          if (tid == 0)
            asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                         : "=r"(arrived)
                         : "l"(p.cnt + (tile - tbase))
                         : "memory");
          fin = __syncthreads_or(tid == 0 && arrived == nct - 1);
        }
        if (fin) {
          if (nct > 1) {
#pragma unroll
            for (int s = 0; s < SC; ++s)
#pragma unroll
              for (int gi = 0; gi < G; ++gi)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[s][gi][k] = 0.f;
            for (int z = 0; z < nct; ++z) {
              float4 v[SC][G];
#pragma unroll
              for (int s = 0; s < SC; ++s)
#pragma unroll
                for (int gi = 0; gi < G; ++gi)
                  v[s][gi] = __ldcg(ws4 + (static_cast<long>(z) * SC * G + s * G + gi) * NT + tid);
#pragma unroll
              for (int s = 0; s < SC; ++s)
#pragma unroll
                for (int gi = 0; gi < G; ++gi) {
                  acc[s][gi][0] += v[s][gi].x;
                  acc[s][gi][1] += v[s][gi].y;
                  acc[s][gi][2] += v[s][gi].z;
                  acc[s][gi][3] += v[s][gi].w;
                }
            }
            if (tid == 0) p.cnt[tile - tbase] = 0;
          }
          write_tile(ib, tile % chunks, acc);
        }
        u0 = (t + 1) * S;
        if (u0 < u1) {  // the ring, the staging are reused: every copy landed, every warp past them
          flashinfer::cp_async::wait_group<0>();
          __syncthreads();
        }
      }
      if (wave < W) {  // the next wave reuses them likewise
        flashinfer::cp_async::wait_group<0>();
        __syncthreads();
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) {
    if (i < nk) issue();
    flashinfer::cp_async::commit_group();
  }
  if constexpr (PT && ACT) {
    // GEMM1's row scales, the reference's FTZ alpha s_t (padding rows 0; kExt gated: s_t, each
    // half its own alpha), read by write_tile past the k loop's barriers
    if (has_act && aq == 0)
#pragma unroll
      for (int j = 0; j < RJ; ++j)
        reinterpret_cast<float*>(smem + kRing)[ar + RP * j] =
            kExt && ACT == 1 ? pt_s[j] : mul_ftz(pt_a, pt_s[j]);
  }
  uint32_t cslot = 0;
  const int tile = blockIdx.x;
  // quarters of this warp's TW rows that hold a real row of the tile's block
  const int nq =
      SC == 1 ? 1 : min(Q, (max(0, p.block_rows[tile / chunks] - wt * TW) * Q + TW - 1) / TW);
  if constexpr (USW) {
    // the k loop once for a whole tile (nq >= Q) and once as below (see SK >= 2)
    auto kloop = [&](auto full) {
      for (int u = 0; u < nk; ++u) {
        flashinfer::cp_async::wait_group<STAGES - 2>();
        __syncthreads();
        if (u + STAGES - 1 < nk) issue();
        flashinfer::cp_async::commit_group();
        const uint32_t sb = cslot;
        cslot = cslot + kStage == kRing ? 0u : cslot + kStage;
        bool hf = false;
        if constexpr (KT) hf = half && u == S - 1;
        if constexpr (MX && KT) mx_nj = u == S - 1 ? (F8 ? kra : kr) / 32 : 4;
        if constexpr (decltype(full)::value) {
          step(std::integral_constant<int, G>{}, sb, hf);
        } else {
          // clang-format off
#define W4A16_STEP(n) case n: if constexpr (n < Q) { \
          step(std::integral_constant<int, n * G / Q>{}, sb, hf); break; } [[fallthrough]];
          switch (nq) {
            case 0: break;
            W4A16_STEP(1) W4A16_STEP(2) W4A16_STEP(3) W4A16_STEP(4) W4A16_STEP(5) W4A16_STEP(6)
            W4A16_STEP(7) W4A16_STEP(8) W4A16_STEP(9) W4A16_STEP(10) W4A16_STEP(11)
            default: step(std::integral_constant<int, G>{}, sb, hf);
          }
#undef W4A16_STEP
          // clang-format on
        }
      }
    };
    if (nq >= Q)
      kloop(std::true_type{});
    else
      kloop(std::false_type{});
  } else {
    for (int u = 0; u < nk; ++u) {
      flashinfer::cp_async::wait_group<STAGES - 2>();
      __syncthreads();
      if (u + STAGES - 1 < nk) issue();
      flashinfer::cp_async::commit_group();
      const uint32_t sb = cslot;
      cslot = cslot + kStage == kRing ? 0u : cslot + kStage;
      bool hf = false;
      if constexpr (KT) hf = half && u == S - 1;
      if constexpr (MX && KT) mx_nj = u == S - 1 ? (F8 ? kra : kr) / 32 : 4;
      // clang-format off
#define W4A16_STEP(n) case n: if constexpr (n < Q) { \
        step(std::integral_constant<int, n * G / Q>{}, sb, hf); break; } [[fallthrough]];
    switch (nq) {
      case 0: break;
      W4A16_STEP(1) W4A16_STEP(2) W4A16_STEP(3) W4A16_STEP(4) W4A16_STEP(5) W4A16_STEP(6)
      W4A16_STEP(7) W4A16_STEP(8) W4A16_STEP(9) W4A16_STEP(10) W4A16_STEP(11)
      default: step(std::integral_constant<int, G>{}, sb, hf);
    }
#undef W4A16_STEP
      // clang-format on
    }
  }
  if constexpr (SK == 1) {
    // split y's partial sums at ws [tile][y][SC G][NT] (float4); the tile's last CTA to arrive
    // adds the splits in split order (deterministic), resets cnt[tile] and writes the tile
    const int y = blockIdx.y, spl = gridDim.y;
    float4* ws4 = reinterpret_cast<float4*>(p.ws) + static_cast<long>(tile) * spl * SC * G * NT;
#pragma unroll
    for (int s = 0; s < SC; ++s)
#pragma unroll
      for (int gi = 0; gi < G; ++gi)
        __stcg(ws4 + (static_cast<long>(y) * SC * G + s * G + gi) * NT + tid,
               make_float4(acc[s][gi][0], acc[s][gi][1], acc[s][gi][2], acc[s][gi][3]));
    __syncthreads();
    int arrived = 0;
    if (tid == 0)
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                   : "=r"(arrived)
                   : "l"(p.cnt + tile)
                   : "memory");
    if (!__syncthreads_or(tid == 0 && arrived == spl - 1)) return;
    if constexpr (R == 64) {
      // every split incl. this CTA's own is read back from ws (the own partial was stored above), a
      // split's SC G loads in flight together; the sum starts at 0 and runs z = 0..spl-1
#pragma unroll
      for (int s = 0; s < SC; ++s)
#pragma unroll
        for (int gi = 0; gi < G; ++gi)
#pragma unroll
          for (int k = 0; k < 4; ++k) acc[s][gi][k] = 0.f;
      for (int z = 0; z < spl; ++z) {
        float4 v[SC][G];
#pragma unroll
        for (int s = 0; s < SC; ++s)
#pragma unroll
          for (int gi = 0; gi < G; ++gi)
            v[s][gi] = __ldcg(ws4 + (static_cast<long>(z) * SC * G + s * G + gi) * NT + tid);
#pragma unroll
        for (int s = 0; s < SC; ++s)
#pragma unroll
          for (int gi = 0; gi < G; ++gi) {
            acc[s][gi][0] += v[s][gi].x;
            acc[s][gi][1] += v[s][gi].y;
            acc[s][gi][2] += v[s][gi].z;
            acc[s][gi][3] += v[s][gi].w;
          }
      }
    } else {
#pragma unroll
      for (int s = 0; s < SC; ++s)
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
          float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int z = 0; z < spl; ++z) {
            const float4 v =
                z == y ? make_float4(acc[s][gi][0], acc[s][gi][1], acc[s][gi][2], acc[s][gi][3])
                       : __ldcg(ws4 + (static_cast<long>(z) * SC * G + s * G + gi) * NT + tid);
            t.x += v.x;
            t.y += v.y;
            t.z += v.z;
            t.w += v.w;
          }
          acc[s][gi][0] = t.x;
          acc[s][gi][1] = t.y;
          acc[s][gi][2] = t.z;
          acc[s][gi][3] = t.w;
        }
    }
    if (tid == 0) p.cnt[tile] = 0;
  }
  if constexpr (FQ && ACT != 0) {
    write_tile_fq(tile / chunks, tile % chunks, acc, cslot);
  } else {
    write_tile(tile / chunks, tile % chunks, acc);
    if constexpr (FQ) fin_chunk<NT, NC * kTileN, kRing>(p, tile % chunks, nb);
  }
}

template <int R, int WC, int NW, int ACT, int STAGES, bool KT, int NC = 1, bool G1E = false,
          bool Q12F = false, bool VS = false, bool FQ = false, bool PT = false>
__global__ void __launch_bounds__(NW * 32) gemm(GemmParamsT<FQ> p) {
  gemm_body<R, WC, NW, ACT, STAGES, KT, NC, G1E, Q12F, VS, FQ, PT>(p);
}

// OW: the modules without epilogue extensions (no ACT) hold the dense GEMMs, gemm_fp4 (mm_fp4; a
// 16-bit a is quantized in its prep) and gemm_fp8 (mm_fp8, bmm_fp8; F8 3: mm_fp16_fp8), prep_fp8.
#if !defined(W4A16_SM80_ACT)
#define W4A16_SM80_OW
// SK: split over K, gridDim.y splits, p.ws / p.cnt its partial sums and arrival counts; SK 2, 3:
// the grouped split, mode 1, 2 (gemm_body)
template <int R, int WC, int NW, int STAGES, bool KT, bool MX = false, bool SH = false, int F8 = 0,
          bool GW = false, int SK = 0, bool USW = false>
__global__ void __launch_bounds__(NW * 32) gemm_ow(GemmParamsT<false, true, MX, F8> p) {
  gemm_body<R, WC, NW, 0, STAGES, KT, 1, false, false, false, false, false, true, MX, SH, F8, GW,
            SK, USW>(p);
}

// The grouped split-K mode 2 (SK 3) of the FP16-accumulate modules, its own entry for its register
// cap: 208 (it needs 203; mode 1's need 235 / 238, so it keeps its own, uncapped), a cap and
// __launch_bounds__ not on one kernel.
template <int R, int WC, int NW, int STAGES>
__global__ void __maxnreg__(208) gemm_ow_sk3_f16(GemmParamsT<false, true, false, 0> p) {
  gemm_body<R, WC, NW, 0, STAGES, false, 1, false, false, false, false, false, true, false, false,
            0, false, 3, false>(p);
}

// gemm_fp8's input: the threads stride over the routing of b batches of bm rows to blocks of R
// (block blk: batch blk / nbb, its rows (blk % nbb) R ..; meta and rowmap as prep's), then over x
// [b bm][K] FP8 (F8A 1: E4M3, 2: E5M2) restored times 2^112 into x_out [b bm][kp] BF16, a k32 group
// stored as gemm_fp8 reads it (position 8 t + 4 h + j: k 16 h + 4 t + {0, 2, 1, 3}[j]), zeros past
// K (K % 16 == 0). F8A 0 (F8 3's): x [b bm][K] XT, moved as it is.
template <int F8A>
__global__ void prep_fp8(const void* __restrict__ xv, XT* __restrict__ xo, int* __restrict__ meta,
                         int* __restrict__ rowmap, int max_blocks, int R, int nbb, long tokens,
                         int bm, int K, int kp) {
  const long n = static_cast<long>(gridDim.x) * blockDim.x;
  const long i0 = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int nblocks = bm ? static_cast<int>(tokens / bm) * nbb : 0;
  if (i0 == 0) meta[0] = nblocks;
  for (long i = i0; i < static_cast<long>(nblocks) * R; i += n) {
    const int blk = static_cast<int>(i / R), r = static_cast<int>(i % R);
    const int row = (blk % nbb) * R + r;
    rowmap[i] = row < bm ? (blk / nbb) * bm + row : -1;
    if (r == 0) {
      meta[1 + blk] = blk / nbb;
      meta[1 + max_blocks + blk] = min(R, bm - row);
    }
  }
  const int gk = kp / 32;
  for (long u = i0; u < tokens * gk * 4; u += n) {  // (token, k32 group G, t)
    const int t = static_cast<int>(u & 3), G = static_cast<int>((u >> 2) % gk);
    const long tok = (u >> 2) / gk;
    if constexpr (F8A == 0) {  // XT k .. k + 3 (8 B): the pairs (k, k + 2), (k + 1, k + 3)
      const XT* xr = static_cast<const XT*>(xv) + tok * K + 32 * G + 4 * t;
      uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int h = 0; h < 2; ++h)
        if (h == 0 || 32 * G + 16 < K) {
          const uint2 w = *reinterpret_cast<const uint2*>(xr + 16 * h);
          o[2 * h] = __byte_perm(w.x, w.y, 0x5410);
          o[2 * h + 1] = __byte_perm(w.x, w.y, 0x7632);
        }
      *reinterpret_cast<uint4*>(xo + tok * kp + 32 * G + 8 * t) =
          make_uint4(o[0], o[1], o[2], o[3]);
      continue;
    }
    const uint8_t* xr = static_cast<const uint8_t*>(xv) + tok * K + 32 * G + 4 * t;
    const uint32_t v[2] = {*reinterpret_cast<const uint32_t*>(xr),
                           32 * G + 16 < K ? *reinterpret_cast<const uint32_t*>(xr + 16) : 0u};
    // f8_bf16x2: the value times 2^-120 (E4M3) or 2^-112 (E5M2), in two exact steps to 2^112
    constexpr float sc = F8A == 1 ? 0x1p116f : 0x1p112f;
    uint32_t o[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t w[2];
      f8_bf16x2<F8A, true>(v[h], w[0], w[1]);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(
            __uint_as_float(w[c] << 16) * sc * sc, __uint_as_float(w[c] & 0xFFFF0000u) * sc * sc);
        o[2 * h + c] = *reinterpret_cast<const uint32_t*>(&b);
      }
    }
    *reinterpret_cast<uint4*>(xo + tok * kp + 32 * G + 8 * t) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}
#endif

// Per-token NVFP4 GEMM2 input (PT): the real rows of GEMM1's blocked output y [nb x R][kb x 16]
// quantized as nvfp4QuantAndPerTokenScaleKernel (a thread per 16-value block, a row on whole warps:
// the row's maximum |y|, its token scale s_r under gs[0] (null: the recipe's base inverse scale),
// pt_scales) and restored in place; rs[b R + r] = alpha2[e] x s_r (FTZ, as nvfp4RowScalesKernel),
// alpha2 = out2[e] x out1[e] rounded as torch's product (out1 [E] or [1]: o1s 1 or 0; null:
// out2[e]). CTA (b, z) holds rows z rpc .. z rpc + rpc - 1 of block b. FO (row_quant_fo,
// W4A16_SM80_ACT modules): also SM100's fc2_input_out: row rowmap[b R + r] = f < entries receives
// codes [f][kb x 8 B], E4M3 block scales [f][kb] and token scale [f], rows ld >= kb blocks apart (a
// padded intermediate size). F8 (row_fp8): per-row FP8 (fp8_row) in place of NVFP4, rs[b R + r] =
// out2[e] / q.
struct Fc2Out {
  const int* rowmap;
  uint8_t* codes;
  uint8_t* sf;
  float* ts;
  int entries, ld;
};
template <bool FO, bool F8 = false>
__device__ __forceinline__ void row_quant_body(XT* y, const int* __restrict__ meta, int max_blocks,
                                               int R, int kb, const float* __restrict__ out2,
                                               const float* __restrict__ out1, int o1s,
                                               const float* __restrict__ gs, float* __restrict__ rs,
                                               Fc2Out const& fo) {
  namespace tk = tensorrt_llm::kernels;
  __shared__ float wmax[32];
  const int b = blockIdx.x, kbp = (kb + 31) & ~31, rpc = blockDim.x / kbp;
  if (b >= meta[0]) return;  // the CTA's block is past the count, or its rows are padding
  const int rows = meta[1 + max_blocks + b], r = blockIdx.y * rpc + threadIdx.x / kbp;
  if (static_cast<int>(blockIdx.y) * rpc >= rows) return;
  const int j = threadIdx.x % kbp, warp = threadIdx.x >> 5;
  const bool live = r < rows && j < kb;
  const int e = meta[1 + b];
  const float a2 = out1 ? __fmul_rn(__ldg(out2 + e), __ldg(out1 + e * o1s)) : __ldg(out2 + e);
  const long i = (static_cast<long>(b) * R + r) * kb + j;
  tk::PackedVec<XT, 16> v;
  uint4* src = reinterpret_cast<uint4*>(y) + 2 * i;
  reinterpret_cast<uint4*>(&v)[0] = live ? src[0] : make_uint4(0, 0, 0, 0);
  reinterpret_cast<uint4*>(&v)[1] = live ? src[1] : make_uint4(0, 0, 0, 0);
  if constexpr (F8 && kF16) {  // GEMM1's FP16 overflow saturates (SM90 quantizes it in FP32)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 f = x2_f(v.elts[k]);
      v.elts[k] = to_x2(isinf(f.x) ? copysignf(65504.f, f.x) : f.x,
                        isinf(f.y) ? copysignf(65504.f, f.y) : f.y);
    }
  }
  XT2 m2 = to_x2(0.f);
#pragma unroll
  for (int k = 0; k < 8; ++k) m2 = __hmax2(m2, __habs2(v.elts[k]));
  float m = fmaxf(0.f, static_cast<float>(__hmax(m2.x, m2.y)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) wmax[warp] = m;
  __syncthreads();
  if (!live) return;
  const int w0 = threadIdx.x / kbp * kbp / 32;
  for (int w = w0; w < w0 + kbp / 32; ++w) m = fmaxf(m, wmax[w]);
  if constexpr (F8) {
    const float s = fp8_row(v, m, src);
    if (j == 0) rs[static_cast<long>(b) * R + r] = mul_ftz(a2, s);
    return;
  }
  const float2 sr = pt_scales(m, gs ? __ldg(gs) : 1.f / (kE4M3Max * 6.f));
  uint8_t sf;
  const uint64_t c = fp4_cvt(v, sr.y, &sf, m);
  uint4 o[2];
  restore_nvfp4x8(static_cast<uint32_t>(c), sf, reinterpret_cast<uint32_t*>(o));
  restore_nvfp4x8(static_cast<uint32_t>(c >> 32), sf, reinterpret_cast<uint32_t*>(o + 1));
  src[0] = o[0];
  src[1] = o[1];
  if (j == 0) rs[static_cast<long>(b) * R + r] = tk::nvfp4_quantize_mul(a2, sr.x);
  if constexpr (FO) {
    const int f = fo.rowmap[static_cast<long>(b) * R + r];
    if (static_cast<unsigned>(f) < static_cast<unsigned>(fo.entries)) {
      const long o = static_cast<long>(f) * fo.ld + j;
      reinterpret_cast<uint2*>(fo.codes)[o] =
          make_uint2(static_cast<uint32_t>(c), static_cast<uint32_t>(c >> 32));
      fo.sf[o] = sf;
      if (j == 0) fo.ts[f] = sr.x;
    }
  }
}
__global__ void __launch_bounds__(1024)
    row_quant(XT* y, const int* __restrict__ meta, int max_blocks, int R, int kb,
              const float* __restrict__ out2, const float* __restrict__ out1, int o1s,
              const float* __restrict__ gs, float* __restrict__ rs) {
  row_quant_body<false>(y, meta, max_blocks, R, kb, out2, out1, o1s, gs, rs, Fc2Out{});
}
#ifdef W4A16_SM80_ACT
__global__ void __launch_bounds__(1024)
    row_quant_fo(XT* y, const int* __restrict__ meta, int max_blocks, int R, int kb,
                 const float* __restrict__ out2, const float* __restrict__ out1, int o1s,
                 const float* __restrict__ gs, float* __restrict__ rs, Fc2Out fo) {
  row_quant_body<true>(y, meta, max_blocks, R, kb, out2, out1, o1s, gs, rs, fo);
}
__global__ void __launch_bounds__(1024)
    row_fp8(XT* y, const int* __restrict__ meta, int max_blocks, int R, int kb,
            const float* __restrict__ out2, float* __restrict__ rs) {
  row_quant_body<false, true>(y, meta, max_blocks, R, kb, out2, nullptr, 0, nullptr, rs, Fc2Out{});
}
// GEMM2 input FQ F (W4A16_SM80_ACT modules): the real rows of y, times inv[e] if given (rounded to
// XT), quantized in place on row_quant's blocks and restored to code x scale: F 1 MXFP8 and F 2
// MXFP4 under E8M0 scales per 32 values (cvt_warp_fp16_to_mxfp8, cvt_warp_fp16_to_fp4 UE8M0), F 3
// FP8 E4M3 (saturated). Exact in BF16 (FP16: in its range).
template <int F>
__global__ void __launch_bounds__(1024) row_mx(XT* y, const int* __restrict__ meta, int max_blocks,
                                               int R, int kb, const float* __restrict__ inv) {
  namespace tk = tensorrt_llm::kernels;
  const int b = blockIdx.x, kbp = (kb + 31) & ~31, rpc = blockDim.x / kbp;
  if (b >= meta[0]) return;
  const int rows = meta[1 + max_blocks + b], r = blockIdx.y * rpc + threadIdx.x / kbp;
  if (static_cast<int>(blockIdx.y) * rpc >= rows) return;
  const int j = threadIdx.x % kbp;
  const bool live = r < rows && j < kb;
  uint4* src = reinterpret_cast<uint4*>(y) + 2 * ((static_cast<long>(b) * R + r) * kb + j);
  tk::PackedVec<XT, 16> v;
  reinterpret_cast<uint4*>(&v)[0] = live ? src[0] : make_uint4(0, 0, 0, 0);
  reinterpret_cast<uint4*>(&v)[1] = live ? src[1] : make_uint4(0, 0, 0, 0);
  if (inv) {
    const float s = __ldg(inv + meta[1 + b]);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 f = x2_f(v.elts[k]);
      v.elts[k] = to_x2(__fmul_rn(f.x, s), __fmul_rn(f.y, s));
    }
  }
  uint8_t sf = 127;
  float q[16];
  if constexpr (F == 2) {
    const uint64_t c = tk::cvt_warp_fp16_to_fp4<XT, 32, 16, true>(v, 1.f, &sf);
#pragma unroll
    for (int k = 0; k < 16; ++k) q[k] = tk::e2m1_to_fp32_sw(static_cast<uint32_t>(c >> 4 * k));
  } else {
    uint4 c;
    if constexpr (F == 1) {
      c = tk::cvt_warp_fp16_to_mxfp8<XT, 32, 16>(v, &sf);
    } else {
      float2 f[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        f[k] = x2_f(v.elts[k]);
        f[k] =
            make_float2(fminf(fmaxf(f[k].x, -448.f), 448.f), fminf(fmaxf(f[k].y, -448.f), 448.f));
      }
      c = tk::fp32_vec_to_e4m3(f);
    }
    const uint8_t* e = reinterpret_cast<const uint8_t*>(&c);
#pragma unroll
    for (int k = 0; k < 16; ++k) q[k] = tk::e4m3_to_fp32_sw(e[k]);
  }
  if (!live) return;
  const float s = __uint_as_float(static_cast<uint32_t>(sf) << 23);  // 2^(sf - 127); 0: zeros
  uint4 o[2];
  XT2* o2 = reinterpret_cast<XT2*>(o);
#pragma unroll
  for (int k = 0; k < 8; ++k) o2[k] = to_x2(q[2 * k] * s, q[2 * k + 1] * s);
  src[0] = o[0];
  src[1] = o[1];
}
#endif

// NVFP4 input restored to BF16 for GEMM1 (W4A4): CTAs from cta0 on, each thread one 16-value
// block of x [tokens][K / 2] (E2M1 pairs) with its E4M3 scale sf: [tokens][sf_pitch], or with
// swizzled the 128x4 swizzled layout (sf_pitch = K / 64 tiles of 128 rows x 4 scales).
struct DqArgs {
  const uint8_t* x;                // E2M1 pairs, or (gs) the XT input
  const uint8_t* sf;               // its E4M3 scales (not with gs)
  const float* gs;                 // XT input: the global scale it is quantized under here
  XT* out;                         // [tokens][K]
  int blocks, kb, sf_pitch, cta0;  // tokens x K / 16, K / 16
  int kbi;                         // KP (dense prep): the input row's blocks, <= kb
  bool swizzled;
  const int* lut;  // prep<R, DQ, true>: ids are slots, lut[slot] their experts
  int* cnt;        // prep (R < 64): the kFinCnt GEMM2 sum counters to zero, or null
  int ncnt;        // prep_dense: zeroes cnt[0, ncnt), split > 1's arrival counts
  float* ts;       // DQ 3 (per-token BF16 input): [tokens] the token scales s_t, written
  // DQ 4 (gs [E]): out row f = token * top_k + slot, x's row token under gs[ids[f]]
  const int* ids;
  int top_k, num_experts;
};
// Past 128 bytes, prep loads DqArgs's fields inside the restores' loop, which then spills.
static_assert(sizeof(DqArgs) <= 128, "DqArgs past 128 bytes spills prep");

// The GEMM alphas [2][E], or null: num1[e] / den1[0], then num2[e] / den2[0]. A parameter apart
// from DqArgs, which they would push past 128 bytes.
struct AlArgs {
  float* al;
  const float *num1, *num2, *den1, *den2;
};

// The first CTA's GEMM alphas, IEEE as torch's division.
__device__ __forceinline__ void prep_alphas(AlArgs const& a, int E) {
  if (!a.al) return;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    // Load all four first: else num2 and den2 load after the first store, which may alias them.
    const float n1 = a.num1[e], n2 = a.num2[e], d1 = *a.den1, d2 = *a.den2;
    a.al[e] = __fdiv_rn(n1, d1);
    a.al[E + e] = __fdiv_rn(n2, d2);
  }
}

// Scale g of token t: [tokens][sf_pitch], or 128x4 swizzled (sf_pitch tiles of 128 rows x 4),
// or (S8) 8x4 swizzled (sf_pitch tiles of 8 rows x 4).
template <bool S8 = false>
__device__ __forceinline__ long sf_index(DqArgs const& d, int t, int g) {
  if constexpr (S8) return (static_cast<long>(t / 8) * d.sf_pitch + g / 4) * 32 + t % 8 * 4 + g % 4;
  return d.swizzled ? (static_cast<long>(t / 128) * d.sf_pitch + g / 4) * 512 + t % 32 * 16 +
                          t % 128 / 32 * 4 + g % 4
                    : static_cast<long>(t) * d.sf_pitch + g;
}

// One token, BF16 input of at most kPairBlocks blocks (3 warps a scheduler): the recipe's
// two-thread form (PAIR), 8 values a thread and one shuffle for the block maximum, a shorter chain
// a thread. More blocks would make the second thread's scale issue cost more than the chain saves.
constexpr int kPairBlocks = 192;

// BF: the input is BF16, quantized first under d.gs (PE: per entry, DQ 4). S8: NVFP4 scales 8x4.
// PK: each 8 values in the OW NVFP4 step's order (pair_k4). ANY (the dense prep): PAIR whatever
// the block count, the host sizes the grid for 2 threads a block. KP (the dense prep of a 16-bit
// input row of kbi <= kb blocks): the row's blocks kbi .. kb - 1 restore 0, as a zero-padded K.
template <bool BF, bool PAIR = false, bool PE = false, bool S8 = false, bool PK = false,
          bool ANY = false, bool KP = false>
__device__ __forceinline__ void dequant_input(DqArgs const& d) {
  static_assert(!ANY || (PAIR && BF && !PE), "ANY: the pair form of a BF16 input");
  static_assert(!KP || (BF && !PAIR && !PE), "KP: the plain form of a 16-bit input");
  const int stride = (gridDim.x - d.cta0) * blockDim.x;
  [[maybe_unused]] float gs = BF && !PE ? __ldg(d.gs) : 0.f;
  if constexpr (PAIR) {
    // whole warps (full-mask shuffle); lanes past the end store nothing
    if (ANY || d.blocks <= kPairBlocks) {
      const int n = 2 * d.blocks;
      for (int u0 = (blockIdx.x - d.cta0) * blockDim.x + (threadIdx.x & ~31); u0 < n;
           u0 += stride) {
        const int u = u0 + (threadIdx.x & 31);
        tensorrt_llm::kernels::PackedVec<std::conditional_t<PK && kInBf16, __nv_bfloat16, XT>, 8> v;
        reinterpret_cast<uint4*>(&v)[0] =
            u < n ? __ldg(reinterpret_cast<const uint4*>(d.x) + u) : make_uint4(0, 0, 0, 0);
        uint8_t s;
        const uint32_t c = fp4_cvt(v, gs, &s);
        uint4 o;
        restore_nvfp4x8(c, s, reinterpret_cast<uint32_t*>(&o));
        if constexpr (PK) pair_k4(reinterpret_cast<uint32_t*>(&o));
        if (u < n) reinterpret_cast<uint4*>(d.out)[u] = o;
      }
      return;
    }
  }
  for (int i = (blockIdx.x - d.cta0) * blockDim.x + threadIdx.x; i < d.blocks; i += stride) {
    const int t = i / d.kb, j = i % d.kb;
    if constexpr (KP) {
      if (j >= d.kbi) {
        uint4* z = reinterpret_cast<uint4*>(d.out) + 2 * static_cast<long>(i);
        z[0] = z[1] = make_uint4(0, 0, 0, 0);
        continue;
      }
    }
    uint2 c;
    uint8_t s;
    if constexpr (BF) {  // the input quantizer's recipe (16 values a thread: no shuffle)
      // the dense prep (PK) of a W4A16_SM80_IO_BF16 module reads BF16
      tensorrt_llm::kernels::PackedVec<std::conditional_t<PK && kInBf16, __nv_bfloat16, XT>, 16> v;
      long xi = KP ? static_cast<long>(t) * d.kbi + j : i;
      if constexpr (PE) {  // entry t: its token's row, its expert's scale (other experts: 1)
        const int e = __ldg(d.ids + t);
        gs =
            static_cast<unsigned>(e) < static_cast<unsigned>(d.num_experts) ? __ldg(d.gs + e) : 1.f;
        xi = static_cast<long>(t / d.top_k) * d.kb + j;
      }
      const uint4* src = reinterpret_cast<const uint4*>(d.x) + 2 * xi;
      reinterpret_cast<uint4*>(&v)[0] = __ldg(src);
      reinterpret_cast<uint4*>(&v)[1] = __ldg(src + 1);
      const uint64_t codes = fp4_cvt(v, gs, &s);
      c = make_uint2(static_cast<uint32_t>(codes), static_cast<uint32_t>(codes >> 32));
    } else {
      c = __ldg(reinterpret_cast<const uint2*>(d.x) + i);
      s = d.sf[sf_index<S8>(d, t, j)];
    }
    uint4 o[2];
    restore_nvfp4x8(c.x, s, reinterpret_cast<uint32_t*>(o));
    restore_nvfp4x8(c.y, s, reinterpret_cast<uint32_t*>(o + 1));
    if constexpr (PK) {
      pair_k4(reinterpret_cast<uint32_t*>(o));
      pair_k4(reinterpret_cast<uint32_t*>(o + 1));
    }
    uint4* dst = reinterpret_cast<uint4*>(d.out) + 2 * static_cast<long>(i);
    dst[0] = o[0];
    dst[1] = o[1];
  }
}

// MX inputs (DQ 5 to 7, W4A16_SM80_ACT modules; FP16 no MXFP4) restored for GEMM1, a thread per
// 16-value block i: F 1 MXFP8 (E4M3 bytes [tokens][K]) and F 3 MXFP4 (E2M1 pairs [tokens][K / 2])
// under E8M0 scales per 32 values, laid out as NVFP4's; F 2 FP8 E4M3 alone, its per-tensor scale in
// GEMM1's alpha. Every product is exact in BF16 (FP16: in its range). RAW (DQ 9, W4A16_SM80_OW):
// MXFP4 without its scales, times 2^119; gemm_fp4 applies the E8M0 scales.
template <int F, bool RAW = false>
__device__ __forceinline__ void dequant_mx(DqArgs const& d) {
  namespace tk = tensorrt_llm::kernels;
  const int stride = (gridDim.x - d.cta0) * blockDim.x;
  for (int i = (blockIdx.x - d.cta0) * blockDim.x + threadIdx.x; i < d.blocks; i += stride) {
    float s = RAW ? 0x1p119f : 1.f;  // 2^(b - 127); byte 255 NaN
    if constexpr (F != 2 && !RAW) {
      const uint32_t b = d.sf[sf_index(d, i / d.kb, i % d.kb / 2)];
      s = __uint_as_float(b == 255 ? 0x7FFFFFFFu : b ? b << 23 : 1u << 22);
    }
    uint4 o[2];
    XT2* o2 = reinterpret_cast<XT2*>(o);
    if constexpr (F == 3) {
      const uint2 c = __ldg(reinterpret_cast<const uint2*>(d.x) + i);
      flashinfer::e2m1x8_to_16bx8<XT>(c.x, reinterpret_cast<uint32_t*>(o));
      flashinfer::e2m1x8_to_16bx8<XT>(c.y, reinterpret_cast<uint32_t*>(o + 1));
#pragma unroll
      for (int k = 0; k < 8; ++k) o2[k] = __hmul2(o2[k], to_x2(s));
    } else {
      const uint4 c = __ldg(reinterpret_cast<const uint4*>(d.x) + i);
      const uint8_t* q = reinterpret_cast<const uint8_t*>(&c);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        o2[k] = to_x2(tk::e4m3_to_fp32_sw(q[2 * k]) * s, tk::e4m3_to_fp32_sw(q[2 * k + 1]) * s);
    }
    uint4* dst = reinterpret_cast<uint4*>(d.out) + 2 * static_cast<long>(i);
    dst[0] = o[0];
    dst[1] = o[1];
  }
}

// Per-token BF16 input (DQ 3), as nvfp4QuantAndPerTokenScaleKernel: a thread per 16-value block,
// a token on whole warps (kb <= blockDim), blockDim / kbp tokens a pass. The token's maximum |x|
// (NaN ignored: any order), its token scale s_t under gs (the base inverse scale, pt_scales), its
// blocks quantized and restored; ts[t] = s_t. pt_max: 128 B of dynamic shared memory. F8 (DQ 8,
// x_fmt 4): per-token FP8 (fp8_row, gs unread), ts[t] = 1 / q.
template <bool F8 = false>
__device__ __forceinline__ void dequant_pt(DqArgs const& d) {
  namespace tk = tensorrt_llm::kernels;
  extern __shared__ float pt_max[];  // [warps] the warps' maxima
  const int kbp = (d.kb + 31) & ~31, tpp = blockDim.x / kbp, tokens = d.blocks / d.kb;
  const int lt = threadIdx.x / kbp, j = threadIdx.x % kbp, warp = threadIdx.x >> 5;
  [[maybe_unused]] const float gs = F8 ? 0.f : __ldg(d.gs);
  // the same t0 across the CTA: every thread reaches the barriers
  for (int t0 = (blockIdx.x - d.cta0) * tpp; t0 < tokens; t0 += (gridDim.x - d.cta0) * tpp) {
    const int t = t0 + lt;
    const bool live = lt < tpp && t < tokens && j < d.kb;
    const long i = static_cast<long>(t) * d.kb + j;
    tk::PackedVec<XT, 16> v;
    const uint4* src = reinterpret_cast<const uint4*>(d.x) + 2 * i;
    reinterpret_cast<uint4*>(&v)[0] = live ? __ldg(src) : make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(&v)[1] = live ? __ldg(src + 1) : make_uint4(0, 0, 0, 0);
    XT2 m2 = to_x2(0.f);
#pragma unroll
    for (int k = 0; k < 8; ++k) m2 = __hmax2(m2, __habs2(v.elts[k]));
    float m = fmaxf(0.f, static_cast<float>(__hmax(m2.x, m2.y)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) pt_max[warp] = m;
    __syncthreads();
    if constexpr (F8) {
      if (live) {
        for (int w = lt * kbp / 32; w < (lt + 1) * kbp / 32; ++w) m = fmaxf(m, pt_max[w]);
        const float s = fp8_row(v, m, reinterpret_cast<uint4*>(d.out) + 2 * i);
        if (j == 0) d.ts[t] = s;
      }
    } else if (live) {
      for (int w = lt * kbp / 32; w < (lt + 1) * kbp / 32; ++w) m = fmaxf(m, pt_max[w]);
      const float2 s = pt_scales(m, gs);
      uint8_t sf;
      const uint64_t c = fp4_cvt(v, s.y, &sf, m);
      uint4 o[2];
      restore_nvfp4x8(static_cast<uint32_t>(c), sf, reinterpret_cast<uint32_t*>(o));
      restore_nvfp4x8(static_cast<uint32_t>(c >> 32), sf, reinterpret_cast<uint32_t*>(o + 1));
      uint4* dst = reinterpret_cast<uint4*>(d.out) + 2 * i;
      dst[0] = o[0];
      dst[1] = o[1];
      if (j == 0) d.ts[t] = s.x;
    }
    __syncthreads();  // the next pass rewrites pt_max
  }
}

// An expert id outside [0, E) has no slot (as a negative one): -1.
__device__ __forceinline__ int slot_expert(int e, int E) { return e < E ? e : -1; }

// Two CTAs an SM (32 registers), one where the 4over6 recipe quantizes: its two candidates spill.
template <int DQ>
constexpr int kPrepCtas = k4over6 && DQ >= 2 ? 1 : 2;

// One-CTA prep: warp w < W counts entries [w Q, (w + 1) Q) per expert in its own table row.
// DQ: CTAs past the first restore the NVFP4 input instead (2: quantize the BF16 input first; 3:
// per token, dequant_pt; 4: per entry under its expert's scale; 5 to 7: dequant_mx; 8: per token
// FP8, dequant_pt<true>; 9: MXFP4 without its scales; 10: scales 8x4 swizzled).
// ONE (one token, M <= 32): a one-row block per entry in entry order, its experts being distinct;
// a BF16 input may take the PAIR restore.
template <int R, int DQ = 0, bool LUT = false, bool ONE = false>
__global__ void __launch_bounds__(1024, kPrepCtas<DQ>)
    prep(const int* __restrict__ ids, int M, int E, int W, int Q, int* nblocks, int* block_expert,
         int* block_rows, int* rowmap, DqArgs dq, AlArgs al) {
  if constexpr (DQ == 3 || DQ == 8) {
    if (blockIdx.x >= dq.cta0) {
      dequant_pt<DQ == 8>(dq);
      return;
    }
  } else if constexpr (DQ > 4 && DQ < 10) {
    if (blockIdx.x >= dq.cta0) {
      dequant_mx<DQ == 9 ? 3 : DQ - 4, DQ == 9>(dq);
      return;
    }
  } else if constexpr (DQ) {
    if (blockIdx.x >= dq.cta0) {
      dequant_input<DQ != 1 && DQ != 10, ONE && DQ == 2, DQ == 4, DQ == 10>(dq);
      return;
    }
  }
  if (dq.cnt && threadIdx.x < kFinCnt) dq.cnt[threadIdx.x] = 0;
  prep_alphas(al, E);
  if constexpr (ONE) {
    const int t = threadIdx.x;
    for (int i = t; i < M * R; i += blockDim.x)
      if (i % R) rowmap[i] = -1;
    if (t < 32) {
      const int e = t < M ? slot_expert(LUT ? dq.lut[ids[t]] : ids[t], E) : -1;
      const unsigned valid = __ballot_sync(0xffffffffu, e >= 0);  // a negative id has no slot
      const int b = __popc(valid & ((1u << t) - 1u));
      if (e >= 0) {
        block_expert[b] = e;
        block_rows[b] = 1;
        rowmap[b * R] = t;
      }
      if (t == 0) *nblocks = __popc(valid);
    }
    return;
  }
  extern __shared__ int sh[];
  int* tab = sh;          // [W][E]: warp w's entries of expert e, then its next rank
  int* cnt = sh + W * E;  // [E]
  int* off = cnt + E;     // [E] first block of each expert
  __shared__ int wsum[32];
  const int tid = threadIdx.x, nt = blockDim.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < W * E; i += nt) tab[i] = 0;
  __syncthreads();
  const int f0 = warp * Q, f1 = min(f0 + Q, M);
  if (warp < W) {
    for (int c = f0; c < f1; c += 32) {
      const int f = c + lane;
      const int e = f < f1 ? slot_expert(LUT ? dq.lut[ids[f]] : ids[f], E) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && lane == __ffs(peers) - 1) tab[warp * E + e] += __popc(peers);
      __syncwarp();  // the next 32 may give this expert another leader lane
    }
  }
  __syncthreads();
  // This thread's experts [e0, e1): counts, warp prefixes, blocks; contiguous
  // runs keep expert order.
  const int per = (E + 1023) / 1024;  // the host launches !ONE prep with 1024 threads
  const int e0 = min(tid * per, E), e1 = min(e0 + per, E);
  int v = 0;
  for (int e = e0; e < e1; ++e) {
    int c = 0;
    for (int w = 0; w < W; ++w) {
      const int t = tab[w * E + e];
      tab[w * E + e] = c;
      c += t;
    }
    cnt[e] = c;
    v += (c + R - 1) / R;
  }
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[warp] = x;
  __syncthreads();
  if (tid < 32) {
    int s = tid < static_cast<int>(nt >> 5) ? wsum[tid] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, s, o);
      if (tid >= o) s += y;
    }
    wsum[tid] = s;
  }
  __syncthreads();
  const int excl = x - v + (warp > 0 ? wsum[warp - 1] : 0);
  int b = excl;
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e], n = (c + R - 1) / R;
    off[e] = b;
    for (int bb = 0; bb < n; ++bb) {
      const int rows = min(R, c - bb * R);
      block_expert[b + bb] = e;
      block_rows[b + bb] = rows;
      for (int r = rows; r < R; ++r) rowmap[(b + bb) * R + r] = -1;
    }
    b += n;
  }
  if (tid == nt - 1) *nblocks = excl + v;
  __syncthreads();
  if (warp < W) {
    for (int c = f0; c < f1; c += 32) {
      const int f = c + lane;
      const int e = f < f1 ? slot_expert(LUT ? dq.lut[ids[f]] : ids[f], E) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0) {
        const int q = tab[warp * E + e] + __popc(peers & ((1u << lane) - 1u));
        rowmap[(off[e] + q / R) * R + q % R] = f;
      }
      __syncwarp();
      if (e >= 0 && lane == __ffs(peers) - 1) tab[warp * E + e] += __popc(peers);
      __syncwarp();
    }
  }
}

// Multi-CTA prep, the same blocks and rowmap as prep (entries of an expert in f order): CTA c of nC
// owns entries [c CH, (c + 1) CH). prepx_count: per-chunk expert counts pc[c][E]. prepx_scan (one
// CTA): pc becomes each chunk's first rank within its expert, blocks as in prep, off[e] = the
// expert's first block. prepx_place: prep's two passes over the chunk (warp w owns [f0 + w Q, f0 +
// (w + 1) Q)), ranks offset by the chunk's base.
template <int DQ = 0>
__global__ void __launch_bounds__(1024, kPrepCtas<DQ>)
    prepx_count(const int* __restrict__ ids, int M, int E, int CH, int* __restrict__ pc, DqArgs dq,
                AlArgs al) {
  if constexpr (DQ == 3 || DQ == 8) {
    if (blockIdx.x >= dq.cta0) {
      dequant_pt<DQ == 8>(dq);
      return;
    }
  } else if constexpr (DQ > 4 && DQ < 10) {
    if (blockIdx.x >= dq.cta0) {
      dequant_mx<DQ == 9 ? 3 : DQ - 4, DQ == 9>(dq);
      return;
    }
  } else if constexpr (DQ) {
    if (blockIdx.x >= dq.cta0) {
      dequant_input<DQ != 1 && DQ != 10, false, DQ == 4, DQ == 10>(dq);
      return;
    }
  }
  if (blockIdx.x == 0) prep_alphas(al, E);
  extern __shared__ int hist[];
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int i = tid; i < E; i += nt) hist[i] = 0;
  __syncthreads();
  const int f0 = blockIdx.x * CH, f1 = min(f0 + CH, M);
  for (int f = f0 + tid; f < f1; f += nt) {
    const int e = slot_expert(ids[f], E);
    if (e >= 0) atomicAdd(hist + e, 1);  // as prep: a negative id has no slot
  }
  __syncthreads();
  for (int i = tid; i < E; i += nt) pc[blockIdx.x * E + i] = hist[i];
}

template <int R>
__global__ void __launch_bounds__(1024)
    prepx_scan(int E, int nC, int* __restrict__ pc, int* __restrict__ off, int* nblocks,
               int* block_expert, int* block_rows, int* rowmap) {
  extern __shared__ int cnt[];  // [E]
  __shared__ int wsum[32];
  // the host's one launch uses 1024 threads
  const int tid = threadIdx.x, nt = 1024, warp = tid >> 5, lane = tid & 31;
  const int per = (E + nt - 1) / nt;
  const int e0 = min(tid * per, E), e1 = min(e0 + per, E);
  int v = 0;
  for (int e = e0; e < e1; ++e) {
    int c = 0;
    for (int k0 = 0; k0 < nC; k0 += 8) {  // 8 chunk counts loaded before their ranks are stored
      int t[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) t[j] = k0 + j < nC ? pc[(k0 + j) * E + e] : 0;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (k0 + j < nC) {
          pc[(k0 + j) * E + e] = c;
          c += t[j];
        }
    }
    cnt[e] = c;
    v += (c + R - 1) / R;
  }
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[warp] = x;
  __syncthreads();
  if (tid < 32) {
    int s = tid < static_cast<int>(nt >> 5) ? wsum[tid] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, s, o);
      if (tid >= o) s += y;
    }
    wsum[tid] = s;
  }
  __syncthreads();
  const int excl = x - v + (warp > 0 ? wsum[warp - 1] : 0);
  int b = excl;
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e], n = (c + R - 1) / R;
    off[e] = b;
    for (int bb = 0; bb < n; ++bb) {
      const int rows = min(R, c - bb * R);
      block_expert[b + bb] = e;
      block_rows[b + bb] = rows;
      for (int r = rows; r < R; ++r) rowmap[(b + bb) * R + r] = -1;
    }
    b += n;
  }
  if (tid == nt - 1) *nblocks = excl + v;
}

template <int R>
__global__ void __launch_bounds__(1024)
    prepx_place(const int* __restrict__ ids, int M, int E, int CH, int W, int Q,
                const int* __restrict__ pc, const int* __restrict__ off, int* __restrict__ rowmap) {
  extern __shared__ int sh[];
  int* tab = sh;           // [W][E]: warp w's entries of expert e, then its next rank
  int* base = sh + W * E;  // [E]: the expert's first row (off R) plus this
                           // chunk's first rank
  const int tid = threadIdx.x, nt = blockDim.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < W * E; i += nt) tab[i] = 0;
  __syncthreads();
  const int c0 = blockIdx.x * CH, c1 = min(c0 + CH, M);
  const int f0 = c0 + warp * Q, f1 = min(f0 + Q, c1);
  if (warp < W) {
    for (int c = f0; c < f1; c += 32) {
      const int f = c + lane;
      const int e = f < f1 ? slot_expert(ids[f], E) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && lane == __ffs(peers) - 1) tab[warp * E + e] += __popc(peers);
      __syncwarp();
    }
  }
  __syncthreads();
  for (int e = tid; e < E; e += nt) {
    int c = 0;
    for (int w = 0; w < W; ++w) {
      const int t = tab[w * E + e];
      tab[w * E + e] = c;
      c += t;
    }
    base[e] = off[e] * R + pc[blockIdx.x * E + e];
  }
  __syncthreads();
  if (warp < W) {
    for (int c = f0; c < f1; c += 32) {
      const int f = c + lane;
      const int e = f < f1 ? slot_expert(ids[f], E) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0) rowmap[base[e] + tab[warp * E + e] + __popc(peers & ((1u << lane) - 1u))] = f;
      __syncwarp();
      if (e >= 0 && lane == __ffs(peers) - 1) tab[warp * E + e] += __popc(peers);
      __syncwarp();
    }
  }
}

// The dense mm_fp4's prep: one expert and its M rows in order, as prep_fp8's one batch, so no
// expert ids. CTA 0 zeroes dq.cnt[0, ncnt) and writes meta and rowmap as prep's (block b: rows
// b R .. min(M, (b + 1) R) - 1); the CTAs from 1 restore the input as prep<R, DQ>'s (DQ 1, 9, 10),
// NVFP4 (DQ 1, 10) in the OW NVFP4 step's order (pair_k4).
template <int DQ, bool PAIR = false, bool KP = false>
__global__ void __launch_bounds__(1024, kPrepCtas<DQ>)
    prep_dense(int M, int R, int max_blocks, int* __restrict__ meta, int* __restrict__ rowmap,
               DqArgs dq) {
  static_assert(DQ == 1 || DQ == 2 || DQ == 9 || DQ == 10, "prep_dense restores NVFP4 or MXFP4");
  static_assert(!PAIR || DQ == 2, "PAIR: the 16-bit x quantized in the prep");
  static_assert(!KP || (DQ == 2 && !PAIR), "KP: the 16-bit x of a shorter K");
  if (blockIdx.x) {
    if constexpr (DQ == 9)
      dequant_mx<3, true>(dq);
    else if constexpr (DQ == 2)  // 16-bit x quantized under dq.gs (the input quantizer's recipe)
      dequant_input<true, PAIR, false, false, true, PAIR, KP>(dq);
    else
      dequant_input<false, false, false, DQ == 10, true>(dq);
    return;
  }
  const int nb = (M + R - 1) / R;
  for (int i = threadIdx.x; i < dq.ncnt; i += blockDim.x) dq.cnt[i] = 0;
  if (threadIdx.x == 0) meta[0] = nb;
  for (int b = threadIdx.x; b < nb; b += blockDim.x) {
    meta[1 + b] = 0;
    meta[1 + max_blocks + b] = min(R, M - b * R);
  }
  for (int i = threadIdx.x; i < nb * R; i += blockDim.x) rowmap[i] = i < M ? i : -1;
}

// The top-k sum (fin_sum), a thread per 8 columns of a token.
template <typename WT, int U>
__global__ void finalize(const XT* __restrict__ y, const WT* __restrict__ w,
                         const int* __restrict__ ids, XT* __restrict__ out, int tokens, int top_k,
                         int H, int id_end) {
  const int h8 = H / 8;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tokens * h8) return;
  fin_sum<WT, U>(y, w, ids, out, idx / h8, idx % h8, top_k, H, id_end);
}

template <cudaDeviceAttr A>
int dev_attr(int dev) {  // attribute A of device dev, cached for the first 64 devices
  static std::atomic<int> cache[64] = {};
  int v = 0;
  if (dev < 64) v = cache[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    cudaDeviceGetAttribute(&v, A, dev);
    if (dev < 64) cache[dev].store(v, std::memory_order_relaxed);
  }
  return v;
}
template <cudaDeviceAttr A>
int dev_attr() {  // attribute A of the current device
  int dev = 0;
  cudaGetDevice(&dev);
  return dev_attr<A>(dev);
}
int max_smem_optin(int dev) { return dev_attr<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev); }
int max_smem_optin() { return dev_attr<cudaDevAttrMaxSharedMemoryPerBlockOptin>(); }
int max_smem_per_sm(int dev) { return dev_attr<cudaDevAttrMaxSharedMemoryPerMultiprocessor>(dev); }
int max_smem_per_sm() { return dev_attr<cudaDevAttrMaxSharedMemoryPerMultiprocessor>(); }
// Raise kern's dynamic shared memory limit to all the device allows: the limit is per kernel,
// so a concurrent launch that needs less must not lower it under another's (as sampling.cuh).
template <typename F>
void raise_smem_limit(F kern, int max_smem) {
  cudaFuncAttributes a{};
  TVM_FFI_ICHECK(cudaFuncGetAttributes(&a, kern) == cudaSuccess &&
                 cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      max_smem - static_cast<int>(a.sharedSizeBytes)) ==
                     cudaSuccess)
      << "cannot raise the shared memory limit";
}

template <auto K, int SMEM>
int ctas_per_sm(int dev) {  // resident 256-thread CTAs per SM of K at SMEM bytes on device dev
  static std::atomic<int> cache[64] = {};
  int v = 0;
  if (dev < 64) v = cache[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, K, 256, SMEM);
    if (dev < 64) cache[dev].store(v, std::memory_order_relaxed);
  }
  return v;
}
template <auto K, int SMEM>
int ctas_per_sm() {  // as above on the current device
  int dev = 0;
  cudaGetDevice(&dev);
  return ctas_per_sm<K, SMEM>(dev);
}

template <int R, int WC, int NW, int ACT, int STAGES, bool KT, int NC = 1, bool G1E = false,
          bool Q12F = false, bool VS = false, bool FQ = false, bool PT = false>
void launch_gemm(GemmParamsT<FQ> const& p, int grid, cudaStream_t st) {
  static_assert(NC > 1 || STAGES * Cfg<R, NC>::kStageBytes <= kSmemLimit);
  const int smem = STAGES * Cfg<R, NC>::kStageBytes + (PT && ACT ? R * 4 : 0);  // PT: row scales
  TVM_FFI_ICHECK(smem <= max_smem_optin()) << "W4A16 MoE GEMM: tile exceeds device shared memory";
  cudaFuncSetAttribute(gemm<R, WC, NW, ACT, STAGES, KT, NC, G1E, Q12F, VS, FQ, PT>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  gemm<R, WC, NW, ACT, STAGES, KT, NC, G1E, Q12F, VS, FQ, PT><<<grid, NW * 32, smem, st>>>(p);
}

// R 32 at 2 stages where an SM has at most 100 KiB; R 64 at 3 stages fits two CTAs per SM.
// PT (per-token NVFP4): the kBase tiles with the row scales, GEMM1 takes R x 4 B of shared memory
// past the ring (FQ: the R 8 GEMM2 with the top-k sum); no R 96.
template <int ACT, bool KT, bool G1S2 = false, bool G1E = false, bool Q12F = false, bool FQ = false,
          bool PT = false>
void launch_tile(int R, GemmParamsT<FQ> const& p, int grid, cudaStream_t st) {
  if constexpr (PT && FQ) {
    launch_gemm<8, 8, 8, 0, 4, KT, 1, false, false, false, true, true>(p, grid, st);
  } else if (R == 8) {  // 3 stages where they hold more CTAs per SM than 4 (SM80: 4 against 3)
    constexpr int s = Cfg<8, 1>::kStageBytes, rs = PT && ACT ? 32 : 0;
    if (ctas_per_sm<gemm<8, 8, 8, ACT, 3, KT, 1, false, false, false, FQ, PT>, 3 * s + rs>() >
        ctas_per_sm<gemm<8, 8, 8, ACT, 4, KT, 1, false, false, false, FQ, PT>, 4 * s + rs>())
      launch_gemm<8, 8, 8, ACT, 3, KT, 1, false, false, false, FQ, PT>(p, grid, st);
    else
      launch_gemm<8, 8, 8, ACT, 4, KT, 1, false, false, false, FQ, PT>(p, grid, st);
  } else if (R == 16)
    launch_gemm<16, 8, 8, ACT, 2, KT, 1, false, false, false, FQ, PT>(p, grid, st);
  else if (R == 32) {
    if (max_smem_per_sm() <= 100 * 1024)
      launch_gemm<32, 8, 8, ACT, 2, KT, 1, false, false, false, FQ, PT>(p, grid, st);
    else
      launch_gemm<32, 8, 8, ACT, 4, KT, 1, false, false, false, FQ, PT>(p, grid, st);
  } else if (R == 96 && !PT) {
    if constexpr (!PT) {
      if (max_smem_optin() >= 3 * Cfg<96, 2>::kStageBytes)
        launch_gemm<96, 8, 8, ACT, 3, KT, 2, G1E, Q12F, false, FQ>(p, grid, st);
      else
        launch_gemm<96, 8, 8, ACT, 2, KT, 2, G1E, Q12F, false, FQ>(p, grid, st);
    }
  } else
    launch_gemm<64, 4, 4, ACT, G1S2 && ACT != 0 ? 2 : 3, KT, 1, false, false, false, FQ, PT>(
        p, grid, st);
}

#ifdef W4A16_SM80_OW
// CTAs resident at once on device dev: kernel K at SMEM dynamic bytes and `threads` a CTA
template <auto K>
int resident_ctas(int dev, int threads, int smem) {
  static std::atomic<int> cache[64] = {};
  int v = 0;
  if (dev < 64) v = cache[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    int per_sm = 0, sms = 0;
    cudaError_t e = cudaFuncSetAttribute(K, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e == cudaSuccess)
      e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, K, threads, smem);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    TVM_FFI_ICHECK(e == cudaSuccess && per_sm > 0 && sms > 0)
        << "W4A16 MoE GEMM: resident CTA query failed: " << cudaGetErrorString(e);
    v = per_sm * sms;
    if (dev < 64) cache[dev].store(v, std::memory_order_relaxed);
  }
  return v;
}

// The resident CTAs P of a grouped split-K launch at R 64 (grouped 1: mode 1, 2: mode 2) of the
// kernel that launch runs: mode 1 the k loop unswitched on nq >= Q (gemm_body USW), mode 2 the
// plain
inline int grouped_resident(int dev, int grouped) {
  constexpr int smem = 3 * stage_bytes<64, 1, 0, false, false>();
  if (grouped == 1)  // mode 1 in every module (its 235 / 238 registers: one CTA an SM of the sm86 /
                     // 89 FP16-accumulate modules)
    return resident_ctas<gemm_ow<64, 4, 4, 3, false, false, false, 0, false, 2, true>>(dev, 128,
                                                                                       smem);
  if constexpr (kF16Acc)  // mode 2 of the FP16-accumulate modules is capped at 208
                          // (gemm_ow_sk3_f16)
    return resident_ctas<gemm_ow_sk3_f16<64, 4, 4, 3>>(dev, 128, smem);
  else
    return resident_ctas<gemm_ow<64, 4, 4, 3, false, false, false, 0, false, 3>>(dev, 128, smem);
}

// The tiles whose partial sums a grouped split-K keeps (ws, cnt, tile - the first): mode 1 splits
// the T' = T - W P tiles after W = (T - 1) / P whole waves of P (one tile a CTA, none), mode 2 all
inline int64_t grouped_sum_tiles(int64_t tiles, int P, int grouped) {
  return grouped == 1 ? tiles - (tiles - 1) / P * P : tiles;
}

template <int R, int WC, int NW, int STAGES, bool KT, bool MX, bool SH, int F8, bool GW>
void launch_gemm_ow(GemmParamsT<false, true, MX, F8> const& p, int grid, cudaStream_t st, int dev,
                    int spl = 1, int grouped = 0) {
  constexpr int smem = STAGES * stage_bytes<R, 1, F8, MX, GW>();
  TVM_FFI_ICHECK(smem <= max_smem_optin(dev))
      << "W4A16 MoE GEMM: tile exceeds device shared memory";
  if constexpr (R == 64 && !KT && !MX && !SH && F8 == 0 && !GW) {
    if (grouped) {
      // grouped split over K, a base split of 2 whose CTAs overfill the P resident slots: of the T
      // tiles mode 1 takes whole waves of P (a tile a CTA) and splits the T' of the last (P / 2 <
      // T' <= P): ng = 2 T' - P groups of g tiles on 2 g - 1 CTAs in place of 2 g, the others on 2
      // (g <= 3 bounds a CTA's k-steps at 24 / 20 of a tile's 40); mode 2 one group of every tile
      // on all P (a CTA's k-steps within one of T S / P, a tile on at most 3 CTAs as T S / P >
      // S / 2; over P tiles, T <= 2 P, a tile on at most 2). P CTAs in all.
      const int P = grouped_resident(dev, grouped);
      const int T = grid, Tt = static_cast<int>(grouped_sum_tiles(T, P, grouped));
      TVM_FFI_ICHECK(spl == 2 && 2 * Tt > P && Tt <= (grouped == 1 ? P : 2 * P))
          << "grouped split-K: a base split of 2, tiles " << T << ", of the last wave " << Tt
          << " in (" << P / 2 << ", " << P << "] (mode 2: up to " << 2 * P << ")";
      // the k-step indices (jc GU + c - 1, t S c: up to P T S + P) stay in int
      TVM_FFI_ICHECK(static_cast<long>(P) * T * (p.K / kTileK) + P <= 2147483647L)
          << "grouped split-K: K " << p.K << " too large for " << T << " tiles";
      // either way P CTAs: the groups' (ng (2 g - 1)) and the lone tiles' (2 (T - ng g))
      if (grouped == 1) {
        gemm_ow<R, WC, NW, STAGES, false, false, false, 0, false, 2, true>
            <<<P, NW * 32, smem, st>>>(p);
      } else if constexpr (kF16Acc)
        gemm_ow_sk3_f16<R, WC, NW, STAGES><<<P, NW * 32, smem, st>>>(p);
      else
        gemm_ow<R, WC, NW, STAGES, false, false, false, 0, false, 3><<<P, NW * 32, smem, st>>>(p);
      return;
    }
    if (spl == 1) {  // the whole k loop (SK 0) unswitched on nq >= Q
      cudaFuncSetAttribute(gemm_ow<R, WC, NW, STAGES, false, false, false, 0, false, 0, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      gemm_ow<R, WC, NW, STAGES, false, false, false, 0, false, 0, true>
          <<<grid, NW * 32, smem, st>>>(p);
      return;
    }
  }
  TVM_FFI_ICHECK(!grouped) << "grouped split-K: R 64, NVFP4, whole k-steps";
  if constexpr (!KT && !MX && !SH && F8 == 0 && !GW) {
    if (spl > 1) {
      cudaFuncSetAttribute(gemm_ow<R, WC, NW, STAGES, false, false, false, 0, false, 1>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      gemm_ow<R, WC, NW, STAGES, false, false, false, 0, false, 1>
          <<<dim3(grid, spl), NW * 32, smem, st>>>(p);
      return;
    }
  }
  TVM_FFI_ICHECK(spl == 1) << "split-K: NVFP4, whole k-steps";
  cudaFuncSetAttribute(gemm_ow<R, WC, NW, STAGES, KT, MX, SH, F8, GW>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  gemm_ow<R, WC, NW, STAGES, KT, MX, SH, F8, GW><<<grid, NW * 32, smem, st>>>(p);
}

// OW: launch_tile's kBase tiles
template <bool KT, bool MX, bool SH, int F8 = 0, bool GW = false>
void launch_tile_ow(int R, GemmParamsT<false, true, MX, F8> const& p, int grid, cudaStream_t st,
                    int spl = 1, int grouped = 0) {
  int dev = 0;  // one device query a call
  cudaGetDevice(&dev);
  if (R == 8) {  // as launch_tile
    constexpr int s = stage_bytes<8, 1, F8, MX, GW>();
    if (ctas_per_sm<gemm_ow<8, 8, 8, 3, KT, MX, SH, F8, GW>, 3 * s>(dev) >
        ctas_per_sm<gemm_ow<8, 8, 8, 4, KT, MX, SH, F8, GW>, 4 * s>(dev))
      launch_gemm_ow<8, 8, 8, 3, KT, MX, SH, F8, GW>(p, grid, st, dev, spl, grouped);
    else
      launch_gemm_ow<8, 8, 8, 4, KT, MX, SH, F8, GW>(p, grid, st, dev, spl, grouped);
  } else if (R == 16)
    launch_gemm_ow<16, 8, 8, 2, KT, MX, SH, F8, GW>(p, grid, st, dev, spl, grouped);
  else if (R == 32) {
    if (max_smem_per_sm(dev) <= 100 * 1024)
      launch_gemm_ow<32, 8, 8, 2, KT, MX, SH, F8, GW>(p, grid, st, dev, spl, grouped);
    else
      launch_gemm_ow<32, 8, 8, 4, KT, MX, SH, F8, GW>(p, grid, st, dev, spl, grouped);
  } else
    launch_gemm_ow<64, 4, 4, 3, KT, MX, SH, F8, GW>(p, grid, st, dev, spl, grouped);
}
#endif

template <int R>
int prep_static_smem() {  // prep's own __shared__ bytes (wsum)
  static const int s = [] {
    cudaFuncAttributes a{};
    cudaFuncGetAttributes(&a, prep<R>);
    return static_cast<int>(a.sharedSizeBytes);
  }();
  return s;
}

constexpr int kPrepChunk = 2048;  // multi-CTA prep: routed entries per CTA

// GEMM configs (see the file comment); kStage2 (GEMM1), kG2Lin (GEMM2): R 64 at 2 stages.
enum Variant : int64_t {
  kBase = 0,
  kStage2 = 1,
  kG2Lin = 2,
  kW64s = 3,
  kG2W64x = 4,
  kG2W64v = 5,
  kX96 = 6,
  kQ12 = 7
};

}  // namespace flashinfer::w4a16_moe_sm80

using namespace flashinfer::w4a16_moe_sm80;

// The row tiles the launches take (r96: also 96).
static void check_row_tile(int64_t row_tile, bool r96 = false) {
  TVM_FFI_ICHECK(row_tile == 8 || row_tile == 16 || row_tile == 32 || row_tile == 64 ||
                 (r96 && row_tile == 96))
      << (r96 ? "row_tile must be 8, 16, 32, 64 or 96" : "row_tile must be 8, 16, 32 or 64");
}

// The blocked GEMM parameters every launch shares: meta (block count, then each block's expert and
// row count), the row map, the output and the shape.
template <class P>
static void set_blocks(P& p, TensorView meta, int64_t max_blocks, TensorView rowmap, TensorView out,
                       int64_t N, int64_t K, int64_t Nout) {
  const int* m = static_cast<const int*>(meta.data_ptr());
  p.nblocks = m;
  p.block_expert = m + 1;
  p.block_rows = m + 1 + max_blocks;
  p.rowmap = static_cast<const int*>(rowmap.data_ptr());
  p.out = static_cast<XT*>(out.data_ptr());
  p.N = static_cast<int>(N);
  p.K = static_cast<int>(K);
  p.Nout = static_cast<int>(Nout);
}

// topk_ids [tokens, top_k] int32 -> meta: [0] block count, [1, 1 + max_blocks) each block's expert,
// [1 + max_blocks, 1 + 2 max_blocks) its row count; rowmap [max_blocks x row_tile]: each block
// row's entry (token * top_k + slot) or -1. Row tiles 64 and 96 take the multi-CTA prep (per-chunk
// counts and bases in workspace: at least (ceil(M / 2048) + 1) x num_experts int32).
// Extra CTAs of the first prep kernel restore x into x_out [tokens][K] BF16: NVFP4 (W4A4) x
// [tokens][K / 2] E2M1 pairs with E4M3 x_sf [tokens][>= K / 16] or (sf_swizzled) 128x4 swizzled; a
// BF16 x is quantized first under the FP32 global scale x_sf [1] or [num_experts] (x_out [M][K]:
// entry f under its expert's). slot_experts (with x, row_tile < 64): topk_ids are slots. x_ts (FP32
// [tokens], BF16 x): per-token quantization (x_sf the base inverse scale), x_ts the token scales.
// x_fmt (W4A16_SM80_ACT modules): 1 MXFP8 [tokens][K], 3 MXFP4 [tokens][K / 2] under E8M0 x_sf
// [tokens][>= K / 32] (or 128x4 swizzled), 2 FP8 E4M3 [tokens][K] (x_sf unread), 4 per-token FP8
// E4M3 as SM90's Humming path (x_ts gets 1 / q); W4A16_SM80_OW: 5 MXFP4 without its scales (times
// 2^119; gemm_fp4's input), 6 NVFP4 under 8x4 swizzled scales (sf_swizzled).
// alphas (FP32 [2 num_experts]): the first CTA writes the GEMM alphas num1 / den1, then num2 / den2
// (FP32 [num_experts] over [1]). Dense (mm_fp4, W4A16_SM80_OW): prep_dense routes the M rows in
// order to the one expert (topk_ids gives M, data unread; workspace unused) and zeroes cnt[0,
// ncnt).
static void prep_host(TensorView topk_ids, TensorView meta, TensorView rowmap, TensorView workspace,
                      int64_t num_experts, int64_t row_tile, int64_t max_blocks,
                      tvm::ffi::Optional<TensorView> x, tvm::ffi::Optional<TensorView> x_sf,
                      tvm::ffi::Optional<TensorView> x_out, bool sf_swizzled,
                      tvm::ffi::Optional<TensorView> slot_experts,
                      tvm::ffi::Optional<TensorView> x_ts, int64_t x_fmt,
                      tvm::ffi::Optional<TensorView> alphas, tvm::ffi::Optional<TensorView> num1,
                      tvm::ffi::Optional<TensorView> num2, tvm::ffi::Optional<TensorView> den1,
                      tvm::ffi::Optional<TensorView> den2, int* cnt, int64_t ncnt,
                      bool dense = false) {
  CHECK_INPUT_AND_TYPE(topk_ids, dl_int32);
  CHECK_INPUT_AND_TYPE(meta, dl_int32);
  CHECK_INPUT_AND_TYPE(rowmap, dl_int32);
  CHECK_INPUT_AND_TYPE(workspace, dl_int32);
  check_row_tile(row_tile, true);
  const int R = static_cast<int>(row_tile);
  const int M = static_cast<int>(topk_ids.numel());
  const int e = static_cast<int>(num_experts);
  const int nb = static_cast<int>(max_blocks);
  TVM_FFI_ICHECK(e >= 1) << "num_experts must be positive";
  const int q = std::min(e, M);  // nonempty experts: a block each, a further one per R more rows
  TVM_FFI_ICHECK(nb >= q + (M - q) / R) << "max_blocks is below the routing bound";
  TVM_FFI_ICHECK(meta.numel() >= 1 + 2 * max_blocks && rowmap.numel() >= max_blocks * row_tile)
      << "meta or rowmap is too small";
  ffi::CUDADeviceGuard device_guard(topk_ids.device().device_id);
  const cudaStream_t st = get_stream(topk_ids.device());
  const int* ids = static_cast<const int*>(topk_ids.data_ptr());
  int* m = static_cast<int*>(meta.data_ptr());
  int* rm = static_cast<int*>(rowmap.data_ptr());
  const bool dq = x.has_value();
  TVM_FFI_ICHECK(dq == x_sf.has_value() && dq == x_out.has_value())
      << "x, x_sf and x_out go together";
  DqArgs d{};
  AlArgs al{};
  int dq_ctas = 0;
#ifdef W4A16_SM80_ACT
  TVM_FFI_ICHECK(x_fmt >= 0 && x_fmt <= 4 &&
                 (!x_fmt || (dq && !(kF16 && x_fmt == 3) && x_ts.has_value() == (x_fmt == 4))))
      << "x_fmt: 0, 1 to 3 (FP16 x_out: 1, 2) with no x_ts, or 4 with x_ts";
#elif defined(W4A16_SM80_OW)
  TVM_FFI_ICHECK(x_fmt == 0 || !kF16) << "the FP16 module's dense prep takes NVFP4 (x_fmt 0)";
  TVM_FFI_ICHECK(x_fmt == 0 || ((x_fmt == 5 || (x_fmt == 6 && sf_swizzled)) && dq &&
                                !slot_experts.has_value() && !x_ts.has_value()))
      << "x_fmt: 0, or with x 5 (MXFP4 for gemm_fp4) or 6 (NVFP4, 8x4 swizzled x_sf)";
#endif
  if (dq) {
    TensorView xv = x.value(), sv = x_sf.value(), ov = x_out.value();
    const bool bf16 = xv.dtype() == (dense ? kAdl : kXdl);  // 16-bit input (kF16: FP16)
    if (!bf16) {
      CHECK_INPUT_AND_TYPE(xv, dl_uint8);
    }
    CHECK_INPUT_AND_TYPE(ov, kXdl);
    CHECK_INPUT(sv);
    CHECK_DIM(2, xv);
    if (!sf_swizzled && !bf16 && x_fmt != 2) CHECK_DIM(2, sv);
    CHECK_DIM(2, ov);
    const int64_t tokens = ov.size(0), K = ov.size(1);
    const int64_t tiles = (K / 16 + 3) / 4;  // swizzled: 128-row x 4-scale tiles per row band
    if (bf16) {
      CHECK_INPUT(xv);
      const bool pe = !x_fmt && e > 1 && sv.numel() == e;  // entry f under x_sf[topk_ids[f]]
      TVM_FFI_ICHECK(x_fmt == 4 || (!x_fmt && sv.dtype() == dl_float32 && (sv.numel() == 1 || pe) &&
                                    !sf_swizzled))
          << "16-bit input: x_sf must be the FP32 global scale, [1] or [num_experts] (x_fmt 4: "
             "unread)";
      // the dense prep's x may be shorter than K by under 32: K up to the GEMM's 32, zero-filled
      TVM_FFI_ICHECK(
          K % 16 == 0 && xv.size(1) % 16 == 0 &&
          (dense ? xv.size(1) <= K && K - xv.size(1) < 32 : xv.size(1) == K) &&
          (pe ? xv.size(0) > 0 && tokens == M && M % xv.size(0) == 0 : xv.size(0) == tokens))
          << "16-bit input: x [tokens, K], x_out [tokens, K] (x_sf [num_experts]: [M, K]; the "
             "dense prep: x [tokens, K - 0 or 16])";
      d.gs = static_cast<const float*>(sv.data_ptr());
      if (pe) {
        d.ids = ids;
        d.top_k = static_cast<int>(M / xv.size(0));
        d.num_experts = e;
      }
    } else if (x_fmt && x_fmt != 6) {  // MX
      const int64_t t32 = (K / 32 + 3) / 4;
      TVM_FFI_ICHECK(
          K % 32 == 0 && xv.size(0) == tokens &&
          xv.size(1) == (x_fmt == 3 || x_fmt == 5 ? K / 2 : K) &&
          (x_fmt == 2 || (sv.dtype().bits == 8 &&
                          (sf_swizzled ? sv.numel() >= (tokens + 127) / 128 * 128 * t32 * 4
                                       : sv.size(0) == tokens && sv.size(1) >= K / 32))))
          << "MX input: x [tokens, K] (MXFP4: K / 2), x_sf E8M0 [tokens, >= K / 32] (or 128x4 "
             "swizzled), x_out [tokens, K]";
      d.sf = static_cast<const uint8_t*>(sv.data_ptr());
      d.sf_pitch = static_cast<int>(sf_swizzled ? t32 : x_fmt == 2 ? 0 : sv.size(1));
    } else {
      TVM_FFI_ICHECK(sv.dtype().bits == 8) << "x_sf must hold one byte per scale";
      const int64_t band = x_fmt == 6 ? 8 : 128;  // rows of a swizzled tile
      TVM_FFI_ICHECK(K % 16 == 0 && xv.size(0) == tokens && xv.size(1) == K / 2 &&
                     (sf_swizzled ? sv.numel() >= (tokens + band - 1) / band * band * tiles * 4
                                  : sv.size(0) == tokens && sv.size(1) >= K / 16))
          << "NVFP4 input: x [tokens, K / 2], x_sf [tokens, >= K / 16] (or 128x4 / 8x4 "
             "swizzled), x_out [tokens, K]";
      d.sf = static_cast<const uint8_t*>(sv.data_ptr());
      d.sf_pitch = static_cast<int>(sf_swizzled ? tiles : sv.size(1));
    }
    TVM_FFI_ICHECK(tokens * (K / 16) <= INT32_MAX) << "NVFP4 input is too large";
    d.x = static_cast<const uint8_t*>(xv.data_ptr());
    d.out = static_cast<XT*>(ov.data_ptr());
    d.blocks = static_cast<int>(tokens * (K / 16));
    d.kb = static_cast<int>(K / 16);
    d.kbi = bf16 ? static_cast<int>(xv.size(1) / 16) : d.kb;
    d.swizzled = sf_swizzled;
    TVM_FFI_ICHECK(
        (reinterpret_cast<uintptr_t>(d.x) & (bf16 || x_fmt == 1 || x_fmt == 2 ? 15 : 7)) == 0 &&
        (reinterpret_cast<uintptr_t>(d.out) & 15) == 0)
        << "NVFP4 input: x must be 8 B (16-bit: 16 B) and x_out 16 B aligned";
    dq_ctas = std::max(1, (d.blocks + 4095) / 4096);  // four blocks a thread
    if (x_ts.has_value()) {
      TensorView tv = x_ts.value();
      CHECK_INPUT_AND_TYPE(tv, dl_float32);
      TVM_FFI_ICHECK(bf16 && !d.ids && tv.numel() == tokens && d.kb <= 1024)
          << "x_ts: FP32 [tokens] with a 16-bit x of K <= 16384 and x_sf [1]";
      d.ts = static_cast<float*>(tv.data_ptr());
      // whole warps a token, 1024 threads a CTA, four passes a CTA
      const int tpp = 1024 / ((d.kb + 31) / 32 * 32);
      dq_ctas = std::max(1, static_cast<int>((tokens + 4 * tpp - 1) / (4 * tpp)));
    }
  }
  TVM_FFI_ICHECK(dq || !x_ts.has_value()) << "x_ts goes with x";
  if (slot_experts.has_value()) {
    CHECK_INPUT_AND_TYPE(slot_experts.value(), dl_int32);
    TVM_FFI_ICHECK(dq && R < 64 && !d.ids) << "slot_experts go with x, row_tile < 64, x_sf [1]";
    d.lut = static_cast<const int*>(slot_experts.value().data_ptr());
  }
  if (alphas.has_value()) {
    TVM_FFI_ICHECK(num1.has_value() && num2.has_value() && den1.has_value() && den2.has_value())
        << "alphas take num1, num2, den1 and den2";
    for (TensorView t : {alphas.value(), num1.value(), num2.value(), den1.value(), den2.value()}) {
      CHECK_INPUT_AND_TYPE(t, dl_float32);
    }
    TVM_FFI_ICHECK(alphas.value().numel() == 2 * e && num1.value().numel() == e &&
                   num2.value().numel() == e && den1.value().numel() == 1 &&
                   den2.value().numel() == 1)
        << "alphas: FP32 [2 num_experts], num1 and num2 [num_experts], den1 and den2 [1]";
    al.al = static_cast<float*>(alphas.value().data_ptr());
    al.num1 = static_cast<const float*>(num1.value().data_ptr());
    al.num2 = static_cast<const float*>(num2.value().data_ptr());
    al.den1 = static_cast<const float*>(den1.value().data_ptr());
    al.den2 = static_cast<const float*>(den2.value().data_ptr());
  }

#ifdef W4A16_SM80_OW
  if (dense) {
    TVM_FFI_ICHECK(dq && !d.ids && !d.lut && !al.al && !d.ts)
        << "dense prep: an FP4 x or a 16-bit x under x_sf [1], no alphas";
    // a thread a restored block, 256 a CTA: a decode row's few hundred blocks spread over SMs
    // (a 16-bit x of at most kDensePairBlocks blocks: 2 threads a block, the pair form, a shorter
    // chain; beyond, the two threads' extra scale issue costs more than the chain saves)
    constexpr int kDensePairBlocks = 10240;
    const bool pair = d.gs && d.blocks <= kDensePairBlocks && d.kbi == d.kb;
    const int units = pair ? 2 * d.blocks : d.blocks;
    int nt = std::min(256, std::max(32, (units + 31) / 32 * 32));
    // a decode-size pair prep runs shorter on more 64-thread CTAs (the unit-to-output map is the
    // grid stride's, so the result does not depend on nt)
    constexpr int kDenseSmallUnits = 10240;
    if (pair && units <= kDenseSmallUnits) nt = 64;
    d.cta0 = 1;
    d.cnt = cnt;
    d.ncnt = static_cast<int>(ncnt);
    auto run = [&](auto kern) {
      kern<<<1 + (units + nt - 1) / nt, nt, 0, st>>>(M, R, nb, m, rm, d);
    };
    d.gs         ? (pair            ? run(prep_dense<2, true>)
                    : d.kbi != d.kb ? run(prep_dense<2, false, true>)
                                    : run(prep_dense<2>))
    : x_fmt == 5 ? run(prep_dense<9>)
    : x_fmt == 6 ? run(prep_dense<10>)
                 : run(prep_dense<1>);
    return;
  }
#else
  TVM_FFI_ICHECK(!dense) << "dense prep takes a W4A16_SM80_OW module";
#endif
  TVM_FFI_ICHECK(!cnt) << "cnt goes with the dense prep";
  const int max_smem = max_smem_optin();
  if (R < 64) {
    if (workspace.numel() >= kFinCnt) d.cnt = static_cast<int*>(workspace.data_ptr());
    const int stat = R == 8    ? prep_static_smem<8>()
                     : R == 16 ? prep_static_smem<16>()
                               : prep_static_smem<32>();
    const int tab_ints = (max_smem - stat) / static_cast<int>(sizeof(int));  // [W][E] + 2 x [E]
    TVM_FFI_ICHECK(3 * e <= tab_ints) << "num_experts is too large for the shared table";
    const int W = std::max(1, std::min({32, tab_ints / e - 2, (M + 31) / 32}));
    const int Q = ((M + W - 1) / W + 31) / 32 * 32;
    const int smem = (W + 2) * e * static_cast<int>(sizeof(int));
    // One token (topk_ids [1, top_k]): its entries need no expert table, and the CTAs a thread
    // per restore unit (two a block for PAIR), at least the routing warp.
    const bool one = topk_ids.ndim() == 2 && topk_ids.size(0) == 1 && M <= 32 && nb >= M &&
                     d.blocks <= INT32_MAX / 2;
    const int units =
        one ? std::min(1024,
                       (d.gs && !d.ts && !d.ids && d.blocks <= kPairBlocks ? 2 : 1) * d.blocks)
            : 0;
    const int nt = one ? std::max(32, (units + 31) / 32 * 32) : 1024;
    // DQ 3: at least dequant_pt's 128 B
    const int dyn = d.ts ? std::max(one ? 0 : smem, 128) : one ? 0 : smem;
    auto run = [&](auto kern) {
      // the 48 KB default bounds dynamic plus static shared memory
      if (!one && dyn + stat > 48 * 1024) raise_smem_limit(kern, max_smem);
      d.cta0 = 1;
      kern<<<1 + dq_ctas, nt, dyn, st>>>(ids, M, e, W, Q, m, m + 1, m + 1 + nb, rm, d, al);
    };
    auto pick = [&](auto tile) {
      constexpr int RT = decltype(tile)::value;
      auto go = [&](auto o) {
        constexpr bool O = decltype(o)::value;
#ifdef W4A16_SM80_ACT
        auto mx = [&](auto f) {
          constexpr int DQ = 4 + decltype(f)::value;
          d.lut ? run(prep<RT, DQ, true, O>) : run(prep<RT, DQ, false, O>);
        };
        if (x_fmt) {
          x_fmt == 1   ? mx(std::integral_constant<int, 1>{})
          : x_fmt == 2 ? mx(std::integral_constant<int, 2>{})
          : x_fmt == 3 ? mx(std::integral_constant<int, 3>{})
                       : mx(std::integral_constant<int, 4>{});
          return;
        }
#elif defined(W4A16_SM80_OW)
        if (x_fmt) {
          x_fmt == 5 ? run(prep<RT, 9, false, O>) : run(prep<RT, 10, false, O>);
          return;
        }
#endif
        !dq     ? run(prep<RT, 0, false, O>)
        : d.ts  ? (d.lut ? run(prep<RT, 3, true, O>) : run(prep<RT, 3, false, O>))
        : d.ids ? run(prep<RT, 4, false, O>)
        : d.lut ? (d.gs ? run(prep<RT, 2, true, O>) : run(prep<RT, 1, true, O>))
        : d.gs  ? run(prep<RT, 2, false, O>)
                : run(prep<RT, 1, false, O>);
      };
      one ? go(std::true_type{}) : go(std::false_type{});
    };
    if (R == 8)
      pick(std::integral_constant<int, 8>{});
    else if (R == 16)
      pick(std::integral_constant<int, 16>{});
    else
      pick(std::integral_constant<int, 32>{});
    return;
  }

  const int ch = kPrepChunk;
  const int nC = std::max(1, (M + ch - 1) / ch);
  TVM_FFI_ICHECK(workspace.numel() >= static_cast<int64_t>(nC + 1) * e) << "workspace is too small";
  const int ints = max_smem / static_cast<int>(sizeof(int)) - 64;  // [W][E] + [E], wsum aside
  TVM_FFI_ICHECK(2 * e <= ints) << "num_experts is too large for the shared table";
  const int W = std::max(1, std::min({32, ints / e - 1, (ch + 31) / 32}));
  const int Q = ((ch + W - 1) / W + 31) / 32 * 32;
  int* pc = static_cast<int*>(workspace.data_ptr());
  int* off = pc + static_cast<long>(nC) * e;
  const int sm_e = e * static_cast<int>(sizeof(int)), sm_p = (W + 1) * sm_e;
  auto big = [&](auto kern, int smem) {
    if (smem > 48 * 1024 - 256) raise_smem_limit(kern, max_smem);
  };
  big(prepx_count<0>, sm_e);
  const int sm_q = d.ts ? std::max(sm_e, 128) : sm_e;  // DQ 3: dequant_pt's 128 B
#ifdef W4A16_SM80_ACT
  auto count_mx = [&](auto f, bool launch) {  // DQ 8: sm_q
    constexpr auto kern = prepx_count<4 + decltype(f)::value>;
    launch ? kern<<<nC + dq_ctas, 1024, sm_q, st>>>(ids, M, e, ch, pc, d, al) : big(kern, sm_q);
  };
  auto mx = [&](bool launch) {
    x_fmt == 1   ? count_mx(std::integral_constant<int, 1>{}, launch)
    : x_fmt == 2 ? count_mx(std::integral_constant<int, 2>{}, launch)
    : x_fmt == 3 ? count_mx(std::integral_constant<int, 3>{}, launch)
                 : count_mx(std::integral_constant<int, 4>{}, launch);
  };
  if (x_fmt) mx(false);
#elif defined(W4A16_SM80_OW)
  auto mx = [&](bool launch) {  // x_fmt 5 and 6
    auto go = [&](auto kern) {
      launch ? kern<<<nC + dq_ctas, 1024, sm_q, st>>>(ids, M, e, ch, pc, d, al) : big(kern, sm_q);
    };
    x_fmt == 5 ? go(prepx_count<9>) : go(prepx_count<10>);
  };
  if (x_fmt) mx(false);
#endif
  if (dq && !x_fmt)
    d.ts    ? big(prepx_count<3>, sm_q)
    : d.ids ? big(prepx_count<4>, sm_e)
    : d.gs  ? big(prepx_count<2>, sm_e)
            : big(prepx_count<1>, sm_e);
  d.cta0 = nC;
  auto route = [&](auto tile) {
    constexpr int RT = decltype(tile)::value;
    big(prepx_scan<RT>, sm_e);
    big(prepx_place<RT>, sm_p);
    if (!dq)
      prepx_count<<<nC, 1024, sm_e, st>>>(ids, M, e, ch, pc, d, al);
    else if (x_fmt)
      mx(true);
    else if (d.ts)
      prepx_count<3><<<nC + dq_ctas, 1024, sm_q, st>>>(ids, M, e, ch, pc, d, al);
    else if (d.ids)
      prepx_count<4><<<nC + dq_ctas, 1024, sm_e, st>>>(ids, M, e, ch, pc, d, al);
    else if (d.gs)
      prepx_count<2><<<nC + dq_ctas, 1024, sm_e, st>>>(ids, M, e, ch, pc, d, al);
    else
      prepx_count<1><<<nC + dq_ctas, 1024, sm_e, st>>>(ids, M, e, ch, pc, d, al);
    prepx_scan<RT><<<1, 1024, sm_e, st>>>(e, nC, pc, off, m, m + 1, m + 1 + nb, rm);
    prepx_place<RT><<<nC, 1024, sm_p, st>>>(ids, M, e, ch, W, Q, pc, off, rm);
  };
  if (R == 96)
    route(std::integral_constant<int, 96>{});
  else
    route(std::integral_constant<int, 64>{});
}

void w4a16_moe_sm80_prep(TensorView topk_ids, TensorView meta, TensorView rowmap,
                         TensorView workspace, int64_t num_experts, int64_t row_tile,
                         int64_t max_blocks, tvm::ffi::Optional<TensorView> x,
                         tvm::ffi::Optional<TensorView> x_sf, tvm::ffi::Optional<TensorView> x_out,
                         bool sf_swizzled, tvm::ffi::Optional<TensorView> slot_experts,
                         tvm::ffi::Optional<TensorView> x_ts, int64_t x_fmt,
                         tvm::ffi::Optional<TensorView> alphas, tvm::ffi::Optional<TensorView> num1,
                         tvm::ffi::Optional<TensorView> num2, tvm::ffi::Optional<TensorView> den1,
                         tvm::ffi::Optional<TensorView> den2) {
  prep_host(topk_ids, meta, rowmap, workspace, num_experts, row_tile, max_blocks, x, x_sf, x_out,
            sf_swizzled, slot_experts, x_ts, x_fmt, alphas, num1, num2, den1, den2, nullptr, 0);
}

// One GEMM over the routed blocks. GEMM1 (activation 1: silu(gate) * up, 2: relu(x)^2) reads act
// [tokens][K] through rowmap and writes the blocked intermediate [max_blocks x row_tile][Nout];
// GEMM2 (activation 0) reads that and writes [tokens * top_k][Nout]. Packed weights [E][N / 128
// chunks][k steps], N a multiple of 128 (gated: gate and up each padded to 64); alpha [E]
// per-expert global scales. fc2_num / fc2_den (GEMM1; float32 [E] or [1], den absent or zero:
// fc2_num): the activation is quantized to NVFP4 under that global scale and written as BF16 code x
// scale. topk_weights (GEMM2): sum_out = out's top-k sum with topk_ids in [0, id_end) (finalize).
// counters: the prep's workspace. row_scales (per-token NVFP4, variant kBase, row_tile <= 64, relu2
// or GEMM2): GEMM1 the token scales s_t [tokens] (alpha s_t per row), GEMM2 row_quant's or row_mx
// fmt 4's [max_blocks x row_tile] (alpha unused).
void w4a16_moe_sm80_finalize(TensorView y, TensorView topk_weights, TensorView topk_ids,
                             TensorView out, int64_t top_k, int64_t id_end);
void w4a16_moe_sm80_gemm(
    TensorView packed_weights, TensorView alpha, TensorView act, TensorView meta, TensorView rowmap,
    TensorView out, int64_t row_tile, int64_t activation, int64_t top_k, int64_t N, int64_t K,
    int64_t Nout, int64_t max_blocks, int64_t variant, tvm::ffi::Optional<TensorView> fc2_num,
    tvm::ffi::Optional<TensorView> fc2_den, tvm::ffi::Optional<TensorView> topk_weights,
    tvm::ffi::Optional<TensorView> topk_ids, tvm::ffi::Optional<TensorView> sum_out,
    tvm::ffi::Optional<TensorView> counters, tvm::ffi::Optional<TensorView> row_scales,
    int64_t id_end, tvm::ffi::Optional<TensorView> act_p0, tvm::ffi::Optional<TensorView> act_p1,
    tvm::ffi::Optional<TensorView> act_p2, double act_s0, double act_s1, double act_s2,
    int64_t act_p_alpha, tvm::ffi::Optional<TensorView> bias, bool bias_alpha,
    tvm::ffi::Optional<TensorView> lora, tvm::ffi::Optional<TensorView> routing_weights,
    tvm::ffi::Optional<TensorView> act_out, tvm::ffi::Optional<TensorView> alpha_up) {
  CHECK_INPUT_AND_TYPE(packed_weights, dl_uint8);
  CHECK_INPUT_AND_TYPE(alpha, dl_float32);
  CHECK_INPUT_AND_TYPE(act, kXdl);
  CHECK_INPUT_AND_TYPE(out, kOdl);
  TVM_FFI_ICHECK(!kOutOnly ||
                 (activation == 0 && !topk_weights.has_value() && !row_scales.has_value()))
      << "the FP16- and FP32-output modules run GEMM2 alone";
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(act.data_ptr()) & 15) == 0 &&
                 (reinterpret_cast<uintptr_t>(packed_weights.data_ptr()) & 15) == 0)
      << "act and packed weights must be 16 B aligned";
  TVM_FFI_ICHECK(N % kTileN == 0 && K % 16 == 0 && Nout % 8 == 0 && Nout <= N)
      << "W4A16 MoE GEMM: shape";
  check_row_tile(row_tile, true);
  TVM_FFI_ICHECK(activation >= 0 && activation <= 2) << "activation must be 0, 1 or 2";
  TVM_FFI_ICHECK(!kExt || activation == 0 || activation == kExtMode)
      << "activation " << activation << " is not this module's";
  const bool g1 = activation != 0;
  TVM_FFI_ICHECK(
      variant == kBase || (variant == kStage2 && row_tile == 64) ||
      ((variant == kG2Lin || variant == kG2W64x || variant == kG2W64v) && row_tile == 64 && !g1) ||
      (variant == kW64s && row_tile == 64 && g1) ||
      ((variant == kX96 || variant == kQ12) && row_tile == 96))
      << "variant " << variant << " does not run row_tile " << row_tile << ", activation "
      << activation;
  ffi::CUDADeviceGuard device_guard(act.device().device_id);
  const cudaStream_t st = get_stream(act.device());
  GemmParamsFq q{};
  GemmParams& p = q;
  p.w = static_cast<const uint8_t*>(packed_weights.data_ptr());
  p.alpha = static_cast<const float*>(alpha.data_ptr());
  p.act = static_cast<const XT*>(act.data_ptr());
  set_blocks(p, meta, max_blocks, rowmap, out, N, K, Nout);
  if (g1) p.topk_dm = cutlass::FastDivmod(static_cast<int>(top_k));  // G1 only; G2 keeps identity
  p.id_end = static_cast<int>(id_end);
  const bool fq = fc2_num.has_value();
  TVM_FFI_ICHECK(fq || !fc2_den.has_value()) << "fc2_den needs fc2_num";
  if (fq) {
    TVM_FFI_ICHECK(g1) << "NVFP4 activation output is a GEMM1 epilogue";
    TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(p.out) & 15) == 0) << "out must be 16 B aligned";
    const int64_t E = alpha.numel();
    auto scale = [&](TensorView t, const float*& ptr, int& stride) {
      CHECK_INPUT_AND_TYPE(t, dl_float32);
      TVM_FFI_ICHECK(t.numel() == 1 || t.numel() == E) << "FC2 global scale must be [1] or [E]";
      ptr = static_cast<const float*>(t.data_ptr());
      stride = t.numel() == 1 ? 0 : 1;
    };
    scale(fc2_num.value(), q.fq_num, q.fq_num_stride);
    if (fc2_den.has_value()) scale(fc2_den.value(), q.fq_den, q.fq_den_stride);
  }
  const bool ext = act_p0.has_value() || act_p1.has_value() || act_p2.has_value() ||
                   bias.has_value() || lora.has_value() || routing_weights.has_value() ||
                   act_out.has_value() || alpha_up.has_value();
#ifdef W4A16_SM80_ACT
  {
    GemmExt& x = p.x;
    const tvm::ffi::Optional<TensorView>* ap[3] = {&act_p0, &act_p1, &act_p2};
    const double as[3] = {act_s0, act_s1, act_s2};
    for (int i = 0; i < 3; ++i) {
      x.as[i] = static_cast<float>(as[i]);
      if (!ap[i]->has_value()) continue;
      TensorView t = ap[i]->value();
      CHECK_INPUT_AND_TYPE(t, dl_float32);
      TVM_FFI_ICHECK(t.numel() == 1 || t.numel() == alpha.numel())
          << "activation parameters must be [1] or [E]";
      x.ap[i] = static_cast<const float*>(t.data_ptr());
      x.ap_one |= (t.numel() == 1) << i;
    }
    x.ap_alpha = static_cast<int>(act_p_alpha);
    if (bias.has_value()) {
      TensorView t = bias.value();
      CHECK_INPUT(t);
      TVM_FFI_ICHECK(t.numel() == alpha.numel() * Nout * (activation == 1 ? 2 : 1))
          << "bias must be [E, Nout] ([E, 2 Nout] gated)";
      x.bias = t.data_ptr();
      x.bias_t = t.dtype() == dl_float32 ? 0 : t.dtype() == dl_bfloat16 ? 1 : 2;
      TVM_FFI_ICHECK(x.bias_t < 2 || t.dtype() == dl_float16) << "bias must be FP32, BF16 or FP16";
      x.bias_alpha = bias_alpha;
    }
    if (lora.has_value()) {
      TVM_FFI_ICHECK(activation == 1) << "LoRA delta: gated GEMM1";
      CHECK_INPUT_AND_TYPE(lora.value(), dl_bfloat16);
      TVM_FFI_ICHECK(lora.value().numel() == act.numel() / K * top_k * 2 * Nout)
          << "LoRA delta must be [tokens x top_k, 2 Nout]";
      x.lora = static_cast<const __nv_bfloat16*>(lora.value().data_ptr());
    }
    if (routing_weights.has_value()) {
      TensorView t = routing_weights.value();
      CHECK_INPUT(t);
      TVM_FFI_ICHECK(g1 && (t.dtype() == dl_float32 || t.dtype() == kXdl) &&
                     t.numel() == act.numel() / K * top_k)
          << "routing weights: GEMM1, FP32 or the 16-bit type [tokens, top_k]";
      x.rw = t.data_ptr();
      x.rw16 = t.dtype() == kXdl;
    }
    if (act_out.has_value()) {
      CHECK_INPUT_AND_TYPE(act_out.value(), dl_bfloat16);
      TVM_FFI_ICHECK(g1 && act_out.value().numel() == act.numel() / K * top_k * Nout)
          << "activation output: GEMM1, [tokens x top_k, Nout]";
      x.act_out = static_cast<__nv_bfloat16*>(act_out.value().data_ptr());
    }
    if (alpha_up.has_value()) {
      CHECK_INPUT_AND_TYPE(alpha_up.value(), dl_float32);
      TVM_FFI_ICHECK(g1 && activation == 1 && alpha_up.value().numel() == alpha.numel())
          << "the linear half's alpha: gated GEMM1, [E]";
      x.up = static_cast<const float*>(alpha_up.value().data_ptr());
    }
  }
#else
  TVM_FFI_ICHECK(!ext && act_p_alpha == 0)
      << "activation parameters, bias, LoRA, routing weights, the activation output and alpha_up "
         "take a W4A16_SM80_ACT module";
#endif
  const bool pt = row_scales.has_value();
  if (pt) {
    TensorView rs = row_scales.value();
    CHECK_INPUT_AND_TYPE(rs, dl_float32);
    TVM_FFI_ICHECK(variant == kBase && row_tile <= 64 && !fq)
        << "row_scales: variant kBase, row_tile <= 64, a GEMM1 or GEMM2";
    TVM_FFI_ICHECK(g1 ? rs.numel() >= act.numel() / K : rs.numel() >= max_blocks * row_tile)
        << "row_scales: GEMM1 [tokens], GEMM2 [max_blocks x row_tile]";
    p.ws = static_cast<float*>(rs.data_ptr());
    // GEMM1 loads one scale per row, GEMM2 a float2 per row pair
    TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(p.ws) & (g1 ? 3 : 7)) == 0)
        << "row_scales: GEMM1 4 B, GEMM2 8 B aligned";
  }
  const int columns = static_cast<int>(N / kTileN);
  const bool nc2 = row_tile == 96 || variant == kW64s || variant == kG2W64x || variant == kG2W64v;
  const int grid = static_cast<int>(max_blocks) * (nc2 ? (columns + 1) / 2 : columns);
  const int R = static_cast<int>(row_tile);
  const bool kt = K % kTileK != 0;
  // Decode (finalize's n <= 256) at R 8: the last CTA of each column chunk sums it (fin_chunk).
  const bool sum = topk_weights.has_value();
  bool fuse = false;
  if (sum) {
    TVM_FFI_ICHECK(!g1 && topk_ids.has_value() && sum_out.has_value() && counters.has_value())
        << "the top-k sum takes GEMM2, topk_ids, sum_out and counters";
    TensorView tw = topk_weights.value(), so = sum_out.value(), ct = counters.value();
    CHECK_INPUT(tw);
    TVM_FFI_ICHECK(tw.dtype() == kXdl || tw.dtype() == dl_float32)
        << "topk_weights must be float32 or the 16-bit type";
    CHECK_INPUT_AND_TYPE(topk_ids.value(), dl_int32);
    CHECK_INPUT_AND_TYPE(so, kXdl);
    CHECK_INPUT_AND_TYPE(ct, dl_int32);
    CHECK_DIM(2, so);
    TVM_FFI_ICHECK(so.size(1) == Nout && Nout % 8 == 0 &&
                   (reinterpret_cast<uintptr_t>(so.data_ptr()) & 15) == 0)
        << "sum_out must be [tokens, Nout], 8 | Nout, 16 B aligned";
    constexpr int kFinTopK = 4 * Cfg<8, 1>::kStageBytes / (kTileN * 2 + 8);  // fin_chunk's stage
    fuse = R == 8 && variant == kBase && so.size(0) * (Nout / 8) <= 256 && columns <= kFinCnt &&
           ct.numel() >= kFinCnt && top_k <= kFinTopK;
    if (fuse) {
      q.fin_w = tw.data_ptr();
      q.fin_ids = static_cast<const int*>(topk_ids.value().data_ptr());
      q.sum_out = static_cast<XT*>(so.data_ptr());
      q.tokens = static_cast<int>(so.size(0));
      q.fin16 = tw.dtype() == kXdl;
      p.cnt = static_cast<int*>(ct.data_ptr());
      p.top_k = static_cast<int>(top_k);
    }
  }
  auto run = [&](auto act_c, auto kt_c, auto fq_c) {
    constexpr int A = decltype(act_c)::value;
    constexpr bool T = decltype(kt_c)::value;
    constexpr bool F = decltype(fq_c)::value;
    GemmParamsT<F> const& pq = q;
    if (pt) {
      if constexpr (!F || A == 0) launch_tile<A, T, false, false, false, F, true>(R, pq, grid, st);
    } else if constexpr (F && A == 0) {
      launch_gemm<8, 8, 8, 0, 4, T, 1, false, false, false, true>(pq, grid, st);  // fuse
    } else if (variant == kBase)
      launch_tile<A, T, false, false, false, F>(R, pq, grid, st);
    else if (variant == kStage2)
      launch_tile<A, T, true, false, false, F>(R, pq, grid, st);
    else if (variant == kX96)
      launch_tile<A, T, false, true, false, F>(R, pq, grid, st);
    else if (variant == kQ12)
      launch_tile<A, T, false, true, true, F>(R, pq, grid, st);
    else if constexpr (A == 0) {
      if (variant == kG2Lin)
        launch_gemm<64, 4, 4, 0, 2, T>(p, grid, st);
      else if (variant == kG2W64v)
        launch_gemm<64, 4, 4, 0, 2, T, 2, false, false, true>(p, grid, st);
      else
        launch_gemm<64, 4, 4, 0, 2, T, 2>(p, grid, st);
    } else {
      launch_gemm<64, 4, 4, A, 2, T, 2, false, false, false, F>(pq, grid, st);
    }
  };
  auto run_kt = [&](auto act_c) {
    if (fq || fuse)
      kt ? run(act_c, std::true_type{}, std::true_type{})
         : run(act_c, std::false_type{}, std::true_type{});
    else
      kt ? run(act_c, std::true_type{}, std::false_type{})
         : run(act_c, std::false_type{}, std::false_type{});
  };
  if (activation == 0)
    run_kt(std::integral_constant<int, 0>{});
  else if constexpr (kExt)  // the module's activation only
    run_kt(std::integral_constant<int, kExtMode>{});
  else if (activation == 1)
    run_kt(std::integral_constant<int, 1>{});
  else
    run_kt(std::integral_constant<int, 2>{});
  if (sum && !fuse)
    w4a16_moe_sm80_finalize(out, topk_weights.value(), topk_ids.value(), sum_out.value(), top_k,
                            id_end);
}

#ifdef W4A16_SM80_OW
// The dense mm_fp4 (OW): out [rows][Nout] = alpha x act w^T, act [rows][K] BF16 (prep's restored
// NVFP4 activation, one expert: meta and rowmap of prep; without act_sf each 8 values in pair_k4's
// order), w the NVFP4 weights [N][K / 2] as they are, sf their E4M3 block scales 128x4-swizzled
// [pad(N, 128)][pad(K / 16, 4)]; alpha [1], or [rows] per row with alpha_rows. Columns N .. Nout -
// 1 are 0. With shuffled (NVFP4, N % 32 == 0) w and sf hold their rows in TRT-LLM's
// epilogue-tile-128 shuffle (nvfp4_quantize do_shuffle). gemm_fp4_split_k: gemm_fp4 split over K
// into split CTAs per tile (NVFP4, K % 128 == 0), sk_ws float32 >= tiles x split x row_tile x 128
// their partial sums (a grouped split -2: the tiles of the last wave of P), sk_cnt int32 >= tiles
// zeroed once (each launch leaves it zero). The caller holds act's device guard and passes its
// stream st.
static void gemm_fp4_sk_on(cudaStream_t st, TensorView w, TensorView sf, TensorView alpha,
                           TensorView act, TensorView meta, TensorView rowmap, TensorView out,
                           int64_t row_tile, int64_t N, int64_t K, int64_t max_blocks,
                           bool alpha_rows, tvm::ffi::Optional<TensorView> act_sf, bool shuffled,
                           tvm::ffi::Optional<TensorView> act_sf_off, int64_t act_shift,
                           int64_t split, tvm::ffi::Optional<TensorView> sk_ws,
                           tvm::ffi::Optional<TensorView> sk_cnt, bool exact_blocks = false) {
  // exact_blocks: meta[0] is max_blocks (the dense prep's), so the grid's tiles are the kernel's;
  // else meta[0] <= max_blocks and the kernel's tiles may be fewer than the grid's, where the
  // grouped splits (-2, -3: windows on the tile count, a trap outside) are refused
  // act_sf: MXFP4 (E8M0 scales of both operands, the activation's 128x4 [pad(M, 128)][4 nka]).
  // act_sf_off (int32 [groups]): w, sf (NVFP4 too, group e's at e [pad(N, 128)][4 nka]) and
  // act_sf as GemmParamsMx's groups, act block-ordered, alpha [groups]. act_shift: MXFP4's sh.
  const bool mx = act_sf.has_value();
  TVM_FFI_ICHECK(!kF16 || (!mx && !shuffled))
      << "the FP16 module's gemm_fp4 takes unshuffled NVFP4 weights only";
  const int64_t groups = act_sf_off.has_value() ? act_sf_off.value().numel() : 1;
  TVM_FFI_ICHECK(act_shift == 0 || (mx && act_shift == 7)) << "act_shift: 0, or MXFP4's 7";
  TVM_FFI_ICHECK(!shuffled || (!mx && N % 32 == 0 && groups == 1))
      << "shuffled weights: NVFP4, N % 32 == 0, one group";
  CHECK_INPUT_AND_TYPE(w, dl_uint8);
  CHECK_INPUT_AND_TYPE(sf, dl_uint8);
  CHECK_INPUT_AND_TYPE(alpha, dl_float32);
  CHECK_INPUT_AND_TYPE(act, kXdl);
  CHECK_INPUT_AND_TYPE(out, kOdl);
  CHECK_DIM(2, out);
  const int64_t Nout = out.size(1), n_pad = (N + kTileN - 1) / kTileN * kTileN,
                nka = mx ? (K + 127) / 128 : (K + 63) / 64;
  TVM_FFI_ICHECK(N > 0 && K > 0 && K % 32 == 0 && Nout % 8 == 0 && Nout <= n_pad)
      << "W4A16 dense FP4 GEMM: shape";
  TVM_FFI_ICHECK(w.numel() >= groups * N * (K / 2) && sf.numel() >= groups * n_pad * nka * 4 &&
                 alpha.numel() >= (alpha_rows ? out.size(0) : groups))
      << "w [N, K / 2], sf [pad(N, 128), pad(K / 16, 4)], alpha [groups] or [rows]";
  if (mx) {
    const TensorView asf = act_sf.value();
    CHECK_INPUT_AND_TYPE(asf, dl_uint8);
    TVM_FFI_ICHECK(
        (act_sf_off.has_value() || asf.numel() >= (out.size(0) + 127) / 128 * 128 * nka * 4) &&
        (reinterpret_cast<uintptr_t>(asf.data_ptr()) & 3) == 0)
        << "act_sf [pad(M, 128), pad(K / 32, 4)], 4 B aligned";
  }
  if (act_sf_off.has_value()) {
    CHECK_INPUT_AND_TYPE(act_sf_off.value(), dl_int32);
  }
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0 &&
                 (reinterpret_cast<uintptr_t>(sf.data_ptr()) & 15) == 0 &&
                 (reinterpret_cast<uintptr_t>(act.data_ptr()) & 15) == 0)
      << "w, sf and act must be 16 B aligned";
  check_row_tile(row_tile);
  GemmParamsMx p{};  // the NVFP4 launches take its GemmParamsOw
  p.w = static_cast<const uint8_t*>(w.data_ptr());
  p.sf = static_cast<const uint8_t*>(sf.data_ptr());
  p.nka = static_cast<int>(nka);
  p.alpha_rows = alpha_rows;
  p.alpha = static_cast<const float*>(alpha.data_ptr());
  p.act = static_cast<const XT*>(act.data_ptr());
  set_blocks(p, meta, max_blocks, rowmap, out, N, K, Nout);
  p.asf = mx ? static_cast<const uint8_t*>(act_sf.value().data_ptr()) : nullptr;
  p.asf_off =
      act_sf_off.has_value() ? static_cast<const int*>(act_sf_off.value().data_ptr()) : nullptr;
  p.sh = static_cast<int>(act_shift);
  const int grid = static_cast<int>(max_blocks * (n_pad / kTileN));
  const int rt = static_cast<int>(row_tile);
  // split -2, -3: the grouped split over K (1: groups of tiles, 2: all tiles one group) on a base
  // split of 2 (kSkSlots partial sums a tile)
  const int grouped = split < 0 ? static_cast<int>(-split) - 1 : 0;
  TVM_FFI_ICHECK(!grouped || exact_blocks)
      << "grouped split-K (-2, -3): the dense mm_fp4 path only (meta[0] == max_blocks)";
  const int64_t base = grouped ? 2 : split, slots = grouped ? kSkSlots : split;
  if (base > 1) {
    TVM_FFI_ICHECK(!mx && !shuffled && groups == 1 && K % kTileK == 0 && base <= K / kTileK &&
                   sk_ws.has_value() && sk_cnt.has_value())
        << "split-K: NVFP4, unshuffled, one group, K % 128 == 0, split <= K / 128, sk_ws, sk_cnt";
    CHECK_INPUT_AND_TYPE(sk_ws.value(), dl_float32);
    CHECK_INPUT_AND_TYPE(sk_cnt.value(), dl_int32);
    const int64_t P1 = grouped == 1 ? grouped_resident(act.device().device_id, 1) : 0;
    const int64_t ws_tiles = grouped == 1 ? grouped_sum_tiles(grid, static_cast<int>(P1), 1) : grid;
    TVM_FFI_ICHECK(sk_ws.value().numel() >= ws_tiles * slots * row_tile * 128 &&
                   sk_cnt.value().numel() >= grid)
        << "sk_ws [tiles x split x row_tile x 128] (grouped mode 1: the last wave's tiles), sk_cnt "
           "[tiles]";
    p.ws = static_cast<float*>(sk_ws.value().data_ptr());
    p.cnt = static_cast<int*>(sk_cnt.value().data_ptr());
  }
  TVM_FFI_ICHECK(split >= -3 && split != -1) << "grouped split-K: split -2 or -3";
  const int spl = static_cast<int>(base > 1 ? base : 1);
  auto tile = [&](auto kt, GemmParamsMx const& q, int g) {
    constexpr bool T = decltype(kt)::value;
    if constexpr (kF16) {
      launch_tile_ow<T, false, false>(rt, q, g, st, spl, grouped);
    } else {
      mx         ? launch_tile_ow<T, true, false>(rt, q, g, st, spl)
      : shuffled ? launch_tile_ow<T, false, true>(rt, q, g, st, spl)
                 : launch_tile_ow<T, false, false>(rt, q, g, st, spl, grouped);
    }
  };
  // R64 tiles walk the N chunks fastest, so each of the max_blocks row tiles streams all of w from
  // DRAM once the weights exceed L2: N slices of at most L2 / 2 bytes, one launch each (every row
  // tile, a slice of the chunks), keep a slice resident across the row tiles. Only where the grid's
  // tiles are the kernel's (exact_blocks): the row paths' meta[0] may be far below max_blocks
  // (a masked bmm), and each slice would then launch a grid of early-exiting CTAs
  int nslice = 1;
  const int64_t n_chunks = n_pad / kTileN;
  if (exact_blocks && rt == 64 && base == 1 && !grouped && !mx && !shuffled && groups == 1 &&
      N == n_pad && Nout == N && max_blocks >= kSliceMinTiles) {
    // a failed or empty device query leaves the whole launch
    int l2 = 0, sms = 0;
    const bool queried = cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize,
                                                act.device().device_id) == cudaSuccess &&
                         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                                act.device().device_id) == cudaSuccess &&
                         l2 > 0 && sms > 0;
    if (queried) {
      const int64_t half = std::max(l2 / 2, 1), wbytes = N * (K / 2) + n_pad * nka * 4;
      nslice = static_cast<int>(std::min((wbytes + half - 1) / half, n_chunks));
      // the busiest SM runs ceil(grid / SMs) CTAs of a launch: the slices' sum must not exceed the
      // whole launch's by more than 1 / kSliceTailDen, else one launch
      int64_t slots = 0;
      for (int s = 0; s < nslice; ++s)
        slots +=
            (max_blocks * (n_chunks * (s + 1) / nslice - n_chunks * s / nslice) + sms - 1) / sms;
      const int64_t whole = (static_cast<int64_t>(grid) + sms - 1) / sms;
      if ((slots - whole) * kSliceTailDen > whole) nslice = 1;
    }
  }
  auto run = [&](auto kt) {
    for (int s = 0; s < nslice; ++s) {
      if (nslice == 1) {
        tile(kt, p, grid);
        continue;
      }
      const int64_t c0 = n_chunks * s / nslice, c1 = n_chunks * (s + 1) / nslice;
      GemmParamsMx q = p;
      q.w += c0 * kTileN * (K / 2);
      q.sf += c0 * nka * 512;
      q.out = reinterpret_cast<XT*>(reinterpret_cast<uint8_t*>(p.out) + c0 * kTileN * sizeof(OT));
      q.N = static_cast<int>((c1 - c0) * kTileN);
      tile(kt, q, static_cast<int>(max_blocks * (c1 - c0)));
    }
  };
  K % kTileK != 0 ? run(std::true_type{}) : run(std::false_type{});
}

void w4a16_moe_sm80_gemm_fp4_split_k(TensorView w, TensorView sf, TensorView alpha, TensorView act,
                                     TensorView meta, TensorView rowmap, TensorView out,
                                     int64_t row_tile, int64_t N, int64_t K, int64_t max_blocks,
                                     bool alpha_rows, tvm::ffi::Optional<TensorView> act_sf,
                                     bool shuffled, tvm::ffi::Optional<TensorView> act_sf_off,
                                     int64_t act_shift, int64_t split,
                                     tvm::ffi::Optional<TensorView> sk_ws,
                                     tvm::ffi::Optional<TensorView> sk_cnt) {
  ffi::CUDADeviceGuard device_guard(act.device().device_id);
  gemm_fp4_sk_on(get_stream(act.device()), w, sf, alpha, act, meta, rowmap, out, row_tile, N, K,
                 max_blocks, alpha_rows, act_sf, shuffled, act_sf_off, act_shift, split, sk_ws,
                 sk_cnt);
}

void w4a16_moe_sm80_gemm_fp4(TensorView w, TensorView sf, TensorView alpha, TensorView act,
                             TensorView meta, TensorView rowmap, TensorView out, int64_t row_tile,
                             int64_t N, int64_t K, int64_t max_blocks, bool alpha_rows,
                             tvm::ffi::Optional<TensorView> act_sf, bool shuffled,
                             tvm::ffi::Optional<TensorView> act_sf_off, int64_t act_shift) {
  w4a16_moe_sm80_gemm_fp4_split_k(w, sf, alpha, act, meta, rowmap, out, row_tile, N, K, max_blocks,
                                  alpha_rows, act_sf, shuffled, act_sf_off, act_shift, 1,
                                  tvm::ffi::Optional<TensorView>(),
                                  tvm::ffi::Optional<TensorView>());
}

namespace {
// A contiguous 1-D (cols 0) or 2-D view of data; the view owns its shape and strides.
struct DenseView {
  int64_t shape[2], strides[2];
  DLTensor dl;
  DenseView(void* data, DLDataType dtype, DLDevice device, int64_t rows, int64_t cols = 0)
      : shape{rows, cols}, strides{cols ? cols : 1, 1} {
    dl = DLTensor{data, device, cols ? 2 : 1, dtype, shape, strides, 0};
  }
  DenseView(const DenseView&) = delete;
  operator TensorView() const { return TensorView(&dl); }
};

bool byte_elems(const TensorView& t) { return t.dtype().bits * t.dtype().lanes == 8; }

bool aligned(const TensorView& t, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) & (a - 1)) == 0;
}

// t [r, c] holds its transpose [c, r] contiguous
bool transposed(const TensorView& t) {
  return t.ndim() == 2 && (t.size(0) == 1 || t.stride(0) == 1) &&
         (t.size(1) == 1 || t.stride(1) == t.size(0));
}

// mm_fp4's scratch of `bytes`: the caller's workspace when it is a contiguous byte buffer of `dev`,
// 256 B aligned and at least `bytes` long, else a tensor-allocator buffer that `own` keeps alive. A
// capturing stream always takes the allocator's buffer: a graph must not bake in a workspace that
// other graphs on the stream share.
char* mm_fp4_scratch(const tvm::ffi::Optional<TensorView>& workspace, DLDevice dev, int64_t bytes,
                     ffi::Tensor& own, cudaStream_t st) {
  if (workspace.has_value()) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t query = cudaStreamIsCapturing(st, &capture);
    TVM_FFI_ICHECK(query == cudaSuccess)
        << "mm_fp4: cudaStreamIsCapturing failed: " << cudaGetErrorString(query);
    const TensorView ws = workspace.value();
    if (capture == cudaStreamCaptureStatusNone && ws.device().device_type == dev.device_type &&
        ws.device().device_id == dev.device_id && byte_elems(ws) && ws.IsContiguous() &&
        aligned(ws, 256) && ws.numel() >= bytes)
      return static_cast<char*>(ws.data_ptr());
  }
  own = alloc_tensor({bytes}, dl_uint8, dev);
  return static_cast<char*>(own.data_ptr());
}
}  // namespace

// mm_fp4's NVFP4 (MXFP4) GEMM in one host call, operands as mm_fp4 takes them: out [M, Nout] = (a @
// b) x alpha, columns N .. Nout - 1 (Nout <= pad(N, 8)) 0, a [M, K / 2], b [K / 2, N] the transpose
// of the [N, K / 2] weights, a_sf and b_sf their swizzled scales (contiguous, or 2-D with their
// transpose contiguous). prep (the dense prep_dense) restores a to BF16 (x_fmt 0: NVFP4, 5: MXFP4,
// 6: NVFP4 under 8x4 swizzled a_sf), then gemm_fp4 (split > 1: gemm_fp4_split_k) writes out; their
// scratch is one buffer (split > 1's arrival counts zeroed by prep): `scratch` when usable
// (mm_fp4_scratch; it must not overlap the operands), else an allocator buffer. False, nothing
// launched: an operand's layout or alignment that the caller normalizes first (out: Nout % 8 == 0,
// contiguous, 16 B aligned).
bool w4a16_moe_sm80_mm_fp4(TensorView a, TensorView b, TensorView a_sf, TensorView b_sf,
                           TensorView alpha, TensorView out, int64_t row_tile, int64_t x_fmt,
                           bool shuffled, int64_t split, tvm::ffi::Optional<TensorView> scratch) {
  // a16: a [M, K] of the module's 16-bit type, quantized by prep under a_sf, FP32 [1] the global
  // scale (fp4_quantize's), with the input quantizer's recipe (x_fmt 0)
  const bool a16 = a.dtype() == kAdl && x_fmt == 0;
  // a16: a [M, K] or, for a K the weights padded to 32 (b [K_pad / 2, N], the pad zero, as its
  // scales'), [M, K_pad - 16]: prep zero-fills the rest of the row
  TVM_FFI_ICHECK(
      a.ndim() == 2 && b.ndim() == 2 && out.ndim() == 2 &&
      (a16 ? a.size(1) <= 2 * b.size(0) && 2 * b.size(0) - a.size(1) < 32 : a.size(1) == b.size(0)))
      << "mm_fp4: a [M, K / 2] (16-bit: [M, K], or [M, K - 16] for a weight padded to 32), "
         "b [K / 2, N], out [M, Nout]";
  const int64_t M = a.size(0), kh = b.size(0), N = b.size(1), K = 2 * kh, Nout = out.size(1);
  TVM_FFI_ICHECK(M > 0 && out.size(0) == M && Nout >= N && Nout <= (N + 7) / 8 * 8)
      << "mm_fp4: out [M, Nout], N <= Nout <= pad(N, 8)";
  TVM_FFI_ICHECK(row_tile > 0 && (split > 0 || (split < -1 && split >= -3)))
      << "mm_fp4: row_tile positive, split positive (or -2, -3: a grouped split)";
  CHECK_CUDA(a);
  CHECK_DEVICE(b, a);
  CHECK_DEVICE(a_sf, a);
  CHECK_DEVICE(b_sf, a);
  CHECK_DEVICE(alpha, a);
  CHECK_DEVICE(out, a);
  const int64_t R = row_tile, nb = (M + R - 1) / R, nmeta = 1 + 2 * nb, nrow = nb * R,
                sp = split < 0 ? 2 : split, tiles = sp > 1 ? nb * ((N + kTileN - 1) / kTileN) : 0;
  if (!(a16 || byte_elems(a)) || !a.IsContiguous() || !aligned(a, 16) || !byte_elems(b) ||
      !(kh == 1 || b.stride(0) == 1) || !(N == 1 || b.stride(1) == kh) || !aligned(b, 16) ||
      !byte_elems(b_sf) || !(b_sf.IsContiguous() || transposed(b_sf)) || !aligned(b_sf, 16) ||
      !(a16 ? a_sf.dtype() == dl_float32 && a_sf.numel() == 1
            : byte_elems(a_sf) && (a_sf.IsContiguous() || transposed(a_sf))) ||
      !aligned(a_sf, 4) || Nout % 8 != 0 || !out.IsContiguous() || !aligned(out, 16))
    return false;
  const DLDevice dev = a.device();
  ffi::CUDADeviceGuard device_guard(dev.device_id);
  const int64_t nsum =  // split -2 keeps partial sums for the last wave's tiles only
      (split == -2 ? grouped_sum_tiles(tiles, grouped_resident(dev.device_id, 1), 1) : tiles) *
      (split < 0 ? kSkSlots : split) * R * kTileN;
  // prep's ints and the arrival counts, the BF16 activation and split > 1's partial sums, each
  // 256 B aligned
  auto up = [](int64_t bytes) { return (bytes + 255) / 256 * 256; };
  const cudaStream_t st = get_stream(dev);
  const int64_t act_at = up(4 * (nmeta + nrow + tiles)),
                sum_at = act_at + up(M * K * kXdl.bits / 8);
  ffi::Tensor own;
  char* base = mm_fp4_scratch(scratch, dev, sum_at + 4 * nsum, own, st);
  int* ip = reinterpret_cast<int*>(base);
  // ids gives prep_dense M, its data unread; no workspace
  DenseView ids(nullptr, dl_int32, dev, M, 1), cnt(ip + nmeta + nrow, dl_int32, dev, tiles),
      meta(ip, dl_int32, dev, nmeta), rowmap(ip + nmeta, dl_int32, dev, nrow),
      workspace(ip, dl_int32, dev, 0), act(base + act_at, kXdl, dev, M, K),
      sums(base + sum_at, dl_float32, dev, nsum),
      x(a.data_ptr(), a16 ? kAdl : dl_uint8, dev, M, a16 ? a.size(1) : kh),
      x_sf(a_sf.data_ptr(), a16 ? dl_float32 : dl_uint8, dev, a_sf.numel()),
      w(b.data_ptr(), dl_uint8, dev, N, kh), sf(b_sf.data_ptr(), dl_uint8, dev, b_sf.numel());
  using Opt = tvm::ffi::Optional<TensorView>;
  const Opt none, sums_o = sp > 1 ? Opt(TensorView(sums)) : none,
                  cnt_o = sp > 1 ? Opt(TensorView(cnt)) : none,
                  asf_o = x_fmt == 5 ? Opt(TensorView(x_sf)) : none;
  prep_host(ids, meta, rowmap, workspace, 1, R, nb, TensorView(x), TensorView(x_sf),
            TensorView(act), !a16, none, none, x_fmt, none, none, none, none, none,
            tiles ? ip + nmeta + nrow : nullptr, tiles, true);
  gemm_fp4_sk_on(st, w, sf, alpha, act, meta, rowmap, out, R, N, K, nb, alpha.numel() > 1, asf_o,
                 shuffled, none, 0, split, sums_o, cnt_o, true);
  return true;
}

// gemm_fp8's input (prep_fp8): x [b bm][K] FP8 as uint8 (fmt 1: E4M3, 2: E5M2; BF16 modules) or
// 16-bit (fmt 0: the module's type, w_fmt 3's), x_out [b bm][pad(K, 32)] of that type; meta and
// rowmap route the b batches of bm = rows / b to blocks of row_tile.
void w4a16_moe_sm80_prep_fp8(TensorView x, TensorView x_out, TensorView meta, TensorView rowmap,
                             int64_t b, int64_t K, int64_t row_tile, int64_t max_blocks,
                             int64_t fmt) {
  TVM_FFI_ICHECK(fmt == 0 || (!kF16 && (fmt == 1 || fmt == 2)))
      << "fmt: 0 (16-bit), 1 (E4M3) or 2 (E5M2; BF16 modules)";
  if (fmt == 0) {
    CHECK_INPUT_AND_TYPE(x, kXdl);
  } else {
    CHECK_INPUT_AND_TYPE(x, dl_uint8);
  }
  CHECK_INPUT_AND_TYPE(x_out, kXdl);
  CHECK_INPUT_AND_TYPE(meta, dl_int32);
  CHECK_INPUT_AND_TYPE(rowmap, dl_int32);
  CHECK_DIM(2, x_out);
  check_row_tile(row_tile);
  const int64_t rows = x_out.size(0), kp = (K + 31) / 32 * 32, R = row_tile;
  TVM_FFI_ICHECK(b >= 1 && rows % b == 0 && K > 0 && K % 16 == 0 && x_out.size(1) == kp &&
                 x.numel() == rows * K)
      << "x [b, m, K] (K % 16 == 0), x_out [b m, pad(K, 32)]";
  const int64_t bm = rows / b, nbb = (bm + R - 1) / R;
  TVM_FFI_ICHECK(b * nbb <= max_blocks && meta.numel() >= 1 + 2 * max_blocks &&
                 rowmap.numel() >= max_blocks * R)
      << "max_blocks, meta or rowmap is too small";
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & (fmt == 0 ? 7 : 3)) == 0 &&
                 (reinterpret_cast<uintptr_t>(x_out.data_ptr()) & 15) == 0)
      << "x must be 4 B aligned (fmt 0: 8 B), x_out 16 B";
  ffi::CUDADeviceGuard device_guard(x.device().device_id);
  const int64_t work = std::max(rows * (kp / 8), b * nbb * R);
  const int grid =
      static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, 1 << 20)));
  auto run = [&](auto kern) {
    kern<<<grid, 256, 0, get_stream(x.device())>>>(
        x.data_ptr(), static_cast<XT*>(x_out.data_ptr()), static_cast<int*>(meta.data_ptr()),
        static_cast<int*>(rowmap.data_ptr()), static_cast<int>(max_blocks), static_cast<int>(R),
        static_cast<int>(nbb), rows, static_cast<int>(bm), static_cast<int>(K),
        static_cast<int>(kp));
  };
  if constexpr (kF16)
    run(prep_fp8<0>);
  else
    fmt == 0 ? run(prep_fp8<0>) : fmt == 1 ? run(prep_fp8<1>) : run(prep_fp8<2>);
}

// The dense mm_fp8 / bmm_fp8 (F8): out [b bm][Nout] = alpha[0] x act w^T (bmm: alpha[0] bs[0], the
// scales' product first) over prep_fp8's act, meta and rowmap; w FP8 as uint8 (w_fmt 1: E4M3, 2:
// E5M2), byte (batch, n, k) at batch batch_stride + n row_stride + (k / 128) kstep_stride + k %
// 128; shuffled (N % 32 == 0, E4M3): row n stored at row shuffled_row(n) (TRT-LLM's
// epilogue-tile-128 shuffle, prepare_low_latency_gemm_weights). Columns N .. Nout - 1 are 0. MXFP8
// (sf): E8M0 block scales, sf the weights' (128x4 [pad(N, 128)][pad(K / 32, 4)], batch b at b
// sf_bstride; shuffled: the rows in the weights' shuffle) and asf the activation's (128x4, or 8x4
// with a8x4, over the b bm rows), alpha 1. GW (gsb): groupwise FP32 scales per k-step, gsa
// [ceil(rows / gm)][nka] of the activation's rows in gm-row groups and gsb [batches][ceil(N /
// 128)][nka] of each batch's 128-row weight groups (any strides), alpha 1. w_fmt 3 (mm_bf16_fp8,
// mm_fp16_fp8; the FP16 module's only, not an out module's): E4M3 weights restored exactly against
// prep_fp8's fmt 0 act, out = alpha[0] act w^T + bias (bias [Nout] of act's type, or none).
void w4a16_moe_sm80_gemm_fp8(TensorView w, TensorView alpha, tvm::ffi::Optional<TensorView> bs,
                             TensorView act, TensorView meta, TensorView rowmap, TensorView out,
                             int64_t row_tile, int64_t N, int64_t K, int64_t max_blocks,
                             int64_t batches, int64_t row_stride, int64_t kstep_stride,
                             int64_t batch_stride, int64_t w_fmt, bool shuffled,
                             tvm::ffi::Optional<TensorView> sf, tvm::ffi::Optional<TensorView> asf,
                             bool a8x4, int64_t sf_bstride, tvm::ffi::Optional<TensorView> gsa,
                             tvm::ffi::Optional<TensorView> gsb, int64_t gm,
                             tvm::ffi::Optional<TensorView> bias) {
  CHECK_INPUT_AND_TYPE(w, dl_uint8);
  CHECK_INPUT_AND_TYPE(alpha, dl_float32);
  CHECK_INPUT_AND_TYPE(act, kXdl);
  CHECK_INPUT_AND_TYPE(out, kOdl);
  CHECK_DIM(2, act);
  CHECK_DIM(2, out);
  if (bs.has_value()) {
    CHECK_INPUT_AND_TYPE(bs.value(), dl_float32);
  }
  TVM_FFI_ICHECK(kF16 ? w_fmt == 3 && !kOutOnly
                      : w_fmt == 1 || w_fmt == 2 || (w_fmt == 3 && !kOutOnly))
      << "w_fmt: 1 (E4M3) or 2 (E5M2; BF16 modules), 3 (E4M3 over a 16-bit act; no out module)";
  TVM_FFI_ICHECK(w_fmt == 3 ? !(shuffled || sf.has_value() || gsb.has_value() || bs.has_value())
                            : !bias.has_value())
      << "w_fmt 3: plain weights, no bs; bias: w_fmt 3 only";
  if (bias.has_value()) {
    CHECK_INPUT_AND_TYPE(bias.value(), kXdl);
    TVM_FFI_ICHECK(bias.value().numel() >= out.size(1)) << "bias [Nout]";
  }
  TVM_FFI_ICHECK(!shuffled || (w_fmt == 1 && N % 32 == 0)) << "shuffled weights: E4M3, N % 32 == 0";
  const int64_t Nout = out.size(1), n_pad = (N + kTileN - 1) / kTileN * kTileN;
  TVM_FFI_ICHECK(N > 0 && K > 0 && K % 16 == 0 && Nout <= n_pad && batches >= 1 &&
                 act.size(1) == (K + 31) / 32 * 32 && act.size(0) == out.size(0))
      << "FP8 dense GEMM: shape";
  TVM_FFI_ICHECK(row_stride % 16 == 0 && kstep_stride % 16 == 0 && batch_stride % 16 == 0 &&
                 w.numel() >= (batches - 1) * batch_stride + (N - 1) * row_stride +
                                  (K - 1) / kTileK * kstep_stride + (K - 1) % kTileK + 1 &&
                 alpha.numel() >= 1 && (!bs.has_value() || bs.value().numel() >= 1))
      << "w strides (16 B multiples) or size, alpha [1], bs [1]";
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0 &&
                 (reinterpret_cast<uintptr_t>(act.data_ptr()) & 15) == 0)
      << "w and act must be 16 B aligned";
  check_row_tile(row_tile);
  const bool mx = sf.has_value();
  TVM_FFI_ICHECK(mx == asf.has_value()) << "MXFP8: sf and asf together";
  const int64_t nka = (K + kTileK - 1) / kTileK;
  const bool gw = gsb.has_value();
  TVM_FFI_ICHECK(gw == gsa.has_value() && !(gw && (mx || shuffled)))
      << "GW: gsa and gsb together, not MXFP8 or shuffled";
  if (gw) {
    const TensorView ga = gsa.value(), gb = gsb.value();
    CHECK_CUDA(ga);
    CHECK_INPUT_TYPE(ga, dl_float32);
    CHECK_CUDA(gb);
    CHECK_INPUT_TYPE(gb, dl_float32);
    CHECK_DIM(2, ga);
    CHECK_DIM(3, gb);
    TVM_FFI_ICHECK(gm >= 1 && ga.size(0) >= (out.size(0) + gm - 1) / gm && ga.size(1) >= nka &&
                   gb.size(0) >= batches && gb.size(1) >= n_pad / kTileN && gb.size(2) >= nka &&
                   ga.stride(0) >= 0 && ga.stride(1) >= 0 && gb.stride(0) >= 0 &&
                   gb.stride(1) >= 0 && gb.stride(2) >= 0)
        << "GW: gsa [ceil(rows / gm)][ceil(K / 128)], gsb [batches][ceil(N / 128)][ceil(K / 128)]";
  }
  if (mx) {
    CHECK_INPUT_AND_TYPE(sf.value(), dl_uint8);
    CHECK_INPUT_AND_TYPE(asf.value(), dl_uint8);
    const int64_t rows = out.size(0);
    TVM_FFI_ICHECK(sf_bstride % 16 == 0 &&
                   sf.value().numel() >= (batches - 1) * sf_bstride + n_pad * nka * 4 &&
                   (reinterpret_cast<uintptr_t>(sf.value().data_ptr()) & 15) == 0)
        << "sf [pad(N, 128), pad(K / 32, 4)] per batch (sf_bstride: a 16 B multiple), 16 B aligned";
    TVM_FFI_ICHECK(asf.value().numel() >=
                       (a8x4 ? (rows + 7) / 8 * 8 : (rows + 127) / 128 * 128) * nka * 4 &&
                   (reinterpret_cast<uintptr_t>(asf.value().data_ptr()) & 3) == 0)
        << "asf [pad(rows, 128) (8x4: 8), pad(K / 32, 4)], 4 B aligned";
  }
  ffi::CUDADeviceGuard device_guard(act.device().device_id);
  const cudaStream_t st = get_stream(act.device());
  GemmParamsF8 p{};
  p.w = static_cast<const uint8_t*>(w.data_ptr());
  p.alpha = static_cast<const float*>(alpha.data_ptr());
  p.bs = bs.has_value() ? static_cast<const float*>(bs.value().data_ptr()) : nullptr;
  p.act = static_cast<const XT*>(act.data_ptr());
  set_blocks(p, meta, max_blocks, rowmap, out, N, K, Nout);
  p.kp = static_cast<int>(act.size(1));
  p.row_stride = row_stride;
  p.kstep_stride = kstep_stride;
  p.batch_stride = batch_stride;
  p.bias = bias.has_value() ? static_cast<const XT*>(bias.value().data_ptr()) : nullptr;
  if (mx) {
    p.sf = static_cast<const uint8_t*>(sf.value().data_ptr());
    p.nka = static_cast<int>(nka);
    p.asf = static_cast<const uint8_t*>(asf.value().data_ptr());
    p.sf_bstride = sf_bstride;
    p.a8x4 = a8x4;
  }
  if (gw) {
    p.gsa = static_cast<const float*>(gsa.value().data_ptr());
    p.gsb = static_cast<const float*>(gsb.value().data_ptr());
    p.sa_r = gsa.value().stride(0);
    p.sa_k = gsa.value().stride(1);
    p.sf_bstride = gsb.value().stride(0);
    p.sb_n = gsb.value().stride(1);
    p.sb_k = gsb.value().stride(2);
    p.gm = static_cast<int>(gm);
  }
  const int grid = static_cast<int>(max_blocks * (n_pad / kTileN));
  const int rt = static_cast<int>(row_tile);
  auto tile = [&](auto kt) {
    constexpr bool T = decltype(kt)::value;
    if (w_fmt == 3) {
      if constexpr (!kOutOnly) launch_tile_ow<T, false, false, 3>(rt, p, grid, st);
    } else if constexpr (!kF16) {
      if (gw)
        w_fmt == 1 ? launch_tile_ow<T, false, false, 1, true>(rt, p, grid, st)
                   : launch_tile_ow<T, false, false, 2, true>(rt, p, grid, st);
      else if (mx)
        shuffled     ? launch_tile_ow<T, true, true, 1>(rt, p, grid, st)
        : w_fmt == 1 ? launch_tile_ow<T, true, false, 1>(rt, p, grid, st)
                     : launch_tile_ow<T, true, false, 2>(rt, p, grid, st);
      else
        shuffled     ? launch_tile_ow<T, false, true, 1>(rt, p, grid, st)
        : w_fmt == 1 ? launch_tile_ow<T, false, false, 1>(rt, p, grid, st)
                     : launch_tile_ow<T, false, false, 2>(rt, p, grid, st);
    }
  };
  K % kTileK != 0 ? tile(std::true_type{}) : tile(std::false_type{});
}
#endif

// Per-token NVFP4 GEMM2 input: the real rows of GEMM1's blocked output y [max_blocks x row_tile][I]
// (I % 16 == 0) quantized per row under gs (the base inverse scale, FP32 [1]; none: the recipe's)
// and restored in place; row_scales [max_blocks x row_tile]: out2[e] (out1[e]) times the row's
// scale (see row_quant). With fc2_ts (W4A16_SM80_ACT modules) the entries of rowmap below
// fc2_ts.numel() also go to fc2_codes, fc2_sf and fc2_ts.
void w4a16_moe_sm80_row_quant(
    TensorView y, TensorView meta, TensorView out2, tvm::ffi::Optional<TensorView> out1,
    TensorView row_scales, int64_t row_tile, int64_t max_blocks, tvm::ffi::Optional<TensorView> gs,
    tvm::ffi::Optional<TensorView> rowmap, tvm::ffi::Optional<TensorView> fc2_codes,
    tvm::ffi::Optional<TensorView> fc2_sf, tvm::ffi::Optional<TensorView> fc2_ts) {
  CHECK_INPUT_AND_TYPE(y, kXdl);
  CHECK_INPUT_AND_TYPE(meta, dl_int32);
  CHECK_INPUT_AND_TYPE(out2, dl_float32);
  if (out1.has_value()) {
    CHECK_INPUT_AND_TYPE(out1.value(), dl_float32);
  }
  CHECK_INPUT_AND_TYPE(row_scales, dl_float32);
  if (gs.has_value()) {
    CHECK_INPUT_AND_TYPE(gs.value(), dl_float32);
  }
  CHECK_DIM(2, y);
  const int64_t I = y.size(1), rows = max_blocks * row_tile;
  const int64_t o1 = out1.has_value() ? out1.value().numel() : 1;
  TVM_FFI_ICHECK(row_tile >= 8 && row_tile <= 64 && I % 16 == 0 && I / 16 <= 1024 &&
                 y.size(0) >= rows && meta.numel() >= 1 + 2 * max_blocks &&
                 row_scales.numel() >= rows && (o1 == 1 || out2.numel() == o1) &&
                 (!gs.has_value() || gs.value().numel() == 1))
      << "row_quant: y [>= max_blocks x row_tile, I] with 16 | I <= 16384, meta, row_scales "
         "[max_blocks x row_tile], out2 [E], out1 [E] or [1] and gs [1]";
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(y.data_ptr()) & 15) == 0) << "y must be 16 B aligned";
  if (max_blocks == 0) return;
  ffi::CUDADeviceGuard device_guard(y.device().device_id);
  const cudaStream_t st = get_stream(y.device());
  const int kb = static_cast<int>(I / 16), kbp = (kb + 31) / 32 * 32;
  const int rpc = std::max(1, 256 / kbp), R = static_cast<int>(row_tile);
  const dim3 grid(static_cast<unsigned>(max_blocks), static_cast<unsigned>((R + rpc - 1) / rpc));
  auto run = [&](auto kern, auto... extra) {
    kern<<<grid, rpc * kbp, 0, st>>>(
        static_cast<XT*>(y.data_ptr()), static_cast<const int*>(meta.data_ptr()),
        static_cast<int>(max_blocks), R, kb, static_cast<const float*>(out2.data_ptr()),
        out1.has_value() ? static_cast<const float*>(out1.value().data_ptr()) : nullptr,
        o1 == 1 ? 0 : 1,
        gs.has_value() ? static_cast<const float*>(gs.value().data_ptr()) : nullptr,
        static_cast<float*>(row_scales.data_ptr()), extra...);
  };
  const bool fo = fc2_ts.has_value();
  TVM_FFI_ICHECK(fo == rowmap.has_value() && fo == fc2_codes.has_value() &&
                 fo == fc2_sf.has_value())
      << "rowmap, fc2_codes, fc2_sf and fc2_ts go together";
  if (!fo) return run(row_quant);
#ifdef W4A16_SM80_ACT
  TensorView rm = rowmap.value(), cv = fc2_codes.value(), sv = fc2_sf.value(), tv = fc2_ts.value();
  CHECK_INPUT_AND_TYPE(rm, dl_int32);
  CHECK_INPUT_AND_TYPE(cv, dl_uint8);
  CHECK_INPUT(sv);
  CHECK_INPUT_AND_TYPE(tv, dl_float32);
  CHECK_DIM(2, cv);
  CHECK_DIM(2, sv);
  const int64_t n = tv.numel(), ld = sv.size(1);
  TVM_FFI_ICHECK(rm.numel() >= rows && sv.dtype().bits == 8 && cv.size(0) >= n && sv.size(0) >= n &&
                 cv.size(1) == 8 * ld && ld >= kb && n <= INT32_MAX)
      << "fc2 input: rowmap [max_blocks x row_tile], codes [entries, I' / 2], block scales "
         "[entries, I' / 16] with I' >= I, token scales FP32 [entries]";
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(cv.data_ptr()) & 7) == 0)
      << "fc2 input codes must be 8 B aligned";
  const Fc2Out f{static_cast<const int*>(rm.data_ptr()),
                 static_cast<uint8_t*>(cv.data_ptr()),
                 static_cast<uint8_t*>(sv.data_ptr()),
                 static_cast<float*>(tv.data_ptr()),
                 static_cast<int>(n),
                 static_cast<int>(ld)};
  run(row_quant_fo, f);
#else
  TVM_FFI_ICHECK(false) << "the fc2 input output takes a W4A16_SM80_ACT module";
#endif
}

#ifdef W4A16_SM80_ACT
// GEMM2 input FQ fmt (1 MXFP8, 2 MXFP4, 3 FP8 E4M3): the real rows of GEMM1's blocked output y
// [max_blocks x row_tile][I] (I % 32 == 0), times inv[e] (FP32 [E]) if given, quantized and
// restored in place (see row_mx). fmt 4 (row_fp8): FP8 E4M3 per row as SM90's Humming path, y
// unscaled and row_scales (FP32 [max_blocks x row_tile]) receiving inv[e] / q, inv GEMM2's alpha.
void w4a16_moe_sm80_row_mx(TensorView y, TensorView meta, int64_t row_tile, int64_t max_blocks,
                           int64_t fmt, tvm::ffi::Optional<TensorView> inv,
                           tvm::ffi::Optional<TensorView> row_scales) {
  CHECK_INPUT_AND_TYPE(y, kXdl);
  CHECK_INPUT_AND_TYPE(meta, dl_int32);
  if (inv.has_value()) {
    CHECK_INPUT_AND_TYPE(inv.value(), dl_float32);
  }
  CHECK_DIM(2, y);
  const int64_t I = y.size(1);
  TVM_FFI_ICHECK(fmt >= 1 && fmt <= 4 && row_tile >= 8 && row_tile <= 96 && I % 32 == 0 &&
                 I / 16 <= 1024 && y.size(0) >= max_blocks * row_tile &&
                 meta.numel() >= 1 + 2 * max_blocks &&
                 (reinterpret_cast<uintptr_t>(y.data_ptr()) & 15) == 0 &&
                 (fmt == 4) == row_scales.has_value() && (fmt < 4 || inv.has_value()))
      << "row_mx: fmt 1 to 4 (4: with inv and row_scales), y [>= max_blocks x row_tile, I] 16 B "
         "aligned, 32 | I <= 16384";
  float* rs = nullptr;
  if (fmt == 4) {
    CHECK_INPUT_AND_TYPE(row_scales.value(), dl_float32);
    TVM_FFI_ICHECK(row_scales.value().numel() >= max_blocks * row_tile)
        << "row_scales: [max_blocks x row_tile]";
    rs = static_cast<float*>(row_scales.value().data_ptr());
  }
  if (max_blocks == 0) return;
  ffi::CUDADeviceGuard device_guard(y.device().device_id);
  const int kb = static_cast<int>(I / 16), kbp = (kb + 31) / 32 * 32;
  const int rpc = std::max(1, 256 / kbp), R = static_cast<int>(row_tile);
  const dim3 grid(static_cast<unsigned>(max_blocks), static_cast<unsigned>((R + rpc - 1) / rpc));
  auto run = [&](auto kern, auto... extra) {
    kern<<<grid, rpc * kbp, 0, get_stream(y.device())>>>(
        static_cast<XT*>(y.data_ptr()), static_cast<const int*>(meta.data_ptr()),
        static_cast<int>(max_blocks), R, kb,
        inv.has_value() ? static_cast<const float*>(inv.value().data_ptr()) : nullptr, extra...);
  };
  fmt == 1   ? run(row_mx<1>)
  : fmt == 2 ? run(row_mx<2>)
  : fmt == 3 ? run(row_mx<3>)
             : run(row_fp8, rs);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(row_mx, w4a16_moe_sm80_row_mx);
#endif

// out = the top-k weighted sum of y: see the finalize kernel. topk_weights: float32 or XT.
void w4a16_moe_sm80_finalize(TensorView y, TensorView topk_weights, TensorView topk_ids,
                             TensorView out, int64_t top_k, int64_t id_end) {
  CHECK_INPUT_AND_TYPE(y, kXdl);
  CHECK_INPUT(topk_weights);
  const bool w16 = topk_weights.dtype() == kXdl;
  TVM_FFI_ICHECK(w16 || topk_weights.dtype() == dl_float32)
      << "topk_weights must be float32 or the 16-bit type";
  CHECK_INPUT_AND_TYPE(topk_ids, dl_int32);
  CHECK_INPUT_AND_TYPE(out, kXdl);
  CHECK_DIM(2, out);
  const int tokens = static_cast<int>(out.size(0)), H = static_cast<int>(out.size(1));
  TVM_FFI_ICHECK(H % 8 == 0 && (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0)
      << "out must be 16 B aligned, its hidden size a multiple of 8";
  ffi::CUDADeviceGuard device_guard(out.device().device_id);
  const cudaStream_t st = get_stream(out.device());
  const int n = tokens * (H / 8);
  if (n == 0) return;
  auto run = [&](auto w) {
    using WT = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
    // Decode: all slots' loads at once (a batch of 6, 11 or 22 >= top_k), CTAs of 32 over the SMs.
    const bool dec = n <= 256;
    auto kern = !dec          ? finalize<WT, 1>
                : top_k <= 6  ? finalize<WT, 6>
                : top_k <= 11 ? finalize<WT, 11>
                              : finalize<WT, 22>;
    const int nt = dec ? 32 : 256;
    kern<<<(n - 1) / nt + 1, nt, 0, st>>>(static_cast<const XT*>(y.data_ptr()), w,
                                          static_cast<const int*>(topk_ids.data_ptr()),
                                          static_cast<XT*>(out.data_ptr()), tokens,
                                          static_cast<int>(top_k), H, static_cast<int>(id_end));
  };
  if (w16)
    run(static_cast<const XT*>(topk_weights.data_ptr()));
  else
    run(static_cast<const float*>(topk_weights.data_ptr()));
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(prep, w4a16_moe_sm80_prep);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm, w4a16_moe_sm80_gemm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(finalize, w4a16_moe_sm80_finalize);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(row_quant, w4a16_moe_sm80_row_quant);
#ifdef W4A16_SM80_OW
#include "flashinfer/gemm/fp8_gemm_sm8x_routing.cuh"

namespace flashinfer::fp8_gemm_sm8x_routing {

inline void check_routing_launch(const char* name) {
  const cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "fp8_gemm_sm8x_routing: " << name << " launch failed: " << cudaGetErrorString(err);
}

template <int Tag, typename KernelT>
inline void set_max_smem_if_needed(KernelT kern, int smem_bytes, int dev_id, const char* name) {
  if (smem_bytes <= 32 * 1024) {
    return;
  }
  static std::atomic<int> configured[64] = {};
  if (dev_id < 64 && configured[dev_id].load(std::memory_order_relaxed)) {
    return;
  }
  const cudaError_t err = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kMaxSmemGroups * 3 * sizeof(int64_t));
  TVM_FFI_ICHECK(err == cudaSuccess) << "fp8_gemm_sm8x_routing: cudaFuncSetAttribute(" << name
                                     << ") failed: " << cudaGetErrorString(err);
  if (dev_id < 64) {
    configured[dev_id].store(1, std::memory_order_relaxed);
  }
}

void group_rows(TensorView starts, TensorView ends, int64_t rows, int64_t r, int64_t max_blocks,
                TensorView meta, TensorView rowmap, tvm::ffi::Optional<TensorView> perm) {
  CHECK_INPUT(starts);
  CHECK_INPUT(ends);
  CHECK_INPUT_AND_TYPE(meta, dl_int32);
  CHECK_INPUT_AND_TYPE(rowmap, dl_int32);
  CHECK_DEVICE(meta, starts);
  CHECK_DEVICE(meta, ends);
  CHECK_DEVICE(meta, rowmap);
  TVM_FFI_ICHECK(starts.ndim() == 1 && ends.ndim() == 1) << "starts and ends must be 1D";
  const int64_t groups = starts.size(0);
  TVM_FFI_ICHECK(groups >= 1 && groups <= kMaxSmemGroups && ends.size(0) == groups)
      << "starts and ends must be non-empty, <= " << kMaxSmemGroups << ", and equal length";
  TVM_FFI_ICHECK(starts.dtype() == dl_int32 || starts.dtype() == dl_int64)
      << "starts must have dtype int32 or int64";
  TVM_FFI_ICHECK(ends.dtype() == starts.dtype()) << "ends must match starts dtype";
  TVM_FFI_ICHECK(rows >= 0 && rows <= INT_MAX - kMaxSmemGroups && r >= 1 && r <= INT_MAX &&
                 max_blocks >= 0 && max_blocks <= INT_MAX)
      << "rows/r/max_blocks out of range";
  TVM_FFI_ICHECK(meta.numel() >= 1 + 2 * max_blocks && rowmap.numel() >= max_blocks * r)
      << "meta or rowmap buffer too small";

  const void* perm_ptr = nullptr;
  int perm_is_i64 = 0;
  if (perm.has_value()) {
    TensorView pv = perm.value();
    CHECK_INPUT(pv);
    CHECK_DEVICE(meta, pv);
    TVM_FFI_ICHECK(pv.ndim() == 1 && pv.size(0) >= rows) << "perm must be 1D with length >= rows";
    TVM_FFI_ICHECK(pv.dtype() == dl_int32 || pv.dtype() == dl_int64)
        << "perm must have dtype int32 or int64";
    perm_ptr = pv.data_ptr();
    perm_is_i64 = (pv.dtype() == dl_int64) ? 1 : 0;
  }

  ffi::CUDADeviceGuard device_guard(meta.device().device_id);
  cudaStream_t stream = get_stream(meta.device());
  const int dev_id = meta.device().device_id;
  const int smem_bytes = static_cast<int>(3 * groups * sizeof(int));
  const int grid =
      max_blocks == 0
          ? 1
          : static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((max_blocks + 7) / 8, 128)));

  if (starts.dtype() == dl_int32) {
    auto kern = fp8_group_rows_kernel<int32_t>;
    set_max_smem_if_needed<0>(kern, smem_bytes, dev_id, "group_rows_i32");
    kern<<<grid, kGroupThreads, smem_bytes, stream>>>(
        static_cast<const int32_t*>(starts.data_ptr()),
        static_cast<const int32_t*>(ends.data_ptr()), perm_ptr, perm_is_i64, rows,
        static_cast<int>(r), static_cast<int>(groups), static_cast<int>(max_blocks),
        static_cast<int*>(meta.data_ptr()), static_cast<int*>(rowmap.data_ptr()));
  } else {
    auto kern = fp8_group_rows_kernel<int64_t>;
    set_max_smem_if_needed<1>(kern, smem_bytes, dev_id, "group_rows_i64");
    kern<<<grid, kGroupThreads, smem_bytes, stream>>>(
        static_cast<const int64_t*>(starts.data_ptr()),
        static_cast<const int64_t*>(ends.data_ptr()), perm_ptr, perm_is_i64, rows,
        static_cast<int>(r), static_cast<int>(groups), static_cast<int>(max_blocks),
        static_cast<int*>(meta.data_ptr()), static_cast<int*>(rowmap.data_ptr()));
  }
  check_routing_launch("group_rows");
}

void indptr_ids(TensorView m_indptr, int64_t rows, TensorView out_ids) {
  CHECK_INPUT(m_indptr);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, m_indptr);
  TVM_FFI_ICHECK(m_indptr.ndim() == 1) << "m_indptr must be 1D";
  TVM_FFI_ICHECK(m_indptr.dtype() == dl_int32 || m_indptr.dtype() == dl_int64)
      << "m_indptr must have dtype int32 or int64";
  const int64_t groups = m_indptr.size(0);
  TVM_FFI_ICHECK(groups >= 1 && groups <= kMaxSmemGroups)
      << "m_indptr length must be in [1, " << kMaxSmemGroups << "]";
  TVM_FFI_ICHECK(rows >= 0 && rows <= INT_MAX && out_ids.numel() >= rows)
      << "rows or out_ids buffer invalid";
  if (rows == 0) return;

  const int smem_bytes = static_cast<int>(groups * sizeof(int));
  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((rows + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(m_indptr.device().device_id);
  cudaStream_t stream = get_stream(m_indptr.device());

  if (m_indptr.dtype() == dl_int32) {
    fp8_indptr_ids_kernel<int32_t><<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int32_t*>(m_indptr.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    fp8_indptr_ids_kernel<int64_t><<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int64_t*>(m_indptr.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("indptr_ids");
}

void masked_ids(TensorView masked_m, int64_t m, TensorView out_ids) {
  CHECK_INPUT(masked_m);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, masked_m);
  TVM_FFI_ICHECK(masked_m.ndim() == 1) << "masked_m must be 1D";
  TVM_FFI_ICHECK(masked_m.dtype() == dl_int32 || masked_m.dtype() == dl_int64)
      << "masked_m must have dtype int32 or int64";
  const int64_t batches = masked_m.size(0);
  TVM_FFI_ICHECK(batches >= 1 && batches <= INT_MAX && m >= 0) << "batches or m out of range";
  const int64_t total = batches * m;
  TVM_FFI_ICHECK(out_ids.numel() >= total) << "out_ids buffer too small";
  if (total == 0) return;

  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((total + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(masked_m.device().device_id);
  cudaStream_t stream = get_stream(masked_m.device());

  if (masked_m.dtype() == dl_int32) {
    fp8_masked_ids_kernel<int32_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int32_t*>(masked_m.data_ptr()), static_cast<int>(batches), m,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    fp8_masked_ids_kernel<int64_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int64_t*>(masked_m.data_ptr()), static_cast<int>(batches), m,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("masked_ids");
}

void span_ids(TensorView starts, TensorView ends, int64_t rows, TensorView out_ids) {
  CHECK_INPUT(starts);
  CHECK_INPUT(ends);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, starts);
  CHECK_DEVICE(out_ids, ends);
  TVM_FFI_ICHECK(starts.ndim() == 1 && ends.ndim() == 1) << "starts and ends must be 1D";
  const int64_t groups = starts.size(0);
  TVM_FFI_ICHECK(groups >= 1 && groups <= kMaxSmemGroups && ends.size(0) == groups)
      << "starts and ends must be non-empty, <= " << kMaxSmemGroups << ", and equal length";
  TVM_FFI_ICHECK(starts.dtype() == dl_int32 || starts.dtype() == dl_int64)
      << "starts must have dtype int32 or int64";
  TVM_FFI_ICHECK(ends.dtype() == starts.dtype()) << "ends must match starts dtype";
  TVM_FFI_ICHECK(rows >= 0 && out_ids.numel() >= rows) << "rows or out_ids buffer invalid";
  if (rows == 0) return;

  const int smem_bytes = static_cast<int>(2 * groups * sizeof(int64_t));
  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((rows + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(starts.device().device_id);
  cudaStream_t stream = get_stream(starts.device());
  const int dev_id = starts.device().device_id;

  if (starts.dtype() == dl_int32) {
    auto kern = fp8_span_ids_kernel<int32_t>;
    set_max_smem_if_needed<2>(kern, smem_bytes, dev_id, "span_ids_i32");
    kern<<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int32_t*>(starts.data_ptr()),
        static_cast<const int32_t*>(ends.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    auto kern = fp8_span_ids_kernel<int64_t>;
    set_max_smem_if_needed<3>(kern, smem_bytes, dev_id, "span_ids_i64");
    kern<<<grid, kBlockThreads, smem_bytes, stream>>>(
        static_cast<const int64_t*>(starts.data_ptr()),
        static_cast<const int64_t*>(ends.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("span_ids");
}

void clamp_ids(TensorView m_keys, int64_t groups, TensorView out_ids) {
  CHECK_INPUT(m_keys);
  CHECK_INPUT_AND_TYPE(out_ids, dl_int32);
  CHECK_DEVICE(out_ids, m_keys);
  TVM_FFI_ICHECK(m_keys.dtype() == dl_int32 || m_keys.dtype() == dl_int64)
      << "m_keys must have dtype int32 or int64";
  TVM_FFI_ICHECK(groups >= 0 && groups <= INT_MAX) << "groups out of range";
  const int64_t rows = m_keys.numel();
  TVM_FFI_ICHECK(out_ids.numel() >= rows) << "out_ids buffer too small";
  if (rows == 0) return;

  const int grid = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((rows + kBlockThreads - 1) / kBlockThreads, 1024)));

  ffi::CUDADeviceGuard device_guard(m_keys.device().device_id);
  cudaStream_t stream = get_stream(m_keys.device());

  if (m_keys.dtype() == dl_int32) {
    fp8_clamp_ids_kernel<int32_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int32_t*>(m_keys.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  } else {
    fp8_clamp_ids_kernel<int64_t><<<grid, kBlockThreads, 0, stream>>>(
        static_cast<const int64_t*>(m_keys.data_ptr()), static_cast<int>(groups), rows,
        static_cast<int*>(out_ids.data_ptr()));
  }
  check_routing_launch("clamp_ids");
}

}  // namespace flashinfer::fp8_gemm_sm8x_routing

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm_fp4, w4a16_moe_sm80_gemm_fp4);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm_fp4_split_k, w4a16_moe_sm80_gemm_fp4_split_k);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mm_fp4, w4a16_moe_sm80_mm_fp4);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(prep_fp8, w4a16_moe_sm80_prep_fp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm_fp8, w4a16_moe_sm80_gemm_fp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(group_rows, flashinfer::fp8_gemm_sm8x_routing::group_rows);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(indptr_ids, flashinfer::fp8_gemm_sm8x_routing::indptr_ids);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(masked_ids, flashinfer::fp8_gemm_sm8x_routing::masked_ids);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(span_ids, flashinfer::fp8_gemm_sm8x_routing::span_ids);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(clamp_ids, flashinfer::fp8_gemm_sm8x_routing::clamp_ids);
#endif
