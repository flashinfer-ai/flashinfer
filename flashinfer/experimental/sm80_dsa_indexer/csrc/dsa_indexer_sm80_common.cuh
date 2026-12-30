/*
 * Shared device helpers of the SM8x DSA indexer kernels (H = 8 heads, D = 128, FP8 e4m3 q / k).
 *
 * No hardware FP8 conversion exists before SM89, so an e4m3 byte is moved into an fp16 bit
 * pattern and scaled by 2^4: every finite nonzero value maps into normal fp16 (2^-13 .. 28.0,
 * zero subnormals), and NaN bytes 0x7f / 0xff map to fp16 NaN (0x7e00).
 * The accumulator of a q . k product therefore holds (q . k) * 2^-8.  The ragged kernel restores
 * the 2^8 by loading the head weights as w * 2^8 (exact), so every head term w * relu(acc) is the
 * very same fp32 product as w * relu(q . k).  The module is compiled with use_fast_math=False (no
 * FTZ). Contract: |w| <= FLT_MAX / 2^8 for ragged; |w|, |k_scale| <= FLT_MAX / 16 for paged.
 *
 * mma.sync m16n8k16 (fp16, fp32 accumulate): A = 16 keys x 16 D, B = D x 8 heads of one token,
 * C = 16 keys x 8 heads.  The D axis is permuted identically for q and k (the sum is
 * permutation invariant): lane (g = lane / 4, t = lane % 4) holds, for the k16 block c, the four
 * consecutive bytes at word_off(t, c) of its row, converted to the fp16 pairs
 * {slots 2t, 2t+1} = (b0, b2) and {slots 2t+8, 2t+9} = (b1, b3).
 */
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace dsa_sm80 {

constexpr int kH = 8;
constexpr int kD = 128;

// two e4m3 bytes in the low bytes of the 16-bit lanes of `a` -> two fp16 holding value * 2^-4.
// Scaling by 2^4 maps every finite nonzero E4M3 value (min 2^-9 -> 2^-13, max 448 -> 28.0) into
// the normal FP16 range (avoiding unspecified MMA FP16 subnormal behavior) and preserves NaN.
__device__ __forceinline__ uint32_t cvt_pair(uint32_t a) {
  const uint32_t raw = ((a << 7) & 0x3F803F80u) | ((a << 8) & 0x80008000u);
  __half2 raw_h;
  memcpy(&raw_h, &raw, sizeof(raw_h));
  const __half2 h = __hmul2(raw_h, __halves2half2(__float2half(16.f), __float2half(16.f)));
  uint32_t out;
  memcpy(&out, &h, sizeof(out));
  if ((a & 0x7Fu) == 0x7Fu) out = (out & 0xFFFF0000u) | 0x7E00u;
  if (((a >> 16) & 0x7Fu) == 0x7Fu) out = (out & 0x0000FFFFu) | 0x7E000000u;
  return out;
}

// 4 fp8 bytes -> {slots 2t,2t+1} and {slots 2t+8,2t+9} fp16 pairs of one MMA k16 block
__device__ __forceinline__ void cvt_word(uint32_t x, uint32_t& r0, uint32_t& r1) {
  r0 = cvt_pair(x & 0x00FF00FFu);
  r1 = cvt_pair((x >> 8) & 0x00FF00FFu);
}

__device__ __forceinline__ float relu_nan(float x) { return x < 0.f ? 0.f : x; }

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// mapping of the D offset (bytes) of word c for slot-set t
__device__ __forceinline__ int word_off(int t, int c) {
  return (c < 4) ? (16 * t + 4 * c) : (64 + 16 * t + 4 * (c - 4));
}

}  // namespace dsa_sm80
