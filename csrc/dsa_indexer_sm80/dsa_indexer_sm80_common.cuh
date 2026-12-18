/*
 * Shared device helpers of the SM8x DSA indexer kernels (H = 8 heads, D = 128, FP8 e4m3 q / k).
 *
 * No hardware FP8 conversion exists before SM89, so an e4m3 byte is moved into an fp16 bit
 * pattern: h = ((b & 0x7f) << 7) | ((b & 0x80) << 8) is exactly the e4m3 value * 2^-8
 * (subnormals included; the NaN bytes 0x7f / 0xff map to +-1.875, the input domain is finite).
 * The accumulator of a q . k product therefore holds (q . k) * 2^-16.  The ragged kernel restores the
 * 2^16 by loading the head weights as w * 2^16 (exact), so every head term w * relu(acc) is the very same
 * fp32 product as w * relu(q . k) (the accumulator is a normal fp32, |q . k| >= 2^-18 when nonzero) and the
 * logit is the fp32 evaluation of s = k_scale * sum_h w_h * relu(q . k) in the kernel's own FMA and
 * summation order (the same bits as a plain fp32 evaluation whenever the head products are exact).
 * Contract: |w| <= FLT_MAX / 2^16 (w * 2^16 must stay finite).  The paged kernel restores the 2^16 with
 * w * 2^8 and k_scale * 2^8, which narrows its range differently (see its header).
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

namespace dsa_sm80 {

constexpr int kH = 8;
constexpr int kD = 128;

// two e4m3 bytes in the low bytes of the 16-bit lanes of `a` -> two fp16 holding value * 2^-8
__device__ __forceinline__ uint32_t cvt_pair(uint32_t a) {
  return ((a << 7) & 0x3F803F80u) | ((a << 8) & 0x80008000u);
}

// 4 fp8 bytes -> {slots 2t,2t+1} and {slots 2t+8,2t+9} fp16 pairs of one MMA k16 block
__device__ __forceinline__ void cvt_word(uint32_t x, uint32_t& r0, uint32_t& r1) {
  r0 = cvt_pair(x & 0x00FF00FFu);
  r1 = cvt_pair((x >> 8) & 0x00FF00FFu);
}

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
