// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm89.hpp>
#include <cute/tensor.hpp>
#include <flashinfer/fastdiv.cuh>
#include <flashinfer/math.cuh>

#include "../../arch/common.cuh"
#include "../../compute/mega.cuh"
#include "../../compute/nvfp4_quantization.cuh"
#include "copy_atom.cuh"

namespace flashinfer::sparse_mla_sm120::cute_prefill {
using namespace cute;
using E4 = cute::float_e4m3_t;
using Mma = decltype(make_tiled_mma(SM89_16x8x32_F32E4M3E4M3F32_TN{}));

// Inline UE8M0-g32 cache parameters; contiguous Q and indices.
struct Params {
  const bf16* q;
  const uint8_t* kv;
  const uint8_t* extra_kv;
  const int* indices;
  const int* extra_indices;
  const int* lengths;
  const int* extra_lengths;
  const int* positions;
  const float* cos_sin;
  const float* sink;
  uint8_t* output;
  uint8_t* scales;
  float* lse;
  int tokens, heads, topk, extra_topk;
  int kv_stride, extra_stride;
  float sm_scale;
};

struct PagedParams : Params {
  bf16* bf16_output;
  size_t lse_stride;
  float lse_scale;
  size_t page_stride, extra_page_stride;
  int page_size, extra_page_size;
  flashinfer::uint_fastdiv page_div, extra_page_div;
};

// Footer pages store all payload rows followed by all 16-byte scale rows.
// Inline rows keep their original flat addressing specialization.
template <bool Inline, bool Scale>
__device__ __forceinline__ const uint8_t* cache_row(const PagedParams& p, bool extra, int id) {
  const uint8_t* cache = extra ? p.extra_kv : p.kv;
  if constexpr (Inline) {
    return cache + size_t(max(id, 0)) * (extra ? p.extra_stride : p.kv_stride) + (Scale ? 512 : 0);
  } else {
    uint32_t page, row;
    (extra ? p.extra_page_div : p.page_div).divmod(uint32_t(max(id, 0)), page, row);
    const size_t page_stride = extra ? p.extra_page_stride : p.page_stride;
    const int page_size = extra ? p.extra_page_size : p.page_size;
    return cache + size_t(page) * page_stride +
           (Scale ? size_t(page_size) * 512 + row * 16 : row * 512);
  }
}

static __device__ __forceinline__ float row_max4(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}
static __device__ __forceinline__ float row_sum4(float x) {
  x += __shfl_xor_sync(0xffffffff, x, 1);
  return x + __shfl_xor_sync(0xffffffff, x, 2);
}
static __device__ __forceinline__ float ue8(uint8_t x) {
  return __uint_as_float(uint32_t(x) << 23);
}

// DSV41_FP4 extra-cache row addressing (288 B/token: 256 B packed E2M1 + 32 B E4M3 scales).
template <bool Inline, bool Scale>
__device__ __forceinline__ const uint8_t* cache_row_fp4(const PagedParams& p, int id) {
  if constexpr (Inline) {
    return p.extra_kv + size_t(max(id, 0)) * p.extra_stride + (Scale ? 256 : 0);
  } else {
    uint32_t page, row;
    p.extra_page_div.divmod(uint32_t(max(id, 0)), page, row);
    return p.extra_kv + size_t(page) * p.extra_page_stride +
           (Scale ? size_t(p.extra_page_size) * 256 + row * 32 : row * 256);
  }
}

// Register-lean two-pass requantization of one 32-wide DSV41_FP4 group
// (16 packed E2M1 bytes + two E4M3 scale bytes) into 32 E4M3 bytes + one UE8M0
// scale byte. Matches dsv41_fp8/convert.cuh exactly without a 32-float register array.
__device__ __forceinline__ uint32_t max_e2m1_mag16(uint32_t w0, uint32_t w1) {
  // E2M1 magnitude is monotonic in its 3 magnitude bits (0..7 -> 0..6.0).
  uint32_t lo = __vmaxu4(w0 & 0x07070707u, w1 & 0x07070707u);
  uint32_t hi = __vmaxu4((w0 >> 4) & 0x07070707u, (w1 >> 4) & 0x07070707u);
  uint32_t m4 = __vmaxu4(lo, hi);
  uint32_t a = max(m4 & 7u, (m4 >> 8) & 7u);
  uint32_t b = max((m4 >> 16) & 7u, (m4 >> 24) & 7u);
  return max(a, b);
}

__device__ __forceinline__ void requantize_fp4_g32_to_fp8_ue8m0(uint4 packed, uint16_t sc2,
                                                                uint4& out0, uint4& out1,
                                                                uint8_t& out_sc) {
  using nvfp4::e2m1x2_code_to_float2;
  using nvfp4::e4m3_byte_to_float;
  const float sc0 = e4m3_byte_to_float(static_cast<uint8_t>(sc2 & 0xFF));
  const float sc1 = e4m3_byte_to_float(static_cast<uint8_t>(sc2 >> 8));
  const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
  const float m0 =
      e2m1x2_code_to_float2(static_cast<uint8_t>(max_e2m1_mag16(words[0], words[1]))).x;
  const float m1 =
      e2m1x2_code_to_float2(static_cast<uint8_t>(max_e2m1_mag16(words[2], words[3]))).x;
  const float amax = fmaxf(m0 * fabsf(sc0), m1 * fabsf(sc1));
  const float ratio = fmaxf(__fdiv_rn(amax, 448.f), 1e-4f);
  const uint32_t rbits = __float_as_uint(ratio);
  const int e = int(rbits >> 23) - 127 + ((rbits & 0x7fffff) ? 1 : 0);
  out_sc = static_cast<uint8_t>(e + 127);
  const float inv = exp2f(float(-e));
  uint32_t out[8];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const float sc = ((w < 2) ? sc0 : sc1) * inv;
    const float2 d0 = e2m1x2_code_to_float2(words[w] & 0xFF);
    const float2 d1 = e2m1x2_code_to_float2((words[w] >> 8) & 0xFF);
    out[2 * w] = math::fp32_vec_to_e4m3(d0.x * sc, d0.y * sc, d1.x * sc, d1.y * sc);
    const float2 d2 = e2m1x2_code_to_float2((words[w] >> 16) & 0xFF);
    const float2 d3 = e2m1x2_code_to_float2((words[w] >> 24) & 0xFF);
    out[2 * w + 1] = math::fp32_vec_to_e4m3(d2.x * sc, d2.y * sc, d3.x * sc, d3.y * sc);
  }
  out0 = make_uint4(out[0], out[1], out[2], out[3]);
  out1 = make_uint4(out[4], out[5], out[6], out[7]);
}

}  // namespace flashinfer::sparse_mla_sm120::cute_prefill
