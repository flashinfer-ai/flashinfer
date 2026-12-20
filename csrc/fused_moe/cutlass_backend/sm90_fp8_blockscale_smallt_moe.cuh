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

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"

#if defined(ENABLE_BF16) && defined(ENABLE_FP8) && defined(COMPILE_HOPPER_TMA_GEMMS)

TRTLLM_NAMESPACE_BEGIN

namespace kernels::cutlass_kernels {

namespace sm90_fp8_bs_smallt {

constexpr int kMaxTokens = 8;
constexpr int kMaxTopK = 16;
// Above ~224 MiB of active expert weights (e.g. DSv3 TP8 T>=6, EP8 T>=1), grouped FP8 GEMMs win.
constexpr int64_t kMaxDirectWeightBytes = 224LL << 20;
constexpr size_t kMaxStaticSmemBytes = 48 * 1024;
constexpr size_t kFc2StageAllMaxBytes = 36 * 1024;
constexpr int kFc2ChunkElemsFallback = 2048;

__device__ __forceinline__ void sync_pdl() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void trigger_pdl() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ uint4 ld_global_nc_na_256b(void const* ptr) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
#else
  v = *reinterpret_cast<uint4 const*>(ptr);
#endif
  return v;
}

__device__ __forceinline__ __half2 u32_to_half2(uint32_t raw) {
  static_assert(sizeof(__half2_raw) == sizeof(uint32_t));
  __half2_raw h_raw;
  memcpy(&h_raw, &raw, sizeof(h_raw));
  return __half2(h_raw);
}

__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
  static_assert(sizeof(__half2_raw) == sizeof(uint32_t));
  __half2_raw const h_raw = h;
  uint32_t raw;
  memcpy(&raw, &h_raw, sizeof(raw));
  return raw;
}

__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t raw) {
  static_assert(sizeof(__nv_bfloat162_raw) == sizeof(uint32_t));
  __nv_bfloat162_raw b_raw;
  memcpy(&b_raw, &raw, sizeof(b_raw));
  return __nv_bfloat162(b_raw);
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t v, __half2& lo, __half2& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t a, b;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(a) : "h"(static_cast<uint16_t>(v & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"(static_cast<uint16_t>(v >> 16)));
  lo = u32_to_half2(a);
  hi = u32_to_half2(b);
#else
  __half2_raw const ra =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFu), __NV_E4M3);
  __half2_raw const rb =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v >> 16), __NV_E4M3);
  lo = ra;
  hi = rb;
#endif
}

// Dot product of 16 raw E4M3 weights with 16 E4M3-quantized activations unpacked to FP16,
// accumulated in FP32.
__device__ __forceinline__ float dot16_e4m3_h2(uint4 w, uint4 x_lo, uint4 x_hi) {
  __half2 a, b;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  auto accum2 = [](__half2 u, __half2 v, float& s0, float& s1) {
    float2 const fu = __half22float2(u);
    float2 const fv = __half22float2(v);
    s0 = fmaf(fu.x, fv.x, s0);
    s1 = fmaf(fu.y, fv.y, s1);
  };
  unpack_e4m3x4(w.x, a, b);
  accum2(a, u32_to_half2(x_lo.x), acc0, acc1);
  accum2(b, u32_to_half2(x_lo.y), acc0, acc1);
  unpack_e4m3x4(w.y, a, b);
  accum2(a, u32_to_half2(x_lo.z), acc0, acc1);
  accum2(b, u32_to_half2(x_lo.w), acc0, acc1);
  unpack_e4m3x4(w.z, a, b);
  accum2(a, u32_to_half2(x_hi.x), acc0, acc1);
  accum2(b, u32_to_half2(x_hi.y), acc0, acc1);
  unpack_e4m3x4(w.w, a, b);
  accum2(a, u32_to_half2(x_hi.z), acc0, acc1);
  accum2(b, u32_to_half2(x_hi.w), acc0, acc1);
  return acc0 + acc1;
}

__device__ __forceinline__ float fast_silu(float g) { return g / (1.0f + __expf(-g)); }

// Quantize one 128-element BF16 block (16 lanes x 8 BF16) to E4M3 with 1x128 scale
// max(amax, 1e-10) / 448 (0 when amax == 0), then unpack directly to FP16.
// Raw E4M3 -> FP16 is exact with no scaling: E4M3 [2^-9, 448] lies inside FP16 normals.
__device__ __forceinline__ void quantize_bf16_block128_to_h2(uint4 raw, unsigned half_mask,
                                                             uint4& out_h2, float& out_blk_scale) {
  float2 const f0 = __bfloat1622float2(u32_to_bf162(raw.x));
  float2 const f1 = __bfloat1622float2(u32_to_bf162(raw.y));
  float2 const f2 = __bfloat1622float2(u32_to_bf162(raw.z));
  float2 const f3 = __bfloat1622float2(u32_to_bf162(raw.w));
  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
#pragma unroll
  for (int off = 8; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, off));
  }
  float const clamped = fmaxf(amax, 1e-10f);
  float const inv_s = (amax == 0.0f) ? 0.0f : (448.0f / clamped);
  float const blk_s = (amax == 0.0f) ? 0.0f : (clamped / 448.0f);

  auto quant_pair = [&](float2 f) -> uint32_t {
    float const x0 = f.x * inv_s;
    float const x1 = f.y * inv_s;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t q;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q) : "f"(x0), "f"(x1));
    uint32_t h_raw;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_raw) : "h"(q));
    return h_raw;
#else
    __nv_fp8x2_storage_t const q =
        __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    return half2_to_u32(__nv_cvt_fp8x2_to_halfraw2(q, __NV_E4M3));
#endif
  };
  out_h2 = make_uint4(quant_pair(f0), quant_pair(f1), quant_pair(f2), quant_pair(f3));
  out_blk_scale = blk_s;
}

// Quantize BF16 [num_rows, dim] into chunked FP16 uint4 blocks and FP32 1x128 scales;
// skips non-local expert slots when topk_ids != nullptr.
template <int LANES_PER_CHUNK>
__global__ void prequantKernel(__nv_bfloat16 const* __restrict__ src, uint4* __restrict__ dst_u4,
                               float* __restrict__ dst_scales, int const* __restrict__ topk_ids,
                               int num_rows, int dim, int start_expert, int num_experts_per_node) {
  sync_pdl();

  int const tid = static_cast<int>(threadIdx.x);
  int const r = static_cast<int>(blockIdx.y);
  bool active = (r < num_rows);
  if (active && topk_ids != nullptr) {
    int const e_local = topk_ids[r] - start_expert;
    active = (e_local >= 0 && e_local < num_experts_per_node);
  }
  if (active) {
    constexpr int kChunkKbs = LANES_PER_CHUNK / 8;
    int const k_blocks = dim >> 7;
    int const num_chunks = (k_blocks + kChunkKbs - 1) / kChunkKbs;
    int const half_warp = tid >> 4;
    int const half_lane = tid & 15;
    unsigned const half_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int const kb = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 4) + half_warp;
    if (kb < k_blocks) {
      uint4 const raw =
          reinterpret_cast<uint4 const*>(src + static_cast<size_t>(r) * dim)[kb * 16 + half_lane];
      uint4 out_v;
      float blk_s;
      quantize_bf16_block128_to_h2(raw, half_mask, out_v, blk_s);
      int const chunk = kb / kChunkKbs;
      int const kb_in_chunk = kb - chunk * kChunkKbs;
      int const owner = (kb_in_chunk << 3) | (half_lane >> 1);
      int const half_sel = half_lane & 1;
      size_t const row_stride_u4 = static_cast<size_t>(num_chunks) * (2 * LANES_PER_CHUNK);
      dst_u4[static_cast<size_t>(r) * row_stride_u4 +
             static_cast<size_t>(chunk) * (2 * LANES_PER_CHUNK) + half_sel * LANES_PER_CHUNK +
             owner] = out_v;
      if (half_lane == 0) {
        dst_scales[static_cast<size_t>(r) * k_blocks + kb] = blk_s;
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    trigger_pdl();
  }
}

// Direct FC1 + SwiGLU (up = rows [0:inter_size], gate = rows [inter_size:2*inter_size]);
// each warp computes two adjacent output rows per iteration.
__global__ __launch_bounds__(128, 8) void fc1Kernel(
    uint4 const* __restrict__ x_q_u4, float const* __restrict__ x_scales,
    uint8_t const* __restrict__ w13, float const* __restrict__ w13_scales,
    int const* __restrict__ topk_ids, __nv_bfloat16* __restrict__ inter_bf16, int hidden_size,
    int inter_size, int h_blocks, int fc1_n_blocks, int top_k, int start_expert,
    int num_experts_per_node) {
  sync_pdl();

  int const tid = static_cast<int>(threadIdx.x);
  int const slot = static_cast<int>(blockIdx.y);
  int const e_local = topk_ids[slot] - start_expert;
  if (e_local < 0 || e_local >= num_experts_per_node) {
    if (tid == 0) {
      trigger_pdl();
    }
    return;
  }

  extern __shared__ uint4 smem_fc1[];
  int const num_chunks = (hidden_size + 511) >> 9;
  int const row_u4 = num_chunks * 64;
  uint4* const xs_u4 = smem_fc1;
  float* const x_blk_scales = reinterpret_cast<float*>(xs_u4 + row_u4);

  int const t = slot / top_k;
  uint4 const* const src_u4 = x_q_u4 + static_cast<size_t>(t) * row_u4;
  for (int i = tid; i < row_u4; i += 128) {
    int const kb = ((i >> 6) << 2) + ((i & 31) >> 3);
    if (kb < h_blocks) {
      xs_u4[i] = src_u4[i];
    }
  }
  float const* const src_s = x_scales + static_cast<size_t>(t) * h_blocks;
  for (int i = tid; i < h_blocks; i += 128) {
    x_blk_scales[i] = src_s[i];
  }
  __syncthreads();

  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const lane_kb = lane >> 3;
  int const full_chunks = hidden_size >> 9;
  int const n_stride = static_cast<int>(gridDim.x) * 8;
  size_t const w_expert_base =
      static_cast<size_t>(e_local) * static_cast<size_t>(2 * inter_size) * hidden_size;
  size_t const s_expert_base =
      static_cast<size_t>(e_local) * static_cast<size_t>(fc1_n_blocks) * h_blocks;

  for (int j0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2; j0 < inter_size; j0 += n_stride) {
    uint8_t const* const wu0_ptr = w13 + w_expert_base + static_cast<size_t>(j0) * hidden_size;
    uint8_t const* const wu1_ptr = wu0_ptr + hidden_size;
    uint8_t const* const wg0_ptr = wu0_ptr + static_cast<size_t>(inter_size) * hidden_size;
    uint8_t const* const wg1_ptr = wg0_ptr + hidden_size;
    // j0 is always even and inter_size is a multiple of 128, so j0 and j0 + 1 share one 128-row
    // scale block.
    float const* const su_ptr =
        w13_scales + s_expert_base + static_cast<size_t>(j0 >> 7) * h_blocks;
    float const* const sg_ptr =
        w13_scales + s_expert_base + static_cast<size_t>((inter_size + j0) >> 7) * h_blocks;

    float acc_u0 = 0.0f;
    float acc_g0 = 0.0f;
    float acc_u1 = 0.0f;
    float acc_g1 = 0.0f;
    uint32_t const blk_mask = 0xFFu << (lane & 24);
    auto accum_chunk = [&](int chunk_idx) {
      int const k0 = (chunk_idx << 9) + (lane << 4);
      uint4 const wu0 = ld_global_nc_na_256b(wu0_ptr + k0);
      uint4 const wg0 = ld_global_nc_na_256b(wg0_ptr + k0);
      uint4 const wu1 = ld_global_nc_na_256b(wu1_ptr + k0);
      uint4 const wg1 = ld_global_nc_na_256b(wg1_ptr + k0);

      uint4 const x_lo = xs_u4[chunk_idx * 64 + lane];
      uint4 const x_hi = xs_u4[chunk_idx * 64 + 32 + lane];
      float d_u0 = dot16_e4m3_h2(wu0, x_lo, x_hi);
      float d_g0 = dot16_e4m3_h2(wg0, x_lo, x_hi);
      float d_u1 = dot16_e4m3_h2(wu1, x_lo, x_hi);
      float d_g1 = dot16_e4m3_h2(wg1, x_lo, x_hi);
      // Reduce unscaled dot products across each 8-lane (128-elem) K-block before applying block
      // scales so opposing large lanes cancel instead of overflowing into +Inf + (-Inf) = NaN.
#pragma unroll
      for (int off = 4; off >= 1; off >>= 1) {
        d_u0 += __shfl_xor_sync(blk_mask, d_u0, off);
        d_g0 += __shfl_xor_sync(blk_mask, d_g0, off);
        d_u1 += __shfl_xor_sync(blk_mask, d_u1, off);
        d_g1 += __shfl_xor_sync(blk_mask, d_g1, off);
      }
      if ((lane & 7) == 0) {
        int const kb = (chunk_idx << 2) + lane_kb;
        float const xs = x_blk_scales[kb];
        float const su = __ldg(su_ptr + kb) * xs;
        float const sg = __ldg(sg_ptr + kb) * xs;
        acc_u0 = fmaf(su, d_u0, acc_u0);
        acc_g0 = fmaf(sg, d_g0, acc_g0);
        acc_u1 = fmaf(su, d_u1, acc_u1);
        acc_g1 = fmaf(sg, d_g1, acc_g1);
      }
    };
    for (int c = 0; c < full_chunks; ++c) {
      accum_chunk(c);
    }
    if ((hidden_size & 511) != 0 && ((full_chunks << 9) + (lane << 4)) < hidden_size) {
      accum_chunk(full_chunks);
    }

#pragma unroll
    for (int off = 16; off >= 8; off >>= 1) {
      acc_u0 += __shfl_xor_sync(0xFFFFFFFFu, acc_u0, off);
      acc_g0 += __shfl_xor_sync(0xFFFFFFFFu, acc_g0, off);
      acc_u1 += __shfl_xor_sync(0xFFFFFFFFu, acc_u1, off);
      acc_g1 += __shfl_xor_sync(0xFFFFFFFFu, acc_g1, off);
    }
    if (lane == 0) {
      __nv_bfloat162 const out2 = __float22bfloat162_rn(
          make_float2(fast_silu(acc_g0) * acc_u0, fast_silu(acc_g1) * acc_u1));
      *reinterpret_cast<__nv_bfloat162*>(inter_bf16 + static_cast<size_t>(slot) * inter_size + j0) =
          out2;
    }
  }

  __syncthreads();
  if (tid == 0) {
    trigger_pdl();
  }
}

// Direct FC2 + top-k weighted reduction into BF16 output; each sub-warp computes 4 hidden rows
// sharing one 128-row scale block.
template <int LANES_PER_ROW, int BLOCK_THREADS, int MIN_BLOCKS, bool STAGE_ALL_HB>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS) void fc2Kernel(
    uint4 const* __restrict__ inter_q_u4, float const* __restrict__ inter_scales,
    uint8_t const* __restrict__ w2, float const* __restrict__ w2_scales,
    int const* __restrict__ topk_ids, float const* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ out, int hidden_size, int inter_size, int h_blocks, int i_blocks,
    int top_k, int start_expert, int num_experts_per_node, bool skip_nonlocal_write) {
  constexpr int kBlockWarps = BLOCK_THREADS / 32;
  constexpr int kSubwarpsPerWarp = 32 / LANES_PER_ROW;
  constexpr int kChunkElems = LANES_PER_ROW * 16;
  constexpr int kChunkKbs = LANES_PER_ROW / 8;

  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const sub_id = lane / LANES_PER_ROW;
  int const sub_lane = lane & (LANES_PER_ROW - 1);
  int const t = static_cast<int>(blockIdx.y);

  // All four rows share a 128-row weight scale block.
  int const warp_d0 = (static_cast<int>(blockIdx.x) * kBlockWarps + warp) * (4 * kSubwarpsPerWarp);
  int const d0 = warp_d0 + sub_id;
  int const d1 = d0 + kSubwarpsPerWarp;
  int const d2 = d0 + 2 * kSubwarpsPerWarp;
  int const d3 = d0 + 3 * kSubwarpsPerWarp;
  int const d_blk = d0 >> 7;
  int const j0 = sub_lane << 4;
  int const k_blk0 = sub_lane >> 3;

  __shared__ int s_local_slot[kMaxTopK];
  __shared__ int s_local_eid[kMaxTopK];
  __shared__ float s_local_tw[kMaxTopK];
  __shared__ int s_n_local;

  // topk_ids, topk_w, w2, and w2_scales are read-only inputs (upstream prequant already synced
  // after fc1), so reading routing and prefetching expert 0 before sync_pdl() is safe.
  if (tid == 0) {
    int nl = 0;
    for (int s = 0; s < top_k; ++s) {
      int const el = topk_ids[t * top_k + s] - start_expert;
      if (el >= 0 && el < num_experts_per_node) {
        s_local_slot[nl] = s;
        s_local_eid[nl] = el;
        s_local_tw[nl] = (topk_w != nullptr) ? topk_w[t * top_k + s] : 1.0f;
        ++nl;
      }
    }
    s_n_local = nl;
  }
  __syncthreads();

  int const n_local = s_n_local;
  if (n_local == 0) {
    sync_pdl();
    if (!skip_nonlocal_write && sub_lane == 0) {
      __nv_bfloat16 const zero = __float2bfloat16_rn(0.0f);
      out[static_cast<size_t>(t) * hidden_size + d0] = zero;
      out[static_cast<size_t>(t) * hidden_size + d1] = zero;
      out[static_cast<size_t>(t) * hidden_size + d2] = zero;
      out[static_cast<size_t>(t) * hidden_size + d3] = zero;
    }
    __syncthreads();
    if (tid == 0) {
      trigger_pdl();
    }
    return;
  }

  // Prefetch W2 and W2S for local expert 0 (4 rows) while intermediate pre-quantization completes.
  int const e0 = s_local_eid[0];
  size_t const base0 = static_cast<size_t>(e0) * static_cast<size_t>(hidden_size) * inter_size;
  uint4 const pre_w0 = ld_global_nc_na_256b(w2 + base0 + static_cast<size_t>(d0) * inter_size + j0);
  uint4 const pre_w1 = ld_global_nc_na_256b(w2 + base0 + static_cast<size_t>(d1) * inter_size + j0);
  uint4 const pre_w2 = ld_global_nc_na_256b(w2 + base0 + static_cast<size_t>(d2) * inter_size + j0);
  uint4 const pre_w3 = ld_global_nc_na_256b(w2 + base0 + static_cast<size_t>(d3) * inter_size + j0);
  float const pre_sc =
      __ldg(w2_scales + (static_cast<size_t>(e0) * h_blocks + d_blk) * i_blocks + k_blk0);

  sync_pdl();

  extern __shared__ uint4 smem_fc2[];
  int const chunks_per_slot = inter_size / kChunkElems;
  int const slot_u4 = chunks_per_slot * (2 * LANES_PER_ROW);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  uint32_t const blk_mask = 0xFFu << (lane & 24);
  auto accum4 = [&](uint4 w0, uint4 w1, uint4 w2_v, uint4 w3, uint4 x_lo, uint4 x_hi, float eff) {
    float d0_v = dot16_e4m3_h2(w0, x_lo, x_hi);
    float d1_v = dot16_e4m3_h2(w1, x_lo, x_hi);
    float d2_v = dot16_e4m3_h2(w2_v, x_lo, x_hi);
    float d3_v = dot16_e4m3_h2(w3, x_lo, x_hi);
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
      d0_v += __shfl_xor_sync(blk_mask, d0_v, off);
      d1_v += __shfl_xor_sync(blk_mask, d1_v, off);
      d2_v += __shfl_xor_sync(blk_mask, d2_v, off);
      d3_v += __shfl_xor_sync(blk_mask, d3_v, off);
    }
    if ((lane & 7) == 0) {
      acc0 = fmaf(eff, d0_v, acc0);
      acc1 = fmaf(eff, d1_v, acc1);
      acc2 = fmaf(eff, d2_v, acc2);
      acc3 = fmaf(eff, d3_v, acc3);
    }
  };

  if constexpr (STAGE_ALL_HB) {
    uint4* const hb_u4 = smem_fc2;
    float* const hb_blk_scales =
        reinterpret_cast<float*>(hb_u4 + static_cast<size_t>(n_local) * slot_u4);
    for (int li = 0; li < n_local; ++li) {
      int const slot = t * top_k + s_local_slot[li];
      uint4 const* const src_u4 = inter_q_u4 + static_cast<size_t>(slot) * slot_u4;
      uint4* const dst_u4 = hb_u4 + static_cast<size_t>(li) * slot_u4;
      for (int off = tid; off < slot_u4; off += BLOCK_THREADS) {
        dst_u4[off] = src_u4[off];
      }
      float const* const src_s = inter_scales + static_cast<size_t>(slot) * i_blocks;
      float* const dst_s = hb_blk_scales + static_cast<size_t>(li) * i_blocks;
      for (int kb = tid; kb < i_blocks; kb += BLOCK_THREADS) {
        dst_s[kb] = src_s[kb];
      }
    }
    __syncthreads();
  }

  for (int li = 0; li < n_local; ++li) {
    int const e = s_local_eid[li];
    float const tw = s_local_tw[li];
    uint8_t const* const w_d0 = w2 + (static_cast<size_t>(e) * hidden_size + d0) * inter_size;
    uint8_t const* const w_d1 = w2 + (static_cast<size_t>(e) * hidden_size + d1) * inter_size;
    uint8_t const* const w_d2 = w2 + (static_cast<size_t>(e) * hidden_size + d2) * inter_size;
    uint8_t const* const w_d3 = w2 + (static_cast<size_t>(e) * hidden_size + d3) * inter_size;
    float const* const wsc = w2_scales + (static_cast<size_t>(e) * h_blocks + d_blk) * i_blocks;

    auto accum_staged = [&](uint4 const* staged_u4, float const* staged_s, int k_base,
                            int kb_offset, int num_local_chunks, bool use_prefetch) {
      int lc = 0;
      if (use_prefetch) {
        uint4 const x_lo = staged_u4[sub_lane];
        uint4 const x_hi = staged_u4[LANES_PER_ROW + sub_lane];
        accum4(pre_w0, pre_w1, pre_w2, pre_w3, x_lo, x_hi, tw * pre_sc * staged_s[k_blk0]);
        lc = 1;
      }
      for (; lc < num_local_chunks; ++lc) {
        int const k0 = k_base + lc * kChunkElems + j0;
        uint4 const w0 = ld_global_nc_na_256b(w_d0 + k0);
        uint4 const w1 = ld_global_nc_na_256b(w_d1 + k0);
        uint4 const w2_v = ld_global_nc_na_256b(w_d2 + k0);
        uint4 const w3 = ld_global_nc_na_256b(w_d3 + k0);
        int const lkb = lc * kChunkKbs + k_blk0;
        float const eff = tw * __ldg(wsc + kb_offset + lkb) * staged_s[lkb];
        uint4 const x_lo = staged_u4[lc * (2 * LANES_PER_ROW) + sub_lane];
        uint4 const x_hi = staged_u4[lc * (2 * LANES_PER_ROW) + LANES_PER_ROW + sub_lane];
        accum4(w0, w1, w2_v, w3, x_lo, x_hi, eff);
      }
    };

    if constexpr (STAGE_ALL_HB) {
      uint4 const* const hb_u4 = smem_fc2 + static_cast<size_t>(li) * slot_u4;
      float const* const hb_blk_scales =
          reinterpret_cast<float const*>(smem_fc2 + static_cast<size_t>(n_local) * slot_u4) +
          static_cast<size_t>(li) * i_blocks;
      accum_staged(hb_u4, hb_blk_scales, 0, 0, chunks_per_slot, li == 0);
    } else {
      // Streaming SMEM fallback when top_k * (inter_size * sizeof(__half) + i_blocks *
      // sizeof(float)) exceeds 36 KiB: stage one 2048-element chunk per expert at a time (~4.2 KiB
      // SMEM).
      uint4* const hb_u4 = smem_fc2;
      float* const hb_blk_scales = reinterpret_cast<float*>(hb_u4 + (kFc2ChunkElemsFallback / 8));
      int const slot = t * top_k + s_local_slot[li];
      uint4 const* const src_slot_u4 = inter_q_u4 + static_cast<size_t>(slot) * slot_u4;
      float const* const src_slot_s = inter_scales + static_cast<size_t>(slot) * i_blocks;

      for (int k_base = 0; k_base < inter_size; k_base += kFc2ChunkElemsFallback) {
        int const chunk_elems = min(kFc2ChunkElemsFallback, inter_size - k_base);
        int const chunk_kbs = chunk_elems >> 7;
        int const kb_offset = k_base >> 7;
        int const local_chunks = chunk_elems / kChunkElems;
        int const chunk_start = k_base / kChunkElems;
        int const chunk_u4 = local_chunks * (2 * LANES_PER_ROW);
        uint4 const* const src_u4 =
            src_slot_u4 + static_cast<size_t>(chunk_start) * (2 * LANES_PER_ROW);
        for (int idx = tid; idx < chunk_u4; idx += BLOCK_THREADS) {
          hb_u4[idx] = src_u4[idx];
        }
        for (int idx = tid; idx < chunk_kbs; idx += BLOCK_THREADS) {
          hb_blk_scales[idx] = src_slot_s[kb_offset + idx];
        }
        __syncthreads();

        accum_staged(hb_u4, hb_blk_scales, k_base, kb_offset, local_chunks, k_base == 0 && li == 0);
        // Ensure all warps finish reading hb_u4 / hb_blk_scales before staging the next chunk.
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int off = LANES_PER_ROW >> 1; off >= 8; off >>= 1) {
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
    acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, off);
    acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, off);
  }
  if (sub_lane == 0) {
    out[static_cast<size_t>(t) * hidden_size + d0] = __float2bfloat16_rn(acc0);
    out[static_cast<size_t>(t) * hidden_size + d1] = __float2bfloat16_rn(acc1);
    out[static_cast<size_t>(t) * hidden_size + d2] = __float2bfloat16_rn(acc2);
    out[static_cast<size_t>(t) * hidden_size + d3] = __float2bfloat16_rn(acc3);
  }

  __syncthreads();
  if (tid == 0) {
    trigger_pdl();
  }
}

inline bool is16ByteAligned(void const* p) {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & uintptr_t(15)) == 0;
}

inline size_t alignUp256(size_t n) { return (n + 255) & ~size_t(255); }

struct SmallTWorkspaceLayout {
  bool valid = false;
  size_t fc1_smem_bytes = 0;
  size_t inter_bf16_offset = 0;
  size_t x_q_u4_offset = 0;
  size_t x_scales_offset = 0;
  size_t inter_q_u4_offset = 0;
  size_t inter_scales_offset = 0;
  size_t total_bytes = 0;
};

struct SmallTDims {
  int num_tokens;
  int hidden_size;
  int inter_size;
  int h_blocks;
  int i_blocks;
  int fc1_n_blocks;
  int top_k;
  int num_routes;
  int start_expert;
  int num_experts_per_node;
};

inline int maxEligibleTokens(int64_t hidden_size, int64_t inter_size, int experts_per_token) {
  if (experts_per_token < 1 || experts_per_token > kMaxTopK || hidden_size < 128 ||
      hidden_size > INT32_MAX || (hidden_size % 128) != 0 || inter_size < 128 ||
      inter_size > (INT32_MAX / 2) || (inter_size % 128) != 0) {
    return 0;
  }
  size_t const fc1_num_chunks = static_cast<size_t>((hidden_size + 511) >> 9);
  size_t const fc1_smem_bytes =
      fc1_num_chunks * 64 * sizeof(uint4) + static_cast<size_t>(hidden_size >> 7) * sizeof(float);
  if (fc1_smem_bytes > kMaxStaticSmemBytes) {
    return 0;
  }
  int64_t const max_routes = ((kMaxDirectWeightBytes / 3) / hidden_size) / inter_size;
  int64_t const max_tokens = max_routes / static_cast<int64_t>(experts_per_token);
  return static_cast<int>(std::min<int64_t>(max_tokens, kMaxTokens));
}

inline SmallTWorkspaceLayout computeWorkspaceLayout(int64_t num_rows, int64_t hidden_size,
                                                    int64_t inter_size, int experts_per_token) {
  SmallTWorkspaceLayout layout{};
  int const max_t = maxEligibleTokens(hidden_size, inter_size, experts_per_token);
  if (num_rows < 1 || num_rows > max_t) {
    return layout;
  }
  size_t const num_tokens = static_cast<size_t>(num_rows);
  size_t const h = static_cast<size_t>(hidden_size);
  size_t const inter = static_cast<size_t>(inter_size);
  size_t const num_routes = num_tokens * static_cast<size_t>(experts_per_token);
  size_t const h_blocks = h >> 7;
  size_t const i_blocks = inter >> 7;
  size_t const fc1_num_chunks = (h + 511) >> 9;

  layout.valid = true;
  layout.fc1_smem_bytes = fc1_num_chunks * 64 * sizeof(uint4) + h_blocks * sizeof(float);

  size_t off = 0;
  layout.inter_bf16_offset = off;
  off += alignUp256(num_routes * inter * sizeof(__nv_bfloat16));
  layout.x_q_u4_offset = off;
  off += alignUp256(num_tokens * fc1_num_chunks * 64 * sizeof(uint4));
  layout.x_scales_offset = off;
  off += alignUp256(num_tokens * h_blocks * sizeof(float));
  layout.inter_q_u4_offset = off;
  off += alignUp256(num_routes * inter * sizeof(__half));
  layout.inter_scales_offset = off;
  off += alignUp256(num_routes * i_blocks * sizeof(float));
  layout.total_bytes = off;
  return layout;
}

// Monotonic upper bound on direct-path workspace across all eligible batch sizes <= max_num_tokens.
inline size_t requiredWorkspaceBytes(int64_t max_num_tokens, int64_t hidden_size,
                                     int64_t inter_size, int experts_per_token) {
  if (max_num_tokens < 1) {
    return 0;
  }
  int const max_direct_t = static_cast<int>(std::min<int64_t>(
      max_num_tokens, maxEligibleTokens(hidden_size, inter_size, experts_per_token)));
  if (max_direct_t < 1) {
    return 0;
  }
  return computeWorkspaceLayout(max_direct_t, hidden_size, inter_size, experts_per_token)
      .total_bytes;
}

inline int getDeviceSmCount() {
  constexpr int kMaxCachedDevices = 64;
  static std::array<std::atomic<int>, kMaxCachedDevices> sm_cache{};
  int device_id = 0;
  TLLM_CUDA_CHECK(cudaGetDevice(&device_id));
  if (device_id >= 0 && device_id < kMaxCachedDevices) {
    int const cached = sm_cache[device_id].load(std::memory_order_relaxed);
    if (cached > 0) {
      return cached;
    }
    int sm_count = 0;
    TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));
    sm_cache[device_id].store(sm_count, std::memory_order_relaxed);
    return sm_count;
  }
  int sm_count = 0;
  TLLM_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));
  return sm_count;
}

inline int selectDirectFc1TilesN(int inter_size, int num_routes, int sm_count) {
  int const max_tiles_n = inter_size / 8;
  int const target_ctas = sm_count * 6;
  if (max_tiles_n * num_routes <= sm_count * 8) {
    return max_tiles_n;
  }
  int best = max_tiles_n;
  for (int div = 2; div <= max_tiles_n; div *= 2) {
    if (max_tiles_n % div != 0) {
      break;
    }
    int const cand = max_tiles_n / div;
    if (cand * num_routes >= target_ctas) {
      best = cand;
    } else {
      break;
    }
  }
  return best;
}

template <typename... KernelArgs, typename... CallArgs>
inline void launchWithPdl(dim3 grid_dim, dim3 block_dim, size_t dynamic_smem_bytes,
                          cudaStream_t stream, bool enable_pdl, void (*kernel)(KernelArgs...),
                          CallArgs&&... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = enable_pdl ? 1 : 0;

  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid_dim;
  cfg.blockDim = block_dim;
  cfg.dynamicSmemBytes = dynamic_smem_bytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<CallArgs>(args)...));
}

template <int LANES_PER_CHUNK>
inline void launchPrequant(__nv_bfloat16 const* src, uint4* dst_u4, float* dst_scales,
                           int const* topk_ids, int num_rows, int dim, int start_expert,
                           int num_experts_per_node, bool enable_pdl, cudaStream_t stream) {
  int const k_blocks = dim >> 7;
  dim3 const grid(static_cast<unsigned int>((k_blocks + 7) / 8),
                  static_cast<unsigned int>(num_rows));
  launchWithPdl(grid, dim3(128), 0, stream, enable_pdl, prequantKernel<LANES_PER_CHUNK>, src,
                dst_u4, dst_scales, topk_ids, num_rows, dim, start_expert, num_experts_per_node);
}

template <int LANES_PER_ROW, int BLOCK_THREADS, int MIN_BLOCKS>
inline void launchDirectFc2(__nv_bfloat16 const* inter_bf16, uint4* inter_q_u4, float* inter_scales,
                            uint8_t const* w2, float const* w2_scales, int const* topk_ids,
                            float const* topk_w, __nv_bfloat16* out, SmallTDims const& dims,
                            bool skip_nonlocal_write, bool enable_pdl, cudaStream_t stream) {
  constexpr int kBlockWarps = BLOCK_THREADS / 32;
  constexpr int kSubwarpsPerWarp = 32 / LANES_PER_ROW;
  constexpr int kRowsPerCta = kBlockWarps * 4 * kSubwarpsPerWarp;

  launchPrequant<LANES_PER_ROW>(inter_bf16, inter_q_u4, inter_scales, topk_ids, dims.num_routes,
                                dims.inter_size, dims.start_expert, dims.num_experts_per_node,
                                enable_pdl, stream);

  size_t const all_hb_smem =
      static_cast<size_t>(dims.top_k) * (static_cast<size_t>(dims.inter_size) * sizeof(__half) +
                                         static_cast<size_t>(dims.i_blocks) * sizeof(float));
  bool const stage_all = (all_hb_smem <= kFc2StageAllMaxBytes);
  size_t const smem_bytes =
      stage_all ? all_hb_smem
                : (static_cast<size_t>(kFc2ChunkElemsFallback) * sizeof(__half) +
                   static_cast<size_t>(kFc2ChunkElemsFallback / 128) * sizeof(float));

  dim3 const grid(static_cast<unsigned int>(dims.hidden_size / kRowsPerCta),
                  static_cast<unsigned int>(dims.num_tokens));
  if (stage_all) {
    launchWithPdl(grid, dim3(BLOCK_THREADS), smem_bytes, stream, enable_pdl,
                  fc2Kernel<LANES_PER_ROW, BLOCK_THREADS, MIN_BLOCKS, true>, inter_q_u4,
                  inter_scales, w2, w2_scales, topk_ids, topk_w, out, dims.hidden_size,
                  dims.inter_size, dims.h_blocks, dims.i_blocks, dims.top_k, dims.start_expert,
                  dims.num_experts_per_node, skip_nonlocal_write);
  } else {
    launchWithPdl(grid, dim3(BLOCK_THREADS), smem_bytes, stream, enable_pdl,
                  fc2Kernel<LANES_PER_ROW, BLOCK_THREADS, MIN_BLOCKS, false>, inter_q_u4,
                  inter_scales, w2, w2_scales, topk_ids, topk_w, out, dims.hidden_size,
                  dims.inter_size, dims.h_blocks, dims.i_blocks, dims.top_k, dims.start_expert,
                  dims.num_experts_per_node, skip_nonlocal_write);
  }
}

inline bool tryLaunch(__nv_bfloat16 const* input_activations,
                      __nv_fp8_e4m3 const* fc1_expert_weights, float const* fc1_scales,
                      __nv_fp8_e4m3 const* fc2_expert_weights, float const* fc2_scales,
                      int const* token_selected_experts, float const* token_final_scales,
                      __nv_bfloat16* final_output, char* workspace_ptr, int64_t num_rows,
                      int64_t hidden_size, int64_t inter_size, int num_experts_per_node,
                      int start_expert, int experts_per_token, bool skip_nonlocal_write,
                      bool enable_pdl, cudaStream_t stream) {
  if (num_experts_per_node <= 0 || num_experts_per_node >= (1 << 24)) {
    return false;
  }
  SmallTWorkspaceLayout const layout =
      computeWorkspaceLayout(num_rows, hidden_size, inter_size, experts_per_token);
  if (!layout.valid) {
    return false;
  }
  if (!is16ByteAligned(input_activations) || !is16ByteAligned(fc1_expert_weights) ||
      !is16ByteAligned(fc2_expert_weights) || !is16ByteAligned(final_output) ||
      !is16ByteAligned(workspace_ptr)) {
    return false;
  }

  SmallTDims const dims{
      /*num_tokens=*/static_cast<int>(num_rows),
      /*hidden_size=*/static_cast<int>(hidden_size),
      /*inter_size=*/static_cast<int>(inter_size),
      /*h_blocks=*/static_cast<int>(hidden_size >> 7),
      /*i_blocks=*/static_cast<int>(inter_size >> 7),
      /*fc1_n_blocks=*/static_cast<int>((2 * inter_size) >> 7),
      /*top_k=*/experts_per_token,
      /*num_routes=*/static_cast<int>(num_rows) * experts_per_token,
      /*start_expert=*/start_expert,
      /*num_experts_per_node=*/num_experts_per_node,
  };

  auto const* w13_u8 = reinterpret_cast<uint8_t const*>(fc1_expert_weights);
  auto const* w2_u8 = reinterpret_cast<uint8_t const*>(fc2_expert_weights);

  auto* inter_bf16 = reinterpret_cast<__nv_bfloat16*>(workspace_ptr + layout.inter_bf16_offset);
  auto* x_q_u4 = reinterpret_cast<uint4*>(workspace_ptr + layout.x_q_u4_offset);
  auto* x_scales = reinterpret_cast<float*>(workspace_ptr + layout.x_scales_offset);
  auto* inter_q_u4 = reinterpret_cast<uint4*>(workspace_ptr + layout.inter_q_u4_offset);
  auto* inter_scales = reinterpret_cast<float*>(workspace_ptr + layout.inter_scales_offset);

  int const tiles_n = selectDirectFc1TilesN(dims.inter_size, dims.num_routes, getDeviceSmCount());

  launchPrequant<32>(input_activations, x_q_u4, x_scales, nullptr, dims.num_tokens,
                     dims.hidden_size, 0, 0, enable_pdl, stream);

  launchWithPdl(
      dim3(static_cast<unsigned int>(tiles_n), static_cast<unsigned int>(dims.num_routes)),
      dim3(128), layout.fc1_smem_bytes, stream, enable_pdl, fc1Kernel, x_q_u4, x_scales, w13_u8,
      fc1_scales, token_selected_experts, inter_bf16, dims.hidden_size, dims.inter_size,
      dims.h_blocks, dims.fc1_n_blocks, dims.top_k, dims.start_expert, dims.num_experts_per_node);

  if ((dims.inter_size % 512) == 0) {
    launchDirectFc2<32, 256, 3>(inter_bf16, inter_q_u4, inter_scales, w2_u8, fc2_scales,
                                token_selected_experts, token_final_scales, final_output, dims,
                                skip_nonlocal_write, enable_pdl, stream);
  } else if ((dims.inter_size % 256) == 0) {
    launchDirectFc2<16, 128, 6>(inter_bf16, inter_q_u4, inter_scales, w2_u8, fc2_scales,
                                token_selected_experts, token_final_scales, final_output, dims,
                                skip_nonlocal_write, enable_pdl, stream);
  } else {
    launchDirectFc2<8, 128, 6>(inter_bf16, inter_q_u4, inter_scales, w2_u8, fc2_scales,
                               token_selected_experts, token_final_scales, final_output, dims,
                               skip_nonlocal_write, enable_pdl, stream);
  }

  return true;
}

}  // namespace sm90_fp8_bs_smallt

}  // namespace kernels::cutlass_kernels

TRTLLM_NAMESPACE_END

#endif  // defined(ENABLE_BF16) && defined(ENABLE_FP8) && defined(COMPILE_HOPPER_TMA_GEMMS)
