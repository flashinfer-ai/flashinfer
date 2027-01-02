/*
 * Copyright (c) 2025 by FlashInfer team.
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
// Fused per-head QK RMSNorm + Rotary Position Embedding.
//
// Adapted from NVIDIA/TensorRT-LLM:
//   cpp/tensorrt_llm/kernels/fusedQKNormRopeKernel.cu
// Each warp processes one or more consecutive heads of the same token (pure Q or pure K).
// Head loads, pos_ids, weights, and cos/sin are overlapped to hide memory latency, and
// multi-head warps amortize pos_ids, cos/sin, and weight loads across heads while holding
// only one head's elements in registers at a time.
#ifndef FLASHINFER_FUSED_QK_NORM_ROPE_CUH_
#define FLASHINFER_FUSED_QK_NORM_ROPE_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <type_traits>

#include "utils.cuh"

namespace flashinfer {

namespace fused_qk_norm_rope_impl {

// ------------------ Helpers ----------------------------------------

// Traits to convert between a 16-bit DType and its 2-wide packed form / float.
template <typename DType>
struct DTypeTraits;

template <>
struct DTypeTraits<__nv_bfloat16> {
  using pack2_t = __nv_bfloat162;
  __device__ __forceinline__ static float2 unpack(pack2_t v) { return __bfloat1622float2(v); }
  __device__ __forceinline__ static pack2_t pack(float2 v) { return __float22bfloat162_rn(v); }
  __device__ __forceinline__ static float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
};

template <>
struct DTypeTraits<__half> {
  using pack2_t = __half2;
  __device__ __forceinline__ static float2 unpack(pack2_t v) { return __half22float2(v); }
  __device__ __forceinline__ static pack2_t pack(float2 v) { return __float22half2_rn(v); }
  __device__ __forceinline__ static float to_float(__half x) { return __half2float(x); }
};

// Number of 32-bit words covered by a warp's register tile. Maps to uint,
// uint2 or uint4 to get coalesced 32/64/128-bit global memory transactions.
template <int kNumWords>
struct PackedVec;
template <>
struct PackedVec<1> {
  using type = uint32_t;
};
template <>
struct PackedVec<2> {
  using type = uint2;
};
template <>
struct PackedVec<4> {
  using type = uint4;
};

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset, 32);
  }
  return val;
}

// YaRN inverse-frequency ramp (from TRT-LLM). Uses exp2f(neg2_log2_over_rdim * half_dim)
// in place of powf(base, -2 * half_dim / rotary_dim), lowering transcendental overhead.
__device__ __forceinline__ float ComputeFreqYarnFast(float neg2_log2_over_rdim, int half_dim,
                                                     float factor, float low, float high) {
  float freq = exp2f(neg2_log2_over_rdim * static_cast<float>(half_dim));
  if (factor != 1.0f) {
    float inv_freq_extrapolation = freq;
    float inv_freq_interpolation = freq / factor;
    float high_adj = high;
    // Prevent division-by-zero when low == high (TRT-LLM does this in-place;
    // we keep a local copy since CUDA function args are const).
    if (fabsf(low - high_adj) <= 1e-6f) {
      high_adj += 0.001f;
    }
    float linear_func = (static_cast<float>(half_dim) - low) / (high_adj - low);
    float ramp_func = fminf(fmaxf(linear_func, 0.0f), 1.0f);
    float inv_freq_extrapolation_factor = 1.0f - ramp_func;
    freq = inv_freq_interpolation * (1.0f - inv_freq_extrapolation_factor) +
           inv_freq_extrapolation * inv_freq_extrapolation_factor;
  }
  return freq;
}

template <int kWidth, bool kInterleave>
__device__ __forceinline__ void LoadOrComputeCosSin(
    float const* __restrict__ cache_row, bool const aligned_cache, int const lane_id,
    float const pid, int const rotary_dim, int const half_rot, float const rope_theta,
    float const yarn_factor, float const yarn_low, float const yarn_high, int const pair_offset,
    float (&cos_reg)[kWidth], float (&sin_reg)[kWidth]) {
  if constexpr (kInterleave) {
    bool const vec_cache_ok =
        (cache_row != nullptr) && aligned_cache && ((half_rot % kWidth) == 0);
    int const active_rot_lanes = half_rot / kWidth;
    if (vec_cache_ok) {
      if (lane_id < active_rot_lanes) {
        if constexpr (kWidth == 1) {
          cos_reg[0] = __ldg(cache_row + lane_id);
          sin_reg[0] = __ldg(cache_row + half_rot + lane_id);
        } else if constexpr (kWidth == 2) {
          float2 const cv = __ldg(reinterpret_cast<float2 const*>(cache_row) + lane_id);
          float2 const sv = __ldg(reinterpret_cast<float2 const*>(cache_row + half_rot) + lane_id);
          cos_reg[0] = cv.x;
          cos_reg[1] = cv.y;
          sin_reg[0] = sv.x;
          sin_reg[1] = sv.y;
        } else {
          float4 const cv0 = __ldg(reinterpret_cast<float4 const*>(cache_row) + lane_id);
          float4 const cv1 = __ldg(reinterpret_cast<float4 const*>(cache_row) + lane_id + 32);
          float4 const sv0 = __ldg(reinterpret_cast<float4 const*>(cache_row + half_rot) + lane_id);
          float4 const sv1 =
              __ldg(reinterpret_cast<float4 const*>(cache_row + half_rot) + lane_id + 32);
          cos_reg[0] = cv0.x;
          cos_reg[1] = cv0.y;
          cos_reg[2] = cv0.z;
          cos_reg[3] = cv0.w;
          cos_reg[4] = cv1.x;
          cos_reg[5] = cv1.y;
          cos_reg[6] = cv1.z;
          cos_reg[7] = cv1.w;
          sin_reg[0] = sv0.x;
          sin_reg[1] = sv0.y;
          sin_reg[2] = sv0.z;
          sin_reg[3] = sv0.w;
          sin_reg[4] = sv1.x;
          sin_reg[5] = sv1.y;
          sin_reg[6] = sv1.z;
          sin_reg[7] = sv1.w;
        }
      }
    } else {
      int const hdim_base = lane_id * kWidth;
      float const neg2_log2_over_rdim = (-2.0f / static_cast<float>(rotary_dim)) * log2f(rope_theta);
#pragma unroll
      for (int p = 0; p < kWidth; p++) {
        int const hdim = hdim_base + p;
        if (hdim < half_rot) {
          if (cache_row != nullptr) {
            cos_reg[p] = __ldg(cache_row + hdim);
            sin_reg[p] = __ldg(cache_row + half_rot + hdim);
          } else {
            float const freq =
                ComputeFreqYarnFast(neg2_log2_over_rdim, hdim, yarn_factor, yarn_low, yarn_high);
            __sincosf(pid * freq, &sin_reg[p], &cos_reg[p]);
          }
        }
      }
    }
  } else {
    int const active_lanes = 2 * pair_offset;
    if (lane_id < active_lanes) {
      bool const vec_cache_ok =
          (cache_row != nullptr) && aligned_cache && ((half_rot % kWidth) == 0);
      if (vec_cache_ok) {
        int const half_lane = lane_id & (pair_offset - 1);
        if constexpr (kWidth == 2) {
          float2 const cv = __ldg(reinterpret_cast<float2 const*>(cache_row) + half_lane);
          float2 const sv = __ldg(reinterpret_cast<float2 const*>(cache_row + half_rot) + half_lane);
          cos_reg[0] = cv.x;
          cos_reg[1] = cv.y;
          sin_reg[0] = sv.x;
          sin_reg[1] = sv.y;
        } else if constexpr (kWidth == 4) {
          float4 const cv = __ldg(reinterpret_cast<float4 const*>(cache_row) + half_lane);
          float4 const sv = __ldg(reinterpret_cast<float4 const*>(cache_row + half_rot) + half_lane);
          cos_reg[0] = cv.x;
          cos_reg[1] = cv.y;
          cos_reg[2] = cv.z;
          cos_reg[3] = cv.w;
          sin_reg[0] = sv.x;
          sin_reg[1] = sv.y;
          sin_reg[2] = sv.z;
          sin_reg[3] = sv.w;
        } else {
          float4 const cv0 = __ldg(reinterpret_cast<float4 const*>(cache_row) + half_lane * 2);
          float4 const cv1 = __ldg(reinterpret_cast<float4 const*>(cache_row) + half_lane * 2 + 1);
          float4 const sv0 =
              __ldg(reinterpret_cast<float4 const*>(cache_row + half_rot) + half_lane * 2);
          float4 const sv1 =
              __ldg(reinterpret_cast<float4 const*>(cache_row + half_rot) + half_lane * 2 + 1);
          cos_reg[0] = cv0.x;
          cos_reg[1] = cv0.y;
          cos_reg[2] = cv0.z;
          cos_reg[3] = cv0.w;
          cos_reg[4] = cv1.x;
          cos_reg[5] = cv1.y;
          cos_reg[6] = cv1.z;
          cos_reg[7] = cv1.w;
          sin_reg[0] = sv0.x;
          sin_reg[1] = sv0.y;
          sin_reg[2] = sv0.z;
          sin_reg[3] = sv0.w;
          sin_reg[4] = sv1.x;
          sin_reg[5] = sv1.y;
          sin_reg[6] = sv1.z;
          sin_reg[7] = sv1.w;
        }
      } else {
        int const hdim_base =
            (lane_id < pair_offset ? lane_id : (lane_id - pair_offset)) * kWidth;
        float const neg2_log2_over_rdim = (-2.0f / static_cast<float>(rotary_dim)) * log2f(rope_theta);
#pragma unroll
        for (int i = 0; i < kWidth; i++) {
          int const hdim = hdim_base + i;
          if (cache_row != nullptr) {
            cos_reg[i] = __ldg(cache_row + hdim);
            sin_reg[i] = __ldg(cache_row + half_rot + hdim);
          } else {
            float const freq =
                ComputeFreqYarnFast(neg2_log2_over_rdim, hdim, yarn_factor, yarn_low, yarn_high);
            __sincosf(pid * freq, &sin_reg[i], &cos_reg[i]);
          }
        }
      }
    }
  }
}

}  // namespace fused_qk_norm_rope_impl

// ------------------ Kernel ------------------------------------------

/*!
 * \brief Fused per-head QK RMSNorm + Rotary Position Embedding kernel.
 *
 * \tparam DType Element dtype (__nv_bfloat16 or __half).
 * \tparam PosT Position ID integer type (int32_t or int64_t).
 * \tparam head_dim Dimension per head. Must be a multiple of 64.
 * \tparam interleave If true, RoPE operates on even/odd pairs (GPT-J style).
 *                    If false, RoPE operates on the first/second half (Neox / Llama style).
 */
template <typename DType, typename PosT, int head_dim, bool interleave>
__global__ void FusedQKNormRopeKernel(
    DType* __restrict__ q,                    // [nnz, H_q, D]
    DType* __restrict__ k,                    // [nnz, H_k, D]
    DType const* __restrict__ q_weight,       // [D]
    DType const* __restrict__ k_weight,       // [D]
    PosT const* __restrict__ pos_ids,         // [nnz]
    float const* __restrict__ cos_sin_cache,  // [P, rotary_dim] or null
    float const weight_offset, int const num_q_heads, int const num_kv_heads, int const rotary_dim,
    float const eps, float const rope_theta, float const yarn_factor, float const yarn_low,
    float const yarn_high, float const yarn_attention_factor, int const num_tokens,
    bool const is_qk_norm, bool const aligned_weights, bool const aligned_cache,
    int const heads_per_warp, size_t const q_stride_n, size_t const q_stride_h,
    size_t const k_stride_n, size_t const k_stride_h) {
  using namespace fused_qk_norm_rope_impl;
  using Traits = DTypeTraits<DType>;
  using pack2_t = typename Traits::pack2_t;

  int const warps_per_block = blockDim.x >> 5;
  int const warp_id = threadIdx.x >> 5;
  int const lane_id = threadIdx.x & 31;

  int const global_warp_idx = blockIdx.x * warps_per_block + warp_id;
  int const q_groups = (num_q_heads + heads_per_warp - 1) / heads_per_warp;
  int const k_groups = (num_kv_heads + heads_per_warp - 1) / heads_per_warp;
  int const total_groups = q_groups + k_groups;

  int const token_idx = global_warp_idx / total_groups;
  int const group_idx = global_warp_idx - token_idx * total_groups;
  if (token_idx >= num_tokens) return;

  bool const is_q = group_idx < q_groups;
  int const local_group = is_q ? group_idx : (group_idx - q_groups);
  int const head_limit = is_q ? num_q_heads : num_kv_heads;
  int const head_start = local_group * heads_per_warp;
  if (head_start >= head_limit) return;
  int const head_end = (head_start + heads_per_warp < head_limit) ? (head_start + heads_per_warp)
                                                                  : head_limit;

  static_assert(head_dim % 64 == 0, "head_dim must be a multiple of 64");
  constexpr int numElemsPerThread = head_dim / 32;
  constexpr int elemSizeBytes = numElemsPerThread * sizeof(DType);
  static_assert(elemSizeBytes % 4 == 0,
                "numElemsPerThread * sizeof(DType) must be a multiple of 4");
  constexpr int vecSize = elemSizeBytes / 4;
  using vec_T = typename PackedVec<vecSize>::type;

  DType* base_ptr = is_q ? q : k;
  size_t const stride_n = is_q ? q_stride_n : k_stride_n;
  size_t const stride_h = is_q ? q_stride_h : k_stride_h;
  size_t const token_base_offset =
      static_cast<size_t>(token_idx) * stride_n + static_cast<size_t>(lane_id) * numElemsPerThread;
  DType const* weight_ptr = is_q ? q_weight : k_weight;

  // Issue independent global loads FIRST (pos_ids, weight, and head_start data) in parallel
  // so the first head never stalls behind a serial pos_ids -> cos_sin_cache pointer chase.
  PosT const pos = __ldg(pos_ids + token_idx);
  vec_T w_vec;
  if (is_qk_norm && aligned_weights) {
    w_vec = __ldg(reinterpret_cast<vec_T const*>(weight_ptr) + lane_id);
  }
  DType* head0_ptr = base_ptr + token_base_offset + static_cast<size_t>(head_start) * stride_h;
  vec_T cur_x_vec = *reinterpret_cast<vec_T const*>(head0_ptr);

  int const half_rot = rotary_dim >> 1;
  float const* cache_row =
      cos_sin_cache == nullptr ? nullptr : cos_sin_cache + static_cast<size_t>(pos) * rotary_dim;
  bool const has_attn_scale = (yarn_attention_factor != 1.0f);
  float const pid = static_cast<float>(pos);

  constexpr int kCosSinWidth = interleave ? (numElemsPerThread / 2) : numElemsPerThread;
  float cos_reg[kCosSinWidth];
  float sin_reg[kCosSinWidth];

  int pair_offset = 0;
  int active_lanes = 0;
  unsigned int active_mask = 0u;
  float rot_sign = 1.0f;
  if constexpr (!interleave) {
    pair_offset = half_rot / numElemsPerThread;
    active_lanes = 2 * pair_offset;
    active_mask = (active_lanes == 32) ? 0xffffffffu : ((1u << active_lanes) - 1u);
    rot_sign = (lane_id < pair_offset) ? -1.0f : 1.0f;
  }

  // Unpack first head and run warp reduction BEFORE waiting on cos/sin when heads_per_warp > 1,
  // overlapping the cache_row / __sincosf latency with the shuffle reduction!
  float elements[numElemsPerThread];
  float sum_of_squares = 0.0f;
#pragma unroll
  for (int i = 0; i < vecSize; i++) {
    float2 vals = Traits::unpack(*(reinterpret_cast<pack2_t const*>(&cur_x_vec) + i));
    if (is_qk_norm) {
      sum_of_squares = fmaf(vals.x, vals.x, sum_of_squares);
      sum_of_squares = fmaf(vals.y, vals.y, sum_of_squares);
    }
    elements[2 * i] = vals.x;
    elements[2 * i + 1] = vals.y;
  }

  float weight_reg[numElemsPerThread];
  if (is_qk_norm) {
    sum_of_squares = WarpReduceSum(sum_of_squares);
    if (aligned_weights) {
#pragma unroll
      for (int i = 0; i < vecSize; i++) {
        float2 wv = Traits::unpack(*(reinterpret_cast<pack2_t const*>(&w_vec) + i));
        weight_reg[2 * i] = wv.x + weight_offset;
        weight_reg[2 * i + 1] = wv.y + weight_offset;
      }
    } else {
      int const dim_base = lane_id * numElemsPerThread;
#pragma unroll
      for (int i = 0; i < numElemsPerThread; i++) {
        weight_reg[i] = Traits::to_float(__ldg(weight_ptr + dim_base + i)) + weight_offset;
      }
    }
  }

  LoadOrComputeCosSin<kCosSinWidth, interleave>(cache_row, aligned_cache, lane_id, pid, rotary_dim,
                                                half_rot, rope_theta, yarn_factor, yarn_low,
                                                yarn_high, pair_offset, cos_reg, sin_reg);

  auto apply_rope_and_store = [&](DType* dst_ptr) __attribute__((always_inline)) {
    if constexpr (interleave) {
#pragma unroll
      for (int p = 0; p < kCosSinWidth; p++) {
        int const hdim = lane_id * kCosSinWidth + p;
        if (hdim < half_rot) {
          float const c = cos_reg[p];
          float const s = sin_reg[p];
          float const x0 = elements[2 * p];
          float const x1 = elements[2 * p + 1];
          elements[2 * p] = fmaf(x0, c, -x1 * s);
          elements[2 * p + 1] = fmaf(x1, c, x0 * s);
          if (has_attn_scale) {
            elements[2 * p] *= yarn_attention_factor;
            elements[2 * p + 1] *= yarn_attention_factor;
          }
        }
      }
    } else {
      if (lane_id < active_lanes) {
#pragma unroll
        for (int i = 0; i < numElemsPerThread; i++) {
          float partner = __shfl_xor_sync(active_mask, elements[i], pair_offset);
          float const out = fmaf(elements[i], cos_reg[i], (rot_sign * partner) * sin_reg[i]);
          elements[i] = has_attn_scale ? (out * yarn_attention_factor) : out;
        }
      }
    }

    vec_T out_vec;
#pragma unroll
    for (int i = 0; i < vecSize; i++) {
      pack2_t packed = Traits::pack(make_float2(elements[2 * i], elements[2 * i + 1]));
      *(reinterpret_cast<pack2_t*>(&out_vec) + i) = packed;
    }
    *reinterpret_cast<vec_T*>(dst_ptr) = out_vec;
  };

  // Finish first head
  if (is_qk_norm) {
    float const rms_rcp = rsqrtf(sum_of_squares / static_cast<float>(head_dim) + eps);
#pragma unroll
    for (int i = 0; i < numElemsPerThread; i++) {
      elements[i] *= rms_rcp * weight_reg[i];
    }
  }
  apply_rope_and_store(head0_ptr);

  // Remaining heads in [head_start + 1, head_end) reuse cached cos_reg, sin_reg, weight_reg!
  for (int h = head_start + 1; h < head_end; ++h) {
    DType* head_ptr = base_ptr + token_base_offset + static_cast<size_t>(h) * stride_h;
    vec_T const x_vec = *reinterpret_cast<vec_T const*>(head_ptr);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < vecSize; i++) {
      float2 vals = Traits::unpack(*(reinterpret_cast<pack2_t const*>(&x_vec) + i));
      if (is_qk_norm) {
        ss = fmaf(vals.x, vals.x, ss);
        ss = fmaf(vals.y, vals.y, ss);
      }
      elements[2 * i] = vals.x;
      elements[2 * i + 1] = vals.y;
    }

    if (is_qk_norm) {
      ss = WarpReduceSum(ss);
      float const rms_rcp = rsqrtf(ss / static_cast<float>(head_dim) + eps);
#pragma unroll
      for (int i = 0; i < numElemsPerThread; i++) {
        elements[i] *= rms_rcp * weight_reg[i];
      }
    }

    apply_rope_and_store(head_ptr);
  }
}

// ------------------ Host launcher -----------------------------------

/*!
 * \brief Host launcher for :c:func:`FusedQKNormRopeKernel`.
 *
 * Dispatches over ``head_dim`` in {64, 128, 256} and ``interleave``. Returns
 * ``cudaErrorInvalidValue`` for unsupported ``head_dim`` so the C++ binding
 * can surface a clean TVM-FFI error.
 */
template <typename DType, typename PosT>
cudaError_t FusedQKNormRopeLauncher(DType* q, DType* k, DType const* q_weight,
                                    DType const* k_weight, PosT const* pos_ids,
                                    float const* cos_sin_cache, float weight_offset, int num_tokens,
                                    int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim,
                                    float eps, float rope_theta, bool interleave, float yarn_factor,
                                    float yarn_low, float yarn_high, float yarn_attention_factor,
                                    bool is_qk_norm, size_t q_stride_n, size_t q_stride_h,
                                    size_t k_stride_n, size_t k_stride_h, cudaStream_t stream) {
  if (num_tokens == 0 || (num_q_heads + num_kv_heads) == 0) {
    return cudaSuccess;
  }

  int const total_qk_heads = num_q_heads + num_kv_heads;
  int64_t const total_head_warps =
      static_cast<int64_t>(num_tokens) * static_cast<int64_t>(total_qk_heads);

  // Amortize pos_ids, cos/sin, and weight loads across consecutive same-tensor heads when
  // enough warps remain to keep all SMs saturated.
  int heads_per_warp = 1;
  if (head_dim == 64) {
    if (total_head_warps >= 4096 && num_q_heads >= 4 && num_kv_heads >= 4) {
      heads_per_warp = 4;
    } else if (total_head_warps >= 1024 && num_q_heads >= 2 && num_kv_heads >= 2) {
      heads_per_warp = 2;
    }
  } else if (head_dim == 128) {
    if (total_head_warps >= 8192 && num_q_heads >= 2 && num_kv_heads >= 2) {
      heads_per_warp = 2;
    }
  }

  int const q_groups = (num_q_heads + heads_per_warp - 1) / heads_per_warp;
  int const k_groups = (num_kv_heads + heads_per_warp - 1) / heads_per_warp;
  int const total_groups = q_groups + k_groups;
  int64_t const total_warps = static_cast<int64_t>(num_tokens) * static_cast<int64_t>(total_groups);

  // Use smaller CTAs (128 threads = 4 warps) for small token counts to spread work across SMs.
  int const block_size = (total_warps <= 128 * 4) ? 128 : 256;
  int const warps_per_block = block_size >> 5;
  // Use int64_t for the intermediate so num_tokens * total_groups cannot silently overflow int32.
  // CUDA's x-grid limit is INT_MAX.
  int64_t const grid_size_i64 = (total_warps + warps_per_block - 1) / warps_per_block;
  if (grid_size_i64 > static_cast<int64_t>(INT_MAX)) {
    return cudaErrorInvalidConfiguration;
  }
  int const grid_size = static_cast<int>(grid_size_i64);
  dim3 grid_dim(grid_size);
  dim3 block_dim(block_size);

#define LAUNCH_IMPL(HEAD_DIM_VAL)                                                                  \
  DISPATCH_INTERLEAVE(interleave, INTERLEAVE, {                                                    \
    constexpr int kNumElems = HEAD_DIM_VAL / 32;                                                   \
    constexpr uintptr_t kWeightAlign = kNumElems * sizeof(DType);                                  \
    constexpr uintptr_t kCacheAlign = INTERLEAVE ? ((kNumElems / 2) * sizeof(float))               \
                                                 : (kNumElems * sizeof(float));                    \
    constexpr int kCacheDiv = INTERLEAVE ? kNumElems : (2 * kNumElems);                            \
    bool const aligned_weights =                                                                   \
        ((reinterpret_cast<uintptr_t>(q_weight) | reinterpret_cast<uintptr_t>(k_weight)) &         \
         (kWeightAlign - 1u)) == 0;                                                                \
    bool const aligned_cache =                                                                     \
        (cos_sin_cache != nullptr) &&                                                              \
        ((reinterpret_cast<uintptr_t>(cos_sin_cache) & (kCacheAlign - 1u)) == 0) &&                \
        ((rotary_dim % kCacheDiv) == 0);                                                           \
    FusedQKNormRopeKernel<DType, PosT, HEAD_DIM_VAL, INTERLEAVE>                                   \
        <<<grid_dim, block_dim, 0, stream>>>(q, k, q_weight, k_weight, pos_ids, cos_sin_cache,     \
                                             weight_offset, num_q_heads, num_kv_heads, rotary_dim, \
                                             eps, rope_theta, yarn_factor, yarn_low, yarn_high,    \
                                             yarn_attention_factor, num_tokens, is_qk_norm,        \
                                             aligned_weights, aligned_cache, heads_per_warp,       \
                                             q_stride_n, q_stride_h, k_stride_n, k_stride_h);      \
  })

  switch (head_dim) {
    case 64:
      LAUNCH_IMPL(64);
      break;
    case 128:
      LAUNCH_IMPL(128);
      break;
    case 256:
      LAUNCH_IMPL(256);
      break;
    default:
      return cudaErrorInvalidValue;
  }
#undef LAUNCH_IMPL

  return cudaGetLastError();
}

}  // namespace flashinfer

#endif  // FLASHINFER_FUSED_QK_NORM_ROPE_CUH_
