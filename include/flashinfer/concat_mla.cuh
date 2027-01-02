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
#ifndef FLASHINFER_CONCAT_MLA_CUH_
#define FLASHINFER_CONCAT_MLA_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "utils.cuh"

namespace flashinfer {

// ======================= Configuration Constants =======================
constexpr int MLA_NUM_LOCAL_HEADS = 128;
constexpr int MLA_QK_NOPE_HEAD_DIM = 128;  // k_nope dimension per head
constexpr int MLA_QK_ROPE_HEAD_DIM = 64;   // k_rope dimension (shared)
constexpr int MLA_K_HEAD_DIM = MLA_QK_NOPE_HEAD_DIM + MLA_QK_ROPE_HEAD_DIM;

// ======================= 16-Byte Vector PTX Helpers =======================
// 16-byte (uint4) transactions deliver 512B per warp for k_nope (read-once, cache-streaming
// load) and k (L1/L2 write-combining store), while shared k_rope uses read-only L1/L2 caching.

__forceinline__ __device__ uint4 ld_mla_v4_cs(const uint4* addr) {
  uint4 val;
  asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(addr));
  return val;
}

__forceinline__ __device__ uint4 ld_mla_v4_nc(const uint4* addr) {
  uint4 val;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
               : "l"(addr));
  return val;
}

__forceinline__ __device__ void st_mla_v4_wb(uint4* addr, uint4 val) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w));
}

// ======================= Compile-Time 16B Layout Traits =======================
// Each warp handles one 512B contiguous k_nope group (2 heads for BF16/FP16, 4 heads for FP8)
// and broadcasts the shared 16B-vectorized k_rope to those heads in a single store instruction:
// - BF16/FP16 (2B): nope = 16 uint4/head -> 2 heads/warp (64 warps/token); rope = 8 uint4/head
//   (lanes 0..15 write 2 heads = 256B = 2 cache lines in one STG.E.128).
// - FP8 (1B):       nope =  8 uint4/head -> 4 heads/warp (32 warps/token); rope = 4 uint4/head
//   (lanes 0..15 write 4 heads = 256B = 2 cache lines in one STG.E.128).
// Holding only one k_nope uint4 and one k_rope uint4 per thread keeps register pressure minimal
// for full occupancy across both L2-resident and DRAM-bound token counts.

template <typename DType>
struct ConcatMLAVec16Traits;

template <>
struct ConcatMLAVec16Traits<nv_half> {
  static constexpr int kHeadShift = 1;   // 2 heads per warp
  static constexpr int kTokenShift = 6;  // 64 warps per token
  static constexpr int kChunkMask = 63;
  static constexpr int kNopeLaneMask = 15;  // 16 uint4 per head
  static constexpr int kNopeHeadShift = 4;  // 2 heads per 32-lane warp
  static constexpr int kNopeStrideShift = 3;
  static constexpr int kRopeLaneMask = 7;   // 8 uint4 per head
  static constexpr int kRopeHeadShift = 3;  // 2 heads across lanes 0..15
};

template <>
struct ConcatMLAVec16Traits<nv_bfloat16> {
  static constexpr int kHeadShift = 1;
  static constexpr int kTokenShift = 6;
  static constexpr int kChunkMask = 63;
  static constexpr int kNopeLaneMask = 15;
  static constexpr int kNopeHeadShift = 4;
  static constexpr int kNopeStrideShift = 3;
  static constexpr int kRopeLaneMask = 7;
  static constexpr int kRopeHeadShift = 3;
};

template <>
struct ConcatMLAVec16Traits<__nv_fp8_e4m3> {
  static constexpr int kHeadShift = 2;   // 4 heads per warp
  static constexpr int kTokenShift = 5;  // 32 warps per token
  static constexpr int kChunkMask = 31;
  static constexpr int kNopeLaneMask = 7;   // 8 uint4 per head
  static constexpr int kNopeHeadShift = 3;  // 4 heads per 32-lane warp
  static constexpr int kNopeStrideShift = 4;
  static constexpr int kRopeLaneMask = 3;   // 4 uint4 per head
  static constexpr int kRopeHeadShift = 2;  // 4 heads across lanes 0..15
};

template <>
struct ConcatMLAVec16Traits<__nv_fp8_e5m2> {
  static constexpr int kHeadShift = 2;
  static constexpr int kTokenShift = 5;
  static constexpr int kChunkMask = 31;
  static constexpr int kNopeLaneMask = 7;
  static constexpr int kNopeHeadShift = 3;
  static constexpr int kNopeStrideShift = 4;
  static constexpr int kRopeLaneMask = 3;
  static constexpr int kRopeHeadShift = 2;
};

// ======================= Vectorized 16B Kernel =======================
/*!
 * \brief 16-byte vectorized CUDA kernel for concatenating k_nope and k_rope for MLA
 *
 * Concatenates:
 *   - k_nope: [num_tokens, num_heads, nope_dim]
 *   - k_rope: [num_tokens, 1, rope_dim] (shared across heads)
 * into:
 *   - k: [num_tokens, num_heads, nope_dim + rope_dim]
 *
 * \tparam DType Data type (nv_bfloat16, nv_half, __nv_fp8_e4m3, __nv_fp8_e5m2)
 */
template <typename DType, int WARPS_PER_BLOCK = 8>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32) void ConcatMLAKKernel(
    DType* __restrict__ k, const DType* __restrict__ k_nope, const DType* __restrict__ k_rope,
    const int num_tokens, const int64_t k_stride_0, const int k_stride_1,
    const int64_t k_nope_stride_0, const int k_nope_stride_1, const int64_t k_rope_stride_0) {
  using Traits = ConcatMLAVec16Traits<DType>;

  const int64_t flat_warp_id =
      static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + (threadIdx.x >> 5);
  const int64_t token_id = flat_warp_id >> Traits::kTokenShift;
  const int chunk_id = static_cast<int>(flat_warp_id & Traits::kChunkMask);
  if (token_id >= num_tokens) return;

  const int lane_id = threadIdx.x & 31;
  const int head_row0 = chunk_id << Traits::kHeadShift;
  const int nope_lane = lane_id & Traits::kNopeLaneMask;
  const int64_t nope_head = static_cast<int64_t>(head_row0 + (lane_id >> Traits::kNopeHeadShift));
  const int rope_lane = lane_id & Traits::kRopeLaneMask;
  const int64_t rope_head = static_cast<int64_t>(head_row0 + (lane_id >> Traits::kRopeHeadShift));

  const uint4 rope_val =
      ld_mla_v4_nc(reinterpret_cast<const uint4*>(k_rope + token_id * k_rope_stride_0) + rope_lane);

  const uint4* __restrict__ nope_src =
      reinterpret_cast<const uint4*>(k_nope + token_id * k_nope_stride_0 +
                                     nope_head * static_cast<int64_t>(k_nope_stride_1)) +
      nope_lane;
  uint4* __restrict__ nope_dst =
      reinterpret_cast<uint4*>(k + token_id * k_stride_0 +
                               nope_head * static_cast<int64_t>(k_stride_1)) +
      nope_lane;

  const uint4 nope_val = ld_mla_v4_cs(nope_src);
  st_mla_v4_wb(nope_dst, nope_val);

  if (lane_id < 16) {
    uint4* __restrict__ rope_dst =
        reinterpret_cast<uint4*>(k + token_id * k_stride_0 +
                                 rope_head * static_cast<int64_t>(k_stride_1) +
                                 MLA_QK_NOPE_HEAD_DIM) +
        rope_lane;
    st_mla_v4_wb(rope_dst, rope_val);
  }
}

// ======================= Alignment-Safe Fallback Kernel =======================
// Handles arbitrary non-16B-aligned base pointers or non-16B-multiple token/head strides.
template <typename DType>
__global__ __launch_bounds__(256) void ConcatMLAKUnalignedKernel(
    DType* __restrict__ k, const DType* __restrict__ k_nope, const DType* __restrict__ k_rope,
    const int num_tokens, const int64_t k_stride_0, const int k_stride_1,
    const int64_t k_nope_stride_0, const int k_nope_stride_1, const int64_t k_rope_stride_0) {
  const int64_t flat_warp_id = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int64_t token_id = flat_warp_id >> 3;
  const int chunk_id = static_cast<int>(flat_warp_id & 7);
  const int lane_id = threadIdx.x & 31;
  if (token_id >= num_tokens) return;

  const int head_row0 = chunk_id * 16;
  const DType* __restrict__ rope_src = k_rope + token_id * k_rope_stride_0;
  const DType r0 = rope_src[lane_id];
  const DType r1 = rope_src[lane_id + 32];

  for (int h = 0; h < 16; ++h) {
    const int64_t head = static_cast<int64_t>(head_row0 + h);
    const DType* __restrict__ nsrc =
        k_nope + token_id * k_nope_stride_0 + head * static_cast<int64_t>(k_nope_stride_1);
    DType* __restrict__ dst = k + token_id * k_stride_0 + head * static_cast<int64_t>(k_stride_1);
    dst[lane_id] = nsrc[lane_id];
    dst[lane_id + 32] = nsrc[lane_id + 32];
    dst[lane_id + 64] = nsrc[lane_id + 64];
    dst[lane_id + 96] = nsrc[lane_id + 96];
    dst[MLA_QK_NOPE_HEAD_DIM + lane_id] = r0;
    dst[MLA_QK_NOPE_HEAD_DIM + lane_id + 32] = r1;
  }
}

/*!
 * \brief Launch the optimized ConcatMLAK kernel
 *
 * Concatenates k_nope and k_rope for MLA attention.
 *
 * \param k Output tensor [num_tokens, num_heads, nope_dim + rope_dim]
 * \param k_nope Input tensor [num_tokens, num_heads, nope_dim]
 * \param k_rope Input tensor [num_tokens, 1, rope_dim] (broadcast to all heads)
 * \param num_tokens Number of tokens
 * \param k_stride_0 Token stride for k
 * \param k_stride_1 Head stride for k
 * \param k_nope_stride_0 Token stride for k_nope
 * \param k_nope_stride_1 Head stride for k_nope
 * \param k_rope_stride_0 Token stride for k_rope
 * \param stream CUDA stream
 */
template <typename DType>
cudaError_t ConcatMLAK(DType* k, const DType* k_nope, const DType* k_rope, int num_tokens,
                       int64_t k_stride_0, int k_stride_1, int64_t k_nope_stride_0,
                       int k_nope_stride_1, int64_t k_rope_stride_0,
                       cudaStream_t stream = nullptr) {
  if (num_tokens == 0) {
    return cudaSuccess;
  }

  constexpr int64_t kElemBytes = static_cast<int64_t>(sizeof(DType));
  const bool aligned_16B = ((reinterpret_cast<uintptr_t>(k) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(k_nope) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(k_rope) & 15u) == 0) &&
                           (((k_stride_0 * kElemBytes) & 15) == 0) &&
                           (((static_cast<int64_t>(k_stride_1) * kElemBytes) & 15) == 0) &&
                           (((k_nope_stride_0 * kElemBytes) & 15) == 0) &&
                           (((static_cast<int64_t>(k_nope_stride_1) * kElemBytes) & 15) == 0) &&
                           (((k_rope_stride_0 * kElemBytes) & 15) == 0);

  constexpr int num_warps_per_block = 8;
  constexpr int block_size = num_warps_per_block * 32;
  if (aligned_16B) {
    constexpr int warps_per_token = 128 >> ConcatMLAVec16Traits<DType>::kHeadShift;
    const int grid_size = ceil_div(num_tokens * warps_per_token, num_warps_per_block);
    ConcatMLAKKernel<DType, num_warps_per_block><<<grid_size, block_size, 0, stream>>>(
        k, k_nope, k_rope, num_tokens, k_stride_0, k_stride_1, k_nope_stride_0, k_nope_stride_1,
        k_rope_stride_0);
  } else {
    const int grid_size = ceil_div(num_tokens * 8, num_warps_per_block);
    ConcatMLAKUnalignedKernel<DType><<<grid_size, block_size, 0, stream>>>(
        k, k_nope, k_rope, num_tokens, k_stride_0, k_stride_1, k_nope_stride_0, k_nope_stride_1,
        k_rope_stride_0);
  }

  return cudaGetLastError();
}

}  // namespace flashinfer

#endif  // FLASHINFER_CONCAT_MLA_CUH_
