/*
 * Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/cuteDslKernels/moeUtils.h"
#include "tensorrt_llm/kernels/cutlass_kernels/moe_gemm/moe_kernels.cuh"

#ifdef ENABLE_FP4
#include <cuda_fp4.h>
#endif
#include <cute/numeric/numeric_types.hpp>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::cute_dsl {
namespace {
using ElemCopyType = uint4;
using SFCopyType = uint32_t;

template <typename T>
auto constexpr bitsPerElem() {
#ifdef ENABLE_FP4
  return std::is_same_v<T, __nv_fp4_e2m1> ? 4 : cute::sizeof_bits_v<T>;
#else
  return cute::sizeof_bits_v<T>;
#endif
}

template <typename T>
auto constexpr elemPerCopy() {
  return bitsPerElem<ElemCopyType>() / bitsPerElem<T>();
}

template <typename T>
auto constexpr sfElemPerCopy() {
  return bitsPerElem<SFCopyType>() / bitsPerElem<T>();
}

// Helper to get max active blocks per SM
template <typename KernelFunc>
int32_t getMaxActiveBlocksPerSM(KernelFunc kernel, int32_t threadsPerBlock,
                                size_t dynamicSmemSize) {
  int numBlocks = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, kernel, threadsPerBlock,
                                                dynamicSmemSize);
  return numBlocks;
}

}  // namespace

template <typename InputType, typename SFType, int32_t kSFVecSize, int32_t kThreadsPerBlock>
__global__ void moePermuteKernel(InputType const* input, InputType* permuted_output,
                                 SFType const* input_sf, SFType* permuted_sf,
                                 int32_t const* tile_idx_to_mn_limit,
                                 int32_t const* permuted_idx_to_expanded_idx,
                                 int32_t const* num_non_exiting_tiles, int32_t const hidden_size,
                                 int32_t const top_k, int32_t const tile_size) {
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  [[maybe_unused]] int32_t constexpr kSFElemPerCopy = sfElemPerCopy<SFType>();
  // Need int64_t to prevent overflow when computing pointer offsets.
  int64_t const kCopyPerToken = hidden_size / kElemPerCopy;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  int32_t const num_tokens = num_non_exiting_tiles[0] * tile_size;
  for (int32_t permuted_idx = blockIdx.x; permuted_idx < num_tokens; permuted_idx += gridDim.x) {
    int32_t const tile_idx = permuted_idx / tile_size;
    if (permuted_idx >= tile_idx_to_mn_limit[tile_idx]) {
      continue;
    }
    int32_t const expanded_idx = permuted_idx_to_expanded_idx[permuted_idx];
    int32_t const token_idx = expanded_idx / top_k;

    auto const* src_ptr = reinterpret_cast<ElemCopyType const*>(input) + token_idx * kCopyPerToken;
    auto* dst_ptr = reinterpret_cast<ElemCopyType*>(permuted_output) + permuted_idx * kCopyPerToken;
    for (int32_t i = threadIdx.x; i < kCopyPerToken; i += kThreadsPerBlock) {
      dst_ptr[i] = src_ptr[i];
    }

#ifdef ENABLE_FP4
    if constexpr (std::is_same_v<InputType, __nv_fp4_e2m1>) {
      // Block-16 input scales are row-major; grouped GEMM consumes 128x4 swizzled scales.
      // Callers that permute scales themselves pass no scale buffers.
      if (input_sf != nullptr && permuted_sf != nullptr) {
        int64_t constexpr kScaleTileRows = 128;
        int64_t constexpr kScaleTileCols = 4;
        int64_t constexpr kScaleRowGroupSize = 32;
        int64_t constexpr kScaleRowGroups = kScaleTileRows / kScaleRowGroupSize;
        int64_t const sf_cols = hidden_size / kSFVecSize;
        for (int64_t col = threadIdx.x; col < sf_cols; col += kThreadsPerBlock) {
          int64_t const dst =
              (permuted_idx / kScaleTileRows) * (kScaleTileRows * sf_cols) +
              (col / kScaleTileCols) * (kScaleTileRows * kScaleTileCols) +
              (permuted_idx % kScaleRowGroupSize) * (kScaleRowGroups * kScaleTileCols) +
              ((permuted_idx % kScaleTileRows) / kScaleRowGroupSize) * kScaleTileCols +
              col % kScaleTileCols;
          permuted_sf[dst] = input_sf[token_idx * sf_cols + col];
        }
      }
    }
#endif
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename InputType, typename SFType>
void moePermute(InputType const* input, InputType* permuted_output, SFType const* input_sf,
                SFType* permuted_sf, int32_t const* tile_idx_to_mn_limit,
                int32_t const* permuted_idx_to_expanded_idx, int32_t const* num_non_exiting_tiles,
                int32_t const max_num_permuted_tokens, int32_t const hidden_size,
                int32_t const top_k, int32_t const tile_size, bool enable_pdl,
                cudaStream_t stream) {
  int32_t constexpr kThreadsPerBlock = 256;
  int32_t constexpr kSFVecSize = 16;
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  TLLM_CHECK_WITH_INFO(hidden_size % kElemPerCopy == 0, "hidden_size must be divisible by %d.",
                       kElemPerCopy);

  auto kernel = &moePermuteKernel<InputType, SFType, kSFVecSize, kThreadsPerBlock>;
  static int32_t const smCount = tensorrt_llm::common::getMultiProcessorCount();
  int32_t const maxBlocksPerSM = getMaxActiveBlocksPerSM(kernel, kThreadsPerBlock, 0);
  int32_t const blocks = std::min(smCount * maxBlocksPerSM, max_num_permuted_tokens);
  int32_t const threads = kThreadsPerBlock;

  cudaLaunchConfig_t config;
  config.gridDim = blocks;
  config.blockDim = threads;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, kernel, input, permuted_output, input_sf, permuted_sf,
                     tile_idx_to_mn_limit, permuted_idx_to_expanded_idx, num_non_exiting_tiles,
                     hidden_size, top_k, tile_size);
}

#define INSTANTIATE_MOE_PERMUTE(InputType, SFType)                                           \
  template void moePermute<InputType, SFType>(                                               \
      InputType const* input, InputType* permuted_output, SFType const* input_sf,            \
      SFType* permuted_sf, int32_t const* tile_idx_to_mn_limit,                              \
      int32_t const* permuted_idx_to_expanded_idx, int32_t const* num_non_exiting_tiles,     \
      int32_t const max_num_permuted_tokens, int32_t const hidden_size, int32_t const top_k, \
      int32_t const tile_size, bool enable_pdl, cudaStream_t stream)

INSTANTIATE_MOE_PERMUTE(half, uint8_t);
#ifdef ENABLE_BF16
INSTANTIATE_MOE_PERMUTE(__nv_bfloat16, uint8_t);
#endif
#ifdef ENABLE_FP8
INSTANTIATE_MOE_PERMUTE(__nv_fp8_e4m3, uint8_t);
#endif
#ifdef ENABLE_FP4
INSTANTIATE_MOE_PERMUTE(__nv_fp4_e2m1, uint8_t);
#endif
#undef INSTANTIATE_MOE_PERMUTE

template <typename InputType, typename TopKScaleType, int32_t kThreadsPerBlock>
__global__ void moeUnpermuteKernel(InputType const* permuted_input, InputType* output,
                                   int32_t const* expanded_idx_to_permuted_idx,
                                   TopKScaleType const* topk_scales, int32_t const hidden_size,
                                   int32_t const top_k, bool const input_is_expanded) {
  using AccumType = float;
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  // Need int64_t to prevent overflow when computing pointer offsets.
  int64_t const kCopyPerToken = hidden_size / kElemPerCopy;
  InputType rmem[kElemPerCopy];
  AccumType rmemAccum[kElemPerCopy];

  int32_t const token_idx = blockIdx.x;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  auto* dst_ptr = reinterpret_cast<ElemCopyType*>(output) + token_idx * kCopyPerToken;
  for (int32_t i = threadIdx.x; i < kCopyPerToken; i += kThreadsPerBlock) {
#pragma unroll
    for (int32_t j = 0; j < kElemPerCopy; j++) {
      rmemAccum[j] = 0;
    }
    for (int32_t k = 0; k < top_k; k++) {
      int32_t const expanded_idx = token_idx * top_k + k;
      int32_t const permuted_idx = expanded_idx_to_permuted_idx[expanded_idx];
      if (permuted_idx < 0) {
        continue;
      }
      int32_t const input_idx = input_is_expanded ? expanded_idx : permuted_idx;
      auto const* src_ptr =
          reinterpret_cast<ElemCopyType const*>(permuted_input) + input_idx * kCopyPerToken;
      *reinterpret_cast<ElemCopyType*>(rmem) = src_ptr[i];
      TopKScaleType const scale = topk_scales[expanded_idx];

#pragma unroll
      for (int32_t j = 0; j < kElemPerCopy; j++) {
        rmemAccum[j] += static_cast<AccumType>(rmem[j]) * static_cast<AccumType>(scale);
      }
    }
#pragma unroll
    for (int32_t j = 0; j < kElemPerCopy; j++) {
      rmem[j] = static_cast<InputType>(rmemAccum[j]);
    }
    dst_ptr[i] = *reinterpret_cast<ElemCopyType*>(rmem);
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

#ifdef ENABLE_BF16
// Independent column tiles for deterministic expert reduction on SM90.
namespace small_expanded {

using Bf16 = __nv_bfloat16;

template <int N>
struct alignas(2 * N) Pack {
  Bf16 values[N];
};

template <int N>
__device__ __forceinline__ void write(Bf16* dst, int pack, float const (&acc)[N]) {
  Pack<N> output;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    output.values[j] = __float2bfloat16_rn(acc[j]);
  }
  reinterpret_cast<Pack<N>*>(dst)[pack] = output;
}

template <int N, int Threads, int Width = 2048>
__global__ void moeFixedEight(Bf16 const* __restrict__ x, Bf16* __restrict__ out,
                              int32_t const* __restrict__ ids, float const* __restrict__ weights) {
  static_assert(Width % (Threads * N) == 0);
  // Each row has gridDim.x full tiles. The host caps the stride at 8192 elements.
  int const packs = Width ? Width / N : int(gridDim.x) * Threads;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  int const token = blockIdx.y;
  int const col = threadIdx.x + blockIdx.x * Threads;
  int const base = token * 8;
  bool valid[8];
  Pack<N> input[8];
  float weight[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    valid[i] = ids[base + i] >= 0;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (valid[i]) {
      input[i] = reinterpret_cast<Pack<N> const*>(x)[(base + i) * packs + col];
      weight[i] = weights[base + i];
    }
  }
  float acc[N] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (valid[i]) {
#pragma unroll
      for (int j = 0; j < N; ++j) {
        acc[j] = __fmaf_rn(float(input[i].values[j]), weight[i], acc[j]);
      }
    }
  }
  write(out, token * packs + col, acc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace small_expanded
#endif

template <typename InputType, typename TopKScaleType>
void moeUnpermute(InputType const* permuted_input, InputType* output,
                  int32_t const* expanded_idx_to_permuted_idx, TopKScaleType const* topk_scales,
                  int32_t const num_tokens, int32_t const hidden_size, int32_t const top_k,
                  bool input_is_expanded, bool enable_pdl, cudaStream_t stream) {
  int32_t constexpr kThreadsPerBlock = 256;
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  TLLM_CHECK_WITH_INFO(hidden_size % kElemPerCopy == 0, "hidden_size must be divisible by %d.",
                       kElemPerCopy);

  int32_t const blocks = num_tokens;
  int32_t const threads = kThreadsPerBlock;

  auto kernel = &moeUnpermuteKernel<InputType, TopKScaleType, kThreadsPerBlock>;

  cudaLaunchConfig_t config;
  config.gridDim = blocks;
  config.blockDim = threads;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
#ifdef ENABLE_BF16
  if constexpr (std::is_same_v<InputType, __nv_bfloat16> && std::is_same_v<TopKScaleType, float>) {
    if (input_is_expanded &&
        (hidden_size == 2048 ||
         (hidden_size >= 3072 && hidden_size <= 8192 && hidden_size % 512 == 0)) &&
        top_k == 8 && num_tokens >= 1 && num_tokens <= 8 &&
        ((reinterpret_cast<uintptr_t>(permuted_input) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(expanded_idx_to_permuted_idx) |
          reinterpret_cast<uintptr_t>(topk_scales)) &
         15u) == 0 &&
        tensorrt_llm::common::getSMVersion() == 90) {
      bool const fixed = hidden_size == 2048;
      config.blockDim = dim3(128);
      config.gridDim = dim3(hidden_size / 512, num_tokens);
      auto fast = fixed ? &small_expanded::moeFixedEight<4, 128>
                        : &small_expanded::moeFixedEight<4, 128, 0>;
      auto result = cudaLaunchKernelEx(&config, fast, permuted_input, output,
                                       expanded_idx_to_permuted_idx, topk_scales);
      TLLM_CHECK_WITH_INFO(result == cudaSuccess, "Expanded reduction failed (%s)",
                           cudaGetErrorString(result));
      return;
    }
  }
#endif
  cudaLaunchKernelEx(&config, kernel, permuted_input, output, expanded_idx_to_permuted_idx,
                     topk_scales, hidden_size, top_k, input_is_expanded);
}

#define INSTANTIATE_MOE_UNPERMUTE(InputType, TopKScaleType)                          \
  template void moeUnpermute<InputType>(                                             \
      InputType const* permuted_input, InputType* output,                            \
      int32_t const* expanded_idx_to_permuted_idx, TopKScaleType const* topk_scales, \
      int32_t const num_tokens, int32_t const hidden_size, int32_t const top_k,      \
      bool input_is_expanded, bool enable_pdl, cudaStream_t stream)

INSTANTIATE_MOE_UNPERMUTE(half, float);
INSTANTIATE_MOE_UNPERMUTE(half, half);
#ifdef ENABLE_BF16
INSTANTIATE_MOE_UNPERMUTE(__nv_bfloat16, float);
INSTANTIATE_MOE_UNPERMUTE(__nv_bfloat16, __nv_bfloat16);
#endif
#undef INSTANTIATE_MOE_UNPERMUTE

template <typename InputType, int32_t kThreadsPerBlock>
__global__ void moeOutputMemsetKernel(InputType* input, int32_t const* tile_idx_to_mn_limit,
                                      int32_t const* expanded_idx_to_permuted_idx,
                                      int32_t const* permuted_idx_to_expanded_idx,
                                      int32_t const* num_non_exiting_tiles,
                                      int32_t const hidden_size, int32_t const top_k,
                                      int32_t const tile_size) {
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  int64_t const kCopyPerToken = hidden_size / kElemPerCopy;

  InputType rmem[kElemPerCopy];
#pragma unroll
  for (int32_t j = 0; j < kElemPerCopy; j++) {
    rmem[j] = 0;
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  int32_t const num_tokens = num_non_exiting_tiles[0] * tile_size;
  for (int32_t permuted_idx = blockIdx.x; permuted_idx < num_tokens; permuted_idx += gridDim.x) {
    int32_t const tile_idx = permuted_idx / tile_size;
    if (permuted_idx >= tile_idx_to_mn_limit[tile_idx]) {
      continue;
    }
    int32_t const expanded_idx = permuted_idx_to_expanded_idx[permuted_idx];
    int32_t const token_idx = expanded_idx / top_k;
    int32_t const topk_idx = expanded_idx % top_k;

    bool is_first_in_topk = true;
    for (int32_t k = 0; k < topk_idx; k++) {
      if (expanded_idx_to_permuted_idx[token_idx * top_k + k] >= 0) {
        is_first_in_topk = false;
        break;
      }
    }
    if (!is_first_in_topk) {
      continue;
    }

    auto* dst_ptr = reinterpret_cast<ElemCopyType*>(input) + token_idx * kCopyPerToken;
    for (int32_t i = threadIdx.x; i < kCopyPerToken; i += kThreadsPerBlock) {
      dst_ptr[i] = *reinterpret_cast<ElemCopyType*>(rmem);
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename InputType>
void moeOutputMemset(InputType* input, int32_t const* tile_idx_to_mn_limit,
                     int32_t const* expanded_idx_to_permuted_idx,
                     int32_t const* permuted_idx_to_expanded_idx,
                     int32_t const* num_non_exiting_tiles, int32_t const max_num_permuted_tokens,
                     int32_t const hidden_size, int32_t const top_k, int32_t const tile_size,
                     bool enable_pdl, cudaStream_t stream) {
  int32_t constexpr kThreadsPerBlock = 256;
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  TLLM_CHECK_WITH_INFO(hidden_size % kElemPerCopy == 0, "hidden_size must be divisible by %d.",
                       kElemPerCopy);

  auto kernel = &moeOutputMemsetKernel<InputType, kThreadsPerBlock>;
  static int32_t const smCount = tensorrt_llm::common::getMultiProcessorCount();
  int32_t const maxBlocksPerSM = getMaxActiveBlocksPerSM(kernel, kThreadsPerBlock, 0);
  int32_t const blocks = std::min(smCount * maxBlocksPerSM, max_num_permuted_tokens);
  int32_t const threads = kThreadsPerBlock;

  cudaLaunchConfig_t config;
  config.gridDim = blocks;
  config.blockDim = threads;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, kernel, input, tile_idx_to_mn_limit, expanded_idx_to_permuted_idx,
                     permuted_idx_to_expanded_idx, num_non_exiting_tiles, hidden_size, top_k,
                     tile_size);
}

#define INSTANTIATE_MOE_OUTPUT_MEMSET(InputType)                                                \
  template void moeOutputMemset<InputType>(                                                     \
      InputType * input, int32_t const* tile_idx_to_mn_limit,                                   \
      int32_t const* expanded_idx_to_permuted_idx, int32_t const* permuted_idx_to_expanded_idx, \
      int32_t const* num_non_exiting_tiles, int32_t const max_num_permuted_tokens,              \
      int32_t const hidden_size, int32_t const top_k, int32_t const tile_size, bool enable_pdl, \
      cudaStream_t stream)

INSTANTIATE_MOE_OUTPUT_MEMSET(half);
#ifdef ENABLE_BF16
INSTANTIATE_MOE_OUTPUT_MEMSET(__nv_bfloat16);
#endif
#undef INSTANTIATE_MOE_OUTPUT_MEMSET

// ============================== Activation Kernels ==============================

template <typename InputType, typename ActFn, int32_t kThreadsPerBlock>
__global__ void moeActivationKernel(InputType const* input, InputType* output,
                                    int32_t const* tile_idx_to_mn_limit,
                                    int32_t const* num_non_exiting_tiles, int32_t const interm_size,
                                    int32_t const tile_size) {
  using ComputeType = float;
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  // Need int64_t to prevent overflow when computing pointer offsets.
  int64_t const kCopyPerToken = interm_size / kElemPerCopy;
  InputType rmem[kElemPerCopy];
  InputType rmemGate[kElemPerCopy];
  ActFn act{};

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // Each thread takes (permuted_idx, copy) items of the flattened
  // [num_tokens, kCopyPerToken] space with a grid stride, so every thread has work
  // even when a row is narrower than the block, and consecutive threads read
  // consecutive 16-byte copies. The item index is stepped as a (row, copy) pair to
  // keep 64-bit divisions out of the loop.
  int32_t const num_tokens = num_non_exiting_tiles[0] * tile_size;
  int64_t const first = static_cast<int64_t>(blockIdx.x) * kThreadsPerBlock + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(gridDim.x) * kThreadsPerBlock;
  int32_t const row_step = static_cast<int32_t>(stride / kCopyPerToken);
  int32_t const copy_step = static_cast<int32_t>(stride % kCopyPerToken);
  int32_t permuted_idx = static_cast<int32_t>(first / kCopyPerToken);
  int32_t i = static_cast<int32_t>(first % kCopyPerToken);
  for (; permuted_idx < num_tokens; permuted_idx += row_step, i += copy_step) {
    if (i >= kCopyPerToken) {
      i -= kCopyPerToken;
      if (++permuted_idx >= num_tokens) {
        break;
      }
    }
    if (permuted_idx >= tile_idx_to_mn_limit[permuted_idx / tile_size]) {
      continue;
    }
    auto const* src_ptr = reinterpret_cast<ElemCopyType const*>(input) +
                          permuted_idx * kCopyPerToken * (ActFn::IS_GLU ? 2 : 1);
    auto* dst_ptr = reinterpret_cast<ElemCopyType*>(output) + permuted_idx * kCopyPerToken;
    *reinterpret_cast<ElemCopyType*>(rmem) = src_ptr[i];
    if constexpr (ActFn::IS_GLU) {
      *reinterpret_cast<ElemCopyType*>(rmemGate) = src_ptr[i + kCopyPerToken];
#pragma unroll
      for (int32_t j = 0; j < kElemPerCopy; j++) {
        rmem[j] = static_cast<InputType>(
            act(static_cast<ComputeType>(rmemGate[j]), static_cast<ComputeType>(rmem[j])));
      }
    } else {
#pragma unroll
      for (int32_t j = 0; j < kElemPerCopy; j++) {
        rmem[j] = static_cast<InputType>(act(static_cast<ComputeType>(rmem[j])));
      }
    }

    dst_ptr[i] = *reinterpret_cast<ElemCopyType*>(rmem);
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename InputType>
void moeActivation(InputType const* input, InputType* output, int32_t const* tile_idx_to_mn_limit,
                   int32_t const* num_non_exiting_tiles, MoeActivationType activation_type,
                   int32_t const max_num_permuted_tokens, int32_t const interm_size,
                   int32_t const tile_size, bool enable_pdl, cudaStream_t stream) {
  int32_t constexpr kThreadsPerBlock = 256;
  int32_t constexpr kElemPerCopy = elemPerCopy<InputType>();
  TLLM_CHECK_WITH_INFO(interm_size > 0 && interm_size % kElemPerCopy == 0,
                       "interm_size must be a positive multiple of %d.", kElemPerCopy);

  using namespace cutlass_kernels;

  auto get_act_kernel = [](MoeActivationType act_type) -> void (*)(InputType const*, InputType*,
                                                                   int32_t const*, int32_t const*,
                                                                   int32_t const, int32_t const) {
    switch (act_type) {
      case MoeActivationType::Identity:
        return &moeActivationKernel<InputType, IdentityAdaptor<cutlass::epilogue::thread::Identity>,
                                    kThreadsPerBlock>;
      case MoeActivationType::Gelu:
        return &moeActivationKernel<InputType, IdentityAdaptor<cutlass::epilogue::thread::GELU>,
                                    kThreadsPerBlock>;
      case MoeActivationType::Geglu:
        return &moeActivationKernel<InputType, GLUAdaptor<cutlass::epilogue::thread::GELU>,
                                    kThreadsPerBlock>;
      case MoeActivationType::Relu:
        return &moeActivationKernel<InputType, IdentityAdaptor<cutlass::epilogue::thread::ReLu>,
                                    kThreadsPerBlock>;
      case MoeActivationType::Silu:
        return &moeActivationKernel<InputType, IdentityAdaptor<cutlass::epilogue::thread::SiLu>,
                                    kThreadsPerBlock>;
      case MoeActivationType::Swiglu:
        return &moeActivationKernel<InputType, GLUAdaptor<cutlass::epilogue::thread::SiLu>,
                                    kThreadsPerBlock>;
      default:
        TLLM_CHECK_WITH_INFO(false, "Unsupported activation type: %d", static_cast<int>(act_type));
        return nullptr;
    }
  };

  auto kernel = get_act_kernel(activation_type);

  static int32_t const smCount = tensorrt_llm::common::getMultiProcessorCount();
  int32_t const maxBlocksPerSM = getMaxActiveBlocksPerSM(kernel, kThreadsPerBlock, 0);
  // One thread per 16-byte input copy of the worst-case rows, capped at one full wave.
  int64_t const maxItems =
      static_cast<int64_t>(max_num_permuted_tokens) * (interm_size / kElemPerCopy);
  int32_t const blocks = static_cast<int32_t>(std::max<int64_t>(
      1, std::min<int64_t>(static_cast<int64_t>(smCount) * maxBlocksPerSM,
                           (maxItems + kThreadsPerBlock - 1) / kThreadsPerBlock)));
  int32_t const threads = kThreadsPerBlock;

  cudaLaunchConfig_t config;
  config.gridDim = blocks;
  config.blockDim = threads;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, kernel, input, output, tile_idx_to_mn_limit, num_non_exiting_tiles,
                     interm_size, tile_size);
}

#define INSTANTIATE_MOE_ACTIVATION(InputType)                                                    \
  template void moeActivation<InputType>(                                                        \
      InputType const* input, InputType* output, int32_t const* tile_idx_to_mn_limit,            \
      int32_t const* num_non_exiting_tiles, MoeActivationType activation_type,                   \
      int32_t const max_num_permuted_tokens, int32_t const interm_size, int32_t const tile_size, \
      bool enable_pdl, cudaStream_t stream)

INSTANTIATE_MOE_ACTIVATION(half);
#ifdef ENABLE_BF16
INSTANTIATE_MOE_ACTIVATION(__nv_bfloat16);
#endif
#undef INSTANTIATE_MOE_ACTIVATION

// Note: moeActivationQuantize (fused activation + FP4 quantization) will be added later
// when NVFP4 output support is needed.

}  // namespace kernels::cute_dsl

TRTLLM_NAMESPACE_END
