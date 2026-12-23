/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.  All rights reserved.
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

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <type_traits>

#include "tensorrt_llm/common/memoryUtils.h"
#include "tensorrt_llm/common/workspace.h"

// Ignore CUTLASS warnings about type punning
#ifdef __GNUC__  // Check if the compiler is GCC or Clang
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#endif
#include "cute/tensor.hpp"
#include "cutlass/arch/memory.h"
#include "cutlass/conv/convolution.h"
// Order matters here, packed_stride.hpp is missing cute and convolution includes
#include "cutlass/array.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass_extensions/epilogue/thread/fused_activations.h"

#ifdef __GNUC__  // Check if the compiler is GCC or Clang
#pragma GCC diagnostic pop
#endif

#include "flashinfer/trtllm/common/config.h"
#include "moe_kernels.h"
#include "moe_util_kernels.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/dataType.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/deep_gemm/scheduler.cuh"
#include "tensorrt_llm/kernels/cutlass_kernels/cutlass_type_conversion.h"
#include "tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers/moe_gemm_tma_ws_mixed_input_prebuild.h"
#include "tensorrt_llm/kernels/preQuantScaleKernel.h"
#include "tensorrt_llm/kernels/quantization.cuh"

#ifndef CUDART_VERSION
#error CUDART_VERSION Undefined!
#elif (CUDART_VERSION >= 11050)
#include <curand_kernel.h>
#include <curand_philox4x32_x.h>

#include <cub/cub.cuh>
#else
#include "3rdparty/cub/cub.cuh"
#endif

using namespace tensorrt_llm::kernels;
using namespace tensorrt_llm::common;

TRTLLM_NAMESPACE_BEGIN

namespace kernels::cutlass_kernels {

constexpr int WARP_SIZE = 32;
constexpr int CVT_ELTS_PER_THREAD = 8;

__device__ __forceinline__ float computeSafeFP8QuantScale(float row_amax) {
  if (!(row_amax > 0.0f)) {
    return 1.0f;
  }

  constexpr float FP8_E4M3_MAX = 448.0f;
  constexpr float MIN_AMAX_FOR_FINITE_SCALE = FP8_E4M3_MAX / FLT_MAX;
  // A tiny nonzero amax can make FP8_E4M3_MAX / row_amax overflow to infinity.
  return FP8_E4M3_MAX / fmaxf(row_amax, MIN_AMAX_FOR_FINITE_SCALE);
}

struct FloatMaxOp {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template <class T>
struct AbsMaxOp {
  using Accum = float;

  __device__ static Accum zero() { return 0.0f; }

  __device__ static Accum abs(T value) { return fabsf(static_cast<float>(value)); }

  __device__ static Accum update(Accum current, T value) { return fmaxf(current, abs(value)); }

  __device__ static float to_float(Accum value) { return value; }
};

template <>
struct AbsMaxOp<half> {
  using Accum = half;

  __device__ static Accum zero() { return __float2half(0.0f); }

  __device__ static Accum abs(half value) { return __habs(value); }

  __device__ static Accum update(Accum current, half value) { return __hmax(current, abs(value)); }

  __device__ static float to_float(Accum value) { return __half2float(value); }
};

template <>
struct AbsMaxOp<__nv_bfloat16> {
  using Accum = __nv_bfloat16;

  __device__ static Accum zero() { return __float2bfloat16(0.0f); }

  __device__ static Accum abs(__nv_bfloat16 value) { return __habs(value); }

  __device__ static Accum update(Accum current, __nv_bfloat16 value) {
    return __hmax(current, abs(value));
  }

  __device__ static float to_float(Accum value) { return __bfloat162float(value); }
};

// Named template helpers instead of nested generic lambdas (the Windows port): the MSVC host
// compiler fails on the original form; behaviour is identical.
template <int E4M3_MAX, NVFP44Over6ErrMode ERR_MODE, bool ERR_USE_FAST_MATH, typename Fn>
decltype(auto) dispatchNVFP44Over6DisableFastMath(bool disableFP4QuantFastMath, Fn& fn) {
  if (disableFP4QuantFastMath) {
    return fn(std::true_type{}, NVFP44Over6Config<E4M3_MAX, ERR_MODE, ERR_USE_FAST_MATH>{});
  }
  return fn(std::false_type{}, NVFP44Over6Config<E4M3_MAX, ERR_MODE, ERR_USE_FAST_MATH>{});
}

template <int E4M3_MAX, NVFP44Over6ErrMode ERR_MODE, typename Fn>
decltype(auto) dispatchNVFP44Over6ErrFastMath(bool errUseFastMath, bool disableFP4QuantFastMath,
                                              Fn& fn) {
  if (errUseFastMath) {
    return dispatchNVFP44Over6DisableFastMath<E4M3_MAX, ERR_MODE, true>(disableFP4QuantFastMath,
                                                                        fn);
  }
  return dispatchNVFP44Over6DisableFastMath<E4M3_MAX, ERR_MODE, false>(disableFP4QuantFastMath, fn);
}

template <int E4M3_MAX, typename Fn>
decltype(auto) dispatchNVFP44Over6ErrMode(NVFP44Over6ErrMode errMode, bool errUseFastMath,
                                          bool disableFP4QuantFastMath, Fn& fn) {
  switch (errMode) {
    case NVFP44Over6ErrMode::MAE:
      return dispatchNVFP44Over6ErrFastMath<E4M3_MAX, NVFP44Over6ErrMode::MAE>(
          errUseFastMath, disableFP4QuantFastMath, fn);
    case NVFP44Over6ErrMode::MSE:
      return dispatchNVFP44Over6ErrFastMath<E4M3_MAX, NVFP44Over6ErrMode::MSE>(
          errUseFastMath, disableFP4QuantFastMath, fn);
    default:
      TLLM_CHECK_WITH_INFO(false, "Unsupported NVFP4 4over6 error mode.");
      return dispatchNVFP44Over6ErrFastMath<E4M3_MAX, NVFP44Over6ErrMode::MAE>(
          errUseFastMath, disableFP4QuantFastMath, fn);
  }
}

// Selects the compile-time NVFP4 quantizer variant from the recipe code
// (resolveNVFP4Recipe(); the default code reads FLASHINFER_NVFP4_4OVER6*).
// FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH stays a separate environment knob.
template <typename Fn>
decltype(auto) dispatchNVFP44Over6Config(int64_t nvfp4_4over6_code, Fn&& fn) {
  auto const recipe = tensorrt_llm::kernels::resolveNVFP4Recipe(nvfp4_4over6_code);
  bool const disableFP4QuantFastMath = tensorrt_llm::common::getEnvDisableFP4QuantFastMath();

  if (recipe.use4Over6) {
    NVFP44Over6ErrMode const errMode = recipe.errMode;
    bool const errUseFastMath = recipe.errUseFastMath;
    int const e4m3Max = recipe.e4m3Max;
    if (e4m3Max == 256) {
      return dispatchNVFP44Over6ErrMode<256>(errMode, errUseFastMath, disableFP4QuantFastMath, fn);
    }
    TLLM_CHECK_WITH_INFO(e4m3Max == 448, "Unsupported NVFP4 4over6 E4M3 max.");
    return dispatchNVFP44Over6ErrMode<448>(errMode, errUseFastMath, disableFP4QuantFastMath, fn);
  }

  if (disableFP4QuantFastMath) {
    return fn(std::true_type{}, std::false_type{});
  }
  return fn(std::false_type{}, std::false_type{});
}

/**
 * Takes the input maps and prepares the expanded maps for min latency
 * @param num_active_experts_per_node: Number of active experts on current node
 * @param experts_to_token_scores: The score of each token for each activated expert. 0 if the
 * expert is not chosen by the token. Only the first num_active_experts_per_ rows are valid
 * @param active_expert_global_ids: The global expert id for each activated expert
 * Only the first num_active_experts_per_ values are valid
 * @param expert_first_token_offset: Store the first token offset for each expert
 */
template <typename T, int BLOCK_SIZE>
__device__ __forceinline__ void initTensor(T* value, int const tid, int const total_num,
                                           T const init_value) {
  for (int i = tid; i < total_num; i += BLOCK_SIZE) {
    value[i] = init_value;
  }
}

template <typename T, int BLOCK_SIZE>
__device__ __forceinline__ void setLocalExperts(int* s_local_experts,
                                                T const* token_selected_experts,
                                                int const total_num_experts, int const tid,
                                                int const start_expert, int const end_expert) {
  for (int i = tid; i < total_num_experts; i += BLOCK_SIZE) {
    int const expert = token_selected_experts[i];

    // If expert is in the current node, subtract start_expert to shift the range to [0,
    // num_experts_per_node)
    bool is_valid_expert = expert >= start_expert && expert < end_expert;
    if (is_valid_expert) {
      int local_expert_id = expert - start_expert;
      if (s_local_experts[local_expert_id] == 0) {
        s_local_experts[local_expert_id] =
            1;  // @TODO: Make sure that we allow duplicated write here
      }
    }
  }
  __syncthreads();
}

template <typename T, int BLOCK_SIZE>
__device__ __forceinline__ void prefixSum(T* out, T* in, int const num, int const tid) {
  typedef cub::BlockScan<T, BLOCK_SIZE> BlockScan;
  __shared__ typename BlockScan::TempStorage tempStorage;

  T threadData = 0;
  if (tid < num) {
    threadData = in[tid];
  }

  BlockScan(tempStorage).InclusiveSum(threadData, threadData);
  __syncthreads();

  if (tid < num) {
    out[tid] = threadData;
  }
  __syncthreads();
}

__device__ __forceinline__ void setActiveNum(int& num_active, int& num_active_offset_start,
                                             int& num_active_offset_end, int const cluster_size,
                                             int const cluster_rank) {
  int num_remainder = num_active % cluster_size;
  int num_active_per_node =
      max(0, num_active - 1) / cluster_size;  // num_active_per_node shouldn't be neg
  if (cluster_rank < num_remainder) {
    num_active = num_active_per_node + 1;
    num_active_offset_start = cluster_rank * num_active;
  } else {
    num_active = num_active_per_node;
    num_active_offset_start = cluster_rank * num_active_per_node + num_remainder;
  }
  num_active_offset_end = num_active_offset_start + num_active;
}

template <int BLOCK_SIZE>
__global__ void buildMinLatencyActiveExpertMapsKernel(
    int* num_active_experts_per_node, float* experts_to_token_scores, int* active_expert_global_ids,
    int64_t* expert_first_token_offset, int const* token_selected_experts,
    float const* token_final_scales, int64_t const num_tokens, int const num_experts_per_token,
    int const start_expert, int const end_expert, int const num_experts_per_node,
    bool const smart_routing, int const cluster_rank, int const cluster_size,
    int const num_experts_smem) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  // Use one block to process the min latency case
  int tid = threadIdx.x;
  // 0. init the global memory experts_to_token_scores [num_experts_per_node, num_token]
  int const total_local_scales = num_experts_per_node * num_tokens;
  initTensor<float, BLOCK_SIZE>(experts_to_token_scores, tid, total_local_scales, 0.0f);
  initTensor<int, BLOCK_SIZE>(active_expert_global_ids, tid, num_experts_per_node, -1);

  __threadfence();  //@Todo: check do I need this fence for previous zero setting

  // 1. mask for the active expert: 1 stands for active
  extern __shared__ int s_local_experts[];
  int* s_store_experts = s_local_experts + num_experts_smem;
  initTensor<int, BLOCK_SIZE>(s_local_experts, tid, num_experts_smem, 0);
  __syncthreads();

  // 2. set the shared array s_local_experts[]
  int const total_num_experts = num_tokens * num_experts_per_token;
  setLocalExperts<int, BLOCK_SIZE>(s_local_experts, token_selected_experts, total_num_experts, tid,
                                   start_expert, end_expert);

  // 3. perform prefix sum to acquire the store position and total active experts
  //@TODO: Use cub first, might need to change it to self-defined api
  prefixSum<int, BLOCK_SIZE>(s_store_experts, s_local_experts, num_experts_smem, tid);

  // 4. store the num of active experts
  int num_active = s_store_experts[num_experts_smem - 1];
  int num_active_offset_start = 0;
  int num_active_offset_end = 0;

  if (smart_routing) {
    setActiveNum(num_active, num_active_offset_start, num_active_offset_end, cluster_size,
                 cluster_rank);
  }

  if (tid == 0) {
    *num_active_experts_per_node = num_active;
  }

  // 5. store the global expert id for each expert
  if (smart_routing) {
    for (int i = tid; i < num_experts_smem; i += BLOCK_SIZE) {
      if (s_local_experts[i]) {
        int offset = s_store_experts[i] - 1;
        if (offset >= num_active_offset_start && offset < num_active_offset_end) {
          active_expert_global_ids[offset - num_active_offset_start] = i;
        } else {
          s_local_experts[i] = 0;
        }
      }
    }
    __syncthreads();  // Need sync to update the s_local_experts
  } else {
    for (int i = tid; i < num_experts_smem; i += BLOCK_SIZE) {
      if (s_local_experts[i]) {
        int offset = s_store_experts[i] - 1;
        active_expert_global_ids[offset] = i + start_expert;
      }
    }
  }

  // 6. store the scale values
  __threadfence();  //@Todo: check do I need this fence for previous zero setting
  for (int i = tid; i < total_num_experts; i += BLOCK_SIZE) {
    int const expert = token_selected_experts[i];

    // If expert is not in the current node, set it to num_experts_per_node
    // If expert is in the current node, subtract start_expert to shift the range to [0,
    // num_experts_per_node)
    bool is_valid_expert =
        smart_routing ? s_local_experts[expert] : (expert >= start_expert && expert < end_expert);

    if (is_valid_expert) {
      int token = i / num_experts_per_token;
      float const scale = token_final_scales[i];
      int offset = s_store_experts[expert - start_expert] - 1 - num_active_offset_start;
      experts_to_token_scores[offset * num_tokens + token] = scale;
    }
  }
  // 7. set default value for redundant memory
  for (int i_exp = num_active + tid; i_exp < num_experts_per_node; i_exp += BLOCK_SIZE) {
    active_expert_global_ids[i_exp] = -1;
  }
  // 8. set expert_first_token_offset
  for (int i_exp = tid; i_exp < num_experts_per_node + 1; i_exp += BLOCK_SIZE) {
    if (i_exp < num_active) {
      expert_first_token_offset[i_exp] = i_exp * num_tokens;
    } else {
      expert_first_token_offset[i_exp] = num_active * num_tokens;
    }
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

void buildMinLatencyActiveExpertMaps(
    int* num_active_experts_per_node, float* experts_to_token_scores, int* active_expert_global_ids,
    int64_t* expert_first_token_offset, int const* token_selected_experts,
    float const* token_final_scales, int64_t const num_tokens, int const experts_per_token,
    int const start_expert, int const end_expert, int const num_experts_per_node,
    int const cluster_rank, int const cluster_size, int const num_experts_smem, bool enable_pdl,
    cudaStream_t const stream) {
  TLLM_CHECK_WITH_INFO(num_experts_per_node == (end_expert - start_expert),
                       "num_experts_per_node must be equal to end_expert - start_expert");

  TLLM_CHECK_WITH_INFO(num_experts_per_node <= 256,
                       "don't support num_experts_per_node > 256 cases");

  int const threads = 256;
  int const blocks = 1;
  bool const smart_routing = cluster_size > 1;

  cudaLaunchConfig_t config;
  config.gridDim = blocks;
  config.blockDim = threads;
  config.dynamicSmemBytes = num_experts_smem * sizeof(int) * 2;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, buildMinLatencyActiveExpertMapsKernel<threads>,
                     num_active_experts_per_node, experts_to_token_scores, active_expert_global_ids,
                     expert_first_token_offset, token_selected_experts, token_final_scales,
                     num_tokens, experts_per_token, start_expert, end_expert, num_experts_per_node,
                     smart_routing, cluster_rank, cluster_size, num_experts_smem);
}

template <int BLOCK_SIZE, int EXPERTS_PER_TOKEN, int LOG2_NUM_EXPERTS>
__global__ void fusedBuildExpertMapsSortFirstTokenKernel(
    int const* const token_selected_experts, int* const permuted_row_to_unpermuted_row,
    int* const unpermuted_row_to_permuted_row, int64_t* const expert_first_token_offset,
    int64_t const num_tokens, int const* num_active_tokens_ptr, int const experts_per_token,
    int const start_expert, int const end_expert, int const num_experts_per_node) {
  // Only using block wise collective so we can only have one block
  assert(gridDim.x == 1);

  assert(start_expert <= end_expert);
  assert(num_experts_per_node == (end_expert - start_expert));
  assert(num_experts_per_node <= (1 << LOG2_NUM_EXPERTS));

  int const token = blockIdx.x * BLOCK_SIZE + threadIdx.x;

  // This is the masked expert id for this token
  int local_token_selected_experts[EXPERTS_PER_TOKEN];
  // This is the final permuted rank of this token (ranked by selected expert)
  int local_token_permuted_indices[EXPERTS_PER_TOKEN];

  // Wait PDL before reading token_selected_experts
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // Tokens at or beyond the device count carry no routing; their ids may be stale. The count is
  // written by an earlier kernel, so it is read after the PDL wait like every other input.
  int64_t const num_live_tokens =
      num_active_tokens_ptr == nullptr
          ? num_tokens
          : max(static_cast<int64_t>(0),
                min(num_tokens, static_cast<int64_t>(*num_active_tokens_ptr)));
  bool is_valid_token = token < num_live_tokens;

// build expert map
// we need to populate expert ids for all threads, even if there are
// fewer tokens
#pragma unroll
  for (int i = 0; i < EXPERTS_PER_TOKEN; i++) {
    int const expert = is_valid_token ? token_selected_experts[token * EXPERTS_PER_TOKEN + i]
                                      : num_experts_per_node;

    // If the token is not valid, set the expert id to num_experts_per_node + 1
    // If expert is not in the current node, set it to num_experts_per_node
    // If expert is in the current node, subtract start_expert to shift the range to [0,
    // num_experts_per_node)
    bool is_valid_expert = expert >= start_expert && expert < end_expert;
    local_token_selected_experts[i] = !is_valid_token   ? num_experts_per_node + 1
                                      : is_valid_expert ? (expert - start_expert)
                                                        : num_experts_per_node;
  }

  // TODO: decompose cub's sort to expose the bucket starts, and just return
  // that to elide the binary search

  // sort the expert map
  using BlockRadixRank = cub::BlockRadixRank<BLOCK_SIZE, LOG2_NUM_EXPERTS, false>;
  extern __shared__ unsigned char temp_storage[];
  auto& sort_temp = *reinterpret_cast<typename BlockRadixRank::TempStorage*>(temp_storage);

  // Sanity check that the number of bins do correspond to the number of experts
  static_assert(BlockRadixRank::BINS_TRACKED_PER_THREAD * BLOCK_SIZE >= (1 << LOG2_NUM_EXPERTS));
  assert(BlockRadixRank::BINS_TRACKED_PER_THREAD * BLOCK_SIZE >= num_experts_per_node);

  int local_expert_first_token_offset[BlockRadixRank::BINS_TRACKED_PER_THREAD];

  cub::BFEDigitExtractor<int> extractor(0, LOG2_NUM_EXPERTS);
  BlockRadixRank(sort_temp).RankKeys(local_token_selected_experts, local_token_permuted_indices,
                                     extractor, local_expert_first_token_offset);

// We are done with compute, launch the dependent kernels while the stores are in flight
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  // write to shared memory and global memory
  if (is_valid_token) {
#pragma unroll
    for (int i = 0; i < EXPERTS_PER_TOKEN; i++) {
      int const unpermuted_row = i * num_tokens + token;
      int const permuted_row = local_token_permuted_indices[i];
      permuted_row_to_unpermuted_row[permuted_row] = unpermuted_row;
      unpermuted_row_to_permuted_row[unpermuted_row] = permuted_row;
    }
  }

#pragma unroll
  for (int expert_id = 0; expert_id < BlockRadixRank::BINS_TRACKED_PER_THREAD; expert_id++) {
    int out_expert_id = expert_id + token * BlockRadixRank::BINS_TRACKED_PER_THREAD;
    if (out_expert_id < num_experts_per_node + 1) {
      expert_first_token_offset[out_expert_id] = local_expert_first_token_offset[expert_id];
    }
  }
}

template <int BLOCK_SIZE, int EXPERTS_PER_TOKEN, int LOG2_NUM_EXPERTS>
bool fusedBuildExpertMapsSortFirstTokenDispatch(
    int const* token_selected_experts, int* permuted_row_to_unpermuted_row,
    int* unpermuted_row_to_permuted_row, int64_t* expert_first_token_offset,
    int64_t const num_tokens, int const* num_active_tokens_ptr, int const num_experts_per_node,
    int const experts_per_token, int const start_expert, int const end_expert, bool enable_pdl,
    cudaStream_t stream) {
  TLLM_CHECK_WITH_INFO(num_experts_per_node == (end_expert - start_expert),
                       "num_experts_per_node must be equal to end_expert - start_expert");
  int const threads = BLOCK_SIZE;
  int const blocks = (num_tokens + threads - 1) / threads;
  TLLM_CHECK_WITH_INFO(blocks == 1, "Current implementation requires single block");

  using BlockRadixRank = cub::BlockRadixRank<BLOCK_SIZE, LOG2_NUM_EXPERTS, false>;
  size_t shared_size = sizeof(typename BlockRadixRank::TempStorage);

  cudaLaunchConfig_t config;
  config.gridDim = blocks;
  config.blockDim = threads;
  config.dynamicSmemBytes = shared_size;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;

  auto kernel =
      &fusedBuildExpertMapsSortFirstTokenKernel<BLOCK_SIZE, EXPERTS_PER_TOKEN, LOG2_NUM_EXPERTS>;

  int device = 0;
  int max_smem_per_block = 0;
  check_cuda_error(cudaGetDevice(&device));
  check_cuda_error(
      cudaDeviceGetAttribute(&max_smem_per_block, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  if (shared_size >= static_cast<size_t>(max_smem_per_block)) {
    // This should mean that
    // cudaFuncSetAttribute(cutlass::Kernel<GemmKernel>,
    // cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size) wouldn't work.
    return false;
  }

  check_cuda_error(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_size));
  check_cuda_error(cudaLaunchKernelEx(
      &config, kernel, token_selected_experts, permuted_row_to_unpermuted_row,
      unpermuted_row_to_permuted_row, expert_first_token_offset, num_tokens, num_active_tokens_ptr,
      experts_per_token, start_expert, end_expert, num_experts_per_node));

  return true;
}

template <int EXPERTS_PER_TOKEN, int LOG2_NUM_EXPERTS>
bool fusedBuildExpertMapsSortFirstTokenBlockSize(
    int const* token_selected_experts, int* permuted_row_to_unpermuted_row,
    int* unpermuted_row_to_permuted_row, int64_t* expert_first_token_offset,
    int64_t const num_tokens, int const* num_active_tokens_ptr, int const num_experts_per_node,
    int const experts_per_token, int const start_expert, int const end_expert, bool enable_pdl,
    cudaStream_t stream) {
  int const block_size = num_tokens;
  if (num_tokens > 256) {
    TLLM_LOG_TRACE(
        "Number of tokens %d is greater than 256, which is not supported for fused moe prologues",
        num_tokens);
    return false;
  }

  auto func = &fusedBuildExpertMapsSortFirstTokenDispatch<32, EXPERTS_PER_TOKEN, LOG2_NUM_EXPERTS>;
  if (block_size > 32 && block_size <= 64) {
    func = &fusedBuildExpertMapsSortFirstTokenDispatch<64, EXPERTS_PER_TOKEN, LOG2_NUM_EXPERTS>;
  } else if (block_size > 64 && block_size <= 128) {
    func = &fusedBuildExpertMapsSortFirstTokenDispatch<128, EXPERTS_PER_TOKEN, LOG2_NUM_EXPERTS>;
  } else if (block_size > 128 && block_size <= 256) {
    func = &fusedBuildExpertMapsSortFirstTokenDispatch<256, EXPERTS_PER_TOKEN, LOG2_NUM_EXPERTS>;
  }

  return func(token_selected_experts, permuted_row_to_unpermuted_row,
              unpermuted_row_to_permuted_row, expert_first_token_offset, num_tokens,
              num_active_tokens_ptr, num_experts_per_node, experts_per_token, start_expert,
              end_expert, enable_pdl, stream);
}

template <int LOG2_NUM_EXPERTS>
bool fusedBuildExpertMapsSortFirstTokenBlockSize(
    int const* token_selected_experts, int* permuted_row_to_unpermuted_row,
    int* unpermuted_row_to_permuted_row, int64_t* expert_first_token_offset,
    int64_t const num_tokens, int const* num_active_tokens_ptr, int const num_experts_per_node,
    int const experts_per_token, int const start_expert, int const end_expert, bool enable_pdl,
    cudaStream_t stream) {
  auto func = &fusedBuildExpertMapsSortFirstTokenBlockSize<1, LOG2_NUM_EXPERTS>;
  switch (experts_per_token) {
    case 1: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<1, LOG2_NUM_EXPERTS>;
      break;
    }
    case 2: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<2, LOG2_NUM_EXPERTS>;
      break;
    }
    case 4: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<4, LOG2_NUM_EXPERTS>;
      break;
    }
    case 6: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<6, LOG2_NUM_EXPERTS>;
      break;
    }
    case 8: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<8, LOG2_NUM_EXPERTS>;
      break;
    }
    case 9: {
      func = &fusedBuildExpertMapsSortFirstTokenBlockSize<9, LOG2_NUM_EXPERTS>;
      break;
    }
    default: {
      TLLM_LOG_TRACE("Top-K value %d does not have supported fused moe prologues",
                     experts_per_token);
      return false;
    }
  }
  return func(token_selected_experts, permuted_row_to_unpermuted_row,
              unpermuted_row_to_permuted_row, expert_first_token_offset, num_tokens,
              num_active_tokens_ptr, num_experts_per_node, experts_per_token, start_expert,
              end_expert, enable_pdl, stream);
}

bool fusedBuildExpertMapsSortFirstToken(int const* token_selected_experts,
                                        int* permuted_row_to_unpermuted_row,
                                        int* unpermuted_row_to_permuted_row,
                                        int64_t* expert_first_token_offset,
                                        int64_t const num_tokens, int const* num_active_tokens_ptr,
                                        int const num_experts_per_node, int const experts_per_token,
                                        int const start_expert, int const end_expert,
                                        bool enable_pdl, cudaStream_t stream) {
  // We need enough bits to represent [0, num_experts_per_node+1] (inclusive) i.e.
  // num_experts_per_node + 2 values This is floor(log2(num_experts_per_node+1)) + 1
  int expert_log = static_cast<int>(log2(num_experts_per_node + 1)) + 1;
  if (expert_log <= 9) {
    auto funcs = std::array{&fusedBuildExpertMapsSortFirstTokenBlockSize<1>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<2>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<3>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<4>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<5>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<6>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<7>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<8>,
                            &fusedBuildExpertMapsSortFirstTokenBlockSize<9>};

    return funcs[expert_log - 1](token_selected_experts, permuted_row_to_unpermuted_row,
                                 unpermuted_row_to_permuted_row, expert_first_token_offset,
                                 num_tokens, num_active_tokens_ptr, num_experts_per_node,
                                 experts_per_token, start_expert, end_expert, enable_pdl, stream);
  }
  TLLM_LOG_TRACE("Experts per node %d does not have supported fused moe prologues",
                 num_experts_per_node);
  return false;
}

int64_t computeNumTokensPerBlock(int64_t const num_tokens, int64_t const num_experts_per_node) {
  for (int64_t num_tokens_per_block = 32; num_tokens_per_block <= 1024; num_tokens_per_block *= 2) {
    int64_t const num_blocks_per_seq =
        tensorrt_llm::common::ceilDiv(num_tokens, num_tokens_per_block);
    if (num_blocks_per_seq * num_experts_per_node <= num_tokens_per_block) {
      return num_tokens_per_block;
    }
  }
  return 1024;
}

template <int kNumTokensPerBlock>
__global__ void blockExpertPrefixSumKernel(
    int const* token_selected_experts, int* blocked_expert_counts,
    int* blocked_row_to_unpermuted_row, int64_t const num_tokens, int const* num_active_tokens_ptr,
    int64_t const num_experts_per_token, int const start_expert_id) {
  using BlockScan = cub::BlockScan<int, kNumTokensPerBlock>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  // target_expert_id and expert_id are offset by start_expert_id
  int const target_expert_id = blockIdx.x;
  int const block_id = blockIdx.y;
  int const num_blocks_per_seq = gridDim.y;
  int const token_id = block_id * kNumTokensPerBlock + threadIdx.x;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // Tokens at or beyond the device count carry no routing; their ids may be stale. The count is
  // written by an earlier kernel, so it is read after the PDL wait like every other input.
  int64_t const num_live_tokens =
      num_active_tokens_ptr == nullptr
          ? num_tokens
          : max(static_cast<int64_t>(0),
                min(num_tokens, static_cast<int64_t>(*num_active_tokens_ptr)));
  int expanded_token_id = -1;
  if (token_id < num_live_tokens) {
    for (int i = 0; i < num_experts_per_token; i++) {
      // TODO(enweiz): Fix uncoalesced access with shared memory.
      int const expert_id =
          token_selected_experts[token_id * num_experts_per_token + i] - start_expert_id;
      if (expert_id == target_expert_id) {
        expanded_token_id = i * num_tokens + token_id;
        break;
      }
    }
  }

  int const has_matched = expanded_token_id >= 0 ? 1 : 0;
  int index;
  BlockScan(temp_storage).ExclusiveSum(has_matched, index);

  if (has_matched) {
    blocked_row_to_unpermuted_row[target_expert_id * num_tokens + block_id * kNumTokensPerBlock +
                                  index] = expanded_token_id;
  }
  if (threadIdx.x == kNumTokensPerBlock - 1) {
    blocked_expert_counts[target_expert_id * num_blocks_per_seq + block_id] = index + has_matched;
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

void blockExpertPrefixSum(int const* token_selected_experts, int* blocked_expert_counts,
                          int* blocked_row_to_unpermuted_row, int64_t const num_tokens,
                          int const* num_active_tokens_ptr, int64_t const num_experts_per_node,
                          int64_t const num_experts_per_token, int64_t const num_tokens_per_block,
                          int64_t const num_blocks_per_seq, int const start_expert_id,
                          bool enable_pdl, cudaStream_t stream) {
  dim3 const blocks(num_experts_per_node, num_blocks_per_seq);
  dim3 const threads(num_tokens_per_block);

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

  auto func = blockExpertPrefixSumKernel<1024>;
  if (num_tokens_per_block <= 32) {
    func = blockExpertPrefixSumKernel<32>;
  } else if (num_tokens_per_block <= 64) {
    func = blockExpertPrefixSumKernel<64>;
  } else if (num_tokens_per_block <= 128) {
    func = blockExpertPrefixSumKernel<128>;
  } else if (num_tokens_per_block <= 256) {
    func = blockExpertPrefixSumKernel<256>;
  } else if (num_tokens_per_block <= 512) {
    func = blockExpertPrefixSumKernel<512>;
  }
  cudaLaunchKernelEx(&config, func, token_selected_experts, blocked_expert_counts,
                     blocked_row_to_unpermuted_row, num_tokens, num_active_tokens_ptr,
                     num_experts_per_token, start_expert_id);
}

template <int kNumThreadsPerBlock>
__global__ void globalExpertPrefixSumLargeKernel(int const* blocked_expert_counts,
                                                 int* blocked_expert_counts_cumsum,
                                                 int64_t* expert_first_token_offset,
                                                 int64_t const num_experts_per_node,
                                                 int64_t const num_blocks_per_seq,
                                                 int64_t const num_elem_per_thread) {
  using BlockScan = cub::BlockScan<int, kNumThreadsPerBlock>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  int offset = threadIdx.x * num_elem_per_thread;
  int cnt = 0;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // Note: Because of limited registers, cannot store thread-level prefix sum or enable #pragma
  // unroll
  for (int i = 0; i < num_elem_per_thread; i++) {
    // TODO(enweiz): Fix uncoalesced access with shared memory.
    if (offset + i < num_experts_per_node * num_blocks_per_seq) {
      cnt += blocked_expert_counts[offset + i];
    }
  }

  int cumsum;
  BlockScan(temp_storage).ExclusiveSum(cnt, cumsum);

  for (int i = 0; i < num_elem_per_thread; i++) {
    if (offset + i < num_experts_per_node * num_blocks_per_seq) {
      blocked_expert_counts_cumsum[offset + i] = cumsum;
      if ((offset + i) % num_blocks_per_seq == 0) {
        expert_first_token_offset[(offset + i) / num_blocks_per_seq] = cumsum;
      }
      cumsum += blocked_expert_counts[offset + i];
      if ((offset + i) == num_experts_per_node * num_blocks_per_seq - 1) {
        expert_first_token_offset[num_experts_per_node] = cumsum;
      }
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int kNumThreadsPerBlock>
__global__ void globalExpertPrefixSumKernel(int const* blocked_expert_counts,
                                            int* blocked_expert_counts_cumsum,
                                            int64_t* expert_first_token_offset,
                                            int64_t const num_experts_per_node,
                                            int64_t const num_blocks_per_seq) {
  using BlockScan = cub::BlockScan<int, kNumThreadsPerBlock>;
  __shared__ typename BlockScan::TempStorage temp_storage;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  int const cnt = threadIdx.x < num_experts_per_node * num_blocks_per_seq
                      ? blocked_expert_counts[threadIdx.x]
                      : 0;
  int cumsum;
  BlockScan(temp_storage).ExclusiveSum(cnt, cumsum);

  if (threadIdx.x < num_experts_per_node * num_blocks_per_seq) {
    blocked_expert_counts_cumsum[threadIdx.x] = cumsum;
    if (threadIdx.x % num_blocks_per_seq == 0) {
      expert_first_token_offset[threadIdx.x / num_blocks_per_seq] = cumsum;
    }
    if (threadIdx.x == num_experts_per_node * num_blocks_per_seq - 1) {
      expert_first_token_offset[num_experts_per_node] = cumsum + cnt;
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

void globalExpertPrefixSum(int const* blocked_expert_counts, int* blocked_expert_counts_cumsum,
                           int64_t* expert_first_token_offset, int64_t const num_experts_per_node,
                           int64_t const num_tokens_per_block, int64_t const num_blocks_per_seq,
                           bool enable_pdl, cudaStream_t stream) {
  int64_t const num_elements = num_experts_per_node * num_blocks_per_seq;

  cudaLaunchConfig_t config;
  config.gridDim = 1;
  config.blockDim = 1024;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;

  if (num_elements <= 1024) {
    auto func = globalExpertPrefixSumKernel<1024>;
    if (num_elements <= 32) {
      func = globalExpertPrefixSumKernel<32>;
      config.blockDim = 32;
    } else if (num_elements <= 64) {
      func = globalExpertPrefixSumKernel<64>;
      config.blockDim = 64;
    } else if (num_elements <= 128) {
      func = globalExpertPrefixSumKernel<128>;
      config.blockDim = 128;
    } else if (num_elements <= 256) {
      func = globalExpertPrefixSumKernel<256>;
      config.blockDim = 256;
    } else if (num_elements <= 512) {
      func = globalExpertPrefixSumKernel<512>;
      config.blockDim = 512;
    }
    cudaLaunchKernelEx(&config, func, blocked_expert_counts, blocked_expert_counts_cumsum,
                       expert_first_token_offset, num_experts_per_node, num_blocks_per_seq);
  } else {
    auto func = globalExpertPrefixSumLargeKernel<1024>;
    int64_t const num_elem_per_thread = tensorrt_llm::common::ceilDiv(num_elements, 1024);
    cudaLaunchKernelEx(&config, func, blocked_expert_counts, blocked_expert_counts_cumsum,
                       expert_first_token_offset, num_experts_per_node, num_blocks_per_seq,
                       num_elem_per_thread);
  }
}

__global__ void mergeExpertPrefixSumKernel(int const* blocked_expert_counts,
                                           int const* blocked_expert_counts_cumsum,
                                           int const* blocked_row_to_unpermuted_row,
                                           int* permuted_token_selected_experts,
                                           int* permuted_row_to_unpermuted_row,
                                           int* unpermuted_row_to_permuted_row,
                                           int const num_tokens) {
  int const target_expert_id = blockIdx.x;
  int const block_id = blockIdx.y;
  int const num_blocks_per_seq = gridDim.y;
  int const token_id = block_id * blockDim.x + threadIdx.x;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  int const cnt = blocked_expert_counts[target_expert_id * num_blocks_per_seq + block_id];
  int const offset = blocked_expert_counts_cumsum[target_expert_id * num_blocks_per_seq + block_id];
  if (threadIdx.x < cnt) {
    int const unpermuted_row =
        blocked_row_to_unpermuted_row[target_expert_id * num_tokens + token_id];
    int const permuted_row = offset + threadIdx.x;
    permuted_row_to_unpermuted_row[permuted_row] = unpermuted_row;
    permuted_token_selected_experts[permuted_row] = target_expert_id;
    unpermuted_row_to_permuted_row[unpermuted_row] = permuted_row;
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

void mergeExpertPrefixSum(int const* blocked_expert_counts, int const* blocked_expert_counts_cumsum,
                          int const* blocked_row_to_unpermuted_row,
                          int* permuted_token_selected_experts, int* permuted_row_to_unpermuted_row,
                          int* unpermuted_row_to_permuted_row, int64_t const num_tokens,
                          int64_t const num_experts_per_node, int64_t const num_tokens_per_block,
                          int64_t const num_blocks_per_seq, bool enable_pdl, cudaStream_t stream) {
  dim3 const blocks(num_experts_per_node, num_blocks_per_seq);
  dim3 const threads(num_tokens_per_block);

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

  cudaLaunchKernelEx(&config, mergeExpertPrefixSumKernel, blocked_expert_counts,
                     blocked_expert_counts_cumsum, blocked_row_to_unpermuted_row,
                     permuted_token_selected_experts, permuted_row_to_unpermuted_row,
                     unpermuted_row_to_permuted_row, num_tokens);
}

// threeStepBuildExpertMapsSortFirstToken uses three kernels to achieve the sort of
// token_selected_experts

// 1. blockExpertPrefixSumKernel launches [num_experts_per_node, num_blocks_per_seq] CTAs; each CTA
// has num_tokens_per_block threads. blocked_row_to_unpermuted_row points to a 2D buffer of size
// [num_experts_per_node, num_tokens], which can be viewed as [num_experts_per_node,
// num_blocks_per_seq] blocks, and each block has num_tokens_per_block tokens. Note that each CTA
// corresponds to a block in blocked_row_to_unpermuted_row. Within each CTA, the threads leverage
// cub::BlockScan to compute the offsets of tokens that activate the target expert. If a thread's
// token activates the target expert, the thread stores its unpermuted_row to the buffer block with
// the offset. In addition, the kernel also stores the expert counts for each block to another 2D
// buffer blocked_expert_counts of size [num_experts_per_node, num_blocks_per_seq].

// 2. globalExpertPrefixSumKernel launches 1 CTA; that CTA has num_experts_per_node *
// num_blocks_per_seq threads. The kernel views blocked_expert_counts as a 1D buffer, and leverages
// cub::BlockScan to compute the prefix sum of the expert counts for each block. The prefix sum is
// stored to blocked_expert_counts_cumsum.

// 3. mergeExpertPrefixSumKernel launches [num_experts_per_node, num_blocks_per_seq] CTAs; each CTA
// has num_tokens_per_block threads. Each CTA obtains the block-level offset from
// blocked_expert_counts_cumsum, and thus compacts blocked_row_to_unpermuted_row to
// permuted_row_to_unpermuted_row. In addition, with the block-level offsets, the kernel fills
// permuted_token_selected_experts.

// computeNumTokensPerBlock decides num_tokens_per_block. Note that both blockExpertPrefixSumKernel
// and globalExpertPrefixSumKernel leverage cub::BlockScan, and their CTA sizes are
// num_tokens_per_block and num_experts_per_node * num_blocks_per_seq, respectively.
// computeNumTokensPerBlock tries to find a minimum CTA size for both kernels, so that the
// block-leval cub::BlockScan can be efficient.

void threeStepBuildExpertMapsSortFirstToken(
    int const* token_selected_experts, int* permuted_token_selected_experts,
    int* permuted_row_to_unpermuted_row, int* unpermuted_row_to_permuted_row,
    int64_t* expert_first_token_offset, int* blocked_expert_counts,
    int* blocked_expert_counts_cumsum, int* blocked_row_to_unpermuted_row, int64_t const num_tokens,
    int const* num_active_tokens_ptr, int64_t const num_experts_per_node,
    int64_t const num_experts_per_token, int const start_expert_id, bool enable_pdl,
    cudaStream_t stream) {
  int64_t const num_tokens_per_block = computeNumTokensPerBlock(num_tokens, num_experts_per_node);
  int64_t const num_blocks_per_seq =
      tensorrt_llm::common::ceilDiv(num_tokens, num_tokens_per_block);

  blockExpertPrefixSum(token_selected_experts, blocked_expert_counts, blocked_row_to_unpermuted_row,
                       num_tokens, num_active_tokens_ptr, num_experts_per_node,
                       num_experts_per_token, num_tokens_per_block, num_blocks_per_seq,
                       start_expert_id, enable_pdl, stream);
  sync_check_cuda_error(stream);

  globalExpertPrefixSum(blocked_expert_counts, blocked_expert_counts_cumsum,
                        expert_first_token_offset, num_experts_per_node, num_tokens_per_block,
                        num_blocks_per_seq, enable_pdl, stream);
  sync_check_cuda_error(stream);

  mergeExpertPrefixSum(blocked_expert_counts, blocked_expert_counts_cumsum,
                       blocked_row_to_unpermuted_row, permuted_token_selected_experts,
                       permuted_row_to_unpermuted_row, unpermuted_row_to_permuted_row, num_tokens,
                       num_experts_per_node, num_tokens_per_block, num_blocks_per_seq, enable_pdl,
                       stream);
}

// ============================== Infer GEMM sizes =================================
// TODO Could linear search be better for small # experts
template <class T>
__device__ inline int64_t findTotalEltsLessThanTarget(T const* sorted_indices,
                                                      int64_t const arr_length, T const target) {
  int64_t low = 0, high = arr_length - 1, target_location = -1;
  while (low <= high) {
    int64_t mid = (low + high) / 2;

    if (sorted_indices[mid] >= target) {
      high = mid - 1;
    } else {
      low = mid + 1;
      target_location = mid;
    }
  }
  return target_location + 1;
}

template <class T>
using sizeof_bits = cutlass::sizeof_bits<
    typename cutlass_kernels::TllmToCutlassTypeAdapter<std::remove_cv_t<T>>::type>;

// Function to safely offset an pointer that may contain sub-byte types (FP4/INT4)
template <class T>
__host__ __device__ constexpr T* safe_inc_ptr(T* ptr, size_t offset) {
  constexpr int adjustment = (sizeof_bits<T>::value < 8) ? (8 / sizeof_bits<T>::value) : 1;
  assert(offset % adjustment == 0 && "Attempt to offset index to sub-byte");
  return ptr + offset / adjustment;
}

__host__ __device__ constexpr int64_t getOffsetWeightSF(
    int64_t expert_id, int64_t gemm_n, int64_t gemm_k,
    TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType scaling_type) {
  auto function = [=](int64_t min_n_dim_alignment, int64_t min_k_dim_alignment,
                      int64_t block_size) {
    int64_t padded_gemm_n =
        TmaWarpSpecializedGroupedGemmInput::alignToSfDim(gemm_n, min_n_dim_alignment);
    int64_t padded_gemm_k =
        TmaWarpSpecializedGroupedGemmInput::alignToSfDim(gemm_k, min_k_dim_alignment);
    assert(gemm_k % block_size == 0);
    return expert_id * padded_gemm_n * padded_gemm_k / block_size;
  };
  switch (scaling_type) {
    case TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX:
      return function(TmaWarpSpecializedGroupedGemmInput::MinNDimAlignmentMXFPX,
                      TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentMXFPX,
                      TmaWarpSpecializedGroupedGemmInput::MXFPXBlockScaleVectorSize);
    case TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4:
      return function(TmaWarpSpecializedGroupedGemmInput::MinNDimAlignmentNVFP4,
                      TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentNVFP4,
                      TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaleVectorSize);
    case TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE:
      return 0;  // No scaling factors, no offset
  }

  assert(false && "Unrecognized scaling type");
  return 0;
}

__host__ __device__ constexpr int64_t getOffsetActivationSF(
    int64_t expert_id, int64_t token_offset, int64_t gemm_k,
    TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType scaling_type) {
  auto function = [=](int64_t min_n_dim_alignment, int64_t min_k_dim_alignment,
                      int64_t block_size) {
    // This formulation ensures that:
    // `sf_offset[i + 1] - sf_offset[i] >= padded(token_offset[i + 1] - token_offset[i])`
    // is true for all possible token distributions.
    int64_t padded_sf_start_offset = TmaWarpSpecializedGroupedGemmInput::alignToSfDim(
        token_offset + expert_id * (min_n_dim_alignment - 1), min_n_dim_alignment);
    int64_t padded_gemm_k =
        TmaWarpSpecializedGroupedGemmInput::alignToSfDim(gemm_k, min_k_dim_alignment);
    assert(gemm_k % block_size == 0);
    assert(padded_gemm_k % block_size == 0);
    return padded_sf_start_offset * padded_gemm_k / block_size;
  };
  switch (scaling_type) {
    case TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX:
      return function(TmaWarpSpecializedGroupedGemmInput::MinNDimAlignmentMXFPX,
                      TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentMXFPX,
                      TmaWarpSpecializedGroupedGemmInput::MXFPXBlockScaleVectorSize);
    case TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4:
      return function(TmaWarpSpecializedGroupedGemmInput::MinNDimAlignmentNVFP4,
                      TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentNVFP4,
                      TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaleVectorSize);
    case TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE:
      return 0;  // No scaling factors, no offset
  }

  assert(false && "Unrecognized scaling type");
  return 0;
}

template <class GemmOutputType, class QuantizedType, class ComputeElem, int VecSize,
          bool DISABLE_FP4_QUANT_FAST_MATH = false, typename NVFP4_4OVER6_CONFIG = std::false_type>
__device__ auto quantizePackedFPXValue(
    ComputeElem& post_act_val, float global_scale_val, int64_t num_tokens_before_expert,
    int64_t expert_id, int64_t token_id, int64_t elem_idx, int64_t num_cols,
    TmaWarpSpecializedGroupedGemmInput::ElementSF* act_sf_flat,
    TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType scaling_type) {
  constexpr bool is_fp8 = std::is_same_v<QuantizedType, __nv_fp8_e4m3>;
  static constexpr int NumThreadsPerSF = VecSize / CVT_ELTS_PER_THREAD;
  // Quantize the input to FP4
  static_assert(std::is_same_v<GemmOutputType, __nv_bfloat16> ||
                std::is_same_v<GemmOutputType, half>);
  static_assert(ComputeElem::kElements == CVT_ELTS_PER_THREAD);
  PackedVec<GemmOutputType> packed_vec{};
  for (int i = 0; i < CVT_ELTS_PER_THREAD / 2; i++) {
    packed_vec.elts[i].x = static_cast<GemmOutputType>(post_act_val[i * 2 + 0]);
    packed_vec.elts[i].y = static_cast<GemmOutputType>(post_act_val[i * 2 + 1]);
  }

  // We need to offset into the scaling factors for just this expert
  auto act_sf_expert = act_sf_flat + getOffsetActivationSF(expert_id, num_tokens_before_expert,
                                                           num_cols, scaling_type);

  // Use `token - num_tokens_before_expert` because we want this to be relative to the start of this
  // expert
  auto sf_out =
      cvt_quant_get_sf_out_offset<TmaWarpSpecializedGroupedGemmInput::ElementSF, NumThreadsPerSF>(
          std::nullopt /* batchIdx */, token_id - num_tokens_before_expert, elem_idx,
          std::nullopt /* numRows */, num_cols / VecSize, act_sf_expert,
          QuantizationSFLayout::SWIZZLED_128x4);

  // Do the conversion and set the output and scaling factor
  auto func = [&]() {
    if constexpr (is_fp8) {
      return [](PackedVec<GemmOutputType>& vec, float /* ignored */, uint8_t* SFout,
                float /* ignored */) -> uint64_t {
        static_assert(TmaWarpSpecializedGroupedGemmInput::MXFPXBlockScaleVectorSize == VecSize);
        return cvt_warp_fp16_to_mxfp8<GemmOutputType, VecSize, CVT_ELTS_PER_THREAD>(vec, SFout);
      };
    } else {
      if (scaling_type == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4) {
        return &cvt_warp_fp16_to_fp4<GemmOutputType, VecSize, CVT_ELTS_PER_THREAD, false,
                                     DISABLE_FP4_QUANT_FAST_MATH, NVFP4_4OVER6_CONFIG>;
      }
      return &cvt_warp_fp16_to_fp4<GemmOutputType, VecSize, CVT_ELTS_PER_THREAD, true,
                                   DISABLE_FP4_QUANT_FAST_MATH>;
    }
  }();

  return func(packed_vec, global_scale_val, sf_out, 0.0f);
}

template <int VecSize, int ElementsPerThread>
__device__ void writeSF(int64_t num_tokens_before_expert, int64_t expert_id,
                        int64_t source_token_id, int64_t token_id, int64_t elem_idx,
                        int64_t num_cols,
                        TmaWarpSpecializedGroupedGemmInput::ElementSF* act_sf_flat,
                        TmaWarpSpecializedGroupedGemmInput::ElementSF const* input_sf,
                        bool const swizzled_input_sf = true, int64_t const input_num_cols = 0) {
  static constexpr int NumThreadsPerSF = VecSize / ElementsPerThread;

  // We need to offset into the scaling factors for just this expert
  auto act_sf_expert =
      act_sf_flat + getOffsetActivationSF(
                        expert_id, num_tokens_before_expert, num_cols,
                        (VecSize == TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaleVectorSize)
                            ? TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4
                            : TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX);

  // Use `token - num_tokens_before_expert` because we want this to be relative to the start of this
  // expert
  auto sf_out =
      cvt_quant_get_sf_out_offset<TmaWarpSpecializedGroupedGemmInput::ElementSF, NumThreadsPerSF>(
          std::nullopt /* batchIdx */, token_id - num_tokens_before_expert, elem_idx,
          std::nullopt /* numRows */, num_cols / VecSize, act_sf_expert,
          QuantizationSFLayout::SWIZZLED_128x4);
  if (sf_out) {
    if (input_sf) {
      if (swizzled_input_sf) {
        auto const sf_in =
            cvt_quant_get_sf_out_offset<TmaWarpSpecializedGroupedGemmInput::ElementSF,
                                        NumThreadsPerSF>(
                std::nullopt /* batchIdx */, source_token_id, elem_idx, std::nullopt /* numRows */,
                num_cols / VecSize,
                const_cast<TmaWarpSpecializedGroupedGemmInput::ElementSF*>(input_sf),
                QuantizationSFLayout::SWIZZLED_128x4);
        *sf_out = *sf_in;
      } else {
        auto const sf_in =
            cvt_quant_get_sf_out_offset<TmaWarpSpecializedGroupedGemmInput::ElementSF,
                                        NumThreadsPerSF>(
                std::nullopt /* batchIdx */, source_token_id, elem_idx, std::nullopt /* numRows */,
                // A LINEAR row has no K padding: its stride is the input's own column count.
                (input_num_cols ? input_num_cols : num_cols) / VecSize,
                const_cast<TmaWarpSpecializedGroupedGemmInput::ElementSF*>(input_sf),
                QuantizationSFLayout::LINEAR);
        *sf_out = *sf_in;
      }
    } else {
      *sf_out = 0x00;
    }
  }
}

// ====================== Compute FP8 dequant scale only ===============================
__global__ void computeFP8DequantScaleKernel(float const** alpha_scale_ptr_array,
                                             int64_t const num_experts_per_node,
                                             float const* fp8_dequant) {
  // First, compute the global tid. We only need 1 thread per expert.
  int const expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= num_experts_per_node) {
    return;
  }

  assert(fp8_dequant != nullptr);
  alpha_scale_ptr_array[expert] = fp8_dequant + expert;
}

float const** computeFP8DequantScale(float const** alpha_scale_ptr_array,
                                     int const num_experts_per_node, float const* fp8_dequant,
                                     cudaStream_t stream) {
  if (!fp8_dequant) {
    return nullptr;
  }

  int const threads = std::min(1024, num_experts_per_node);
  int const blocks = (num_experts_per_node + threads - 1) / threads;

  computeFP8DequantScaleKernel<<<blocks, threads, 0, stream>>>(alpha_scale_ptr_array,
                                                               num_experts_per_node, fp8_dequant);

  return alpha_scale_ptr_array;
}

__global__ void prepareProfilerFP8TokenScalePtrArrayKernel(
    float const** alpha_scale_ptr_array, float const* fp8_token_scale,
    int64_t const* expert_first_token_offset, int const num_experts_per_node,
    int const expert_first_token_offset_stride) {
  int const expert = blockIdx.x * blockDim.x + threadIdx.x;
  int const sample = blockIdx.y;
  if (expert >= num_experts_per_node) {
    return;
  }

  auto const* sample_offsets =
      expert_first_token_offset + sample * expert_first_token_offset_stride;
  alpha_scale_ptr_array[sample * num_experts_per_node + expert] =
      fp8_token_scale + sample_offsets[expert];
}

float const** prepareProfilerFP8TokenScalePtrArray(float const** alpha_scale_ptr_array,
                                                   float const* fp8_token_scale,
                                                   int64_t const* expert_first_token_offset,
                                                   int const num_experts_per_node,
                                                   int const num_samples, cudaStream_t stream) {
  int const threads = std::min(128, num_experts_per_node);
  int const blocks = (num_experts_per_node + threads - 1) / threads;
  prepareProfilerFP8TokenScalePtrArrayKernel<<<dim3(blocks, num_samples), threads, 0, stream>>>(
      alpha_scale_ptr_array, fp8_token_scale, expert_first_token_offset, num_experts_per_node,
      num_experts_per_node + 1);
  return alpha_scale_ptr_array;
}

template <class BSConfig>
__device__ void setupFP4BlockScalingFactors(
    TmaWarpSpecializedGroupedGemmInput& layout_info, int expert, int gemm_m, int gemm_n, int gemm_k,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* weight_block_scale,
    int64_t num_tokens_before_expert) {
  assert(layout_info.fpX_block_scaling_factors_stride_act);
  assert(layout_info.fpX_block_scaling_factors_stride_weight);

  auto stride_act_ptr = reinterpret_cast<typename BSConfig::LayoutSF*>(
      layout_info.fpX_block_scaling_factors_stride_act);
  auto stride_weight_ptr = reinterpret_cast<typename BSConfig::LayoutSF*>(
      layout_info.fpX_block_scaling_factors_stride_weight);
  if (layout_info.swap_ab) {
    // M & N swapped for transpose
    stride_act_ptr[expert] = BSConfig::tile_atom_to_shape_SFB(
        cute::make_shape((int)gemm_n, (int)gemm_m, (int)gemm_k, (int)1));
    stride_weight_ptr[expert] = BSConfig::tile_atom_to_shape_SFA(
        cute::make_shape((int)gemm_n, (int)gemm_m, (int)gemm_k, (int)1));
  } else {
    stride_act_ptr[expert] = BSConfig::tile_atom_to_shape_SFA(
        cute::make_shape((int)gemm_m, (int)gemm_n, (int)gemm_k, (int)1));
    stride_weight_ptr[expert] = BSConfig::tile_atom_to_shape_SFB(
        cute::make_shape((int)gemm_m, (int)gemm_n, (int)gemm_k, (int)1));
  }

  // This assert validates our current assumption that A&B can be safely transposed without needing
  // to modify
  assert(
      BSConfig::tile_atom_to_shape_SFB(
          cute::make_shape((int)gemm_n, (int)gemm_m, (int)gemm_k, 1)) ==
      BSConfig::tile_atom_to_shape_SFA(cute::make_shape((int)gemm_m, (int)gemm_n, (int)gemm_k, 1)));

  auto scaling_type =
      std::is_same_v<BSConfig, TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaledConfig>
          ? TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4
          : TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX;
  layout_info.fpX_block_scaling_factors_act[expert] =
      fp4_act_flat + getOffsetActivationSF(expert, num_tokens_before_expert, gemm_k, scaling_type);

  layout_info.fpX_block_scaling_factors_weight[expert] =
      weight_block_scale + getOffsetWeightSF(expert, gemm_n, gemm_k, scaling_type);
}

__device__ void computeTmaWarpSpecializedInputStrides(
    TmaWarpSpecializedGroupedGemmInput& layout_info, int gemm_m, int gemm_n, int gemm_k,
    int64_t out_idx) {
  if (layout_info.swap_ab) {
    reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::StrideB*>(
        layout_info.stride_act)[out_idx] =
        cutlass::make_cute_packed_stride(TmaWarpSpecializedGroupedGemmInput::StrideB{},
                                         cute::make_shape(gemm_m, gemm_k, 1));
    reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::StrideA*>(
        layout_info.stride_weight)[out_idx] =
        cutlass::make_cute_packed_stride(TmaWarpSpecializedGroupedGemmInput::StrideA{},
                                         cute::make_shape(gemm_n, gemm_k, 1));
  } else {
    reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::StrideA*>(
        layout_info.stride_act)[out_idx] =
        cutlass::make_cute_packed_stride(TmaWarpSpecializedGroupedGemmInput::StrideA{},
                                         cute::make_shape(gemm_m, gemm_k, 1));
    reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::StrideB*>(
        layout_info.stride_weight)[out_idx] =
        cutlass::make_cute_packed_stride(TmaWarpSpecializedGroupedGemmInput::StrideB{},
                                         cute::make_shape(gemm_n, gemm_k, 1));
  }
  if (layout_info.stride_c) {
    // TODO Enable 1xN bias matrix as C
    assert(false && "CUTLASS does not support a 1xN bias");
  }
  if (layout_info.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE ||
      layout_info.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION) {
    if (layout_info.swap_ab) {
      reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::StrideD_T*>(
          layout_info.stride_d)[out_idx] =
          cutlass::make_cute_packed_stride(TmaWarpSpecializedGroupedGemmInput::StrideD_T{},
                                           cute::make_shape(gemm_n, gemm_m, 1));
    } else {
      reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::StrideD*>(
          layout_info.stride_d)[out_idx] =
          cutlass::make_cute_packed_stride(TmaWarpSpecializedGroupedGemmInput::StrideD{},
                                           cute::make_shape(gemm_m, gemm_n, 1));
    }
  }
  if (layout_info.int4_groupwise_params.enabled) {
    layout_info.int4_groupwise_params.stride_s_a[out_idx] = cutlass::make_cute_packed_stride(
        TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::StrideSFA{},
        cute::make_shape(
            gemm_n,
            gemm_k /
                (layout_info.int4_groupwise_params.use_wfp4a16
                     ? TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::wfp4a16_group_size
                     : TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::int4_group_size),
            1));
  }
}

template <class T, class WeightType, class OutputType, class ScaleBiasType>
__device__ void computeTmaWarpSpecializedInputPointers(
    TmaWarpSpecializedGroupedGemmInput& layout_info, int64_t gemm_m, int64_t gemm_n, int64_t gemm_k,
    int num_tokens_before_expert, int64_t expert, T const* in, WeightType const* weights,
    TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::SFA const* w4a8_weight_scale,
    ScaleBiasType const* bias, OutputType* output, float const* router_scales,
    int const* permuted_row_to_unpermuted_row, int64_t const out_idx) {
  // The input prior to this contains K elements per token, with `num_tokens_before_expert` tokens
  layout_info.ptr_act[out_idx] = safe_inc_ptr(in, num_tokens_before_expert * gemm_k);

  // Each expert's weight matrix is a constant size NxK, get the matrix at index `expert`
  layout_info.ptr_weight[out_idx] = safe_inc_ptr(weights, expert * (gemm_n * gemm_k));

  if (layout_info.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE) {
    // The output prior to this contains N elements per token, with `num_tokens_before_expert`
    // tokens
    layout_info.ptr_d[out_idx] = safe_inc_ptr(output, num_tokens_before_expert * gemm_n);
  } else if (layout_info.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION) {
    // The activation epilogue writes the GEMM2 input type (BF16 or MXFP8),
    // which can differ from the ordinary GEMM1 accumulator/output type.
    layout_info.ptr_d[out_idx] =
        safe_inc_ptr(reinterpret_cast<T*>(output), num_tokens_before_expert * gemm_n);
  }
  if (layout_info.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::FINALIZE) {
    layout_info.fused_finalize_epilogue.ptr_source_token_index[expert] =
        permuted_row_to_unpermuted_row + num_tokens_before_expert;
    layout_info.fused_finalize_epilogue.ptr_router_scales[expert] =
        router_scales + num_tokens_before_expert;
    if (layout_info.fused_finalize_epilogue.ptr_bias != nullptr) {
      layout_info.fused_finalize_epilogue.ptr_bias[expert] = bias + gemm_n * expert;
    }
  }
  if (layout_info.int4_groupwise_params.enabled) {
    // The group size of wfp4a16 is multiplied by 2 because each scale uses 1 byte instead of 2
    // bytes
    layout_info.int4_groupwise_params.ptr_s_a[out_idx] = safe_inc_ptr(
        w4a8_weight_scale,
        expert *
            (gemm_n * gemm_k /
             (layout_info.int4_groupwise_params.use_wfp4a16
                  ? TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::wfp4a16_group_size * 2
                  : TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::int4_group_size)));
  }
}

// TODO Some of this setup could be cached
template <class T, class WeightType, class OutputType, class ScaleBiasType>
__global__ void computeStridesTmaWarpSpecializedKernel(
    int64_t const* expert_first_token_offset, TmaWarpSpecializedGroupedGemmInput layout_info1,
    TmaWarpSpecializedGroupedGemmInput layout_info2, int64_t num_tokens,
    int64_t expanded_num_tokens, int64_t gemm1_n, int64_t gemm1_k, int64_t gemm2_n, int64_t gemm2_k,
    int64_t const num_experts_per_node, T const* gemm1_in, T const* gemm2_in,
    WeightType const* weights1, WeightType const* weights2, float const* alpha_scale_flat1,
    float const* alpha_scale_flat2,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat1,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat2, QuantParams quant_params,
    ScaleBiasType const* bias1, ScaleBiasType const* bias2, OutputType* gemm1_output,
    OutputType* gemm2_output, float const* router_scales,
    int const* permuted_row_to_unpermuted_row) {
  // First, compute the global tid. We only need 1 thread per expert.
  int const expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= num_experts_per_node) {
    return;
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // Both gemms use the same token offset
  auto const num_tokens_before_expert = expert_first_token_offset[expert];
  auto const num_tokens_including_expert = expert_first_token_offset[expert + 1];
  auto const num_tokens_to_expert = num_tokens_including_expert - num_tokens_before_expert;
  auto const gemm_m = num_tokens_to_expert;

  if (expert == 0 &&
      layout_info1.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION) {
    *layout_info1.fused_activation_epilogue.norm_constant = 1.0f;
  }
  // M and N transposed since we are using the #tokens as the N dimension
  layout_info1.shape_info.problem_shapes[expert] =
      TmaWarpSpecializedGroupedGemmInput::ProblemShape::UnderlyingProblemShape(
          layout_info1.swap_ab ? gemm1_n : gemm_m, layout_info1.swap_ab ? gemm_m : gemm1_n,
          gemm1_k);
  layout_info2.shape_info.problem_shapes[expert] =
      TmaWarpSpecializedGroupedGemmInput::ProblemShape::UnderlyingProblemShape(
          layout_info2.swap_ab ? gemm2_n : gemm_m, layout_info2.swap_ab ? gemm_m : gemm2_n,
          gemm2_k);

  if (layout_info1.int4_groupwise_params.enabled) {
    layout_info1.int4_groupwise_params.shape.problem_shapes[expert] =
        TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::ProblemShapeInt::
            UnderlyingProblemShape(layout_info1.swap_ab ? gemm1_n : gemm_m,
                                   layout_info1.swap_ab ? gemm_m : gemm1_n, gemm1_k);
  }

  if (layout_info2.int4_groupwise_params.enabled) {
    layout_info2.int4_groupwise_params.shape.problem_shapes[expert] =
        TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::ProblemShapeInt::
            UnderlyingProblemShape(layout_info2.swap_ab ? gemm2_n : gemm_m,
                                   layout_info2.swap_ab ? gemm_m : gemm2_n, gemm2_k);
  }

  bool const needs_zero_token_weight_desc =
      layout_info1.int4_groupwise_params.enabled || layout_info2.int4_groupwise_params.enabled;

  auto compute_tma_strides = [&]() {
    assert(gemm_m <= INT32_MAX);
    assert(gemm1_n > 0 && gemm1_n <= INT32_MAX);
    assert(gemm1_k > 0 && gemm1_k <= INT32_MAX);
    assert(gemm2_n > 0 && gemm2_n <= INT32_MAX);
    assert(gemm2_k > 0 && gemm2_k <= INT32_MAX);
    computeTmaWarpSpecializedInputStrides(layout_info1, gemm_m, gemm1_n, gemm1_k, expert);
    computeTmaWarpSpecializedInputStrides(layout_info2, gemm_m, gemm2_n, gemm2_k, expert);
  };

  if (gemm_m != 0 || needs_zero_token_weight_desc) {
    compute_tma_strides();
  }

  if (gemm_m == 0 && needs_zero_token_weight_desc) {
    layout_info1.ptr_weight[expert] = safe_inc_ptr(weights1, expert * (gemm1_n * gemm1_k));
    layout_info2.ptr_weight[expert] = safe_inc_ptr(weights2, expert * (gemm2_n * gemm2_k));
  }

  // Skip expensive stride/pointer/SF setup for experts with no assigned tokens.
  // All problem shapes (including int4_groupwise) are initialized above so CUTLASS
  // can correctly traverse the problem list. For groupwise W4 paths, weight
  // strides/pointers are initialized above because the prebuilt global weight
  // TMA descriptor uses group 0 as its base even when that expert has no tokens.
  // The remaining work (alpha scales, block scaling factors, activation/output
  // pointers) is only needed for active experts.
  // For decode (1 token, top_k=8, 128 experts), this skips ~120 of 128 experts.
  if (gemm_m == 0) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  if (alpha_scale_flat1 && alpha_scale_flat2) {
    layout_info1.alpha_scale_ptr_array[expert] = alpha_scale_flat1 + expert;
    layout_info2.alpha_scale_ptr_array[expert] = alpha_scale_flat2 + expert;
  }

  auto setupIfSelected = [&](auto bs_config, auto quant_type) {
    if (quant_type.fc1.weight_block_scale) {
      setupFP4BlockScalingFactors<decltype(bs_config)>(
          layout_info1, expert, gemm_m, gemm1_n, gemm1_k, fp4_act_flat1,
          quant_type.fc1.weight_block_scale, num_tokens_before_expert);
    }
    if (quant_type.fc2.weight_block_scale) {
      setupFP4BlockScalingFactors<decltype(bs_config)>(
          layout_info2, expert, gemm_m, gemm2_n, gemm2_k, fp4_act_flat2,
          quant_type.fc2.weight_block_scale, num_tokens_before_expert);
    }
  };

  setupIfSelected(TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaledConfig{}, quant_params.fp4);
  // FP8 x MXFP4 has plain FP8 activation and must not fabricate an activation
  // block-scale tensor.  The Humming-style pre-MMA path consumes folded weight
  // scale through int4_groupwise metadata; future post-MMA FP8 x MXFP4 support
  // should use a weight-scale-only path rather than MXFPX activation SF setup.
  setupIfSelected(TmaWarpSpecializedGroupedGemmInput::MXFPXBlockScaledConfig{},
                  quant_params.mxfp8_mxfp4);
  setupIfSelected(TmaWarpSpecializedGroupedGemmInput::MXFPXBlockScaledConfig{},
                  quant_params.mxfp8_mxfp8);

  if (layout_info1.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION &&
      layout_info1.fpX_block_scaling_type ==
          TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX) {
    assert(!layout_info1.swap_ab);
    layout_info1.fused_activation_epilogue.ptr_block_scaling_factors[expert] =
        const_cast<TmaWarpSpecializedGroupedGemmInput::ElementSF*>(
            fp4_act_flat2 +
            getOffsetActivationSF(expert, num_tokens_before_expert, gemm1_n,
                                  TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX));
  }

  auto const* fc1_weight_scale =
      quant_params.fp8_mxfp4.fc1.weight_block_scale
          ? reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::SFA const*>(
                quant_params.fp8_mxfp4.fc1.weight_block_scale)
          : reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::SFA const*>(
                quant_params.groupwise.fc1.weight_scales);
  auto const* fc2_weight_scale =
      quant_params.fp8_mxfp4.fc2.weight_block_scale
          ? reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::SFA const*>(
                quant_params.fp8_mxfp4.fc2.weight_block_scale)
          : reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::INT4GroupwiseParams::SFA const*>(
                quant_params.groupwise.fc2.weight_scales);

  computeTmaWarpSpecializedInputPointers(
      layout_info1, gemm_m, gemm1_n, gemm1_k, num_tokens_before_expert, expert, gemm1_in, weights1,
      fc1_weight_scale, bias1, gemm1_output, nullptr, nullptr, expert);
  computeTmaWarpSpecializedInputPointers(
      layout_info2, gemm_m, gemm2_n, gemm2_k, num_tokens_before_expert, expert, gemm2_in, weights2,
      fc2_weight_scale, bias2, gemm2_output, router_scales, permuted_row_to_unpermuted_row, expert);
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// ========================== Permutation things =======================================

template <class T, class U>
__host__ __device__ constexpr static U arrayConvert(T const& input) {
  cutlass::NumericArrayConverter<typename U::Element, typename T::Element, U::kElements> converter;
  return converter(input);
}

// Duplicated and permutes rows for MoE. In addition, reverse the permutation map to help with
// finalizing routing.

// "expanded_x_row" simply means that the number of values is num_rows x k. It is "expanded" since
// we will have to duplicate some rows in the input matrix to match the dimensions. Duplicates will
// always get routed to separate experts in the end.

// Note that the permuted_row_to_unpermuted_row map referred to here has indices in the range (0,
// k*rows_in_input - 1). However, it is set up so that index 0, rows_in_input, 2*rows_in_input ...
// (k-1)*rows_in_input all map to row 0 in the original matrix. Thus, to know where to read in the
// source matrix, we simply take the modulus of the expanded index.

constexpr static int EXPAND_THREADS_PER_BLOCK = 256;

// Pre-quantized NVFP4 row expansion: FP4 values in one 16-byte vector, and the scale factors (SFs)
// of one K group of the 128x4 swizzled SF atom (these 4 SFs are contiguous, so one 4-byte access
// moves a group).
constexpr static int kFp4ElemsPerVec = 32;
constexpr static int kSfsPerGroup = 4;

template <class InputActivationsType, class ExpandedActivationsType,
          TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType BlockScalingType,
          bool PRE_QUANT_AWQ, bool DISABLE_FP4_QUANT_FAST_MATH = false,
          typename NVFP4_4OVER6_CONFIG = std::false_type>
__global__ void expandInputRowsKernel(
    InputActivationsType const* unpermuted_input, ExpandedActivationsType* permuted_output,
    float const* unpermuted_scales, float* permuted_scales,
    int const* permuted_row_to_unpermuted_row, int const* permuted_token_selected_experts,
    int64_t const num_tokens, int64_t const hidden_size, int64_t const k,
    float const* fc1_act_global_scale, bool use_per_expert_act_scale,
    int64_t const* expert_first_token_offset,
    TmaWarpSpecializedGroupedGemmInput::ElementSF* fc1_act_sf_flat,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* input_sf, bool const swizzled_input_sf,
    int64_t const num_experts_per_node, InputActivationsType const* prequant_scales = nullptr,
    float* fp8_token_dequant_scale = nullptr, float const* fp8_expert_residual_scale = nullptr,
    float const** fp8_token_scale_ptr_array = nullptr) {
  static_assert(BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE ||
                    !PRE_QUANT_AWQ,
                "AWQ and Block Scaling are mutually exclusive");
  constexpr bool is_mxfp8 =
      std::is_same_v<ExpandedActivationsType, __nv_fp8_e4m3> &&
      BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX &&
      !PRE_QUANT_AWQ;
  constexpr bool is_mxfp8_input = is_mxfp8 && std::is_same_v<InputActivationsType, __nv_fp8_e4m3>;
  constexpr bool need_mxfp8_quant = is_mxfp8 && !is_mxfp8_input;
  constexpr bool need_per_token_fp8_quant =
      std::is_same_v<ExpandedActivationsType, __nv_fp8_e4m3> &&
      BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE &&
      !PRE_QUANT_AWQ && !std::is_same_v<InputActivationsType, ExpandedActivationsType>;

#ifdef ENABLE_FP4
  constexpr bool is_nvfp4 =
      std::is_same_v<ExpandedActivationsType, Fp4Type> &&
      BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4 &&
      !PRE_QUANT_AWQ;
  static_assert(!std::is_same_v<InputActivationsType, Fp4Type>,
                "Pre-quantized NVFP4 input is expanded by expandPrequantizedFp4RowsKernel");
  constexpr bool need_nvfp4_quant = is_nvfp4;
#else
  constexpr bool is_nvfp4 = false;
  constexpr bool need_nvfp4_quant = false;
#endif

  static_assert(need_nvfp4_quant || need_mxfp8_quant || need_per_token_fp8_quant || PRE_QUANT_AWQ ||
                    std::is_same_v<InputActivationsType, ExpandedActivationsType>,
                "Only NVFP4, MXFP8 and WINT4_AFP8 supports outputting a different format as part "
                "of the expansion");
  static_assert(
      !IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value ||
          BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4,
      "NVFP4 4over6 requires NVFP4 block scaling");

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  constexpr int VecSize = is_nvfp4 ? TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaleVectorSize
                                   : TmaWarpSpecializedGroupedGemmInput::MXFPXBlockScaleVectorSize;

  constexpr int64_t ELEM_PER_THREAD = (is_nvfp4 || is_mxfp8)
                                          ? CVT_ELTS_PER_THREAD
                                          : (128 / sizeof_bits<InputActivationsType>::value);

  // This should be VecSize * 4 elements
  // We assume at least VecSize alignment or the quantization will fail
  constexpr int64_t min_k_dim_alignment =
      is_nvfp4 ? TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentNVFP4
               : TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentMXFPX;
  int64_t const padded_hidden_size =
      TmaWarpSpecializedGroupedGemmInput::alignToSfDim(hidden_size, min_k_dim_alignment);

  int64_t const num_valid_tokens = expert_first_token_offset[num_experts_per_node];

  if (fp8_token_scale_ptr_array && fp8_token_dequant_scale && blockIdx.x == 0) {
    for (int expert = threadIdx.x; expert < num_experts_per_node; expert += blockDim.x) {
      fp8_token_scale_ptr_array[expert] =
          fp8_token_dequant_scale + expert_first_token_offset[expert];
    }
  }

  for (int64_t permuted_row = blockIdx.x; permuted_row < num_valid_tokens;
       permuted_row += gridDim.x) {
    int64_t const unpermuted_row = permuted_row_to_unpermuted_row[permuted_row];

    // Load 128-bits per thread

    using DataElem = std::conditional_t<is_mxfp8_input, uint64_t,
                                        cutlass::Array<InputActivationsType, ELEM_PER_THREAD>>;
    using OutputElem = std::conditional_t<
        is_nvfp4, uint32_t,
        std::conditional_t<is_mxfp8, uint64_t,
                           cutlass::Array<ExpandedActivationsType, ELEM_PER_THREAD>>>;

    // Duplicate and permute rows
    int64_t const source_k_rank = unpermuted_row / num_tokens;
    int64_t const source_row = unpermuted_row % num_tokens;

    auto const* source_row_ptr =
        reinterpret_cast<DataElem const*>(unpermuted_input + source_row * hidden_size);
    // Cast first to handle when this is FP4
    auto* dest_row_ptr = reinterpret_cast<OutputElem*>(permuted_output) +
                         permuted_row * hidden_size / ELEM_PER_THREAD;
    assert(reinterpret_cast<std::uintptr_t>(source_row_ptr) % sizeof(DataElem) == 0);
    assert(reinterpret_cast<std::uintptr_t>(dest_row_ptr) % sizeof(OutputElem) == 0);

    int64_t const start_offset = threadIdx.x;
    int64_t const stride = EXPAND_THREADS_PER_BLOCK;
    int64_t const num_elems_in_col = hidden_size / ELEM_PER_THREAD;
    assert(hidden_size % ELEM_PER_THREAD == 0);
    assert(hidden_size % VecSize == 0);

    if constexpr (is_nvfp4 || is_mxfp8) {
      static_assert(ELEM_PER_THREAD == 8, "Expecting 8 elements per thread for quantized types");
      int64_t expert = findTotalEltsLessThanTarget(expert_first_token_offset, num_experts_per_node,
                                                   (int64_t)permuted_row + 1) -
                       1;

      assert(!fc1_act_global_scale || is_nvfp4 && "Global scale is only supported for NVFP4");
      size_t act_scale_idx = use_per_expert_act_scale ? expert : 0;
      float global_scale_val = fc1_act_global_scale ? fc1_act_global_scale[act_scale_idx] : 1.0f;
      int64_t num_tokens_before_expert = expert_first_token_offset[expert];

      for (int elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
        DataElem in_vec;
        cutlass::arch::global_load<DataElem, sizeof(DataElem)>(in_vec, source_row_ptr + elem_index,
                                                               true);
        if constexpr (need_nvfp4_quant || need_mxfp8_quant) {
          auto res =
              quantizePackedFPXValue<InputActivationsType, ExpandedActivationsType, DataElem,
                                     VecSize, DISABLE_FP4_QUANT_FAST_MATH, NVFP4_4OVER6_CONFIG>(
                  in_vec, global_scale_val, num_tokens_before_expert, expert, permuted_row,
                  elem_index, padded_hidden_size, fc1_act_sf_flat,
                  is_nvfp4 ? TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4
                           : TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX);
          static_assert(sizeof(res) == sizeof(*dest_row_ptr),
                        "Quantized value must be the same size as the output");
          auto out_vec = cutlass::platform::bit_cast<OutputElem>(res);
          cutlass::arch::global_store<OutputElem, sizeof(OutputElem)>(
              out_vec, dest_row_ptr + elem_index, true);
        } else {
          assert(act_scale_idx == 0 &&
                 "Cannot use per-expert act scale for pre-quantized activations");
          writeSF<VecSize, ELEM_PER_THREAD>(
              num_tokens_before_expert, expert, source_row, permuted_row, elem_index,
              padded_hidden_size, fc1_act_sf_flat, input_sf, swizzled_input_sf, hidden_size);
          auto out_vec = cutlass::platform::bit_cast<OutputElem>(in_vec);
          cutlass::arch::global_store<OutputElem, sizeof(OutputElem)>(
              out_vec, dest_row_ptr + elem_index, true);
        }
      }

      // Pad zeros in the extra SFs along the K dimension, we do this to ensure there are no nan
      // values in the padded SF atom Use VecSize per thread since we are just writing out zeros so
      // every thread can process a whole vector
      size_t padding_start_offset = hidden_size / VecSize + start_offset;
      size_t padding_elems_in_col = padded_hidden_size / VecSize;
      for (int64_t elem_index = padding_start_offset; elem_index < padding_elems_in_col;
           elem_index += stride) {
        writeSF<VecSize, VecSize>(num_tokens_before_expert, expert, /*source_row*/ -1, permuted_row,
                                  elem_index, padded_hidden_size, fc1_act_sf_flat,
                                  /* input_sf */ nullptr);  // Pass nulltpr input_sf so we write 0
      }
    } else if constexpr (PRE_QUANT_AWQ) {
      static_assert(!is_nvfp4 && !is_mxfp8, "NVFP4 and MXFP8 are not supported for AWQ");
      static_assert(!std::is_same_v<InputActivationsType, ExpandedActivationsType>,
                    "Input and output types must be different for AWQ");
      for (int elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
        DataElem frag_elems;
        cutlass::arch::global_load<DataElem, sizeof(DataElem)>(frag_elems,
                                                               source_row_ptr + elem_index, true);

        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < ELEM_PER_THREAD; e++) {
          frag_elems[e] = frag_elems[e] * prequant_scales[elem_index * ELEM_PER_THREAD + e];
        }

        auto out_vec = arrayConvert<DataElem, OutputElem>(frag_elems);
        cutlass::arch::global_store<OutputElem, sizeof(OutputElem)>(
            out_vec, dest_row_ptr + elem_index, true);
      }
    } else if constexpr (need_per_token_fp8_quant) {
      using AmaxOp = AbsMaxOp<InputActivationsType>;
      typename AmaxOp::Accum thread_amax = AmaxOp::zero();
      for (int elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
        auto input_value = source_row_ptr[elem_index];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < ELEM_PER_THREAD; ++i) {
          thread_amax = AmaxOp::update(thread_amax, input_value[i]);
        }
      }

      using BlockReduce = cub::BlockReduce<float, EXPAND_THREADS_PER_BLOCK>;
      __shared__ typename BlockReduce::TempStorage reduce_storage;
      __shared__ float shared_token_quant_scale;
      float const row_amax =
          BlockReduce(reduce_storage).Reduce(AmaxOp::to_float(thread_amax), FloatMaxOp{});
      if (threadIdx.x == 0) {
        float const quant = computeSafeFP8QuantScale(row_amax);
        float residual = 1.0f;
        if (fp8_expert_residual_scale) {
          int const expert = permuted_token_selected_experts[permuted_row];
          residual = fp8_expert_residual_scale[expert];
        }
        shared_token_quant_scale = quant;
        fp8_token_dequant_scale[permuted_row] = (1.0f / quant) * residual;
      }
      __syncthreads();

      for (int elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
        auto input_value = arrayConvert<DataElem, cutlass::Array<float, ELEM_PER_THREAD>>(
            source_row_ptr[elem_index]);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < ELEM_PER_THREAD; ++i) {
          input_value[i] *= shared_token_quant_scale;
        }
        dest_row_ptr[elem_index] =
            arrayConvert<cutlass::Array<float, ELEM_PER_THREAD>, OutputElem>(input_value);
      }
    } else {
      for (int elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
        DataElem in_vec;
        cutlass::arch::global_load<DataElem, sizeof(DataElem)>(in_vec, source_row_ptr + elem_index,
                                                               true);
        auto out_vec = cutlass::platform::bit_cast<OutputElem>(in_vec);
        cutlass::arch::global_store<OutputElem, sizeof(OutputElem)>(
            out_vec, dest_row_ptr + elem_index, true);
      }
    }

    if (permuted_scales && threadIdx.x == 0) {
      int64_t const source_k_idx = source_row * k + source_k_rank;
      permuted_scales[permuted_row] = unpermuted_scales ? unpermuted_scales[source_k_idx] : 1.0f;
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  // N-dim SF padding (zeroing extra token rows beyond tokens_to_expert up to MinNDimAlignment)
  // is intentionally omitted. The CUTLASS grouped GEMM sets gemm_m = tokens_to_expert per expert
  // and never reads scale factors for rows beyond that. The N-dim padding rows don't correspond
  // to any valid MMA tiles, so their content doesn't affect correctness.
  // K-dim SF padding (above, inside the per-token loop) is still required because MMA tiles may
  // straddle the inter_size boundary within valid rows.
}

#ifdef ENABLE_FP4
static_assert(kFp4ElemsPerVec * sizeof_bits<Fp4Type>::value == 8 * static_cast<int>(sizeof(uint4)));
static_assert(kSfsPerGroup * sizeof(TmaWarpSpecializedGroupedGemmInput::ElementSF) ==
              sizeof(uint32_t));
static_assert(TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentNVFP4 /
                      TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaleVectorSize %
                      kSfsPerGroup ==
                  0,
              "The K padding of the SF rows must hold whole groups");

// Row expansion for NVFP4 input that is already quantized. The expansion is a pure gather of the
// FP4 rows and their scale factors (SFs), so it copies with few and wide accesses:
// - Each CTA copies a contiguous run of permuted rows. All threads share the run's 16-byte vectors.
// - Each row's source row, expert, and SF offsets are looked up once and shared via shared memory.
// - SFs are copied a K group (4 SFs) at a time, since the SFs of one K group of the 128x4 swizzled
//   atom are contiguous.
// expandPrequantizedFp4RowsKernelLauncher checks the alignment this needs.
__global__ void expandPrequantizedFp4RowsKernel(
    Fp4Type const* unpermuted_input, Fp4Type* permuted_output, float const* unpermuted_scales,
    float* permuted_scales, int const* permuted_row_to_unpermuted_row, int64_t const num_tokens,
    int64_t const hidden_size, int64_t const k, int64_t const* expert_first_token_offset,
    TmaWarpSpecializedGroupedGemmInput::ElementSF* fc1_act_sf_flat,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* input_sf, bool const swizzled_input_sf,
    int64_t const num_experts_per_node) {
  using ElementSF = TmaWarpSpecializedGroupedGemmInput::ElementSF;
  constexpr int VecSize = TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaleVectorSize;
  constexpr int rows_per_step = EXPAND_THREADS_PER_BLOCK;

  __shared__ int64_t step_source_row[rows_per_step];
  __shared__ int64_t step_sf_expert_offset[rows_per_step];
  __shared__ int step_row_in_expert[rows_per_step];

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  int64_t const padded_hidden_size = TmaWarpSpecializedGroupedGemmInput::alignToSfDim(
      hidden_size, TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentNVFP4);
  int const num_sf_cols = static_cast<int>(hidden_size / VecSize);
  int const num_padded_sf_cols = static_cast<int>(padded_hidden_size / VecSize);
  int const sf_groups_per_row = num_padded_sf_cols / kSfsPerGroup;
  int const vecs_per_row = static_cast<int>(hidden_size / kFp4ElemsPerVec);
  auto const* input_vecs = reinterpret_cast<uint4 const*>(unpermuted_input);
  auto* output_vecs = reinterpret_cast<uint4*>(permuted_output);
  auto const input_sf_layout =
      swizzled_input_sf ? QuantizationSFLayout::SWIZZLED_128x4 : QuantizationSFLayout::LINEAR;
  // A LINEAR input SF row holds num_sf_cols SFs, so its groups are 4-byte aligned only if
  // num_sf_cols is a multiple of the group size. SWIZZLED_128x4 groups always are.
  bool const input_sf_groups_aligned = swizzled_input_sf || num_sf_cols % kSfsPerGroup == 0;
  auto const sf_scaling_type = TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4;

  int64_t const num_valid_tokens = expert_first_token_offset[num_experts_per_node];
  int64_t const rows_per_block =
      tensorrt_llm::common::ceilDiv(num_valid_tokens, static_cast<int64_t>(gridDim.x));
  int64_t const row_begin = std::min(blockIdx.x * rows_per_block, num_valid_tokens);
  int64_t const row_end = std::min(row_begin + rows_per_block, num_valid_tokens);

  for (int64_t step_begin = row_begin; step_begin < row_end; step_begin += rows_per_step) {
    int const step_rows =
        static_cast<int>(std::min(static_cast<int64_t>(rows_per_step), row_end - step_begin));
    __syncthreads();  // The previous step is done with the shared row tables
    if (threadIdx.x < step_rows) {
      int64_t const permuted_row = step_begin + threadIdx.x;
      int64_t const unpermuted_row = permuted_row_to_unpermuted_row[permuted_row];
      int64_t const source_row = unpermuted_row % num_tokens;
      int64_t const expert = findTotalEltsLessThanTarget(expert_first_token_offset,
                                                         num_experts_per_node, permuted_row + 1) -
                             1;
      int64_t const num_tokens_before_expert = expert_first_token_offset[expert];
      step_source_row[threadIdx.x] = source_row;
      step_sf_expert_offset[threadIdx.x] = getOffsetActivationSF(
          expert, num_tokens_before_expert, padded_hidden_size, sf_scaling_type);
      step_row_in_expert[threadIdx.x] = static_cast<int>(permuted_row - num_tokens_before_expert);
      if (permuted_scales) {
        int64_t const source_k_idx = source_row * k + unpermuted_row / num_tokens;
        permuted_scales[permuted_row] = unpermuted_scales ? unpermuted_scales[source_k_idx] : 1.0f;
      }
    }
    __syncthreads();

    // Consecutive threads copy consecutive 16-byte vectors of the run
    int const step_vecs = step_rows * vecs_per_row;
    for (int index = threadIdx.x; index < step_vecs; index += EXPAND_THREADS_PER_BLOCK) {
      int const row = index / vecs_per_row;
      int const vec = index - row * vecs_per_row;
      output_vecs[(step_begin + row) * vecs_per_row + vec] =
          input_vecs[step_source_row[row] * vecs_per_row + vec];
    }

    // Consecutive threads copy the same SF group of consecutive rows, which are adjacent in the
    // swizzled atom. SFs past hidden_size are the zero padding along K.
    int const step_sf_groups = step_rows * sf_groups_per_row;
    for (int index = threadIdx.x; index < step_sf_groups; index += EXPAND_THREADS_PER_BLOCK) {
      int const sf_col = index / step_rows * kSfsPerGroup;
      int const row = index % step_rows;
      auto* sf_out = cvt_quant_get_sf_out_offset<ElementSF, 1>(
          std::nullopt /* batchIdx */, step_row_in_expert[row], sf_col, std::nullopt /* numRows */,
          num_padded_sf_cols, fc1_act_sf_flat + step_sf_expert_offset[row],
          QuantizationSFLayout::SWIZZLED_128x4);
      if (!sf_out) {
        continue;
      }
      uint32_t sf_group = 0;
      if (input_sf && sf_col < num_sf_cols) {
        // num_sf_cols is the row stride of a LINEAR input SF (no K padding); SWIZZLED_128x4 rounds
        // it up itself.
        auto const* sf_in = cvt_quant_get_sf_out_offset<ElementSF, 1>(
            std::nullopt /* batchIdx */, step_source_row[row], sf_col, std::nullopt /* numRows */,
            num_sf_cols, const_cast<ElementSF*>(input_sf), input_sf_layout);
        int const num_sfs = std::min(static_cast<int>(kSfsPerGroup), num_sf_cols - sf_col);
        if (num_sfs == kSfsPerGroup && input_sf_groups_aligned) {
          sf_group = *reinterpret_cast<uint32_t const*>(sf_in);
        } else {
          for (int i = 0; i < num_sfs; i++) {
            sf_group |= static_cast<uint32_t>(sf_in[i]) << (8 * i);
          }
        }
      }
      *reinterpret_cast<uint32_t*>(sf_out) = sf_group;
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  // N-dim SF padding is intentionally omitted here as well; see expandInputRowsKernel above.
}

inline void expandPrequantizedFp4RowsKernelLauncher(
    Fp4Type const* unpermuted_input, Fp4Type* permuted_output, float const* unpermuted_scales,
    float* permuted_scales, int const* permuted_row_to_unpermuted_row, int64_t const num_rows,
    int64_t const hidden_size, int const k, int const num_experts_per_node,
    QuantParams const& quant_params, int64_t* expert_first_token_offset,
    TmaWarpSpecializedGroupedGemmInput::ElementSF* fc1_act_sf_flat,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* input_sf, bool const swizzled_input_sf,
    bool enable_pdl, cudaStream_t stream) {
  using ElementSF = TmaWarpSpecializedGroupedGemmInput::ElementSF;
  auto const is_aligned = [](void const* ptr, size_t alignment) {
    return reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
  };
  size_t const sf_group_bytes = kSfsPerGroup * sizeof(ElementSF);
  // Pre-quantized NVFP4 expansion only gathers FP4 rows and input_sf without reading
  // fc1.act_global_scale. Do not reject 1-D fc1.act_global_scale (use_per_expert_act_scale):
  // callers may pass a broadcast [num_experts_per_node] tensor, and checking values would sync.
  TLLM_CHECK_WITH_INFO(quant_params.fp4.fc1.weight_block_scale,
                       "NVFP4 block scaling is expected for FP4xFP4");
  TLLM_CHECK_WITH_INFO(
      hidden_size % kFp4ElemsPerVec == 0,
      "Pre-quantized NVFP4 MoE input needs hidden_size to be a multiple of %d, got %lld",
      kFp4ElemsPerVec, static_cast<long long>(hidden_size));
  TLLM_CHECK_WITH_INFO(
      is_aligned(unpermuted_input, sizeof(uint4)) && is_aligned(permuted_output, sizeof(uint4)),
      "Pre-quantized NVFP4 MoE input and permuted rows must be %zu-byte aligned", sizeof(uint4));
  TLLM_CHECK_WITH_INFO(
      fc1_act_sf_flat && is_aligned(fc1_act_sf_flat, sf_group_bytes) &&
          is_aligned(input_sf, sf_group_bytes),
      "Pre-quantized NVFP4 MoE input and FC1 scale factors must be %zu-byte aligned",
      sf_group_bytes);

  auto* func = &expandPrequantizedFp4RowsKernel;
  static int64_t const smCount = tensorrt_llm::common::getMultiProcessorCount();
  static int32_t const maxBlocksPerSM = [&]() {
    int numBlocks = 0;
    check_cuda_error(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, func,
                                                                   EXPAND_THREADS_PER_BLOCK, 0));
    return numBlocks;
  }();
  int64_t const blocks =
      std::min<int64_t>(smCount * maxBlocksPerSM, std::max<int64_t>(num_rows * k, 1));
  int32_t const threads = EXPAND_THREADS_PER_BLOCK;

  cudaLaunchConfig_t config;
  config.gridDim = static_cast<unsigned int>(blocks);
  config.blockDim = threads;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, func, unpermuted_input, permuted_output, unpermuted_scales,
                     permuted_scales, permuted_row_to_unpermuted_row, num_rows, hidden_size,
                     static_cast<int64_t>(k), expert_first_token_offset, fc1_act_sf_flat, input_sf,
                     swizzled_input_sf, static_cast<int64_t>(num_experts_per_node));
}
#endif

// Named functors instead of generic lambdas: the MSVC host compiler of the Windows port
// fails on the nested generic lambdas of the original dispatch (Windows ARM64 port).
template <class InputActivationsType, class ExpandedActivationsType>
struct NVFP4ExpandInputRowsKernelSelector {
  template <class DisableFP4QuantFastMathTag, class NVFP4ConfigTag>
  auto operator()(DisableFP4QuantFastMathTag, NVFP4ConfigTag) const {
    return &expandInputRowsKernel<InputActivationsType, ExpandedActivationsType,
                                  TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4,
                                  false, DisableFP4QuantFastMathTag::value, NVFP4ConfigTag>;
  }
};

template <class InputActivationsType, class ExpandedActivationsType>
void expandInputRowsKernelLauncher(
    InputActivationsType const* unpermuted_input, ExpandedActivationsType* permuted_output,
    float const* unpermuted_scales, float* permuted_scales,
    int const* permuted_row_to_unpermuted_row, int const* permuted_token_selected_experts,
    int64_t const num_rows, int64_t const hidden_size, int const k, int const num_experts_per_node,
    QuantParams const& quant_params, bool use_per_expert_act_scale,
    int64_t* expert_first_token_offset,
    TmaWarpSpecializedGroupedGemmInput::ElementSF* fc1_act_sf_flat,
    TmaWarpSpecializedGroupedGemmInput::ElementSF const* input_sf, bool const swizzled_input_sf,
    void const* prequant_scales, float* fp8_token_dequant_scale,
    float const* fp8_expert_residual_scale, float const** fp8_token_scale_ptr_array,
    bool enable_pdl, cudaStream_t stream) {
#ifdef ENABLE_FP4
  TLLM_CHECK_WITH_INFO((std::is_same_v<ExpandedActivationsType, Fp4Type> && fc1_act_sf_flat) ||
                           !use_per_expert_act_scale,
                       "Per-expert act scale for FC1 is only supported for NVFP4 activations");
#endif

  TLLM_CHECK_WITH_INFO(((hidden_size * std::min(sizeof_bits<InputActivationsType>::value,
                                                sizeof_bits<ExpandedActivationsType>::value)) %
                        128) == 0,
                       "hidden_size %ld rows are not a multiple of 16B; expandInputRowsKernel "
                       "requires 16B-aligned rows",
                       hidden_size);
  TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(unpermuted_input) % 16 == 0 &&
                           reinterpret_cast<uintptr_t>(permuted_output) % 16 == 0,
                       "expandInputRowsKernel input/output pointers must be 16B-aligned");

  static int64_t const smCount = tensorrt_llm::common::getMultiProcessorCount();
  // Note: Launching 8 blocks per SM can fully leverage the memory bandwidth (tested on B200).
  // N-dim SF padding has been removed (CUTLASS grouped GEMM never reads beyond
  // tokens_to_expert), so the grid is driven purely by the expanded token count.
  int64_t const blocks = std::min(smCount * 8, std::max(num_rows * k, int64_t{1}));
  int64_t const threads = EXPAND_THREADS_PER_BLOCK;

  auto func = [&]() {
#ifdef ENABLE_FP8
    // Always MXFP8
    if constexpr (std::is_same_v<ExpandedActivationsType, __nv_fp8_e4m3> &&
                  !std::is_same_v<InputActivationsType, __nv_fp8_e4m3>) {
      bool const use_per_token_fp8_quant = fp8_token_dequant_scale != nullptr;
      TLLM_CHECK_WITH_INFO(quant_params.mxfp8_mxfp4.fc1.weight_block_scale ||
                               quant_params.mxfp8_mxfp8.fc1.weight_block_scale || prequant_scales ||
                               use_per_token_fp8_quant,
                           "MXFP8 block scaling, prequant_scales or FP8 token scale output "
                           "parameters not provided");
      return prequant_scales
                 ? &expandInputRowsKernel<
                       InputActivationsType, ExpandedActivationsType,
                       TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE, true>
             : use_per_token_fp8_quant
                 ? &expandInputRowsKernel<
                       InputActivationsType, ExpandedActivationsType,
                       TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE, false>
                 : &expandInputRowsKernel<
                       InputActivationsType, ExpandedActivationsType,
                       TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX, false>;
    }
    // Could be either regular FP8 or MXFP8
    else if constexpr (std::is_same_v<ExpandedActivationsType, __nv_fp8_e4m3> &&
                       std::is_same_v<InputActivationsType, __nv_fp8_e4m3>) {
      TLLM_CHECK_WITH_INFO(!prequant_scales, "FP8 is not supported for AWQ");
      return (quant_params.mxfp8_mxfp4.fc1.weight_block_scale ||
              quant_params.mxfp8_mxfp8.fc1.weight_block_scale)
                 ? &expandInputRowsKernel<
                       InputActivationsType, ExpandedActivationsType,
                       TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX, false>
                 : &expandInputRowsKernel<
                       InputActivationsType, ExpandedActivationsType,
                       TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE, false>;
    } else
#endif
#ifdef ENABLE_FP4
        if constexpr (std::is_same_v<ExpandedActivationsType, Fp4Type>) {
      TLLM_CHECK_WITH_INFO(quant_params.fp4.fc1.weight_block_scale,
                           "NVFP4 block scaling is expected for FP4xFP4");
      TLLM_CHECK_WITH_INFO(!prequant_scales, "NVFP4 is not supported for AWQ");
      static_assert(
          !std::is_same_v<InputActivationsType, Fp4Type>,
          "Pre-quantized NVFP4 input is expanded by expandPrequantizedFp4RowsKernelLauncher");
      return dispatchNVFP44Over6Config(
          quant_params.fp4.nvfp4_4over6_code,
          NVFP4ExpandInputRowsKernelSelector<InputActivationsType, ExpandedActivationsType>{});
    } else
#endif
    {
      TLLM_CHECK_WITH_INFO(!prequant_scales,
                           "w4afp8 Prequant scales provided for non-FP8 data type");
      return &expandInputRowsKernel<InputActivationsType, ExpandedActivationsType,
                                    TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE,
                                    false>;
    }
  }();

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
  cudaLaunchKernelEx(
      &config, func, unpermuted_input, permuted_output, unpermuted_scales, permuted_scales,
      permuted_row_to_unpermuted_row, permuted_token_selected_experts, num_rows, hidden_size, k,
      quant_params.fp4.fc1.act_global_scale, use_per_expert_act_scale, expert_first_token_offset,
      fc1_act_sf_flat, input_sf, swizzled_input_sf, num_experts_per_node,
      reinterpret_cast<InputActivationsType const*>(prequant_scales), fp8_token_dequant_scale,
      fp8_expert_residual_scale, fp8_token_scale_ptr_array);
}

struct Fp8BlockScaleActOutput {
  __nv_fp8_e4m3* fp8_out = nullptr;
  float* scales = nullptr;
  int64_t scale_leading_dim = 0;
};

// 16B-aligned byte offset from the buffer base to the 1x128 scale region following `rows x cols`
// FP8 activations.
static inline size_t fp8BlockScaleByteOffset(int64_t rows, int64_t cols) {
  return ((static_cast<size_t>(rows) * cols * sizeof(__nv_fp8_e4m3)) + 15) / 16 * 16;
}

static inline size_t fp8BlockScaleRegionBytes(int64_t rows, int64_t cols,
                                              int64_t scale_leading_dim) {
  return fp8BlockScaleByteOffset(rows, cols) +
         static_cast<size_t>(scale_leading_dim) *
             tensorrt_llm::common::ceilDiv(cols, static_cast<int64_t>(128)) * sizeof(float);
}

__device__ inline int64_t fp8BlockScaleExpertPad(int64_t num_tokens_before_expert, int64_t expert) {
  return deep_gemm::compute_padded_offset(num_tokens_before_expert, expert) -
         num_tokens_before_expert;
}

// All lanes of a 128-channel group participate, including in the last partial warp.
template <int LANES>
__device__ __forceinline__ float fp8BlockQuantScale(float amax) {
  static_assert(LANES == 8 || LANES == 16);
  unsigned const group_start = (threadIdx.x & (WARP_SIZE - 1)) & ~(unsigned{LANES} - 1u);
  unsigned const group_mask = ((1u << LANES) - 1u) << group_start;
#pragma unroll
  for (int m = 1; m < LANES; m <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, m, LANES));
  }
  return 448.f / fmaxf(static_cast<float>(static_cast<__nv_bfloat16>(amax)), 1e-10f);
}

constexpr int SCALE_TILE_ROWS = 8;
constexpr int EXPAND_LANES_PER_BLOCK = 8;
constexpr int EXPAND_BLOCKS_PER_TILE = 16;

struct alignas(16) Bf16PairVec {
  __nv_bfloat162 pairs[4];
};

// Keep BF16 pairs packed through the local amax reduction.
__device__ __forceinline__ float quantizeFp8BlockScaleVector(__nv_bfloat16 const* input,
                                                             uint4* output) {
  static_assert(sizeof(Bf16PairVec) == sizeof(uint4));
  auto const* src = reinterpret_cast<uint4 const*>(input);
  uint4 const in0 = src[0];
  uint4 const in1 = src[1];
  auto const lo = cutlass::platform::bit_cast<Bf16PairVec>(in0);
  auto const hi = cutlass::platform::bit_cast<Bf16PairVec>(in1);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
  __nv_bfloat162 v = __float2bfloat162_rn(0.f);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v = __hmax2(v, __hmax2(__habs2(lo.pairs[i]), __habs2(hi.pairs[i])));
  }
  float const local_amax = __bfloat162float(__hmax(v.x, v.y));
#else
  float local_amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    local_amax = fmaxf(local_amax, fabsf(__bfloat162float(lo.pairs[i].x)));
    local_amax = fmaxf(local_amax, fabsf(__bfloat162float(lo.pairs[i].y)));
    local_amax = fmaxf(local_amax, fabsf(__bfloat162float(hi.pairs[i].x)));
    local_amax = fmaxf(local_amax, fabsf(__bfloat162float(hi.pairs[i].y)));
  }
#endif
  float const scale = fp8BlockQuantScale<EXPAND_LANES_PER_BLOCK>(local_amax);
  float2 values[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = make_float2(__bfloat162float(lo.pairs[i].x) * scale,
                            __bfloat162float(lo.pairs[i].y) * scale);
    values[i + 4] = make_float2(__bfloat162float(hi.pairs[i].x) * scale,
                                __bfloat162float(hi.pairs[i].y) * scale);
  }
  *output = fp32_vec_to_e4m3(values);
  return scale;
}

// Coalesce scale stores across rows within each expert.
__device__ __forceinline__ void storeFp8BlockScaleTile(Fp8BlockScaleActOutput out,
                                                       float const smem_scales[][SCALE_TILE_ROWS],
                                                       int64_t const* scale_rows, int tile_rows,
                                                       int kb_begin, int kb_count) {
  __syncthreads();
  for (int idx = threadIdx.x; idx < kb_count * SCALE_TILE_ROWS; idx += blockDim.x) {
    int const r = idx % SCALE_TILE_ROWS;
    int const kb_local = idx / SCALE_TILE_ROWS;
    if (r < tile_rows) {
      out.scales[(kb_begin + kb_local) * out.scale_leading_dim + scale_rows[r]] =
          smem_scales[kb_local][r];
    }
  }
  __syncthreads();  // Wait before reusing shared-memory scales and row offsets.
}

static inline int64_t fp8BlockScaleLeadingDim(int64_t rows, int64_t num_experts_per_node) {
  return deep_gemm::compute_padded_offset(std::max<int64_t>(rows, 1), num_experts_per_node);
}

static inline void runBlockScaleMoeGemm(
    kernels::fp8_blockscale_gemm::CutlassFp8BlockScaleGemmRunnerInterface& runner,
    void* gemm_output, void const* input, void const* weights,
    int64_t const* expert_first_token_offset, int64_t num_experts_per_node, int64_t expected_m,
    int shape_n, int shape_k, int64_t expanded_num_rows, int64_t cols, float const* weight_scales,
    cudaStream_t stream) {
  if (!runner.isActivationPrequantized()) {
    runner.moeGemm(gemm_output, input, weights, expert_first_token_offset, num_experts_per_node,
                   expected_m, shape_n, shape_k, stream, nullptr, weight_scales);
    return;
  }
  int64_t const packed_rows = std::max<int64_t>(expanded_num_rows, 1);
  int64_t const scale_leading_dim = fp8BlockScaleLeadingDim(packed_rows, num_experts_per_node);
  auto const* fp8_a = reinterpret_cast<__nv_fp8_e4m3 const*>(input);
  auto const* scales_a = reinterpret_cast<float const*>(reinterpret_cast<char const*>(input) +
                                                        fp8BlockScaleByteOffset(packed_rows, cols));
  runner.moeGemmPrequantized(gemm_output, fp8_a, weights, expert_first_token_offset,
                             num_experts_per_node, expected_m, packed_rows, scale_leading_dim,
                             shape_n, shape_k, stream, scales_a, weight_scales);
}

struct Fp8BlockScaleRouting {
  float const* unpermuted_scales;
  float* permuted_scales;
  int const* permuted_to_unpermuted;
  int64_t const* expert_first_token_offset;
  int num_tokens;
  int k;
  int num_experts;

  // The permutation encodes k_rank * num_tokens + token, while router scales are [token, k_rank].
  __device__ void prepareRows(int64_t tile_begin, int tile_rows, int32_t* source_rows,
                              int64_t* scale_rows) const {
    int const tid = threadIdx.x;
    if (tid < tile_rows) {
      int64_t const row = tile_begin + tid;
      int const unpermuted_row = permuted_to_unpermuted[row];
      int const source_row = unpermuted_row % num_tokens;
      int64_t const expert =
          findTotalEltsLessThanTarget(expert_first_token_offset, num_experts, row + 1) - 1;
      source_rows[tid] = source_row;
      scale_rows[tid] = row + fp8BlockScaleExpertPad(expert_first_token_offset[expert], expert);
      if (permuted_scales && blockIdx.y == 0) {
        permuted_scales[row] = unpermuted_scales
                                   ? unpermuted_scales[static_cast<int64_t>(source_row) * k +
                                                       unpermuted_row / num_tokens]
                                   : 1.f;
      }
    }
    __syncthreads();
  }
};

__global__ void quantizeTokensFp8BlockScaleKernel(__nv_bfloat16 const* input, uint4* temp_fp8,
                                                  float* temp_scales, int64_t num_groups) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  int const groups_per_block = blockDim.x / EXPAND_LANES_PER_BLOCK;
  int const lane = threadIdx.x % EXPAND_LANES_PER_BLOCK;
  for (int64_t group_idx = static_cast<int64_t>(blockIdx.x) * groups_per_block +
                           threadIdx.x / EXPAND_LANES_PER_BLOCK;
       group_idx < num_groups; group_idx += static_cast<int64_t>(gridDim.x) * groups_per_block) {
    int64_t const vec = group_idx * EXPAND_LANES_PER_BLOCK + lane;
    float const scale = quantizeFp8BlockScaleVector(input + vec * 16, temp_fp8 + vec);
    if (lane == 0) {
      temp_scales[group_idx] = 1.f / scale;
    }
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void expandPrequantizedFp8BlockScaleKernel(uint4 const* temp_fp8,
                                                      float const* temp_scales,
                                                      Fp8BlockScaleActOutput out,
                                                      Fp8BlockScaleRouting routing,
                                                      int num_k_blocks) {
  constexpr int ROWS_PER_TILE = SCALE_TILE_ROWS;
  __shared__ int32_t source_rows[ROWS_PER_TILE];
  __shared__ int64_t scale_rows[ROWS_PER_TILE];
  int const tid = threadIdx.x;
  int const warp_id = tid / WARP_SIZE;
  int const lane = tid % WARP_SIZE;
  int const warps_per_block = blockDim.x / WARP_SIZE;
  int64_t const vec_cols = static_cast<int64_t>(num_k_blocks) * EXPAND_LANES_PER_BLOCK;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  int64_t const num_valid_tokens = routing.expert_first_token_offset[routing.num_experts];
  for (int64_t tile = blockIdx.x; tile * ROWS_PER_TILE < num_valid_tokens; tile += gridDim.x) {
    int64_t const tile_begin = tile * ROWS_PER_TILE;
    int const tile_rows = min(int64_t{ROWS_PER_TILE}, num_valid_tokens - tile_begin);
    routing.prepareRows(tile_begin, tile_rows, source_rows, scale_rows);

    for (int r = warp_id; r < tile_rows; r += warps_per_block) {
      auto const* src = temp_fp8 + source_rows[r] * vec_cols;
      auto* dst = reinterpret_cast<uint4*>(out.fp8_out) + (tile_begin + r) * vec_cols;
      for (int vec = lane; vec < vec_cols; vec += WARP_SIZE) {
        dst[vec] = src[vec];
      }
    }
    // Transpose row-major scratch scales into the padded MN-major GEMM layout.
    for (int idx = tid; idx < num_k_blocks * ROWS_PER_TILE; idx += blockDim.x) {
      int const r = idx % ROWS_PER_TILE;
      int const kb = idx / ROWS_PER_TILE;
      if (r < tile_rows) {
        out.scales[kb * out.scale_leading_dim + scale_rows[r]] =
            temp_scales[static_cast<int64_t>(source_rows[r]) * num_k_blocks + kb];
      }
    }
    if ((tile + gridDim.x) * ROWS_PER_TILE < num_valid_tokens) __syncthreads();
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <int ROWS_PER_TILE>
__global__ void expandInputRowsFp8BlockScaleKernel(__nv_bfloat16 const* input,
                                                   Fp8BlockScaleActOutput out,
                                                   Fp8BlockScaleRouting routing, int num_k_blocks) {
  constexpr int BLOCKS_PER_TILE = EXPAND_BLOCKS_PER_TILE;
  __shared__ int32_t source_rows[ROWS_PER_TILE];
  __shared__ int64_t scale_rows[ROWS_PER_TILE];
  __shared__ float smem_scales[ROWS_PER_TILE > 1 ? BLOCKS_PER_TILE : 1][ROWS_PER_TILE];
  int const kb_begin = blockIdx.y * BLOCKS_PER_TILE;
  int const kb_local = threadIdx.x / EXPAND_LANES_PER_BLOCK;
  int const kb = kb_begin + kb_local;
  int64_t const vec_cols = static_cast<int64_t>(num_k_blocks) * EXPAND_LANES_PER_BLOCK;

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  int64_t const num_valid_tokens = routing.expert_first_token_offset[routing.num_experts];
  for (int64_t tile = blockIdx.x; tile * ROWS_PER_TILE < num_valid_tokens; tile += gridDim.x) {
    int64_t const tile_begin = tile * ROWS_PER_TILE;
    int const tile_rows = min(int64_t{ROWS_PER_TILE}, num_valid_tokens - tile_begin);
    routing.prepareRows(tile_begin, tile_rows, source_rows, scale_rows);

    if (kb < num_k_blocks) {
      int const vec = kb_begin * EXPAND_LANES_PER_BLOCK + threadIdx.x;
      for (int r = 0; r < tile_rows; ++r) {
        auto const* src = input + (source_rows[r] * vec_cols + vec) * 16;
        auto* dst = reinterpret_cast<uint4*>(out.fp8_out) + (tile_begin + r) * vec_cols + vec;
        float const scale = quantizeFp8BlockScaleVector(src, dst);
        if (threadIdx.x % EXPAND_LANES_PER_BLOCK == 0) {
          if constexpr (ROWS_PER_TILE == 1) {
            out.scales[kb * out.scale_leading_dim + scale_rows[0]] = 1.f / scale;
          } else {
            smem_scales[kb_local][r] = 1.f / scale;
          }
        }
      }
    }
    if constexpr (ROWS_PER_TILE == 1) {
      if (tile + gridDim.x < num_valid_tokens) __syncthreads();
    } else {
      storeFp8BlockScaleTile(out, smem_scales, scale_rows, tile_rows, kb_begin,
                             min(BLOCKS_PER_TILE, num_k_blocks - kb_begin));
    }
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

void expandInputRowsFp8BlockScaleKernelLauncher(
    __nv_bfloat16 const* unpermuted_input, Fp8BlockScaleActOutput fp8_block_scale_out,
    float const* unpermuted_scales, float* permuted_scales,
    int const* permuted_row_to_unpermuted_row, int64_t const num_rows, int64_t const hidden_size,
    int const k, int const num_experts_per_node, int64_t* expert_first_token_offset,
    void* scratch_buf, int ep_size, bool enable_pdl, cudaStream_t stream) {
  if (num_rows == 0) return;
  TLLM_CHECK_WITH_INFO(hidden_size % 128 == 0,
                       "Fused FC1 activation quant requires hidden_size %% 128 == 0.");
  TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(unpermuted_input) % 16 == 0 &&
                           reinterpret_cast<uintptr_t>(fp8_block_scale_out.fp8_out) % 16 == 0,
                       "expandInputRowsFp8BlockScaleKernel pointers must be 16B-aligned");
  int const smCount = tensorrt_llm::common::getMultiProcessorCount();
  int const num_k_blocks = hidden_size / 128;
  Fp8BlockScaleRouting const routing{unpermuted_scales,
                                     permuted_scales,
                                     permuted_row_to_unpermuted_row,
                                     expert_first_token_offset,
                                     static_cast<int>(num_rows),
                                     k,
                                     num_experts_per_node};
  cudaLaunchConfig_t config{};
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;

  bool const use_two_step =
      (scratch_buf != nullptr) && (ep_size == 1) && (k >= 2) && (num_rows >= 64);
  if (use_two_step) {
    // Reuse the idle FC2 output buffer. T*H FP8 values plus T*H/128 scales fit in its BF16
    // allocation.
    TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(scratch_buf) % 16 == 0,
                         "expandInputRowsFp8BlockScaleKernel scratch_buf must be 16B-aligned");
    auto* temp_fp8 = static_cast<uint4*>(scratch_buf);
    auto* temp_scales = reinterpret_cast<float*>(temp_fp8 + num_rows * (hidden_size / 16));
    int64_t const num_groups = num_rows * num_k_blocks;
    constexpr int QUANT_THREADS = 256;
    constexpr int QUANT_GROUPS_PER_BLOCK = QUANT_THREADS / EXPAND_LANES_PER_BLOCK;
    config.blockDim = QUANT_THREADS;
    config.gridDim =
        std::min<int64_t>(ceilDiv(num_groups, int64_t{QUANT_GROUPS_PER_BLOCK}), smCount * 16);
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, quantizeTokensFp8BlockScaleKernel, unpermuted_input,
                                       temp_fp8, temp_scales, num_groups));
    config.blockDim = 128;
    config.gridDim =
        std::min<int64_t>(ceilDiv(num_rows * k, int64_t{SCALE_TILE_ROWS}), smCount * 16);
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, expandPrequantizedFp8BlockScaleKernel, temp_fp8,
                                       temp_scales, fp8_block_scale_out, routing, num_k_blocks));
  } else {
    bool const single_row = num_rows * k / ep_size < 256;
    int64_t const tiles =
        single_row ? num_rows * k : ceilDiv(num_rows * k, int64_t{SCALE_TILE_ROWS});
    config.blockDim = EXPAND_BLOCKS_PER_TILE * EXPAND_LANES_PER_BLOCK;
    config.gridDim =
        dim3(std::min<int64_t>(tiles, smCount * 8), ceilDiv(num_k_blocks, EXPAND_BLOCKS_PER_TILE));
    auto* func = single_row ? &expandInputRowsFp8BlockScaleKernel<1>
                            : &expandInputRowsFp8BlockScaleKernel<SCALE_TILE_ROWS>;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, func, unpermuted_input, fp8_block_scale_out,
                                       routing, num_k_blocks));
  }
}

template <class T>
__global__ void padEmptyFp8BlockScaleMoeInputKernel(T* permuted_input,
                                                    int64_t const* expert_first_token_offset,
                                                    int64_t* gemm_expert_first_token_offset,
                                                    int num_experts_per_node, int64_t hidden_size,
                                                    Fp8BlockScaleActOutput fused_out) {
  for (int index = threadIdx.x; index <= num_experts_per_node; index += blockDim.x) {
    gemm_expert_first_token_offset[index] = expert_first_token_offset[index];
  }

  if (expert_first_token_offset[num_experts_per_node] != 0) {
    return;
  }

  if (fused_out.fp8_out != nullptr) {
    for (int64_t index = threadIdx.x; index < hidden_size; index += blockDim.x) {
      fused_out.fp8_out[index] = __nv_fp8_e4m3(0.f);
    }
    int64_t const scale_row =
        deep_gemm::compute_padded_offset(int64_t{0}, num_experts_per_node - 1);
    for (int64_t kb = threadIdx.x; kb < hidden_size / 128; kb += blockDim.x) {
      fused_out.scales[kb * fused_out.scale_leading_dim + scale_row] = 1.f;
    }
  } else {
    for (int64_t index = threadIdx.x; index < hidden_size; index += blockDim.x) {
      permuted_input[index] = T(0);
    }
  }
  __syncthreads();

  // Assign the zero row to the final local expert. The all-gather/reduce-scatter
  // finalizer ignores it because no real token selected that expert.
  if (threadIdx.x == 0) {
    gemm_expert_first_token_offset[num_experts_per_node] = 1;
  }
}

template <class T>
void padEmptyFp8BlockScaleMoeInput(T* permuted_input, int64_t const* expert_first_token_offset,
                                   int64_t* gemm_expert_first_token_offset,
                                   int num_experts_per_node, int64_t hidden_size,
                                   cudaStream_t stream, Fp8BlockScaleActOutput fused_out = {}) {
  constexpr int threads = 256;
  // Normal stream ordering waits for input expansion even when it uses PDL.
  padEmptyFp8BlockScaleMoeInputKernel<<<1, threads, 0, stream>>>(
      permuted_input, expert_first_token_offset, gemm_expert_first_token_offset,
      num_experts_per_node, hidden_size, fused_out);
}

#define INSTANTIATE_EXPAND_INPUT_ROWS(InputActivationsType, ExpandedActivationsType)               \
  template void expandInputRowsKernelLauncher<InputActivationsType, ExpandedActivationsType>(      \
      InputActivationsType const* unpermuted_input, ExpandedActivationsType* permuted_output,      \
      float const* unpermuted_scales, float* permuted_scales,                                      \
      int const* permuted_row_to_unpermuted_row, int const* permuted_token_selected_experts,       \
      int64_t const num_rows, int64_t const hidden_size, int const k,                              \
      int const num_experts_per_node, QuantParams const& quant_params,                             \
      bool use_per_expert_act_scale, int64_t* expert_first_token_offset,                           \
      TmaWarpSpecializedGroupedGemmInput::ElementSF* fc1_act_sf_flat,                              \
      TmaWarpSpecializedGroupedGemmInput::ElementSF const* input_sf, bool const swizzled_input_sf, \
      void const* prequant_scales, float* fp8_token_dequant_scale,                                 \
      float const* fp8_expert_residual_scale, float const** fp8_token_scale_ptr_array,             \
      bool enable_pdl, cudaStream_t stream)

// Instantiate the data types that are used by the external pytorch op
// INSTANTIATE_EXPAND_INPUT_ROWS(float, float);
// INSTANTIATE_EXPAND_INPUT_ROWS(half, half);
// #ifdef ENABLE_BF16
// INSTANTIATE_EXPAND_INPUT_ROWS(__nv_bfloat16, __nv_bfloat16);
// #endif

// Stream single-use GEMM results to reduce bias cache pollution.
template <class Vec>
__device__ __forceinline__ Vec loadMoeGemmVector(Vec const* ptr) {
  if constexpr (sizeof(Vec) == sizeof(uint4)) {
    return cutlass::platform::bit_cast<Vec>(__ldcs(reinterpret_cast<uint4 const*>(ptr)));
  } else {
    return *ptr;
  }
}

template <class OutputType, class GemmOutputType, class ScaleBiasType>
struct FinalizeMoeRoutingParams {
  static constexpr int VEC =
      128 / std::min(sizeof_bits<OutputType>::value, sizeof_bits<GemmOutputType>::value);

  GemmOutputType const* expanded_permuted_rows;
  OutputType* output;
  ScaleBiasType const* bias;
  float const* scales;
  int const* unpermuted_to_permuted;
  int const* permuted_to_unpermuted;
  int const* token_selected_experts;
  int64_t const* expert_first_token_offset;
  int64_t num_rows;
  int const* num_active_tokens_ptr;
  int64_t padded_cols;
  int64_t unpadded_cols;
  int64_t experts_per_token;
  int num_experts_per_node;
  int start_expert_id;
};

// Each CTA owns one hidden-dimension tile. Warp 0 compacts local routes in increasing k order;
// all threads, including those beyond the last column, participate in the metadata barriers.
template <bool HasBias, bool Vec128, bool NoFilling, class OutputType, class GemmOutputType,
          class ScaleBiasType>
__device__ __forceinline__ void finalizeMoeRoutingRow(
    FinalizeMoeRoutingParams<OutputType, GemmOutputType, ScaleBiasType> const& params, int64_t row,
    int64_t max_perm_rows, int source_k_rank = 0) {
  constexpr int VEC =
      Vec128 ? FinalizeMoeRoutingParams<OutputType, GemmOutputType, ScaleBiasType>::VEC : 1;
  constexpr int K_CHUNK = WARP_SIZE;
  using InputElem = cutlass::Array<GemmOutputType, VEC>;
  using BiasElem = cutlass::Array<ScaleBiasType, VEC>;
  using ComputeElem = cutlass::Array<float, VEC>;
  using OutputElem = cutlass::Array<OutputType, VEC>;

  __shared__ int64_t smem_row_offset[K_CHUNK];
  __shared__ float smem_scale[K_CHUNK];
  __shared__ int smem_expert_id[K_CHUNK];
  __shared__ int smem_valid_k;
  int64_t const vec_col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t const vec_stride = params.padded_cols / VEC;
  bool const in_bounds = vec_col < params.unpadded_cols / VEC;
  auto const* input = reinterpret_cast<InputElem const*>(params.expanded_permuted_rows);
  auto const* bias = reinterpret_cast<BiasElem const*>(params.bias);
  ComputeElem acc;
  acc.fill(0.f);

  for (int64_t k_base = 0; k_base < params.experts_per_token; k_base += K_CHUNK) {
    if (threadIdx.x < WARP_SIZE) {
      int const lane = threadIdx.x;
      int64_t const k_idx = k_base + lane;
      int64_t const k_offset = row * params.experts_per_token + k_idx;
      int const eid = k_idx < params.experts_per_token
                          ? params.token_selected_experts[k_offset] - params.start_expert_id
                          : -1;
      bool valid = eid >= 0 && eid < params.num_experts_per_node;
      bool skip = false;
      if constexpr (NoFilling) {
        unsigned const local_mask = __ballot_sync(0xFFFFFFFFu, valid);
        // Only the first local route owns the all-to-all reduction.
        skip = local_mask && k_base + __ffs(local_mask) - 1 < source_k_rank;
      }
      if (!skip) {
        int perm_row = -1;
        if (valid) {
          perm_row = params.unpermuted_to_permuted[row + k_idx * params.num_rows];
          valid = perm_row >= 0 && perm_row < max_perm_rows;
        }
        unsigned const valid_mask = __ballot_sync(0xFFFFFFFFu, valid);
        if (valid) {
          int const slot = __popc(valid_mask & ((1u << lane) - 1u));
          smem_row_offset[slot] = perm_row * vec_stride;
          smem_scale[slot] = params.scales ? params.scales[k_offset] : 1.f;
          if constexpr (HasBias) smem_expert_id[slot] = eid;
        }
        if (lane == 0) smem_valid_k = __popc(valid_mask);
      } else if (lane == 0) {
        smem_valid_k = -1;
      }
    }
    __syncthreads();
    int const valid_k = smem_valid_k;
    if constexpr (NoFilling) {
      if (valid_k < 0) return;
    }
    if (in_bounds) {
      auto load = [&](int slot) {
        return loadMoeGemmVector(input + smem_row_offset[slot] + vec_col);
      };
      auto accumulate = [&](int slot, InputElem const& in) {
        ComputeElem val = arrayConvert<InputElem, ComputeElem>(in);
        if constexpr (HasBias) {
          auto const& b = bias[smem_expert_id[slot] * vec_stride + vec_col];
          val = val + arrayConvert<BiasElem, ComputeElem>(b);
        }
        float const scale = smem_scale[slot];
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[i] = fmaf(scale, val[i], acc[i]);
        }
      };
      int slot = 0;
      for (; slot + 3 < valid_k; slot += 4) {
        auto const in0 = load(slot);
        auto const in1 = load(slot + 1);
        auto const in2 = load(slot + 2);
        auto const in3 = load(slot + 3);
        accumulate(slot, in0);
        accumulate(slot + 1, in1);
        accumulate(slot + 2, in2);
        accumulate(slot + 3, in3);
      }
      for (; slot < valid_k; ++slot) {
        accumulate(slot, load(slot));
      }
    }
    if (k_base + K_CHUNK < params.experts_per_token) __syncthreads();
  }

  if (in_bounds) {
    auto* dst = params.output + row * params.unpadded_cols + vec_col * VEC;
    if constexpr (std::is_same_v<OutputType, float> && VEC == 8) {
      auto* out = reinterpret_cast<float4*>(dst);
      out[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      out[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    } else {
      auto const result = arrayConvert<ComputeElem, OutputElem>(acc);
      if constexpr (sizeof(OutputElem) == sizeof(uint4)) {
        *reinterpret_cast<uint4*>(dst) = cutlass::platform::bit_cast<uint4>(result);
      } else {
        *reinterpret_cast<OutputElem*>(dst) = result;
      }
    }
  }
}

template <class Params, bool HasBias, bool Vec128>
__global__ void finalizeMoeRoutingKernel(Params params) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  // num_active_tokens_ptr is produced upstream (read after PDL sync). Inactive rows, including
  // stale routing ids, are neither read nor written; live rows without a local expert receive zero.
  int64_t const num_live_rows =
      params.num_active_tokens_ptr == nullptr
          ? params.num_rows
          : max(int64_t{0},
                min(params.num_rows, static_cast<int64_t>(*params.num_active_tokens_ptr)));
  int64_t const max_perm_rows = params.num_rows * params.experts_per_token;
  for (int64_t row = blockIdx.y; row < num_live_rows; row += gridDim.y) {
    finalizeMoeRoutingRow<HasBias, Vec128, false>(params, row, max_perm_rows);
    if (row + gridDim.y < num_live_rows) __syncthreads();
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <class Params, bool HasBias, bool Vec128>
__global__ void finalizeMoeRoutingNoFillingKernel(Params params) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  // The prologue already excluded inactive and remote routes from this prefix.
  int64_t const num_valid_tokens = params.expert_first_token_offset[params.num_experts_per_node];
  int64_t const max_perm_rows = min(num_valid_tokens, params.num_rows * params.experts_per_token);
  for (int64_t perm_row = blockIdx.y; perm_row < num_valid_tokens; perm_row += gridDim.y) {
    int const unpermuted_row = params.permuted_to_unpermuted[perm_row];
    int const num_rows = static_cast<int>(params.num_rows);
    finalizeMoeRoutingRow<HasBias, Vec128, true>(params, unpermuted_row % num_rows, max_perm_rows,
                                                 unpermuted_row / num_rows);
    if (perm_row + gridDim.y < num_valid_tokens) __syncthreads();
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <class Params, bool Vec128>
static auto selectFinalizeMoeRoutingKernel(bool has_bias, bool no_filling) {
  if (has_bias) {
    return no_filling ? &finalizeMoeRoutingNoFillingKernel<Params, true, Vec128>
                      : &finalizeMoeRoutingKernel<Params, true, Vec128>;
  }
  return no_filling ? &finalizeMoeRoutingNoFillingKernel<Params, false, Vec128>
                    : &finalizeMoeRoutingKernel<Params, false, Vec128>;
}

template <class OutputType, class GemmOutputType, class ScaleBiasType>
void finalizeMoeRoutingKernelLauncher(
    GemmOutputType const* expanded_permuted_rows, OutputType* reduced_unpermuted_output,
    ScaleBiasType const* bias, float const* final_scales, int const* unpermuted_row_to_permuted_row,
    int const* permuted_row_to_unpermuted_row, int const* token_selected_experts,
    int64_t const* expert_first_token_offset, int64_t const num_rows,
    int const* num_active_tokens_ptr, int64_t const padded_cols, int64_t const unpadded_cols,
    int64_t const experts_per_token, int64_t const num_experts_per_node,
    MOEParallelismConfig parallelism_config, bool const enable_alltoall, bool enable_pdl,
    cudaStream_t stream) {
  if (num_rows <= 0 || unpadded_cols <= 0) return;
  assert(unpadded_cols <= padded_cols);
  // Apply bias once across TP ranks.
  ScaleBiasType const* bias_ptr = parallelism_config.tp_rank == 0 ? bias : nullptr;
  int const start_expert_id = num_experts_per_node * parallelism_config.ep_rank;
  using Params = FinalizeMoeRoutingParams<OutputType, GemmOutputType, ScaleBiasType>;
  Params const params{expanded_permuted_rows,
                      reduced_unpermuted_output,
                      bias_ptr,
                      final_scales,
                      unpermuted_row_to_permuted_row,
                      permuted_row_to_unpermuted_row,
                      token_selected_experts,
                      expert_first_token_offset,
                      num_rows,
                      num_active_tokens_ptr,
                      padded_cols,
                      unpadded_cols,
                      experts_per_token,
                      static_cast<int>(num_experts_per_node),
                      start_expert_id};

  constexpr int VEC = Params::VEC;
  bool const vec128 = padded_cols % VEC == 0 && unpadded_cols % VEC == 0 &&
                      reinterpret_cast<uintptr_t>(expanded_permuted_rows) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(reduced_unpermuted_output) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(bias_ptr) % 16 == 0;
  int64_t const num_vec_cols = unpadded_cols / (vec128 ? VEC : 1);
  int const threads = num_rows <= 64 && !num_active_tokens_ptr && num_vec_cols >= 128 ? 64 : 128;
  int64_t const h_tiles = ceilDiv(num_vec_cols, threads);
  int64_t row_blocks = num_rows;
  if (num_active_tokens_ptr) {
    int const smCount = tensorrt_llm::common::getMultiProcessorCount();
    row_blocks = std::min(num_rows, std::max<int64_t>(1, (smCount * 8) / h_tiles));
  }
  row_blocks = std::min<int64_t>(row_blocks, 65535);

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(h_tiles, row_blocks);
  config.blockDim = threads;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;

  bool const no_filling = parallelism_config.ep_size > 1 && enable_alltoall;
  auto* func = vec128
                   ? selectFinalizeMoeRoutingKernel<Params, true>(bias_ptr != nullptr, no_filling)
                   : selectFinalizeMoeRoutingKernel<Params, false>(bias_ptr != nullptr, no_filling);
  TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, func, params));
}

#define INSTANTIATE_FINALIZE_MOE_ROUTING(OutputT, GemmOutputT, ScaleBiasT)                  \
  template void finalizeMoeRoutingKernelLauncher<OutputT, GemmOutputT, ScaleBiasT>(         \
      GemmOutputT const* expanded_permuted_rows, OutputT* reduced_unpermuted_output,        \
      ScaleBiasT const* bias, float const* final_scales,                                    \
      int const* unpermuted_row_to_permuted_row, int const* permuted_row_to_unpermuted_row, \
      int const* expert_for_source_row, int64_t const* expert_first_token_offset,           \
      int64_t const num_rows, int const* num_active_tokens_ptr, int64_t const padded_cols,  \
      int64_t const actual_cols, int64_t const experts_per_token,                           \
      int64_t const num_experts_per_node, MOEParallelismConfig parallelism_config,          \
      bool const enable_alltoall, bool enable_pdl, cudaStream_t stream);

// // Instantiate the data types that are used by the external pytorch op
// INSTANTIATE_FINALIZE_MOE_ROUTING(half, half, half);
// INSTANTIATE_FINALIZE_MOE_ROUTING(float, float, float);
// #ifdef ENABLE_BF16
// INSTANTIATE_FINALIZE_MOE_ROUTING(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16);
// #endif

// ============================== Activation Adaptors =================================
template <template <class> class ActFn>
struct IdentityAdaptor {
  constexpr static bool IS_GLU = false;
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = std::numeric_limits<float>::infinity();

  template <class T>
  __device__ T operator()(T const& x) const {
    ActFn<T> fn{};
    return fn(x);
  }
};

template <template <class> class ActFn>
struct GLUAdaptor {
  constexpr static bool IS_GLU = true;
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = std::numeric_limits<float>::infinity();

  template <class T>
  __device__ T operator()(T const& gate, T const& linear) const {
    ActFn<T> fn{};
    return fn(gate) * linear;
  }
};

struct SwigluBiasAdaptor {
  constexpr static bool IS_GLU = true;
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = std::numeric_limits<float>::infinity();

  template <class T>
  __device__ T operator()(T const& gate, T const& linear) const {
    cutlass::epilogue::thread::Sigmoid<T> fn{};
    T linear_clamped = cutlass::maximum<T>{}(cutlass::minimum<T>{}(linear, limit), -limit);
    T gate_clamped = cutlass::minimum<T>{}(gate, limit);
    return gate_clamped * fn(gate_clamped * alpha) * (linear_clamped + beta);
  }
};

// SwiGLU variant used by Step-3.5/3.7-Flash: out = min(silu(gate), limit) * clamp(up, -limit,
// limit). limit defaults to 7.0 (the Step-3.x model value) when no per-expert swiglu_limit is
// supplied.
struct SwigluStepAdaptor {
  constexpr static bool IS_GLU = true;
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = 7.0f;

  template <class T>
  __device__ T operator()(T const& gate, T const& linear) const {
    cutlass::epilogue::thread::SiLu<T> fn{};
    T gate_clamped = cutlass::minimum<T>{}(fn(gate), limit);
    T linear_clamped = cutlass::maximum<T>{}(cutlass::minimum<T>{}(linear, limit), -limit);
    return gate_clamped * linear_clamped;
  }
};

// SiTU-GLU (Kimi-K3 / mistral ffn_activations.situ_glu). A gated activation that transforms both
// branches, evaluated in fp32 (bf16 rounding is visible at the tanh saturation points):
//   out = (beta * tanh(gate / beta) * sigmoid(gate)) * (linear_beta * tanh(up / linear_beta))
// Note the sigmoid reads the *uncapped* gate.
struct SituAdaptor {
  constexpr static bool IS_GLU = true;
  float beta = 4.0f;
  float linear_beta = 25.0f;

  template <class T>
  __device__ T operator()(T const& gate, T const& linear) const {
    cutlass::epilogue::thread::Sigmoid<T> sigmoid{};
    // tanh(z) == 2*sigmoid(2z) - 1. CUTLASS's Sigmoid uses ::expf, whereas its Tanh lowers to
    // tanh.approx.f32 whose 2^-11 absolute error linear_beta=25 would amplify to ~1e-2.
    // The `+ (-1.0f)` is because cutlass::Array has no operator-(Array, scalar).
    auto tanh = [&](T const& z) { return sigmoid(z * 2.0f) * 2.0f + (-1.0f); };
    return (tanh(gate * (1.0f / beta)) * sigmoid(gate) * beta) *
           (tanh(linear * (1.0f / linear_beta)) * linear_beta);
  }
};

// PowLU-GLU. The gate branch replaces
// SiLU's linear factor by a self-adapting power, and the negative half is plain SiLU:
//   PowLU(g) = g > 0 ? g^(m / (sqrt(g) + 1)) * sigmoid(g)
//                    : g * sigmoid(g)
//   out      = min(PowLU(gate), limit) * clamp(up, -limit, limit)
// The two branches agree at g == 0 (both 0) and at g == 1, so PowLU is continuous.
//
// `alpha` carries the exponent numerator m. PowLU needs exactly one scalar besides `limit`, so it
// reuses the generic per-expert swiglu_alpha/swiglu_limit slots instead of widening the
// ActivationParams ABI -- the same trade SwigluStepAdaptor makes for `limit`. Per-expert
// `swiglu_limit` covers split limits (routed experts vs. a fused shared expert).
//
// PowLU is bounded: for m == 2.5 it peaks at 4.02 (g ~= 12.9) and decays back toward 1 as g grows,
// so a `limit` above that peak never clips the gate branch and only clamps `up`.
struct PowLUAdaptor {
  constexpr static bool IS_GLU = true;
  float alpha = 2.5f;  // m
  // Unused by the math; present so the generic setPerExpertActivationParams branch compiles.
  float beta = 0.0f;
  float limit = std::numeric_limits<float>::infinity();

  template <class T>
  __device__ T operator()(T const& gate, T const& linear) const {
    // Element-wise rather than whole-Array: the gate needs a sign-dependent branch, which the
    // cutlass::Array functors cannot express. T is always cutlass::Array<float, N> here (both
    // dispatch sites call the adaptor with ComputeElem).
    T out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < T::kElements; ++i) {
      float const g = gate[i];
      // __expf overflows to +inf for very negative g, giving sigmoid == 0 exactly (not NaN).
      float const sigmoid = 1.0f / (1.0f + __expf(-g));
      // __powf(g, e) is exp2f(e * __log2f(g)). The Triton reference computes exp(e * log(g));
      // the two agree to <= 6e-6 relative, far below bf16 resolution. Shared edge with that
      // reference: an overflowed gate (g == inf) gives e == 0 and 0 * log(inf) == NaN, which the
      // non-propagating fminf below turns into `limit` -- torch.pow(inf, 0) == 1 instead.
      float act = g > 0.0f ? __powf(g, alpha / (sqrtf(g) + 1.0f)) * sigmoid : g * sigmoid;
      act = fminf(act, limit);
      float const u = fmaxf(fminf(linear[i], limit), -limit);
      out[i] = act * u;
    }
    return out;
  }
};

__device__ inline bool hasPerExpertActivationParams(ActivationParams const& params) {
  // clamped_relu2_limit applies model-wide and is consumed only by the fused GEMM1 epilogue.
  return params.swiglu_alpha || params.swiglu_beta || params.swiglu_limit || params.situ_beta ||
         params.situ_linear_beta;
}

// Only assigns what the caller actually supplied, so each adaptor keeps its compile-time default
// (e.g. SwigluStepAdaptor::limit == 7.0, SituAdaptor::beta == 4.0).
template <class ActFn>
__device__ void setPerExpertActivationParams(ActFn& fn, ActivationParams const& params,
                                             int64_t expert) {
  if constexpr (std::is_same_v<ActFn, SituAdaptor>) {
    if (params.situ_beta) fn.beta = params.situ_beta[expert];
    if (params.situ_linear_beta) fn.linear_beta = params.situ_linear_beta[expert];
  } else {
    if (params.swiglu_alpha) fn.alpha = params.swiglu_alpha[expert];
    if (params.swiglu_beta) fn.beta = params.swiglu_beta[expert];
    if (params.swiglu_limit) fn.limit = params.swiglu_limit[expert];
  }
}

// ============================== Gated Activation =================================
constexpr static int MAX_ACTIVATION_THREADS_PER_BLOCK = 256;

template <class ActivationOutputType, class GemmOutputType, class ActFn>
__global__ void doGatedActivationKernel(ActivationOutputType* output,
                                        GemmOutputType const* gemm_result,
                                        int64_t const* expert_first_token_offset,
                                        int64_t inter_size, int64_t num_experts_per_node,
                                        ActivationParams activation_type) {
  int64_t const tid = threadIdx.x;
  int64_t const token = blockIdx.x;
  if (token >= expert_first_token_offset[num_experts_per_node]) {
    return;
  }

  output = output + token * inter_size;
  gemm_result = gemm_result + token * inter_size * 2;

  constexpr int64_t ACTIVATION_ELEM_PER_THREAD = 128 / sizeof_bits<ActivationOutputType>::value;

  using OutputElem = cutlass::Array<ActivationOutputType, ACTIVATION_ELEM_PER_THREAD>;
  using GemmResultElem = cutlass::Array<GemmOutputType, ACTIVATION_ELEM_PER_THREAD>;
  using ComputeElem = cutlass::Array<float, ACTIVATION_ELEM_PER_THREAD>;
  auto gemm_result_vec = reinterpret_cast<GemmResultElem const*>(gemm_result);
  auto output_vec = reinterpret_cast<OutputElem*>(output);
  int64_t const start_offset = tid;
  int64_t const stride = MAX_ACTIVATION_THREADS_PER_BLOCK;
  assert(inter_size % ACTIVATION_ELEM_PER_THREAD == 0);
  int64_t const num_elems_in_col = inter_size / ACTIVATION_ELEM_PER_THREAD;
  int64_t const inter_size_vec = inter_size / ACTIVATION_ELEM_PER_THREAD;

  ActFn fn{};
  if (hasPerExpertActivationParams(activation_type)) {
    int64_t const expert = findTotalEltsLessThanTarget(expert_first_token_offset,
                                                       num_experts_per_node, (int64_t)token + 1) -
                           1;
    setPerExpertActivationParams(fn, activation_type, expert);
  }
  for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
    auto linear_value = arrayConvert<GemmResultElem, ComputeElem>(gemm_result_vec[elem_index]);
    // BF16 isn't supported, use FP32 for activation function
    auto gate_value =
        arrayConvert<GemmResultElem, ComputeElem>(gemm_result_vec[elem_index + inter_size_vec]);
    auto gate_act = fn(gate_value, linear_value);
    output_vec[elem_index] = arrayConvert<ComputeElem, OutputElem>(gate_act);
  }
}

template <typename ActivationOutputType, typename GemmOutputType>
void doGatedActivation(ActivationOutputType* output, GemmOutputType const* gemm_result,
                       int64_t const* expert_first_token_offset, int64_t inter_size,
                       int64_t num_tokens, int64_t num_experts_per_node,
                       ActivationParams activation_type, cudaStream_t stream) {
  int64_t const blocks = num_tokens;
  int64_t const threads = MAX_ACTIVATION_THREADS_PER_BLOCK;

  auto* fn = (activation_type == ActivationType::Swiglu)
                 ? &doGatedActivationKernel<ActivationOutputType, GemmOutputType,
                                            GLUAdaptor<cutlass::epilogue::thread::SiLu>>
             : activation_type == ActivationType::Geglu
                 ? &doGatedActivationKernel<ActivationOutputType, GemmOutputType,
                                            GLUAdaptor<cutlass::epilogue::thread::GELU>>
             : activation_type == ActivationType::GegluTanh
                 ? &doGatedActivationKernel<ActivationOutputType, GemmOutputType,
                                            GLUAdaptor<cutlass::epilogue::thread::GELU_taylor>>
             : activation_type == ActivationType::SwigluBias
                 ? &doGatedActivationKernel<ActivationOutputType, GemmOutputType, SwigluBiasAdaptor>
             : activation_type == ActivationType::SwigluStep
                 ? &doGatedActivationKernel<ActivationOutputType, GemmOutputType, SwigluStepAdaptor>
             : activation_type == ActivationType::Situ
                 ? &doGatedActivationKernel<ActivationOutputType, GemmOutputType, SituAdaptor>
             : activation_type == ActivationType::PowLU
                 ? &doGatedActivationKernel<ActivationOutputType, GemmOutputType, PowLUAdaptor>
                 : nullptr;
  TLLM_CHECK_WITH_INFO(fn != nullptr, "Invalid activation type");
  fn<<<blocks, threads, 0, stream>>>(output, gemm_result, expert_first_token_offset, inter_size,
                                     num_experts_per_node, activation_type);
}

// ============================== Activation =================================

template <class ActFn, class GemmOutputType, class ScaleBiasType>
__device__ __forceinline__ void doActivationFp8BlockScale(
    GemmOutputType const* gemm_result, float const* fp8_quant, ScaleBiasType const* bias_ptr,
    bool bias_is_broadcast, int64_t const* expert_first_token_offset, int num_experts_per_node,
    int64_t inter_size, bool use_per_expert_act_scale, ActivationParams activation_params,
    Fp8BlockScaleActOutput fp8_block_scale_out) {
  assert(inter_size % 128 == 0 && blockDim.x % 16 == 0);
  constexpr bool IsGated = ActFn::IS_GLU;
  constexpr int LANES_PER_BLOCK = 16;
  using GemmElem = cutlass::Array<GemmOutputType, 8>;
  using BiasElem = cutlass::Array<ScaleBiasType, 8>;
  using ComputeElem = cutlass::Array<float, 8>;
  __shared__ float smem_scales[MAX_ACTIVATION_THREADS_PER_BLOCK / LANES_PER_BLOCK][SCALE_TILE_ROWS];
  __shared__ int64_t scale_rows[SCALE_TILE_ROWS];
  __shared__ int smem_expert[SCALE_TILE_ROWS];

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  int64_t const num_valid_tokens = expert_first_token_offset[num_experts_per_node];
  int64_t const rows_per_block = ceilDiv(num_valid_tokens, static_cast<int64_t>(gridDim.x));
  int64_t const row_begin = blockIdx.x * rows_per_block;
  int64_t const row_end = min(row_begin + rows_per_block, num_valid_tokens);
  int const num_k_blocks = inter_size / 128;
  int const blocks_per_step = blockDim.x / LANES_PER_BLOCK;
  int64_t const vec_cols = inter_size / 8;
  int64_t const gemm_stride = vec_cols * (IsGated ? 2 : 1);
  auto const* gemm = reinterpret_cast<GemmElem const*>(gemm_result);
  auto const* bias = reinterpret_cast<BiasElem const*>(bias_ptr);
  auto* out = reinterpret_cast<uint64_t*>(fp8_block_scale_out.fp8_out);

  // Sorted rows need one expert lookup per CTA.
  int expert = 0;
  if (threadIdx.x == 0 && row_begin < row_end) {
    expert = findTotalEltsLessThanTarget(expert_first_token_offset, num_experts_per_node,
                                         row_begin + 1) -
             1;
  }
  for (int64_t tile_begin = row_begin; tile_begin < row_end; tile_begin += SCALE_TILE_ROWS) {
    int const tile_rows = min(int64_t{SCALE_TILE_ROWS}, row_end - tile_begin);
    if (threadIdx.x == 0) {
      for (int r = 0; r < tile_rows; ++r) {
        int64_t const token = tile_begin + r;
        while (expert + 1 < num_experts_per_node &&
               expert_first_token_offset[expert + 1] <= token) {
          ++expert;
        }
        smem_expert[r] = expert;
        scale_rows[r] = token + fp8BlockScaleExpertPad(expert_first_token_offset[expert], expert);
      }
    }
    __syncthreads();

    for (int kb_begin = 0; kb_begin < num_k_blocks; kb_begin += blocks_per_step) {
      int64_t const vec = static_cast<int64_t>(kb_begin) * LANES_PER_BLOCK + threadIdx.x;
      if (vec < vec_cols) {
        for (int r = 0; r < tile_rows; ++r) {
          int64_t const token = tile_begin + r;
          int const eid = smem_expert[r];
          ActFn fn{};
          setPerExpertActivationParams(fn, activation_params, eid);
          auto load_value = [&](int64_t col) {
            auto const in = loadMoeGemmVector(gemm + token * gemm_stride + col);
            auto val = arrayConvert<GemmElem, ComputeElem>(in);
            if (bias) {
              int64_t const bias_row = bias_is_broadcast ? eid : token;
              val = val + arrayConvert<BiasElem, ComputeElem>(bias[bias_row * gemm_stride + col]);
            }
            return val;
          };
          auto const activation = [&]() {
            if constexpr (IsGated) {
              return fn(load_value(vec + vec_cols), load_value(vec));
            } else {
              return fn(load_value(vec));
            }
          }();
          float const quant = fp8_quant ? fp8_quant[use_per_expert_act_scale ? eid : 0] : 1.f;
          // Match the unfused BF16 intermediate before reducing the 1x128 maximum.
          float rounded[8];
          float amax = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            rounded[i] = static_cast<float>(static_cast<GemmOutputType>(activation[i] * quant));
            amax = fmaxf(amax, fabsf(rounded[i]));
          }
          float const scale = fp8BlockQuantScale<LANES_PER_BLOCK>(amax);
          float2 pairs[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            pairs[i] = make_float2(rounded[i * 2] * scale, rounded[i * 2 + 1] * scale);
          }
          out[token * vec_cols + vec] = fp32_vec_to_e4m3(pairs);
          if (threadIdx.x % LANES_PER_BLOCK == 0) {
            smem_scales[threadIdx.x / LANES_PER_BLOCK][r] = 1.f / scale;
          }
        }
      }
      storeFp8BlockScaleTile(fp8_block_scale_out, smem_scales, scale_rows, tile_rows, kb_begin,
                             min(blocks_per_step, num_k_blocks - kb_begin));
    }
  }
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <class T, class GemmOutputType, class ScaleBiasType, class ActFn,
          TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType BlockScalingType,
          bool DISABLE_FP4_QUANT_FAST_MATH = false, typename NVFP4_4OVER6_CONFIG = std::false_type,
          bool WriteFp8BlockScale = false>
__global__ __launch_bounds__(MAX_ACTIVATION_THREADS_PER_BLOCK) void doActivationKernel(
    T* output, GemmOutputType const* gemm_result, float const* fp8_quant,
    ScaleBiasType const* bias_ptr, bool bias_is_broadcast, int64_t const* expert_first_token_offset,
    int const* permuted_token_selected_experts, int num_experts_per_node, int64_t inter_size,
    float const* fc2_act_global_scale, bool use_per_expert_act_scale,
    TmaWarpSpecializedGroupedGemmInput::ElementSF* fc2_act_sf_flat, float* fp8_token_dequant_scale,
    float const* fp8_expert_residual_scale, ActivationParams activation_params,
    Fp8BlockScaleActOutput fp8_block_scale_out = {}) {
#ifdef ENABLE_FP4
  constexpr bool IsNVFP4 =
      std::is_same_v<T, Fp4Type> &&
      BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4;
  constexpr bool IsMXFP8 =
      std::is_same_v<T, __nv_fp8_e4m3> &&
      BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX;
#else
  constexpr bool IsNVFP4 = cute::dependent_false<T>;
  constexpr bool IsMXFP8 = cute::dependent_false<T>;
#endif

  int64_t const tid = threadIdx.x;
  constexpr bool IsGated = ActFn::IS_GLU;
  size_t gated_size_mul = IsGated ? 2 : 1;
  size_t gated_off = IsGated ? inter_size : 0;

  constexpr int64_t VecSize = IsNVFP4
                                  ? TmaWarpSpecializedGroupedGemmInput::NVFP4BlockScaleVectorSize
                                  : TmaWarpSpecializedGroupedGemmInput::MXFPXBlockScaleVectorSize;
  // Load 128-bits per thread, according to the smallest data type we read/write
  constexpr int64_t ACTIVATION_ELEM_PER_THREAD =
      (IsNVFP4 || IsMXFP8)
          ? CVT_ELTS_PER_THREAD
          : (128 / std::min(sizeof_bits<T>::value, sizeof_bits<GemmOutputType>::value));
  static_assert(!IsNVFP44Over6Config<NVFP4_4OVER6_CONFIG>::value || IsNVFP4,
                "NVFP4 4over6 requires NVFP4 block scaling");

  if constexpr (WriteFp8BlockScale && ACTIVATION_ELEM_PER_THREAD == 8) {
    doActivationFp8BlockScale<ActFn>(gemm_result, fp8_quant, bias_ptr, bias_is_broadcast,
                                     expert_first_token_offset, num_experts_per_node, inter_size,
                                     use_per_expert_act_scale, activation_params,
                                     fp8_block_scale_out);
    return;
  }

  // This should be VecSize * 4 elements
  // We assume at least VecSize alignment or the quantization will fail
  int64_t const min_k_dim_alignment =
      IsNVFP4 ? TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentNVFP4
              : TmaWarpSpecializedGroupedGemmInput::MinKDimAlignmentMXFPX;
  int64_t const padded_inter_size = ceilDiv(inter_size, min_k_dim_alignment) * min_k_dim_alignment;

  int64_t const num_valid_tokens = expert_first_token_offset[num_experts_per_node];

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif
  for (int64_t token = blockIdx.x; token < num_valid_tokens; token += gridDim.x) {
    size_t gemm_result_offset = token * inter_size * gated_size_mul;
    size_t output_offset = token * inter_size;

    int64_t expert = 0;
    if (bias_ptr || IsNVFP4 || IsMXFP8 || WriteFp8BlockScale || use_per_expert_act_scale ||
        hasPerExpertActivationParams(activation_params)) {
      expert = permuted_token_selected_experts
                   ? permuted_token_selected_experts[token]
                   : findTotalEltsLessThanTarget(expert_first_token_offset, num_experts_per_node,
                                                 token + 1) -
                         1;
    }

    size_t act_scale_idx = use_per_expert_act_scale ? expert : 0;
    float const quant_scale = fp8_quant ? fp8_quant[act_scale_idx] : 1.f;

    // Some globals for FP4
    float global_scale_val = fc2_act_global_scale ? fc2_act_global_scale[act_scale_idx] : 1.0f;
    int64_t num_tokens_before_expert =
        (IsNVFP4 || IsMXFP8 || WriteFp8BlockScale) ? expert_first_token_offset[expert] : 0;

    size_t bias_offset = 0;
    if (bias_ptr) {
      bias_offset = (bias_is_broadcast ? expert * inter_size * gated_size_mul : gemm_result_offset);
    }

    using BiasElem = cutlass::Array<ScaleBiasType, ACTIVATION_ELEM_PER_THREAD>;
    using GemmResultElem = cutlass::Array<GemmOutputType, ACTIVATION_ELEM_PER_THREAD>;
    using OutputElem = std::conditional_t<
        IsNVFP4, uint32_t,
        std::conditional_t<IsMXFP8, uint64_t, cutlass::Array<T, ACTIVATION_ELEM_PER_THREAD>>>;
    using ComputeElem = cutlass::Array<float, ACTIVATION_ELEM_PER_THREAD>;
    // Aliases gemm_result for non-gated, non-fp8 cases
    auto gemm_result_vec =
        reinterpret_cast<GemmResultElem const*>(gemm_result + gemm_result_offset);
    auto output_vec = reinterpret_cast<OutputElem*>(safe_inc_ptr(output, output_offset));
    auto bias_ptr_vec = reinterpret_cast<BiasElem const*>(bias_ptr + bias_offset);
    assert(reinterpret_cast<std::uintptr_t>(gemm_result_vec) % sizeof(GemmResultElem) == 0);
    assert(reinterpret_cast<std::uintptr_t>(output_vec) % sizeof(OutputElem) == 0);
    assert(reinterpret_cast<std::uintptr_t>(bias_ptr_vec) % sizeof(BiasElem) == 0);

    int64_t const start_offset = tid;
    int64_t const stride = blockDim.x;
    assert(inter_size % ACTIVATION_ELEM_PER_THREAD == 0);
    int64_t const num_elems_in_col = inter_size / ACTIVATION_ELEM_PER_THREAD;
    assert(gated_off % ACTIVATION_ELEM_PER_THREAD == 0);
    int64_t const gated_off_vec = gated_off / ACTIVATION_ELEM_PER_THREAD;

    ActFn fn{};
    setPerExpertActivationParams(fn, activation_params, expert);
    auto compute_activation = [&](int64_t elem_index) {
      GemmResultElem fc1_gemm_value;
      cutlass::arch::global_load<GemmResultElem, sizeof(GemmResultElem)>(
          fc1_gemm_value, gemm_result_vec + elem_index + gated_off_vec, true);
      auto fc1_value = arrayConvert<GemmResultElem, ComputeElem>(fc1_gemm_value);
      if (bias_ptr) {
        BiasElem fc1_bias_value;
        cutlass::arch::global_load<BiasElem, sizeof(BiasElem)>(
            fc1_bias_value, bias_ptr_vec + elem_index + gated_off_vec, true);
        fc1_value = fc1_value + arrayConvert<BiasElem, ComputeElem>(fc1_bias_value);
      }

      auto gate_act = [&]() {
        if constexpr (IsGated) {
          GemmResultElem linear_gemm_value;
          cutlass::arch::global_load<GemmResultElem, sizeof(GemmResultElem)>(
              linear_gemm_value, gemm_result_vec + elem_index, true);
          auto linear_value = arrayConvert<GemmResultElem, ComputeElem>(linear_gemm_value);
          if (bias_ptr) {
            BiasElem linear_bias_value;
            cutlass::arch::global_load<BiasElem, sizeof(BiasElem)>(linear_bias_value,
                                                                   bias_ptr_vec + elem_index, true);
            linear_value = linear_value + arrayConvert<BiasElem, ComputeElem>(linear_bias_value);
          }
          return fn(fc1_value, linear_value);
        } else {
          return fn(fc1_value);
        }
      }();
      return gate_act;
    };

    bool const use_per_token_fp8_quant =
        std::is_same_v<T, __nv_fp8_e4m3> &&
        BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE &&
        fp8_token_dequant_scale != nullptr;

    float token_quant_scale = quant_scale;
    if (use_per_token_fp8_quant) {
      float thread_amax = 0.0f;
      for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
        auto gate_act = compute_activation(elem_index);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < ComputeElem::kElements; ++i) {
          thread_amax = fmaxf(thread_amax, fabsf(gate_act[i]));
        }
      }

      using BlockReduce = cub::BlockReduce<float, MAX_ACTIVATION_THREADS_PER_BLOCK>;
      __shared__ typename BlockReduce::TempStorage reduce_storage;
      __shared__ float shared_token_quant_scale;
      float const row_amax = BlockReduce(reduce_storage).Reduce(thread_amax, FloatMaxOp{});
      if (tid == 0) {
        float const quant = computeSafeFP8QuantScale(row_amax);
        float residual = 1.0f;
        // The GEMM1 profiler passes no expert map and does not consume the generated FC2 scale.
        if (fp8_expert_residual_scale && permuted_token_selected_experts) {
          int const residual_expert = permuted_token_selected_experts[token];
          residual = fp8_expert_residual_scale[residual_expert];
        }
        shared_token_quant_scale = quant;
        fp8_token_dequant_scale[token] = (1.0f / quant) * residual;
      }
      __syncthreads();
      token_quant_scale = shared_token_quant_scale;
    }

    for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
      auto post_act_val = compute_activation(elem_index) * token_quant_scale;

      if constexpr (IsNVFP4 || IsMXFP8) {
        // We use GemmOutputType as the intermediate compute type as that should always be
        // unquantized
        auto res = quantizePackedFPXValue<GemmOutputType, T, ComputeElem, VecSize,
                                          DISABLE_FP4_QUANT_FAST_MATH, NVFP4_4OVER6_CONFIG>(
            post_act_val, global_scale_val, num_tokens_before_expert, expert, token, elem_index,
            inter_size, fc2_act_sf_flat,
            IsNVFP4 ? TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4
                    : TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX);
        static_assert(sizeof(res) == sizeof(*output_vec),
                      "Quantized value must be the same size as the output");
        auto out_vec = cutlass::platform::bit_cast<OutputElem>(res);
        cutlass::arch::global_store<OutputElem, sizeof(OutputElem)>(out_vec,
                                                                    output_vec + elem_index, true);
      } else {
        auto out_vec = arrayConvert<ComputeElem, OutputElem>(post_act_val);
        cutlass::arch::global_store<OutputElem, sizeof(OutputElem)>(out_vec,
                                                                    output_vec + elem_index, true);
      }
    }

    // Pad zeros in the extra SFs along the K dimension, we do this to ensure there are no nan
    // values in the padded SF atom
    if constexpr (IsNVFP4 || IsMXFP8) {
      // Use VecSize per thread since we are just writing out zeros so every thread can process a
      // whole vector
      size_t padding_start_offset = inter_size / VecSize + start_offset;
      size_t padding_elems_in_col = padded_inter_size / VecSize;
      for (int64_t elem_index = padding_start_offset; elem_index < padding_elems_in_col;
           elem_index += stride) {
        writeSF<VecSize, VecSize>(num_tokens_before_expert, expert, /*source_row*/ -1, token,
                                  elem_index, padded_inter_size, fc2_act_sf_flat,
                                  /* input_sf */ nullptr);  // Pass nulltpr input_sf so we write 0
      }
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  // N-dim SF padding (zeroing extra token rows beyond tokens_to_expert up to MinNDimAlignment)
  // is intentionally omitted. The CUTLASS grouped GEMM sets gemm_m = tokens_to_expert per expert
  // and never reads scale factors for rows beyond that. The N-dim padding rows don't correspond
  // to any valid MMA tiles, so their content doesn't affect correctness.
  // K-dim SF padding (above, inside the per-token loop) is still required because MMA tiles may
  // straddle the inter_size boundary within valid rows.
}

template <class T, class GemmOutputType, class ScaleBiasType>
using ActivationKernelPtr =
    decltype(&doActivationKernel<T, GemmOutputType, ScaleBiasType,
                                 IdentityAdaptor<cutlass::epilogue::thread::Identity>,
                                 TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE,
                                 false, std::false_type, false>);

template <class T, class GemmOutputType, class ScaleBiasType,
          TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType BlockScalingType,
          bool DisableFP4QuantFastMath, class NVFP4Config, bool WriteFp8BlockScale = false>
ActivationKernelPtr<T, GemmOutputType, ScaleBiasType> selectActivationKernel(
    ActivationType activation_type) {
  using KernelPtr = ActivationKernelPtr<T, GemmOutputType, ScaleBiasType>;
  static constexpr std::array<KernelPtr, 11> kernels = {
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          IdentityAdaptor<cutlass::epilogue::thread::GELU>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // Gelu
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          IdentityAdaptor<cutlass::epilogue::thread::ReLu>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // Relu
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          IdentityAdaptor<cutlass::epilogue::thread::SiLu>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // Silu
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          GLUAdaptor<cutlass::epilogue::thread::SiLu>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // Swiglu
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          GLUAdaptor<cutlass::epilogue::thread::GELU>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // Geglu
      &doActivationKernel<T, GemmOutputType, ScaleBiasType, SwigluBiasAdaptor, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // SwigluBias
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          IdentityAdaptor<cutlass::epilogue::thread::Relu2>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // Relu2
      &doActivationKernel<T, GemmOutputType, ScaleBiasType, SwigluStepAdaptor, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // SwigluStep
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          GLUAdaptor<cutlass::epilogue::thread::GELU_taylor>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // GegluTanh
      &doActivationKernel<T, GemmOutputType, ScaleBiasType,
                          IdentityAdaptor<cutlass::epilogue::thread::Identity>, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>,  // Identity
      &doActivationKernel<T, GemmOutputType, ScaleBiasType, SituAdaptor, BlockScalingType,
                          DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>  // Situ
  };
  // PowLU is CUTLASS-only and numbered after InvalidType (like ClampedRelu2), so it is
  // outside the dense enum-indexed range of kernels and dispatched here instead.
  if (activation_type == ActivationType::PowLU) {
    return &doActivationKernel<T, GemmOutputType, ScaleBiasType, PowLUAdaptor, BlockScalingType,
                               DisableFP4QuantFastMath, NVFP4Config, WriteFp8BlockScale>;
  }
  auto const activation_index = static_cast<size_t>(activation_type);
  TLLM_CHECK_WITH_INFO(activation_index < kernels.size(),
                       "Unsupported activation type in doActivation");
  return kernels[activation_index];
}

template <class T, class GemmOutputType, class ScaleBiasType>
struct NVFP4ActivationKernelSelector {
  ActivationType activation_type;

  template <class DisableFP4QuantFastMathTag, class NVFP4ConfigTag>
  auto operator()(DisableFP4QuantFastMathTag, NVFP4ConfigTag) const {
    return selectActivationKernel<T, GemmOutputType, ScaleBiasType,
                                  TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4,
                                  DisableFP4QuantFastMathTag::value, NVFP4ConfigTag>(
        activation_type);
  }
};

template <class T, class GemmOutputType, class ScaleBiasType>
void doActivation(T* output, GemmOutputType const* gemm_result, float const* fp8_quant,
                  ScaleBiasType const* bias, bool bias_is_broadcast,
                  int64_t const* expert_first_token_offset,
                  int const* permuted_token_selected_experts, int num_experts_per_node,
                  int64_t inter_size, int64_t expanded_num_tokens, ActivationParams activation_type,
                  QuantParams const& quant_params, bool use_per_expert_act_scale,
                  TmaWarpSpecializedGroupedGemmInput::ElementSF* fc2_act_sf_flat,
                  float* fp8_token_dequant_scale, float const* fp8_expert_residual_scale,
                  bool enable_pdl, cudaStream_t stream,
                  Fp8BlockScaleActOutput fp8_block_scale_out = {}) {
  TLLM_CHECK_WITH_INFO(
      (inter_size * std::min(sizeof_bits<T>::value, sizeof_bits<GemmOutputType>::value)) % 128 == 0,
      "inter_size %ld rows are not a multiple of 16B; doActivationKernel requires 16B-aligned rows",
      inter_size);
  TLLM_CHECK_WITH_INFO(reinterpret_cast<uintptr_t>(gemm_result) % 16 == 0 &&
                           reinterpret_cast<uintptr_t>(output) % 16 == 0 &&
                           reinterpret_cast<uintptr_t>(bias) % 16 == 0,
                       "doActivationKernel input/output/bias pointers must be 16B-aligned");

  // N-dim SF padding has been removed (CUTLASS grouped GEMM never reads beyond
  // tokens_to_expert), so the grid is driven purely by the expanded token count.

  // Select block size (up to MAX_ACTIVATION_THREADS_PER_BLOCK) per the threads
  // needed to process each row to avoid inactive warps and improve occupancy.
#ifdef ENABLE_FP4
  bool const use_mxfp8_block_scaling = quant_params.mxfp8_mxfp4.fc2.weight_block_scale ||
                                       quant_params.mxfp8_mxfp8.fc2.weight_block_scale;
  bool const use_fpx_block_scaling =
      std::is_same_v<T, Fp4Type> || (std::is_same_v<T, __nv_fp8_e4m3> && use_mxfp8_block_scaling);
#else
  constexpr bool use_fpx_block_scaling = false;
#endif
  int64_t const elem_per_thread =
      use_fpx_block_scaling
          ? CVT_ELTS_PER_THREAD
          : (128 / std::min(sizeof_bits<T>::value, sizeof_bits<GemmOutputType>::value));
  int64_t const loads_per_row = std::max<int64_t>(inter_size / elem_per_thread, int64_t{1});
  // The per-token FP8 quant path reduces the row amax with
  // cub::BlockReduce<float, MAX_ACTIVATION_THREADS_PER_BLOCK>, which requires
  // blockDim.x to match the compile-time block size, so force a full block there.
  int64_t const threads =
      fp8_token_dequant_scale != nullptr
          ? MAX_ACTIVATION_THREADS_PER_BLOCK
          : std::min<int64_t>(MAX_ACTIVATION_THREADS_PER_BLOCK,
                              tensorrt_llm::common::roundUp(loads_per_row, int64_t{WARP_SIZE}));

  // Limit the grid size to be proportional to the SM count in order to mitigate
  // the warp scheduling pressure on each SM. The proportion can range from 8 to
  // 32 blocks per SM and is adaptive to the block size.
  static int64_t const smCount = tensorrt_llm::common::getMultiProcessorCount();
  int64_t const blocks_per_sm = std::min<int64_t>(
      int64_t{32},
      tensorrt_llm::common::ceilDiv(int64_t{8} * MAX_ACTIVATION_THREADS_PER_BLOCK, threads));
  int64_t const blocks =
      std::min(smCount * blocks_per_sm, std::max(expanded_num_tokens, int64_t{1}));

  ActivationKernelPtr<T, GemmOutputType, ScaleBiasType> fn = nullptr;
#ifdef ENABLE_FP4
  if constexpr (std::is_same_v<T, Fp4Type>) {
    TLLM_CHECK_WITH_INFO(quant_params.fp4.fc2.weight_block_scale,
                         "NVFP4 block scaling is expected for FP4xFP4");
    fn = dispatchNVFP44Over6Config(quant_params.fp4.nvfp4_4over6_code,
                                   NVFP4ActivationKernelSelector<T, GemmOutputType, ScaleBiasType>{
                                       activation_type.activation_type});
  } else if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
    fn =
        use_mxfp8_block_scaling
            ? selectActivationKernel<T, GemmOutputType, ScaleBiasType,
                                     TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX,
                                     false, std::false_type>(activation_type.activation_type)
            : selectActivationKernel<T, GemmOutputType, ScaleBiasType,
                                     TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE,
                                     false, std::false_type>(activation_type.activation_type);
  } else
#endif
  {
    fn = fp8_block_scale_out.fp8_out != nullptr
             ? selectActivationKernel<T, GemmOutputType, ScaleBiasType,
                                      TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE,
                                      false, std::false_type, true>(activation_type.activation_type)
             : selectActivationKernel<T, GemmOutputType, ScaleBiasType,
                                      TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE,
                                      false, std::false_type, false>(
                   activation_type.activation_type);
  }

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
  cudaLaunchKernelEx(&config, fn, output, gemm_result, fp8_quant, bias, bias_is_broadcast,
                     expert_first_token_offset, permuted_token_selected_experts,
                     num_experts_per_node, inter_size, quant_params.fp4.fc2.act_global_scale,
                     use_per_expert_act_scale, fc2_act_sf_flat, fp8_token_dequant_scale,
                     fp8_expert_residual_scale, activation_type, fp8_block_scale_out);
}

// ============================== Lora Add Bias =================================
constexpr static int LORA_KERNELS_THREADS_PER_BLOCK = 256;

template <class ScaleBiasType, class LoraType, bool IsGated>
__global__ void loraAddBiasKernel(ScaleBiasType* output, LoraType const* lora_result,
                                  ScaleBiasType const* bias, int64_t const* num_valid_tokens_ptr,
                                  int* permuted_token_selected_experts, int64_t inter_size) {
  int64_t const tid = threadIdx.x;
  int64_t const token = blockIdx.x;
  int64_t const num_tokens = gridDim.x;
  if (num_valid_tokens_ptr && token >= *num_valid_tokens_ptr) {
    return;
  }

  LoraType const* lora_result_1 = lora_result + token * inter_size;
  int expert_id = permuted_token_selected_experts[token];
  if constexpr (IsGated) {
    output = output + token * inter_size * 2;
    bias = bias + expert_id * inter_size * 2;
  } else {
    output = output + token * inter_size;
    bias = bias + expert_id * inter_size;
  }

  constexpr int64_t LORA_ADD_BIAS_ELEM_PER_THREAD = 128 / sizeof_bits<LoraType>::value;

  using DataElem = cutlass::Array<LoraType, LORA_ADD_BIAS_ELEM_PER_THREAD>;
  using BiasElem = cutlass::Array<ScaleBiasType, LORA_ADD_BIAS_ELEM_PER_THREAD>;
  auto lora_result_1_vec = reinterpret_cast<DataElem const*>(lora_result_1);
  auto bias_vec = reinterpret_cast<BiasElem const*>(bias);
  auto output_vec = reinterpret_cast<BiasElem*>(output);

  int64_t const start_offset = tid;
  int64_t const stride = LORA_KERNELS_THREADS_PER_BLOCK;
  assert(inter_size % LORA_ADD_BIAS_ELEM_PER_THREAD == 0);
  int64_t const num_elems_in_col = inter_size / LORA_ADD_BIAS_ELEM_PER_THREAD;

  for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
    auto lora_value = lora_result_1_vec[elem_index];
    auto bias_value = bias_vec[elem_index];
    output_vec[elem_index] = bias_value + arrayConvert<DataElem, BiasElem>(lora_value);
  }

  if constexpr (IsGated) {
    auto lora_result_2_vec =
        reinterpret_cast<DataElem const*>(lora_result_1 + num_tokens * inter_size);
    int64_t const inter_size_vec = inter_size / LORA_ADD_BIAS_ELEM_PER_THREAD;
    for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
      auto lora_value = lora_result_2_vec[elem_index];
      auto bias_value = bias_vec[elem_index + inter_size_vec];
      output_vec[elem_index + inter_size_vec] =
          bias_value + arrayConvert<DataElem, BiasElem>(lora_value);
    }
  }
}

template <class ScaleBiasType, class LoraType>
void loraAddBias(ScaleBiasType* output, LoraType const* lora_result, ScaleBiasType const* bias,
                 int64_t const* num_valid_tokens_ptr, int64_t inter_size,
                 int* permuted_token_selected_experts, int64_t num_tokens, bool is_gated_activation,
                 cudaStream_t stream) {
  int64_t const blocks = num_tokens;
  int64_t const threads = LORA_KERNELS_THREADS_PER_BLOCK;

  auto selected_fn = is_gated_activation ? loraAddBiasKernel<ScaleBiasType, LoraType, true>
                                         : loraAddBiasKernel<ScaleBiasType, LoraType, false>;
  selected_fn<<<blocks, threads, 0, stream>>>(output, lora_result, bias, num_valid_tokens_ptr,
                                              permuted_token_selected_experts, inter_size);
}

template <class T>
__global__ void loraReorderKernel(T* output, T const* lora_result,
                                  int64_t const* num_valid_tokens_ptr, int64_t inter_size) {
  int64_t const tid = threadIdx.x;
  int64_t const token = blockIdx.x;
  int64_t const num_tokens = gridDim.x;
  if (num_valid_tokens_ptr && token >= *num_valid_tokens_ptr) {
    return;
  }

  T const* lora_result_1 = lora_result + token * inter_size;
  output = output + token * inter_size * 2;

  constexpr int64_t LORA_REORDER_ELEM_PER_THREAD = 128 / sizeof_bits<T>::value;

  using DataElem = cutlass::Array<T, LORA_REORDER_ELEM_PER_THREAD>;
  auto lora_result_1_vec = reinterpret_cast<DataElem const*>(lora_result_1);
  auto output_vec = reinterpret_cast<DataElem*>(output);

  int64_t const start_offset = tid;
  int64_t const stride = LORA_KERNELS_THREADS_PER_BLOCK;
  assert(inter_size % LORA_REORDER_ELEM_PER_THREAD == 0);
  int64_t const num_elems_in_col = inter_size / LORA_REORDER_ELEM_PER_THREAD;

  for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
    auto lora_value = lora_result_1_vec[elem_index];
    output_vec[elem_index] = lora_value;
  }

  auto lora_result_2_vec =
      reinterpret_cast<DataElem const*>(lora_result_1 + num_tokens * inter_size);
  int64_t const inter_size_vec = inter_size / LORA_REORDER_ELEM_PER_THREAD;
  for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
    auto lora_value = lora_result_2_vec[elem_index];
    output_vec[elem_index + inter_size_vec] = lora_value;
  }
}

template <class T>
void loraReorder(T* output, T const* lora_result, int64_t const* num_valid_tokens_ptr,
                 int64_t inter_size, int64_t num_tokens, cudaStream_t stream) {
  int64_t const blocks = num_tokens;
  int64_t const threads = LORA_KERNELS_THREADS_PER_BLOCK;

  loraReorderKernel<T>
      <<<blocks, threads, 0, stream>>>(output, lora_result, num_valid_tokens_ptr, inter_size);
}

// ============================== DEQUANT_FP8 =================================
constexpr static int DEQUANT_KERNELS_THREADS_PER_BLOCK = 256;

template <class OutputType, class InputType>
__global__ void dequantFP8Kernel(OutputType* output, InputType const* input,
                                 int64_t const* num_valid_tokens_ptr, int64_t inter_size,
                                 float const* scale, bool scale_is_dequant) {
  int64_t const tid = threadIdx.x;
  int64_t const token = blockIdx.x;
  if (num_valid_tokens_ptr && token >= *num_valid_tokens_ptr) {
    return;
  }

  output = output + token * inter_size;
  input = input + token * inter_size;

  constexpr int64_t DEQUANT_ELEM_PER_THREAD = 128 / sizeof_bits<InputType>::value;

  using DataElem = cutlass::Array<InputType, DEQUANT_ELEM_PER_THREAD>;
  using OutputElem = cutlass::Array<OutputType, DEQUANT_ELEM_PER_THREAD>;
  using ComputeElem = cutlass::Array<float, DEQUANT_ELEM_PER_THREAD>;
  auto input_vec = reinterpret_cast<DataElem const*>(input);
  auto output_vec = reinterpret_cast<OutputElem*>(output);

  int64_t const start_offset = tid;
  int64_t const stride = DEQUANT_KERNELS_THREADS_PER_BLOCK;
  assert(inter_size % DEQUANT_ELEM_PER_THREAD == 0);
  int64_t const num_elems_in_col = inter_size / DEQUANT_ELEM_PER_THREAD;

  ComputeElem deqaunt_scale_value;
  float dequant_scale = scale[0];
  if (!scale_is_dequant) {
    dequant_scale = 1.f / dequant_scale;
  }
  deqaunt_scale_value.fill(dequant_scale);

  for (int64_t elem_index = start_offset; elem_index < num_elems_in_col; elem_index += stride) {
    auto input_value = arrayConvert<DataElem, ComputeElem>(input_vec[elem_index]);
    output_vec[elem_index] =
        arrayConvert<ComputeElem, OutputElem>(input_value * deqaunt_scale_value);
  }
}

template <class OutputType, class InputType>
void dequantFP8(OutputType* output, InputType const* input, int64_t const* num_valid_tokens_ptr,
                int64_t inter_size, int64_t num_tokens, float const* scale, bool scale_is_dequant,
                cudaStream_t stream) {
  int64_t const blocks = num_tokens;
  int64_t const threads = DEQUANT_KERNELS_THREADS_PER_BLOCK;

  dequantFP8Kernel<OutputType, InputType><<<blocks, threads, 0, stream>>>(
      output, input, num_valid_tokens_ptr, inter_size, scale, scale_is_dequant);
}

template <class T, class WeightType, class OutputType>
std::unique_ptr<kernels::fp8_blockscale_gemm::CutlassFp8BlockScaleGemmRunnerInterface>
makeDeepSeekBlockScaleGemmRunnerIfSupported() {
  // This runner is only for the DeepSeek BF16 activation x FP8 weight
  // block-scale path.  Mixed W4/MXFP4 paths still instantiate CutlassMoeFCRunner
  // but should not construct a DeepSeek block-scale GEMM runner.
  if constexpr (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<WeightType, __nv_fp8_e4m3> &&
                std::is_same_v<OutputType, __nv_bfloat16>) {
    if (tensorrt_llm::common::getSMVersion() == 90) {
      return std::make_unique<kernels::fp8_blockscale_gemm::CutlassFp8BlockScaleGemmRunner<
          __nv_fp8_e4m3, __nv_fp8_e4m3, __nv_bfloat16>>();
    }
    return std::make_unique<kernels::fp8_blockscale_gemm::CutlassFp8BlockScaleGemmRunner<
        __nv_bfloat16, __nv_fp8_e4m3, __nv_bfloat16>>();
  } else {
    return nullptr;
  }
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::CutlassMoeFCRunner()
    : blockscale_gemm_runner_(
          makeDeepSeekBlockScaleGemmRunnerIfSupported<T, WeightType, OutputType>()) {}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
std::map<std::string, std::pair<size_t, size_t>>
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::getWorkspaceDeviceBufferSizes(int64_t const num_rows,
                                                          int64_t const hidden_size,
                                                          int64_t const inter_size,
                                                          int const num_experts_per_node,
                                                          int const experts_per_token,
                                                          ActivationType activation_type,
                                                          bool use_lora,
                                                          bool use_deepseek_fp8_block_scale,
                                                          bool use_mxfp8_act_scaling,
                                                          bool min_latency_mode, bool use_awq) {
  size_t num_moe_inputs =
      min_latency_mode ? num_experts_per_node * num_rows : experts_per_token * num_rows;
  size_t const permuted_elems = num_moe_inputs * hidden_size;
  size_t const interbuf_elems = num_moe_inputs * inter_size;
  size_t glu_inter_elems = 0;
  bool is_gated_activation = isGatedActivation(activation_type);
  if (is_gated_activation) {
    glu_inter_elems = interbuf_elems * 2;
  } else if (mayHaveDifferentGEMMOutputType()) {
    // In this case we are using activation quantization, and some intermediate buffers will be
    // unquantized We need to have separate memory for these as we can no longer alias the output
    // buffer for reuse
    glu_inter_elems = interbuf_elems;
  }

  bool using_tma_ws = moe_gemm_runner_.supportsTmaWarpSpecialized();

  size_t const gemm_output_dtype = sizeof(UnfusedGemmOutputType);

  constexpr float dtype_size = act_fp4 ? 0.5f : (use_w4afp8 ? 2.0f : sizeof(T));

  size_t const permuted_row_to_unpermuted_row_size =
      min_latency_mode ? 0 : num_moe_inputs * sizeof(int);
  size_t const permuted_token_selected_experts_size =
      min_latency_mode ? 0 : num_moe_inputs * sizeof(int);

  int64_t const num_tokens_per_block = computeNumTokensPerBlock(num_rows, num_experts_per_node);
  int64_t const num_blocks_per_seq = tensorrt_llm::common::ceilDiv(num_rows, num_tokens_per_block);
  size_t const blocked_expert_counts_size =
      min_latency_mode ? 0 : num_experts_per_node * num_blocks_per_seq * sizeof(int);
  size_t const blocked_expert_counts_cumsum_size = blocked_expert_counts_size;
  size_t const blocked_row_to_unpermuted_row_size =
      min_latency_mode ? 0 : num_experts_per_node * num_rows * sizeof(int);

  size_t const permuted_data_size = permuted_elems * dtype_size;
  size_t const expert_first_token_offset_size = (num_experts_per_node + 1) * sizeof(int64_t);
  size_t const gemm_expert_first_token_offset_size =
      use_deepseek_fp8_block_scale ? expert_first_token_offset_size : 0;
  size_t const permuted_token_final_scales_size =
      mayHaveFinalizeFused() ? num_moe_inputs * sizeof(float) : 0;
  size_t const glu_inter_size =
      glu_inter_elems * gemm_output_dtype;  // May be an intermediate type for quantization
  size_t const fc1_result_size =
      interbuf_elems * dtype_size;  // Activation quantizes so back to dtype_size
  size_t const fc2_result_size =
      min_latency_mode ? 0
                       : num_moe_inputs * hidden_size *
                             gemm_output_dtype;  // May be an intermediate type for quantization

  // If topk is greater than num_experts_per_node (i.e. large EP value), then we don't need to
  // allocate for the whole tokens*topk
  auto act_sf_rows =
      min_latency_mode
          ? num_moe_inputs
          : std::min(num_moe_inputs, static_cast<size_t>(num_rows * num_experts_per_node));
  size_t const sf_size =
      getScalingType() == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX
          ? sizeof(TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF)
          : sizeof(TmaWarpSpecializedGroupedGemmInput::NVFP4ElementSF);

  size_t const fc1_fp4_act_scale_size =
      getOffsetActivationSF(num_experts_per_node, act_sf_rows, hidden_size, getScalingType()) *
      sf_size;
  size_t const fc2_fp4_act_scale_size =
      getOffsetActivationSF(num_experts_per_node, act_sf_rows, inter_size, getScalingType()) *
      sf_size;
  size_t const fp4_act_scale_size = std::max(fc1_fp4_act_scale_size, fc2_fp4_act_scale_size);
  // A fused MXFP8 activation epilogue reads FC1's input scales while writing
  // FC2's input scales, so those buffers cannot alias as they do when a
  // separate activation kernel runs after GEMM1.
  bool const may_fuse_mxfp8_clamped_relu2 = use_mxfp8_act_scaling &&
                                            activation_type == ActivationType::ClampedRelu2 &&
                                            !use_lora && !min_latency_mode;
  size_t const fused_fc2_fp4_act_scale_size =
      may_fuse_mxfp8_clamped_relu2 ? fc2_fp4_act_scale_size : 0;

  size_t const tma_ws_size = using_tma_ws ? TmaWarpSpecializedGroupedGemmInput::workspaceSize(
                                                num_experts_per_node, getScalingType())
                                          : 0;

  size_t const gemm_workspace_size = moe_gemm_runner_.getMaxWorkspaceSize(num_experts_per_node);
  size_t const precomputed_scheduler_workspace_size =
      (using_tma_ws && use_sm90_mixed_input_gemm)
          ? cutlass_kernels_oss::detail::precomputed_scheduler_workspace_size(
                num_experts_per_node, num_moe_inputs,
                std::max(hidden_size, is_gated_activation ? inter_size * 2 : inter_size))
          : 0;

  // lora related
  size_t const lora_input_size =
      (use_lora && use_fp8) ? std::max(permuted_elems, interbuf_elems) * sizeof(ScaleBiasType) : 0;
  size_t const lora_fc1_result_size =
      use_lora ? (is_gated_activation ? 2 * interbuf_elems * sizeof(ScaleBiasType)
                                      : interbuf_elems * sizeof(ScaleBiasType))
               : 0;
  size_t const lora_add_bias_size = use_lora ? lora_fc1_result_size : 0;
  size_t const lora_fc2_result_size = use_lora ? permuted_elems * sizeof(ScaleBiasType) : 0;

  // We do some overlapping of the large workspace buffers. Although we could overlap some of the
  // other buffers, they are small enough (i.e no factor of hidden size) they will only be a couple
  // MiB at most, so we don't bother in the case of fused activation we overlap permuted_data and
  // fc2_result in the case of unfused activation we overlap permuted_data and fc1_result we need to
  // calculate the max possible size, so use the max of all three
  size_t overlapped_gemm1_gemm2_inputs_size = std::max(permuted_data_size, fc2_result_size);
  // When glu_inter_elems is 0 we are always fused, otherwise we may need the un-fused case
  if (glu_inter_elems > 0) {
    overlapped_gemm1_gemm2_inputs_size =
        std::max(overlapped_gemm1_gemm2_inputs_size, fc1_result_size);
  }

  size_t const alpha_scale_ptr_array_size = num_experts_per_node * sizeof(float*);

  // if we have glu_inter we overlap it with fc2_result, otherwise we use fc1_result by itself
  size_t overlapped_gemm1_gemm2_outputs_size = fc1_result_size;
  if (glu_inter_elems > 0) {
    overlapped_gemm1_gemm2_outputs_size =
        std::max(std::max(glu_inter_size, fc2_result_size), overlapped_gemm1_gemm2_outputs_size);
  }

  size_t smoothed_act_size = use_awq
                                 ? std::max(permuted_elems, interbuf_elems) * sizeof(T) * 2
                                 : 0;  // Extra workspace required by AWQ for smoothing activations
  size_t deepseek_fc_workspace_size = 0;
  if (use_deepseek_fp8_block_scale) {
    size_t factor = is_gated_activation ? 2 : 1;
    size_t blockscale_fc1_output_size = factor * interbuf_elems * gemm_output_dtype;
    size_t blockscale_fc2_output_size = permuted_elems * gemm_output_dtype;
    overlapped_gemm1_gemm2_inputs_size = std::max(permuted_data_size, fc1_result_size);
    overlapped_gemm1_gemm2_outputs_size = blockscale_fc1_output_size;

    auto* blockscale_gemm_runner = getDeepSeekBlockScaleGemmRunner();
    TLLM_CHECK(blockscale_gemm_runner != nullptr);
    if (blockscale_gemm_runner->isActivationPrequantized()) {
      // Fused FC2 writes into glu_inter_result_ (outputs buffer) because fc1_result_ (FC2's
      // pre-quantized FP8 input) aliases fc2_result_ in the inputs buffer. Reserve at least 1 row
      // so the non-zero TMA descriptor extent stays inside allocated memory when num_rows == 0.
      size_t const packed_rows = std::max<size_t>(num_moe_inputs, 1);
      size_t const min_fc1_out_bytes = factor * packed_rows * inter_size * gemm_output_dtype;
      size_t const min_fc2_out_bytes = packed_rows * hidden_size * gemm_output_dtype;
      overlapped_gemm1_gemm2_outputs_size =
          std::max(std::max(blockscale_fc1_output_size, blockscale_fc2_output_size),
                   std::max(min_fc1_out_bytes, min_fc2_out_bytes));
      int64_t const scale_leading_dim =
          fp8BlockScaleLeadingDim(static_cast<int64_t>(packed_rows), num_experts_per_node);
      overlapped_gemm1_gemm2_inputs_size =
          std::max(fp8BlockScaleRegionBytes(packed_rows, inter_size, scale_leading_dim),
                   fp8BlockScaleRegionBytes(packed_rows, hidden_size, scale_leading_dim));
    } else {
      overlapped_gemm1_gemm2_inputs_size =
          std::max(overlapped_gemm1_gemm2_inputs_size, blockscale_fc2_output_size);
      auto deepseek_fc1_workspace_size = blockscale_gemm_runner->getWorkspaceSize(
          num_rows, factor * inter_size, hidden_size, experts_per_token, num_experts_per_node);
      auto deepseek_fc2_workspace_size = blockscale_gemm_runner->getWorkspaceSize(
          num_rows, hidden_size, inter_size, experts_per_token, num_experts_per_node);
      deepseek_fc_workspace_size =
          std::max(deepseek_fc1_workspace_size, deepseek_fc2_workspace_size);
    }
  }

  size_t map_offset = 0;
  std::map<std::string, std::pair<size_t, size_t>> out_map;

#define ADD_NAME(name, size)                                                        \
  do {                                                                              \
    auto aligned_size =                                                             \
        tensorrt_llm::common::alignSize(size, tensorrt_llm::common::kCudaMemAlign); \
    out_map[#name] = std::pair{aligned_size, map_offset};                           \
    map_offset += aligned_size;                                                     \
  } while (false)
#define ADD(name) ADD_NAME(name, name##_size)

  ADD(permuted_row_to_unpermuted_row);
  ADD(permuted_token_selected_experts);
  ADD(blocked_expert_counts);
  ADD(blocked_expert_counts_cumsum);
  ADD(blocked_row_to_unpermuted_row);
  ADD(expert_first_token_offset);
  ADD(gemm_expert_first_token_offset);
  ADD(permuted_token_final_scales);
  ADD(overlapped_gemm1_gemm2_inputs);
  ADD(overlapped_gemm1_gemm2_outputs);
  ADD_NAME(alpha_scale_ptr_array_fc1, alpha_scale_ptr_array_size);
  ADD_NAME(alpha_scale_ptr_array_fc2,
           (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0)
               ? 0
               : alpha_scale_ptr_array_size);
  ADD(fp4_act_scale);
  ADD_NAME(act_fp8_token_scale,
           (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0)
               ? num_moe_inputs * sizeof(float)
               : 0);
  ADD(fused_fc2_fp4_act_scale);
  ADD_NAME(tma_ws_gemm1_workspace, tma_ws_size);
  ADD_NAME(tma_ws_gemm2_workspace, tma_ws_size);
  ADD(precomputed_scheduler_workspace);
  ADD(gemm_workspace);
  ADD(lora_input);
  ADD(lora_fc1_result);
  ADD(lora_add_bias);
  ADD(lora_fc2_result);
  ADD(deepseek_fc_workspace);
  ADD(smoothed_act);

  return out_map;

#undef ADD_NAME
#undef ADD
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
size_t
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::getWorkspaceSize(int64_t const num_rows, int64_t const hidden_size,
                                             int64_t const inter_size, int const num_experts,
                                             int const experts_per_token,
                                             ActivationType activation_type,
                                             MOEParallelismConfig parallelism_config, bool use_lora,
                                             bool use_deepseek_fp8_block_scale,
                                             bool use_mxfp8_act_scaling, bool min_latency_mode,
                                             bool use_awq) {
  int const ep_size = parallelism_config.ep_size;
  TLLM_CHECK_WITH_INFO(num_experts % ep_size == 0,
                       "Number of experts must be a multiple of ep size");
  auto sizes_map = getWorkspaceDeviceBufferSizes(
      num_rows, hidden_size, inter_size, num_experts / ep_size, experts_per_token, activation_type,
      use_lora, use_deepseek_fp8_block_scale, use_mxfp8_act_scaling, min_latency_mode, use_awq);
  std::vector<size_t> sizes(sizes_map.size());
  std::transform(sizes_map.begin(), sizes_map.end(), sizes.begin(),
                 [](auto& v) { return v.second.first; });
  size_t size = tensorrt_llm::common::calculateTotalWorkspaceSize(sizes.data(), sizes.size());
  TLLM_LOG_TRACE("Mixture Of Experts Plugin requires workspace of %2f MiB", size / 1024.f / 1024.f);
  return size;
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
void CutlassMoeFCRunner<
    T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
    Enable>::configureWsPtrs(char* ws_ptr, int64_t const num_rows, int64_t const hidden_size,
                             int64_t const inter_size, int const num_experts_per_node,
                             int const experts_per_token, ActivationType activation_type,
                             MOEParallelismConfig parallelism_config, bool use_lora,
                             bool use_deepseek_fp8_block_scale, bool use_mxfp8_act_scaling,
                             bool min_latency_mode, bool use_awq) {
  auto workspaces = getWorkspaceDeviceBufferSizes(
      num_rows, hidden_size, inter_size, num_experts_per_node, experts_per_token, activation_type,
      use_lora, use_deepseek_fp8_block_scale, use_mxfp8_act_scaling, min_latency_mode, use_awq);

  auto getWsPtr = [&](auto type, std::string const& name) {
    return workspaces.at(name).first
               ? reinterpret_cast<decltype(type)*>(ws_ptr + workspaces.at(name).second)
               : nullptr;
  };

  permuted_row_to_unpermuted_row_ = getWsPtr(int{}, "permuted_row_to_unpermuted_row");
  permuted_token_selected_experts_ = getWsPtr(int{}, "permuted_token_selected_experts");
  blocked_expert_counts_ = getWsPtr(int{}, "blocked_expert_counts");
  blocked_expert_counts_cumsum_ = getWsPtr(int{}, "blocked_expert_counts_cumsum");
  blocked_row_to_unpermuted_row_ = getWsPtr(int{}, "blocked_row_to_unpermuted_row");

  expert_first_token_offset_ = getWsPtr(int64_t{}, "expert_first_token_offset");
  gemm_expert_first_token_offset_ = getWsPtr(int64_t{}, "gemm_expert_first_token_offset");

  // We check if the provided config uses fused finalize and disable it if it does not
  bool gemm2_using_finalize_fusion =
      gemm2_config_->epilogue_fusion_type ==
      cutlass_extensions::CutlassGemmConfig::EpilogueFusionType::FINALIZE;
  permuted_token_final_scales_ =
      gemm2_using_finalize_fusion ? getWsPtr(float{}, "permuted_token_final_scales") : nullptr;

  bool const is_gated_activation = isGatedActivation(activation_type);
  bool const gemm1_using_fused_moe = moe_gemm_runner_.isFusedGatedActivation(
      *gemm1_config_, activation_type, inter_size, hidden_size);
  bool const gemm1_using_tma_ws = moe_gemm_runner_.isTmaWarpSpecialized(*gemm1_config_);
  bool const tma_ws_has_glu =
      gemm1_using_tma_ws && (mayHaveDifferentGEMMOutputType() || is_gated_activation);
  // We always use fused path if we can
  bool const non_tma_ws_has_glu = !gemm1_using_fused_moe && is_gated_activation;
  bool const has_glu_inter_result = tma_ws_has_glu || non_tma_ws_has_glu || use_fp8;

  // Always same value, but overlapped with either fc1_result_ or fc2_result_
  permuted_data_ = getWsPtr(T{}, "overlapped_gemm1_gemm2_inputs");
  // Always same value, ignored if not needed
  glu_inter_result_ =
      has_glu_inter_result ? getWsPtr(T{}, "overlapped_gemm1_gemm2_outputs") : nullptr;

  // fc1 and fc2 alias one of the above pointers, but it depends on if actfn is fused/unfused which
  // is overlapped NOTE: It is important to get the overlapped pointers correct as the wrong order
  // will cause the buffer to be used as an input and output for the same gemm, which will cause
  // corruption
  fc1_result_ = has_glu_inter_result ? getWsPtr(T{}, "overlapped_gemm1_gemm2_inputs")
                                     : getWsPtr(T{}, "overlapped_gemm1_gemm2_outputs");
  fc2_result_ = has_glu_inter_result ? getWsPtr(T{}, "overlapped_gemm1_gemm2_outputs")
                                     : getWsPtr(T{}, "overlapped_gemm1_gemm2_inputs");

  if (use_deepseek_fp8_block_scale) {
    permuted_data_ = getWsPtr(T{}, "overlapped_gemm1_gemm2_inputs");
    fc1_result_ = getWsPtr(T{}, "overlapped_gemm1_gemm2_inputs");
    glu_inter_result_ = getWsPtr(T{}, "overlapped_gemm1_gemm2_outputs");
    fc2_result_ = getWsPtr(T{}, "overlapped_gemm1_gemm2_inputs");
  }

  alpha_scale_ptr_array_fc1_ = getWsPtr((float const*)(nullptr), "alpha_scale_ptr_array_fc1");
  if constexpr (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0) {
    alpha_scale_ptr_array_fc2_ = alpha_scale_ptr_array_fc1_;
  } else {
    alpha_scale_ptr_array_fc2_ = getWsPtr((float const*)(nullptr), "alpha_scale_ptr_array_fc2");
  }

  fc1_fp4_act_scale_ = nullptr;
  fc2_fp4_act_scale_ = nullptr;
  if (use_block_scaling) {
    fc1_fp4_act_scale_ = getWsPtr(TmaWarpSpecializedGroupedGemmInput::ElementSF{}, "fp4_act_scale");
    auto* const fused_fc2_fp4_act_scale =
        getWsPtr(TmaWarpSpecializedGroupedGemmInput::ElementSF{}, "fused_fc2_fp4_act_scale");
    fc2_fp4_act_scale_ = fused_fc2_fp4_act_scale ? fused_fc2_fp4_act_scale : fc1_fp4_act_scale_;
    TLLM_CHECK(fc1_fp4_act_scale_ != nullptr);
    TLLM_CHECK(fc2_fp4_act_scale_ != nullptr);
  }
  act_fp8_token_scale_ = getWsPtr(float{}, "act_fp8_token_scale");
  if constexpr (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0) {
    TLLM_CHECK(act_fp8_token_scale_ != nullptr);
  }

  tma_ws_grouped_gemm1_input_ = {};
  tma_ws_grouped_gemm2_input_ = {};
  if (moe_gemm_runner_.supportsTmaWarpSpecialized()) {
    tma_ws_grouped_gemm1_input_.configureWorkspace(
        getWsPtr(int8_t{}, "tma_ws_gemm1_workspace"), num_experts_per_node,
        getWsPtr(int8_t{}, "gemm_workspace"), workspaces.at("gemm_workspace").first,
        getWsPtr(int8_t{}, "precomputed_scheduler_workspace"),
        workspaces.at("precomputed_scheduler_workspace").first, getScalingType());
    tma_ws_grouped_gemm2_input_.configureWorkspace(
        getWsPtr(int8_t{}, "tma_ws_gemm2_workspace"), num_experts_per_node,
        getWsPtr(int8_t{}, "gemm_workspace"), workspaces.at("gemm_workspace").first,
        getWsPtr(int8_t{}, "precomputed_scheduler_workspace"),
        workspaces.at("precomputed_scheduler_workspace").first, getScalingType());
  }

  lora_fc1_result_ = {};
  lora_add_bias_ = {};
  lora_fc2_result_ = {};

  if (use_lora) {
    lora_input_ = getWsPtr(ScaleBiasType{}, "lora_input");
    lora_fc1_result_ = getWsPtr(ScaleBiasType{}, "lora_fc1_result");
    lora_add_bias_ = getWsPtr(ScaleBiasType{}, "lora_add_bias");
    lora_fc2_result_ = getWsPtr(ScaleBiasType{}, "lora_fc2_result");
    TLLM_CHECK_WITH_INFO(!use_fp8 || lora_input_ != nullptr,
                         "LoRA input must not be nullptr if FP8 is enabled");
    TLLM_CHECK(lora_fc1_result_ != nullptr);
    TLLM_CHECK(lora_add_bias_ != nullptr);
    TLLM_CHECK(lora_fc2_result_ != nullptr);
  }

  if (use_deepseek_fp8_block_scale) {
    auto* blockscale_gemm_runner = getDeepSeekBlockScaleGemmRunner();
    TLLM_CHECK(blockscale_gemm_runner != nullptr);
    blockscale_gemm_runner->configureWorkspace(blockscale_gemm_runner->isActivationPrequantized()
                                                   ? nullptr
                                                   : getWsPtr(char{}, "deepseek_fc_workspace"));
  }

  if (use_awq) {
    smoothed_act_ = getWsPtr(int8_t{}, "smoothed_act");
  }
}

template <class T, class WeightType, class OutputType, class InputType, class ScaleBiasType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
kernels::fp8_blockscale_gemm::CutlassFp8BlockScaleGemmRunnerInterface*
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, ScaleBiasType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::getDeepSeekBlockScaleGemmRunner() const {
  TLLM_CHECK_WITH_INFO(
      (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<OutputType, __nv_bfloat16>),
      "Block scale GEMM runner only supports BF16 A/output");
  TLLM_CHECK_WITH_INFO((std::is_same_v<WeightType, __nv_fp8_e4m3>),
                       "Block scale GEMM runner only supports FP8 weights.");
  return blockscale_gemm_runner_.get();
}

template <class T, class WeightType, class OutputType, class InputType, class ScaleBiasType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
void CutlassMoeFCRunner<
    T, WeightType, OutputType, InputType, ScaleBiasType, IsMXFPX, Sm90Wfp4Afp8Mode,
    Enable>::BlockScaleFC1(DeepSeekBlockScaleGemmRunner& gemm_runner, T const* const input,
                           T* const output, void* const gemm_output,
                           int64_t const* const expert_first_token_offset,
                           WeightType const* const fc1_expert_weights,
                           ScaleBiasType const* const fc1_expert_biases,
                           float const* const fc2_fp8_quant, int64_t const num_rows,
                           int64_t const expanded_num_rows, int64_t const hidden_size,
                           int64_t const inter_size, int const num_experts_per_node,
                           ActivationParams fc1_activation_type, QuantParams& quant_params,
                           bool enable_pdl, cudaStream_t stream,
                           int64_t const expected_tokens_per_expert) {
  bool const is_gated_activation = isGatedActivation(fc1_activation_type);

  int shape_n = is_gated_activation ? inter_size * 2 : inter_size;
  int shape_k = hidden_size;
  int64_t const expected_m =
      expected_tokens_per_expert > 0
          ? expected_tokens_per_expert
          : (expanded_num_rows + num_experts_per_node - 1) / num_experts_per_node;

  runBlockScaleMoeGemm(gemm_runner, gemm_output, input, fc1_expert_weights,
                       expert_first_token_offset, num_experts_per_node, expected_m, shape_n,
                       shape_k, expanded_num_rows, hidden_size,
                       quant_params.fp8_block_scaling.fc1_scales_ptrs, stream);

  sync_check_cuda_error(stream);
  constexpr bool bias_is_broadcast = true;
  constexpr bool use_per_expert_act_scale = false;
  if (!gemm_runner.isActivationPrequantized()) {
    doActivation<T, UnfusedGemmOutputType>(
        output, static_cast<UnfusedGemmOutputType const*>(gemm_output), fc2_fp8_quant,
        fc1_expert_biases, bias_is_broadcast, expert_first_token_offset,
        /*permuted_token_selected_experts=*/nullptr, num_experts_per_node, inter_size,
        expanded_num_rows, fc1_activation_type, quant_params, use_per_expert_act_scale, nullptr,
        nullptr, nullptr, enable_pdl, stream);
  } else {
    TLLM_CHECK_WITH_INFO(inter_size % 128 == 0,
                         "Fused FC2 activation quant requires inter_size %% 128 == 0.");
    int64_t const packed_rows = std::max<int64_t>(expanded_num_rows, 1);
    int64_t const scale_leading_dim = fp8BlockScaleLeadingDim(packed_rows, num_experts_per_node);
    auto* fp8_block_output = reinterpret_cast<__nv_fp8_e4m3*>(output);
    auto* fp8_block_scales = reinterpret_cast<float*>(
        reinterpret_cast<char*>(output) + fp8BlockScaleByteOffset(packed_rows, inter_size));
    doActivation<T, UnfusedGemmOutputType>(
        output, static_cast<UnfusedGemmOutputType const*>(gemm_output), fc2_fp8_quant,
        fc1_expert_biases, bias_is_broadcast, expert_first_token_offset,
        /*permuted_token_selected_experts=*/nullptr, num_experts_per_node, inter_size,
        expanded_num_rows, fc1_activation_type, quant_params, use_per_expert_act_scale, nullptr,
        nullptr, nullptr, enable_pdl, stream,
        Fp8BlockScaleActOutput{fp8_block_output, fp8_block_scales, scale_leading_dim});
  }

  sync_check_cuda_error(stream);
}

template <class T, class WeightType, class OutputType, class InputType, class ScaleBiasType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
void CutlassMoeFCRunner<
    T, WeightType, OutputType, InputType, ScaleBiasType, IsMXFPX, Sm90Wfp4Afp8Mode,
    Enable>::BlockScaleFC2(DeepSeekBlockScaleGemmRunner& gemm_runner, T const* const input,
                           void* const gemm_output, OutputType* const final_output,
                           int64_t const* const expert_first_token_offset,
                           WeightType const* const fc2_expert_weights,
                           ScaleBiasType const* const fc2_expert_biases,
                           float const* const unpermuted_final_scales,
                           int const* const unpermuted_row_to_permuted_row,
                           int const* const permuted_row_to_unpermuted_row,
                           int const* const token_selected_experts,
                           int64_t const* const num_valid_tokens_ptr, int64_t const num_rows,
                           int64_t const expanded_num_rows, int64_t const hidden_size,
                           int64_t const unpadded_hidden_size, int64_t const inter_size,
                           int64_t const num_experts_per_node, int64_t const k,
                           MOEParallelismConfig parallelism_config, bool const enable_alltoall,
                           QuantParams& quant_params, bool enable_pdl, cudaStream_t stream,
                           int const* num_active_tokens_ptr, bool fp32_final_output) {
  int shape_n = hidden_size;
  int shape_k = inter_size;

  int64_t const full_num_experts = num_experts_per_node * parallelism_config.ep_size;
  int64_t const expected_m = (expanded_num_rows + full_num_experts - 1) / full_num_experts;
  runBlockScaleMoeGemm(gemm_runner, gemm_output, input, fc2_expert_weights,
                       expert_first_token_offset, num_experts_per_node, expected_m, shape_n,
                       shape_k, expanded_num_rows, inter_size,
                       quant_params.fp8_block_scaling.fc2_scales_ptrs, stream);

  sync_check_cuda_error(stream);

  if (fp32_final_output) {
    finalizeMoeRoutingKernelLauncher<float, UnfusedGemmOutputType>(
        static_cast<UnfusedGemmOutputType const*>(gemm_output),
        reinterpret_cast<float*>(final_output), fc2_expert_biases, unpermuted_final_scales,
        unpermuted_row_to_permuted_row, permuted_row_to_unpermuted_row, token_selected_experts,
        expert_first_token_offset, num_rows, num_active_tokens_ptr, hidden_size,
        unpadded_hidden_size, k, num_experts_per_node, parallelism_config, enable_alltoall,
        enable_pdl, stream);
  } else {
    finalizeMoeRoutingKernelLauncher<OutputType, UnfusedGemmOutputType>(
        static_cast<UnfusedGemmOutputType const*>(gemm_output), final_output, fc2_expert_biases,
        unpermuted_final_scales, unpermuted_row_to_permuted_row, permuted_row_to_unpermuted_row,
        token_selected_experts, expert_first_token_offset, num_rows, num_active_tokens_ptr,
        hidden_size, unpadded_hidden_size, k, num_experts_per_node, parallelism_config,
        enable_alltoall, enable_pdl, stream);
  }
}

template <class T, class WeightType, class OutputType, class InputType, class ScaleBiasType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
T const*
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, ScaleBiasType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::applyPrequantScale(void* smoothed_act, void const* permuted_data,
                                               void const* prequant_scales,
                                               int64_t const* num_valid_tokens_ptr,
                                               int64_t const expanded_num_rows,
                                               int64_t const seq_len, bool const use_awq,
                                               cudaStream_t stream) {
  T const* gemm_input;
  bool use_prequant_scale_kernel = use_awq && !std::is_same_v<T, WeightType>;
  if (use_prequant_scale_kernel) {
    TLLM_CHECK_WITH_INFO((!std::is_same_v<T, WeightType>),
                         "Prequant scales are only used for different weight/activation type!");
    if constexpr (!std::is_same_v<T, WeightType>) {
      tensorrt_llm::kernels::apply_per_channel_scale_kernel_launcher<UnfusedGemmOutputType, T>(
          reinterpret_cast<T*>(smoothed_act),
          reinterpret_cast<UnfusedGemmOutputType const*>(permuted_data),
          reinterpret_cast<UnfusedGemmOutputType const*>(prequant_scales), expanded_num_rows,
          seq_len, num_valid_tokens_ptr, stream);
    }
    gemm_input = reinterpret_cast<T const*>(smoothed_act);
  } else {
    gemm_input = reinterpret_cast<T const*>(permuted_data);
  }
  sync_check_cuda_error(stream);
  return gemm_input;
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
void CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX,
                        Sm90Wfp4Afp8Mode, Enable>::
    gemm1(MoeGemmRunner<T, WeightType, OutputType, ScaleBiasType, IsMXFPX, Sm90Wfp4Afp8Mode>&
              gemm_runner,
          DeepSeekBlockScaleGemmRunner* fp8_blockscale_gemm_runner, T const* const input,
          T* const output, void* const intermediate_result,
          int64_t const* const expert_first_token_offset,
          int const* const permuted_token_selected_experts,
          TmaWarpSpecializedGroupedGemmInput const tma_ws_input_template,
          WeightType const* const fc1_expert_weights, ScaleBiasType const* const fc1_expert_biases,
          int64_t const* const num_valid_tokens_ptr, ScaleBiasType const* const fc1_int_scales,
          float const* const fc1_fp8_dequant, float const* const fc2_fp8_quant,
          float* const act_fp8_token_scale,
          TmaWarpSpecializedGroupedGemmInput::ElementSF const* fc1_fp4_act_flat,
          TmaWarpSpecializedGroupedGemmInput::ElementSF* fc2_fp4_act_flat, QuantParams quant_params,
          int64_t const num_rows, int64_t const expanded_num_rows, int64_t const hidden_size,
          int64_t const inter_size, int const num_experts_per_node,
          ActivationParams fc1_activation_type, float const** alpha_scale_ptr_array,
          bool bias_is_broadcast, cudaStream_t stream, cutlass_extensions::CutlassGemmConfig config,
          bool min_latency_mode, int* num_active_experts_per, int* active_expert_global_ids,
          bool enable_pdl, int64_t const expected_tokens_per_expert) {
  if (fp8_blockscale_gemm_runner) {
    TLLM_CHECK(!min_latency_mode);
    Self::BlockScaleFC1(*fp8_blockscale_gemm_runner, input, output, intermediate_result,
                        expert_first_token_offset, fc1_expert_weights, fc1_expert_biases,
                        fc2_fp8_quant, num_rows, expanded_num_rows, hidden_size, inter_size,
                        num_experts_per_node, fc1_activation_type, quant_params, enable_pdl, stream,
                        expected_tokens_per_expert);
    return;
  }

  bool const using_tma_ws_gemm1 = gemm_runner.isTmaWarpSpecialized(config);
  bool const is_gated_activation = isGatedActivation(fc1_activation_type);
  bool const use_ampere_activation_fusion = gemm_runner.isFusedGatedActivation(
      config, fc1_activation_type.activation_type, inter_size, hidden_size);
  bool const use_fused_activation_epilogue =
      using_tma_ws_gemm1 && tma_ws_input_template.fusion ==
                                TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION;
  TLLM_CHECK_WITH_INFO(fc1_activation_type.activation_type != ActivationType::ClampedRelu2 ||
                           use_fused_activation_epilogue,
                       "ClampedRelu2 requires a supported SM10x activation-fusion tactic");
  size_t const fc1_out_size =
      ((!use_ampere_activation_fusion) && is_gated_activation) ? inter_size * 2 : inter_size;

  int64_t const* total_tokens_including_expert = expert_first_token_offset + 1;

  if (min_latency_mode) {
    TLLM_CHECK_WITH_INFO(using_tma_ws_gemm1,
                         "Only TMA warp specialized GEMM is supported in min latency mode.");
    // TODO: as for bias, need to get the correct expert id according to the active expert global
    // ids
    TLLM_CHECK_WITH_INFO(fc1_expert_biases == nullptr, "Min latency mode does not support bias.");
    TLLM_CHECK(use_fp4);
  }

  if (using_tma_ws_gemm1) {
    TLLM_CHECK(config.is_tma_warp_specialized);
    TLLM_CHECK(!use_ampere_activation_fusion);
    TLLM_CHECK(!use_fp4 || fc1_fp4_act_flat);
    TLLM_CHECK(!use_fp4 || fc2_fp4_act_flat);

    bool has_different_gemm_output_type = using_tma_ws_gemm1 && !std::is_same_v<T, OutputType>;
    bool const has_intermediate = has_different_gemm_output_type || is_gated_activation;
    TLLM_CHECK_WITH_INFO(use_fused_activation_epilogue || has_intermediate || input != output,
                         "Input and output buffers are overlapping");
    auto* gemm_output = use_fused_activation_epilogue
                            ? static_cast<void*>(output)
                            : (has_intermediate ? intermediate_result : static_cast<void*>(output));

    auto tma_ws_input = tma_ws_input_template;

    if (use_w4afp8) {
      alpha_scale_ptr_array = computeFP8DequantScale(alpha_scale_ptr_array, num_experts_per_node,
                                                     quant_params.groupwise.fc1.alpha, stream);
    }
    if constexpr (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0) {
      TLLM_CHECK(alpha_scale_ptr_array != nullptr);
    }

    auto universal_input = GroupedGemmInput<T, WeightType, OutputType, OutputType>{
        input,
        total_tokens_including_expert,
        /*weights*/ nullptr,
        /*scales*/ nullptr,
        /*zeros*/ nullptr,
        /*biases*/ nullptr,
        /*C*/ static_cast<OutputType*>(gemm_output),
        alpha_scale_ptr_array,
        /*occupancy*/ nullptr,
        fc1_activation_type,
        num_rows,
        /*N*/ int64_t(fc1_out_size),
        /*K*/ hidden_size,
        num_experts_per_node,
        quant_params.groupwise.group_size,
        /*bias_is_broadcast*/ true,
        /*use_fused_moe*/ false,
        stream,
        config};
    gemm_runner.moeGemm(universal_input, tma_ws_input);

    sync_check_cuda_error(stream);

    if (use_fused_activation_epilogue) {
      // GEMM1 already produced the activated tensor. The MXFP8 specialization
      // also generated the UE8M0 block scales consumed by GEMM2.
      return;
    }

    // TODO: when bias_is_broadcast is false, fuse bias to gemm
    using GatedActOutputType = std::conditional_t<use_w4afp8, BackBoneType, T>;
    bool use_per_expert_act_scale = use_fp4 ? quant_params.fp4.fc2.use_per_expert_act_scale
                                    : use_wfp4afp8
                                        ? quant_params.fp8_mxfp4.fc2.use_per_expert_act_scale
                                    : use_fp8 ? quant_params.fp8.fc2_use_per_expert_act_scale
                                              : false;
    float* fp8_token_dequant_scale = nullptr;
    float const* fp8_expert_residual_scale = nullptr;
    if constexpr (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0) {
      TLLM_CHECK(quant_params.fp8_mxfp4.fc2.global_scale != nullptr);
      fp8_token_dequant_scale = act_fp8_token_scale;
      fp8_expert_residual_scale = quant_params.fp8_mxfp4.fc2.global_scale;
    }

    doActivation<GatedActOutputType, UnfusedGemmOutputType>(
        reinterpret_cast<GatedActOutputType*>(output),
        static_cast<UnfusedGemmOutputType const*>(gemm_output), fc2_fp8_quant, fc1_expert_biases,
        bias_is_broadcast, expert_first_token_offset, permuted_token_selected_experts,
        num_experts_per_node, inter_size, expanded_num_rows, fc1_activation_type, quant_params,
        use_per_expert_act_scale, fc2_fp4_act_flat, fp8_token_dequant_scale,
        fp8_expert_residual_scale, enable_pdl, stream);

    sync_check_cuda_error(stream);
  } else if (use_fp8) {
    TLLM_CHECK(!use_ampere_activation_fusion);
    TLLM_CHECK(!config.is_tma_warp_specialized);
    TLLM_CHECK(!use_block_scaling);

    alpha_scale_ptr_array = computeFP8DequantScale(alpha_scale_ptr_array, num_experts_per_node,
                                                   quant_params.fp8.dequant_fc1, stream);

    auto universal_input = GroupedGemmInput<T, WeightType, OutputType, OutputType>{
        input,
        total_tokens_including_expert,
        fc1_expert_weights,
        /*scales*/ nullptr,
        /*zeros*/ nullptr,
        /*biases*/ nullptr,
        reinterpret_cast<UnfusedGemmOutputType*>(intermediate_result),
        alpha_scale_ptr_array,
        /*occupancy*/ nullptr,
        fc1_activation_type,
        expanded_num_rows,
        /*N*/ int64_t(fc1_out_size),
        /*K*/ hidden_size,
        num_experts_per_node,
        quant_params.groupwise.group_size,
        /*bias_is_broadcast*/ true,
        /*use_fused_moe*/ false,
        stream,
        config};
    gemm_runner.moeGemm(universal_input, TmaWarpSpecializedGroupedGemmInput{});

    bool use_per_expert_act_scale = use_fp8 ? quant_params.fp8.fc2_use_per_expert_act_scale : false;
    doActivation<T, UnfusedGemmOutputType>(
        output, static_cast<UnfusedGemmOutputType const*>(intermediate_result), fc2_fp8_quant,
        fc1_expert_biases, bias_is_broadcast, expert_first_token_offset,
        permuted_token_selected_experts, num_experts_per_node, inter_size, expanded_num_rows,
        fc1_activation_type, quant_params, use_per_expert_act_scale, nullptr, nullptr, nullptr,
        enable_pdl, stream);

    sync_check_cuda_error(stream);
  } else if (!is_gated_activation) {
    TLLM_CHECK(!use_ampere_activation_fusion);
    TLLM_CHECK(!config.is_tma_warp_specialized);
    TLLM_CHECK(!use_block_scaling);
    if (use_w4afp8) {
      alpha_scale_ptr_array = computeFP8DequantScale(alpha_scale_ptr_array, num_experts_per_node,
                                                     quant_params.groupwise.fc1.alpha, stream);
    }
    auto universal_input = GroupedGemmInput<T, WeightType, OutputType, OutputType>{
        input,
        total_tokens_including_expert,
        fc1_expert_weights,
        /*scales*/ quant_params.groupwise.group_size > 0
            ? static_cast<ScaleBiasType const*>(quant_params.groupwise.fc1.weight_scales)
            : fc1_int_scales,
        /*zeros*/ quant_params.groupwise.group_size > 0
            ? static_cast<ScaleBiasType const*>(quant_params.groupwise.fc1.weight_zeros)
            : nullptr,
        fc1_expert_biases,
        reinterpret_cast<OutputType*>(output),
        alpha_scale_ptr_array,
        /*occupancy*/ nullptr,
        fc1_activation_type,
        expanded_num_rows,
        /*N*/ int64_t(fc1_out_size),
        /*K*/ hidden_size,
        num_experts_per_node,
        quant_params.groupwise.group_size,
        bias_is_broadcast,
        /*use_fused_moe*/ false,
        stream,
        config};
    gemm_runner.moeGemmBiasAct(universal_input, TmaWarpSpecializedGroupedGemmInput{});

    sync_check_cuda_error(stream);
  } else {
    TLLM_CHECK(!config.is_tma_warp_specialized);
    TLLM_CHECK(is_gated_activation);
    TLLM_CHECK_WITH_INFO(!use_ampere_activation_fusion || input != output,
                         "Input and output buffers are overlapping");
    TLLM_CHECK(!use_block_scaling);
    if (use_w4afp8) {
      alpha_scale_ptr_array = computeFP8DequantScale(alpha_scale_ptr_array, num_experts_per_node,
                                                     quant_params.groupwise.fc1.alpha, stream);
    }
    // Run the GEMM with activation function overridden with `Identity`, we do the activation
    // separately
    auto universal_input = GroupedGemmInput<T, WeightType, OutputType, OutputType>{
        input,
        total_tokens_including_expert,
        fc1_expert_weights,
        /*scales*/ quant_params.groupwise.group_size > 0
            ? static_cast<ScaleBiasType const*>(quant_params.groupwise.fc1.weight_scales)
            : fc1_int_scales,
        /*zeros*/ quant_params.groupwise.group_size > 0
            ? static_cast<ScaleBiasType const*>(quant_params.groupwise.fc1.weight_zeros)
            : nullptr,
        fc1_expert_biases,
        static_cast<OutputType*>(use_ampere_activation_fusion ? output : intermediate_result),
        alpha_scale_ptr_array,
        /*occupancy*/ nullptr,
        use_ampere_activation_fusion ? fc1_activation_type.activation_type
                                     : ActivationType::Identity,
        expanded_num_rows,
        /*N*/ int64_t(fc1_out_size),
        /*K*/ hidden_size,
        num_experts_per_node,
        quant_params.groupwise.group_size,
        bias_is_broadcast,
        use_ampere_activation_fusion,
        stream,
        config};
    gemm_runner.moeGemmBiasAct(universal_input, TmaWarpSpecializedGroupedGemmInput{});

    sync_check_cuda_error(stream);

    if (!use_ampere_activation_fusion) {
      using GatedActOutputType = std::conditional_t<use_w4afp8, BackBoneType, T>;
      doGatedActivation<GatedActOutputType, UnfusedGemmOutputType>(
          reinterpret_cast<GatedActOutputType*>(output),
          static_cast<UnfusedGemmOutputType const*>(intermediate_result), expert_first_token_offset,
          inter_size, expanded_num_rows, num_experts_per_node, fc1_activation_type, stream);

      sync_check_cuda_error(stream);
    }
  }
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
void CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX,
                        Sm90Wfp4Afp8Mode, Enable>::
    gemm2(MoeGemmRunner<T, WeightType, OutputType, ScaleBiasType, IsMXFPX, Sm90Wfp4Afp8Mode>&
              gemm_runner,
          DeepSeekBlockScaleGemmRunner* fp8_blockscale_gemm_runner, T const* const input,
          void* const gemm_output, OutputType* const final_output,
          int64_t const* const expert_first_token_offset,
          TmaWarpSpecializedGroupedGemmInput const tma_ws_input_template,
          WeightType const* const fc2_expert_weights, ScaleBiasType const* const fc2_expert_biases,
          ScaleBiasType const* const fc2_int_scales, float const* const fc2_fp8_dequant,
          TmaWarpSpecializedGroupedGemmInput::ElementSF const* fc2_fp4_act_flat,
          QuantParams quant_params, float const* const unpermuted_final_scales,
          float const* const permuted_final_scales, int const* const unpermuted_row_to_permuted_row,
          int const* permuted_row_to_unpermuted_row, int const* const token_selected_experts,
          int64_t const* const num_valid_tokens_ptr, int64_t const num_rows,
          int64_t const expanded_num_rows, int64_t const hidden_size,
          int64_t const unpadded_hidden_size, int64_t const inter_size,
          int const num_experts_per_node, int64_t const k, float const** alpha_scale_ptr_array,
          bool use_lora, void* fc2_lora, cudaStream_t stream,
          MOEParallelismConfig parallelism_config, bool const enable_alltoall,
          cutlass_extensions::CutlassGemmConfig config, bool min_latency_mode,
          int* num_active_experts_per, int* active_expert_global_ids, bool enable_pdl,
          int const* num_active_tokens_ptr, bool fp32_final_output) {
  int64_t const* total_tokens_including_expert = expert_first_token_offset + 1;

  bool const using_tma_ws_gemm2 = gemm_runner.isTmaWarpSpecialized(config);

  if (min_latency_mode) {
    TLLM_CHECK_WITH_INFO(using_tma_ws_gemm2,
                         "Only TMA warp specialized GEMM is supported in min latency mode.");
    TLLM_CHECK(use_fp4);
  }

  if (fp8_blockscale_gemm_runner) {
    Self::BlockScaleFC2(
        *fp8_blockscale_gemm_runner, input, gemm_output, final_output, expert_first_token_offset,
        fc2_expert_weights, fc2_expert_biases, unpermuted_final_scales,
        unpermuted_row_to_permuted_row, permuted_row_to_unpermuted_row, token_selected_experts,
        num_valid_tokens_ptr, num_rows, expanded_num_rows, hidden_size, unpadded_hidden_size,
        inter_size, num_experts_per_node, k, parallelism_config, enable_alltoall, quant_params,
        enable_pdl, stream, num_active_tokens_ptr, fp32_final_output);
    return;
  }

  TmaWarpSpecializedGroupedGemmInput tma_ws_input{};
  if (using_tma_ws_gemm2) {
    tma_ws_input = tma_ws_input_template;
    if (tma_ws_input.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::FINALIZE) {
      // The fused epilogue zero-fills every buffer row and stores OutputType, so it can honor
      // neither a device token count nor an fp32 output; both select the unfused finalize.
      TLLM_CHECK_WITH_INFO(num_active_tokens_ptr == nullptr && !fp32_final_output,
                           "GEMM2 finalize fusion is incompatible with num_active_tokens and "
                           "fp32 output");
      // TODO For some reason this has to be done here, it should not overlap with anything else,
      // but doing it in setupTmaWarpSpecializedInputs gives a different result. Ideally, we want
      // this to run on a second stream and overlap with everything else
      //
      // This also means it is included in the timing for the profiler, which is probably more
      // representative until we can overlap it
      check_cuda_error(cudaMemsetAsync(
          final_output, 0x0, sizeof(OutputType) * num_rows * unpadded_hidden_size, stream));
    }
  } else if (use_fp8) {
    alpha_scale_ptr_array = computeFP8DequantScale(alpha_scale_ptr_array, num_experts_per_node,
                                                   fc2_fp8_dequant, stream);
  }
  if (use_w4afp8) {
    alpha_scale_ptr_array = computeFP8DequantScale(alpha_scale_ptr_array, num_experts_per_node,
                                                   quant_params.groupwise.fc2.alpha, stream);
  }
  if constexpr (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0) {
    TLLM_CHECK(alpha_scale_ptr_array != nullptr);
  }

  bool fuse_lora_bias = use_lora && !(use_fp8 || using_tma_ws_gemm2);
  // Note: expanded_num_rows, to check this value, it's greater than num_rows * num_experts_per_node
  auto universal_input = GroupedGemmInput<T, WeightType, OutputType, OutputType>{
      input,
      total_tokens_including_expert,
      fc2_expert_weights,
      quant_params.groupwise.group_size > 0
          ? static_cast<ScaleBiasType const*>(quant_params.groupwise.fc2.weight_scales)
          : fc2_int_scales,
      quant_params.groupwise.group_size > 0
          ? static_cast<ScaleBiasType const*>(quant_params.groupwise.fc2.weight_zeros)
          : nullptr,
      fuse_lora_bias ? static_cast<ScaleBiasType*>(fc2_lora) : nullptr,
      static_cast<OutputType*>(gemm_output),
      alpha_scale_ptr_array,
      /*occupancy*/ nullptr,
      ActivationType::Identity,
      expanded_num_rows,
      /*N*/ hidden_size,
      /*K*/ inter_size,
      num_experts_per_node,
      quant_params.groupwise.group_size,
      /*bias_is_broadcast*/ false,
      /*use_fused_moe*/ false,
      stream,
      config};
  gemm_runner.moeGemmBiasAct(universal_input, tma_ws_input);
  sync_check_cuda_error(stream);

  if (min_latency_mode) return;

  if (use_lora && !fuse_lora_bias) {
    auto loraBiasApplyFunc =
        doActivation<UnfusedGemmOutputType, UnfusedGemmOutputType, ScaleBiasType>;
    loraBiasApplyFunc(static_cast<UnfusedGemmOutputType*>(gemm_output),
                      static_cast<UnfusedGemmOutputType const*>(gemm_output), nullptr,
                      static_cast<ScaleBiasType const*>(fc2_lora), false, expert_first_token_offset,
                      /*permuted_token_selected_experts=*/nullptr, num_experts_per_node,
                      hidden_size, expanded_num_rows, ActivationParams(ActivationType::Identity),
                      {}, false, nullptr, nullptr, nullptr, enable_pdl, stream,
                      Fp8BlockScaleActOutput{});
    sync_check_cuda_error(stream);
  }

  bool has_different_output_type_ampere = (use_w4afp8 || use_fp8) && !using_tma_ws_gemm2;
  bool using_fused_finalize =
      tma_ws_input.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::FINALIZE;
  bool has_different_output_type_tma_ws = !using_fused_finalize && using_tma_ws_gemm2;

  // fp32_final_output converts on the finalize store; finalize fusion is off in that mode because
  // the fused epilogue writes OutputType.
  auto finalize = [&](auto const* gemm_rows) {
    using GemmRows = std::remove_cv_t<std::remove_pointer_t<decltype(gemm_rows)>>;
    if (fp32_final_output) {
      finalizeMoeRoutingKernelLauncher<float, GemmRows>(
          gemm_rows, reinterpret_cast<float*>(final_output), fc2_expert_biases,
          unpermuted_final_scales, unpermuted_row_to_permuted_row, permuted_row_to_unpermuted_row,
          token_selected_experts, expert_first_token_offset, num_rows, num_active_tokens_ptr,
          hidden_size, unpadded_hidden_size, k, num_experts_per_node, parallelism_config,
          enable_alltoall, enable_pdl, stream);
    } else {
      finalizeMoeRoutingKernelLauncher<OutputType, GemmRows>(
          gemm_rows, final_output, fc2_expert_biases, unpermuted_final_scales,
          unpermuted_row_to_permuted_row, permuted_row_to_unpermuted_row, token_selected_experts,
          expert_first_token_offset, num_rows, num_active_tokens_ptr, hidden_size,
          unpadded_hidden_size, k, num_experts_per_node, parallelism_config, enable_alltoall,
          enable_pdl, stream);
    }
  };
  if (has_different_output_type_ampere || has_different_output_type_tma_ws) {
    finalize(static_cast<UnfusedGemmOutputType const*>(gemm_output));
  } else if (!using_tma_ws_gemm2) {
    finalize(static_cast<T const*>(gemm_output));
  }
  sync_check_cuda_error(stream);
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
bool CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX,
                        Sm90Wfp4Afp8Mode, Enable>::setupLoraWorkspace(int64_t expanded_num_rows,
                                                                      int64_t num_rows,
                                                                      int64_t inter_size,
                                                                      int64_t hidden_size,
                                                                      int start_expert,
                                                                      bool is_gated_activation,
                                                                      int num_experts_per_node,
                                                                      bool needs_num_valid,
                                                                      LoraParams& lora_params,
                                                                      cudaStream_t stream) {
  std::vector<int>& host_permuted_rows = host_lora_workspace_.host_permuted_rows;
  std::vector<void const*>& host_permuted_fc1_weight_ptrs =
      host_lora_workspace_.host_permuted_fc1_weight_ptrs;
  std::vector<void const*>& host_permuted_fc2_weight_ptrs =
      host_lora_workspace_.host_permuted_fc2_weight_ptrs;
  std::vector<void const*>& host_permuted_gated_weight_ptrs =
      host_lora_workspace_.host_permuted_gated_weight_ptrs;

  std::vector<int32_t>& host_permuted_fc1_lora_ranks =
      host_lora_workspace_.host_permuted_fc1_lora_ranks;
  std::vector<int32_t>& host_permuted_fc2_lora_ranks =
      host_lora_workspace_.host_permuted_fc2_lora_ranks;
  std::vector<int32_t>& host_permuted_gated_lora_ranks =
      host_lora_workspace_.host_permuted_gated_lora_ranks;
  std::vector<int64_t>& host_expert_first_token_offset =
      host_lora_workspace_.host_expert_first_token_offset;

  bool all_token_without_lora = true;

  host_permuted_fc1_weight_ptrs.resize(expanded_num_rows * 2);
  host_permuted_fc1_lora_ranks.resize(expanded_num_rows);
  host_permuted_fc2_weight_ptrs.resize(expanded_num_rows * 2);
  host_permuted_fc2_lora_ranks.resize(expanded_num_rows);

  if (is_gated_activation) {
    host_permuted_gated_weight_ptrs.resize(expanded_num_rows * 2);
    host_permuted_gated_lora_ranks.resize(expanded_num_rows);
  }

  TLLM_CUDA_CHECK(cudaEventSynchronize(*(lora_params.memcpy_event_ptr)));

  size_t num_valid_tokens =
      needs_num_valid ? host_expert_first_token_offset[num_experts_per_node] : expanded_num_rows;

  for (int expert_idx = 0; expert_idx < num_experts_per_node; ++expert_idx) {
    int weight_index = expert_idx + start_expert;
    for (size_t i = host_expert_first_token_offset[expert_idx];
         i < host_expert_first_token_offset[expert_idx + 1]; ++i) {
      int source_index = host_permuted_rows[i] % num_rows;
      int32_t lora_rank = lora_params.fc1_lora_ranks[source_index];
      host_permuted_fc1_weight_ptrs[i * 2] =
          reinterpret_cast<ScaleBiasType const*>(
              lora_params.fc1_lora_weight_ptrs[source_index * 2]) +
          weight_index * hidden_size * lora_rank;
      host_permuted_fc1_weight_ptrs[i * 2 + 1] =
          reinterpret_cast<ScaleBiasType const*>(
              lora_params.fc1_lora_weight_ptrs[source_index * 2 + 1]) +
          weight_index * lora_rank * inter_size;
      host_permuted_fc1_lora_ranks[i] = lora_rank;

      lora_rank = lora_params.fc2_lora_ranks[source_index];
      host_permuted_fc2_weight_ptrs[i * 2] =
          reinterpret_cast<ScaleBiasType const*>(
              lora_params.fc2_lora_weight_ptrs[source_index * 2]) +
          weight_index * inter_size * lora_rank;
      host_permuted_fc2_weight_ptrs[i * 2 + 1] =
          reinterpret_cast<ScaleBiasType const*>(
              lora_params.fc2_lora_weight_ptrs[source_index * 2 + 1]) +
          weight_index * lora_rank * hidden_size;
      host_permuted_fc2_lora_ranks[i] = lora_rank;

      if (host_permuted_fc1_lora_ranks[i] || host_permuted_fc2_lora_ranks[i]) {
        all_token_without_lora = false;
      }

      if (is_gated_activation) {
        lora_rank = lora_params.gated_lora_ranks[source_index];
        host_permuted_gated_weight_ptrs[i * 2] =
            reinterpret_cast<ScaleBiasType const*>(
                lora_params.gated_lora_weight_ptrs[source_index * 2]) +
            weight_index * hidden_size * lora_rank;
        host_permuted_gated_weight_ptrs[i * 2 + 1] =
            reinterpret_cast<ScaleBiasType const*>(
                lora_params.gated_lora_weight_ptrs[source_index * 2 + 1]) +
            weight_index * lora_rank * inter_size;
        host_permuted_gated_lora_ranks[i] = lora_rank;

        if (host_permuted_gated_lora_ranks[i]) {
          all_token_without_lora = false;
        }
      }
    }
  }
  return all_token_without_lora;
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
auto CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX,
                        Sm90Wfp4Afp8Mode, Enable>::loraFC1(int64_t expanded_num_rows,
                                                           int64_t inter_size, int64_t hidden_size,
                                                           int num_experts_per_node,
                                                           int start_expert,
                                                           int64_t const* num_valid_tokens_ptr,
                                                           bool is_gated_activation,
                                                           ScaleBiasType const* fc1_expert_biases,
                                                           LoraParams& lora_params,
                                                           float const* input_fp8_dequant,
                                                           cudaStream_t stream)
    -> ScaleBiasType const* {
  TLLM_CHECK_WITH_INFO(!act_fp4, "LoRA does not support FP4 activations");
  std::vector<void const*>& host_permuted_fc1_weight_ptrs =
      host_lora_workspace_.host_permuted_fc1_weight_ptrs;
  std::vector<void const*>& host_permuted_gated_weight_ptrs =
      host_lora_workspace_.host_permuted_gated_weight_ptrs;

  std::vector<int32_t>& host_permuted_fc1_lora_ranks =
      host_lora_workspace_.host_permuted_fc1_lora_ranks;
  std::vector<int32_t>& host_permuted_gated_lora_ranks =
      host_lora_workspace_.host_permuted_gated_lora_ranks;
  std::vector<int64_t>& host_expert_first_token_offset =
      host_lora_workspace_.host_expert_first_token_offset;

  auto fc1_lora_impl = lora_params.fc1_lora_impl;
  int num_reqs = lora_params.num_reqs;

  ScaleBiasType *lora_gated_out = nullptr, *lora_fc1_result = nullptr;

  if (is_gated_activation) {
    lora_gated_out = lora_fc1_result_;
    lora_fc1_result = lora_fc1_result_ + expanded_num_rows * inter_size;
  } else {
    lora_fc1_result = lora_fc1_result_;
  }

  ScaleBiasType* input{};
  if constexpr (use_fp8) {
    TLLM_CHECK(lora_input_);
    bool const scale_is_dequant = true;
    dequantFP8<ScaleBiasType, T>(lora_input_, permuted_data_, num_valid_tokens_ptr, hidden_size,
                                 expanded_num_rows, input_fp8_dequant, scale_is_dequant, stream);
    sync_check_cuda_error(stream);
    input = lora_input_;
  } else if constexpr (!act_fp4) {
    TLLM_CHECK(!lora_input_);
    input = reinterpret_cast<ScaleBiasType*>(permuted_data_);
  }

  void* lora_workspace = lora_params.workspace;
  void* tmp_lora_fc_result = static_cast<void*>(lora_fc1_result);
  int64_t num_valid_tokens = host_expert_first_token_offset[num_experts_per_node];
  int64_t num_reqs_lora =
      std::min(num_valid_tokens, static_cast<int64_t>(num_reqs * num_experts_per_node));

  ::tensorrt_llm::kernels::Lora_run(fc1_lora_impl.get(), num_valid_tokens, num_reqs_lora, input,
                                    host_permuted_fc1_lora_ranks.data(),
                                    host_permuted_fc1_weight_ptrs.data(), 0, &tmp_lora_fc_result,
                                    lora_workspace, stream);

  if (is_gated_activation) {
    void* tmp_lora_gated_result = static_cast<void*>(lora_gated_out);
    ::tensorrt_llm::kernels::Lora_run(fc1_lora_impl.get(), num_valid_tokens, num_reqs_lora, input,
                                      host_permuted_gated_lora_ranks.data(),
                                      host_permuted_gated_weight_ptrs.data(), 0,
                                      &tmp_lora_gated_result, lora_workspace, stream);
  }

  // add bias and reorder
  if (fc1_expert_biases != nullptr) {
    loraAddBias(lora_add_bias_, lora_fc1_result_, fc1_expert_biases, num_valid_tokens_ptr,
                inter_size, permuted_token_selected_experts_, expanded_num_rows,
                is_gated_activation, stream);
    return lora_add_bias_;
  } else if (is_gated_activation) {
    loraReorder(lora_add_bias_, lora_fc1_result_, num_valid_tokens_ptr, inter_size,
                expanded_num_rows, stream);
    return lora_add_bias_;
  } else {
    return lora_fc1_result_;
  }
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
void CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX,
                        Sm90Wfp4Afp8Mode, Enable>::loraFC2(int64_t inter_size, int64_t hidden_size,
                                                           int num_experts_per_node,
                                                           int start_expert,
                                                           int64_t const* num_valid_tokens_ptr,
                                                           int64_t num_tokens,
                                                           LoraParams& lora_params,
                                                           float const* fc2_fp8_quant,
                                                           cudaStream_t stream) {
  std::vector<void const*>& host_permuted_fc2_weight_ptrs =
      host_lora_workspace_.host_permuted_fc2_weight_ptrs;
  std::vector<int32_t>& host_permuted_fc2_lora_ranks =
      host_lora_workspace_.host_permuted_fc2_lora_ranks;
  std::vector<int64_t>& host_expert_first_token_offset =
      host_lora_workspace_.host_expert_first_token_offset;
  auto fc2_lora_impl = lora_params.fc2_lora_impl;
  int num_reqs = lora_params.num_reqs;

  ScaleBiasType* input{};
  if constexpr (use_fp8) {
    TLLM_CHECK(lora_input_);
    bool const scale_is_dequant = false;
    dequantFP8(lora_input_, fc1_result_, num_valid_tokens_ptr, inter_size, num_tokens,
               fc2_fp8_quant, scale_is_dequant, stream);
    sync_check_cuda_error(stream);
    input = lora_input_;
  } else if constexpr (!act_fp4) {
    TLLM_CHECK(!lora_input_);
    input = reinterpret_cast<ScaleBiasType*>(fc1_result_);
  }

  void* lora_workspace = lora_params.workspace;
  int64_t num_valid_tokens = host_expert_first_token_offset[num_experts_per_node];
  void* tmp_lora_fc_result = static_cast<void*>(lora_fc2_result_);
  int64_t num_reqs_lora =
      std::min(num_valid_tokens, static_cast<int64_t>(num_reqs * num_experts_per_node));

  ::tensorrt_llm::kernels::Lora_run(fc2_lora_impl.get(), num_valid_tokens, num_reqs_lora, input,
                                    host_permuted_fc2_lora_ranks.data(),
                                    host_permuted_fc2_weight_ptrs.data(), 0, &tmp_lora_fc_result,
                                    lora_workspace, stream);
  sync_check_cuda_error(stream);
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
void CutlassMoeFCRunner<
    T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
    Enable>::runMoe(void const* input_activations_void, void const* input_sf_void,
                    bool const swizzled_input_sf, int const* token_selected_experts,
                    float const* token_final_scales, void const* fc1_expert_weights_void,
                    void const* fc1_expert_biases_void, ActivationParams fc1_activation_type,
                    void const* fc2_expert_weights_void, void const* fc2_expert_biases_void,
                    QuantParams quant_params, int64_t const num_rows, int64_t const hidden_size,
                    int64_t const unpadded_hidden_size, int64_t const inter_size,
                    int const full_num_experts, int const experts_per_token, char* workspace_ptr,
                    void* final_output_void, int* unpermuted_row_to_permuted_row,
                    MOEParallelismConfig parallelism_config, bool const enable_alltoall,
                    bool use_lora, LoraParams& lora_params, bool use_deepseek_fp8_block_scale,
                    bool use_mxfp8_act_scaling, bool min_latency_mode,
                    MoeMinLatencyParams& min_latency_params, bool enable_pdl, cudaStream_t stream,
                    int const* num_active_tokens_ptr) {
  static constexpr bool int_scales_required = std::is_same<WeightType, uint8_t>::value ||
                                              std::is_same<WeightType, cutlass::uint4b_t>::value ||
                                              use_wfp4a16;
  static constexpr bool fp8_scales_required = std::is_same<WeightType, __nv_fp8_e4m3>::value ||
                                              std::is_same<WeightType, __nv_fp8_e5m2>::value;

  // An empty input may have null data pointers and cannot launch the single-block sort.
  if (num_rows == 0 && !min_latency_mode) return;

  auto const* input_activations = static_cast<InputType const*>(input_activations_void);
  auto const* input_sf =
      input_sf_void
          ? reinterpret_cast<TmaWarpSpecializedGroupedGemmInput::ElementSF const*>(input_sf_void)
          : nullptr;
  auto const* fc1_expert_weights = static_cast<WeightType const*>(fc1_expert_weights_void);
  auto const* fc1_expert_biases = reinterpret_cast<ScaleBiasType const*>(fc1_expert_biases_void);
  auto const* fc2_expert_weights = static_cast<WeightType const*>(fc2_expert_weights_void);
  auto const* fc1_int_scales =
      reinterpret_cast<ScaleBiasType const*>(quant_params.wo.fc1_weight_scales);
  auto const* fc2_int_scales =
      reinterpret_cast<ScaleBiasType const*>(quant_params.wo.fc2_weight_scales);

  auto const* fc1_fp8_dequant = quant_params.fp8.dequant_fc1;
  auto const* fc2_fp8_quant = quant_params.fp8.quant_fc2;
  auto const* fc2_fp8_dequant = quant_params.fp8.dequant_fc2;
  // WMXFP8AMXFP8 keeps dequant scales in mxfp8_mxfp8; remap these shared FP8 pointers so
  // downstream GEMM/TMA setup can reuse the common FP8 code path.
  if (fp8_scales_required && use_mxfp8_act_scaling) {
    TLLM_CHECK_WITH_INFO(quant_params.mxfp8_mxfp8.fc1.weight_block_scale != nullptr,
                         "WMXFP8AMXFP8 requires FC1 weight_block_scale to be non-null");
    fc1_fp8_dequant = quant_params.mxfp8_mxfp8.fc1.global_scale;
    fc2_fp8_dequant = quant_params.mxfp8_mxfp8.fc2.global_scale;
  }
  auto const* input_fp8_dequant = quant_params.fp8.dequant_input;

  auto const* fc2_wfp4afp8_quant_scale =
      (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0)
          ? nullptr
          : quant_params.fp8_mxfp4.fc2.act_global_scale;

  auto const* fc2_expert_biases = reinterpret_cast<ScaleBiasType const*>(fc2_expert_biases_void);
  auto* final_output = static_cast<OutputType*>(final_output_void);
  float const* token_topk_unpermuted_scales = token_final_scales;
  // Note: getDeepSeekBlockScaleGemmRunner will do a sanity check on our template parameters.
  auto* blockscale_gemm_runner =
      use_deepseek_fp8_block_scale ? getDeepSeekBlockScaleGemmRunner() : nullptr;
  bool const use_fused_block_scale_quant =
      (blockscale_gemm_runner != nullptr) && blockscale_gemm_runner->isActivationPrequantized();

  TLLM_CHECK(input_activations);
  TLLM_CHECK(token_selected_experts);
  TLLM_CHECK(fc1_expert_weights);
  TLLM_CHECK(fc2_expert_weights);
  TLLM_CHECK(workspace_ptr);
  // TLLM_CHECK(token_topk_unpermuted_scales);
  TLLM_CHECK(unpermuted_row_to_permuted_row);
  TLLM_CHECK(full_num_experts % parallelism_config.ep_size == 0);
  TLLM_CHECK(full_num_experts % parallelism_config.cluster_size == 0);

  if (quant_params.mxfp8_mxfp4.fc1.weight_block_scale ||
      quant_params.mxfp8_mxfp8.fc1.weight_block_scale) {
    TLLM_CHECK_WITH_INFO(
        hidden_size % (64 * 8 / sizeof_bits<WeightType>::value) == 0,
        "Hidden size %d does not meet minimum alignment requirements for MXFP8 MOE GEMM %d",
        (int)hidden_size, (int)(64 * 8 / sizeof_bits<WeightType>::value));
    TLLM_CHECK_WITH_INFO(
        inter_size % (64 * 8 / sizeof_bits<WeightType>::value) == 0,
        "Inter size %d does not meet minimum alignment requirements for MXFP8 MOE GEMM %d",
        (int)inter_size, (int)(64 * 8 / sizeof_bits<WeightType>::value));
  } else {
    // For NoSmem epilogue schedule, we need to align the output of the GEMM to 256 bits, for gated
    // activation this is automatic if the usual alignment requirement is met
    if (gemm1_config_->epilogue_schedule == cutlass_extensions::EpilogueScheduleType::NO_SMEM &&
        !isGatedActivation(fc1_activation_type)) {
      TLLM_CHECK_WITH_INFO(
          inter_size % (256 / sizeof_bits<WeightType>::value) == 0,
          "Inter size %d does not meet minimum alignment requirements for MOE GEMM %d",
          (int)inter_size, (int)(256 / sizeof_bits<WeightType>::value));
    }

    if (gemm2_config_->epilogue_schedule == cutlass_extensions::EpilogueScheduleType::NO_SMEM) {
      TLLM_CHECK_WITH_INFO(
          gemm2_config_->epilogue_fusion_type !=
              cutlass_extensions::CutlassGemmConfig::EpilogueFusionType::FINALIZE,
          "Got NoSmem epilogue schedule, which is not supported for finalize fusion");
      TLLM_CHECK_WITH_INFO(
          hidden_size % (256 / sizeof_bits<WeightType>::value) == 0,
          "Hidden size %d does not meet minimum alignment requirements for MOE GEMM %d",
          (int)hidden_size, (int)(256 / sizeof_bits<WeightType>::value));
    }

    // Require at least 128 bits of alignment for MOE GEMM
    TLLM_CHECK_WITH_INFO(
        hidden_size % (128 / sizeof_bits<WeightType>::value) == 0,
        "Hidden size %d does not meet minimum alignment requirements for MOE GEMM %d",
        (int)hidden_size, (int)(128 / sizeof_bits<WeightType>::value));
    TLLM_CHECK_WITH_INFO(
        inter_size % (128 / sizeof_bits<WeightType>::value) == 0,
        "Inter size %d does not meet minimum alignment requirements for MOE GEMM %d",
        (int)inter_size, (int)(128 / sizeof_bits<WeightType>::value));
  }

  // These values must fit into an int for building the source maps
  TLLM_CHECK_WITH_INFO(num_rows <= std::numeric_limits<int>::max(), "Number of rows is too large");
  TLLM_CHECK_WITH_INFO(num_rows * full_num_experts <= std::numeric_limits<int>::max(),
                       "Number of rows * num_experts is too large");
  TLLM_CHECK_WITH_INFO(experts_per_token * full_num_experts <= std::numeric_limits<int>::max(),
                       "experts_per_token * num_experts is too large");

  TLLM_CHECK_WITH_INFO(gemm1_config_, "MOE GEMM1 Config is not set");
  TLLM_CHECK_WITH_INFO(gemm2_config_, "MOE GEMM2 Config is not set");

  TLLM_CHECK_WITH_INFO(!use_lora || !act_fp4, "MOE does not support LoRA with FP4 model");

  if (int_scales_required) {
    if (!(quant_params.groupwise.fc1.weight_scales && quant_params.groupwise.fc2.weight_scales)) {
      TLLM_CHECK_WITH_INFO(fc1_int_scales != nullptr,
                           "Weight scales expected but scale for first matmul is a null pointer");
      TLLM_CHECK_WITH_INFO(fc2_int_scales != nullptr,
                           "Weight scales expected but scale for second matmul is a null pointer");
    }
    TLLM_CHECK_WITH_INFO(
        fc1_fp8_dequant == nullptr && fc2_fp8_quant == nullptr && fc2_fp8_dequant == nullptr,
        "FP8 scales are provided for integer quantization");
  } else if (fp8_scales_required && use_mxfp8_act_scaling) {
    TLLM_CHECK_WITH_INFO(
        fc1_fp8_dequant != nullptr,
        "WMXFP8AMXFP8 scales expected but dequant scale for FC1 is a null pointer");
    TLLM_CHECK_WITH_INFO(
        fc2_fp8_dequant != nullptr,
        "WMXFP8AMXFP8 scales expected but dequant scale for FC2 is a null pointer");
    TLLM_CHECK_WITH_INFO(fc1_int_scales == nullptr && fc2_int_scales == nullptr,
                         "Integer scales are provided for WMXFP8AMXFP8 quantization");
  } else if (fp8_scales_required && !use_deepseek_fp8_block_scale) {
    TLLM_CHECK_WITH_INFO(fc1_fp8_dequant != nullptr,
                         "FP8 scales expected but dequant scale for FC1 is a null pointer");
    TLLM_CHECK_WITH_INFO(fc2_fp8_quant != nullptr,
                         "FP8 scales expected but quant scale for FC2 is a null pointer");
    TLLM_CHECK_WITH_INFO(fc2_fp8_dequant != nullptr,
                         "FP8 scales expected but quant scale for FC2 is a null pointer");

    TLLM_CHECK_WITH_INFO(fc1_int_scales == nullptr && fc2_int_scales == nullptr,
                         "Integer scales are provided for FP8 quantization");
  } else if (use_lora && use_fp8) {
    TLLM_CHECK_WITH_INFO(input_fp8_dequant != nullptr,
                         "FP8 scales expected but quant scale for input is a null pointer");
  } else {
    TLLM_CHECK_WITH_INFO(fc1_int_scales == nullptr,
                         "Scales are ignored for fp32/fp16/bf16 but received weight scale for FC1");
    TLLM_CHECK_WITH_INFO(fc2_int_scales == nullptr,
                         "Scales are ignored for fp32/fp16/bf16 but received weight scale for FC2");
    TLLM_CHECK_WITH_INFO(
        fc1_fp8_dequant == nullptr,
        "Scales are ignored for fp32/fp16/bf16 but received dequant scale for FC1");
    TLLM_CHECK_WITH_INFO(fc2_fp8_quant == nullptr,
                         "Scales are ignored for fp32/fp16/bf16 but received quant scale for FC2");
    TLLM_CHECK_WITH_INFO(fc2_fp8_dequant == nullptr,
                         "Scales are ignored for fp32/fp16/bf16 but received quant scale for FC2");
  }

  bool use_awq = quant_params.groupwise.fc1.act_scales && quant_params.groupwise.fc2.act_scales &&
                 !use_wfp4a16;
  int const num_experts_per_node = full_num_experts / parallelism_config.ep_size;

  configureWsPtrs(workspace_ptr, num_rows, hidden_size, inter_size, num_experts_per_node,
                  experts_per_token, fc1_activation_type, parallelism_config, use_lora,
                  use_deepseek_fp8_block_scale, use_mxfp8_act_scaling, min_latency_mode, use_awq);

  int start_expert = num_experts_per_node * parallelism_config.ep_rank;
  int end_expert = start_expert + num_experts_per_node;

  // Rows past the last expert offset hold no token of this rank: with EP they belong to other
  // ranks, with a device token count they lie beyond it.
  bool const needs_num_valid = parallelism_config.ep_size > 1 || num_active_tokens_ptr != nullptr;
  int64_t const* num_valid_tokens_ptr =
      needs_num_valid ? expert_first_token_offset_ + num_experts_per_node : nullptr;

  auto expanded_num_rows = num_rows * experts_per_token;

  if (min_latency_mode) {
    TLLM_CHECK(use_lora == false);
    TLLM_CHECK(use_awq == false);
    TLLM_CHECK(use_fp4 == true);

    buildMinLatencyActiveExpertMaps(
        min_latency_params.num_active_experts_per_node, min_latency_params.experts_to_token_score,
        min_latency_params.active_expert_global_ids, expert_first_token_offset_,
        token_selected_experts, token_final_scales, num_rows, experts_per_token, start_expert,
        end_expert, num_experts_per_node, parallelism_config.cluster_rank,
        parallelism_config.cluster_size, full_num_experts, enable_pdl, stream);
    sync_check_cuda_error(stream);

    auto [gemm1_tma_ws_input, gemm2_tma_ws_input] = setupTmaWarpSpecializedInputs(
        num_rows, expanded_num_rows, fc1_activation_type, hidden_size, unpadded_hidden_size,
        inter_size, num_experts_per_node, input_activations_void, input_sf, final_output,
        fc1_expert_weights, fc2_expert_weights, quant_params, fc1_expert_biases, fc2_expert_biases,
        min_latency_mode, min_latency_params, use_lora, start_expert, parallelism_config,
        enable_pdl, stream);

    // todo: input_activations_void should be nvfp4, waiting for yuxian's mr ready
    Self::gemm1(moe_gemm_runner_, blockscale_gemm_runner,
                reinterpret_cast<T const*>(input_activations_void), fc1_result_, glu_inter_result_,
                expert_first_token_offset_, /*permuted_token_selected_experts=*/nullptr,
                gemm1_tma_ws_input, fc1_expert_weights, fc1_expert_biases, num_valid_tokens_ptr,
                fc1_int_scales, fc1_fp8_dequant,
                use_wfp4afp8 ? fc2_wfp4afp8_quant_scale : fc2_fp8_quant, act_fp8_token_scale_,
                input_sf /*input fp4 scale or expanded fp4 scale*/, fc2_fp4_act_scale_,
                quant_params, num_rows, expanded_num_rows, hidden_size, inter_size,
                num_experts_per_node, fc1_activation_type, alpha_scale_ptr_array_fc1_, !use_lora,
                stream, *gemm1_config_, true, min_latency_params.num_active_experts_per_node,
                min_latency_params.active_expert_global_ids, enable_pdl);
    sync_check_cuda_error(stream);

    auto gemm2_input =
        applyPrequantScale(smoothed_act_, fc1_result_, quant_params.groupwise.fc2.act_scales,
                           num_valid_tokens_ptr, expanded_num_rows, inter_size, use_awq, stream);
    Self::gemm2(moe_gemm_runner_, blockscale_gemm_runner, gemm2_input, final_output, nullptr,
                expert_first_token_offset_, gemm2_tma_ws_input, fc2_expert_weights,
                fc2_expert_biases, fc2_int_scales, fc2_fp8_dequant, fc2_fp4_act_scale_,
                quant_params, token_topk_unpermuted_scales, permuted_token_final_scales_,
                unpermuted_row_to_permuted_row, permuted_row_to_unpermuted_row_,
                token_selected_experts, num_valid_tokens_ptr, num_rows, expanded_num_rows,
                hidden_size, unpadded_hidden_size, inter_size, num_experts_per_node,
                experts_per_token, alpha_scale_ptr_array_fc2_, use_lora, lora_fc2_result_, stream,
                parallelism_config, enable_alltoall, *gemm2_config_, true,
                min_latency_params.num_active_experts_per_node,
                min_latency_params.active_expert_global_ids, enable_pdl);
    sync_check_cuda_error(stream);
  } else {
    bool fused_prologue_result = false;
    if (!use_sm90_mixed_input_gemm) {
      // WAR: fusedBuildExpertMapsSortFirstToken kernel will lead to illegal memory access for
      // W4AFP8
      fused_prologue_result = fusedBuildExpertMapsSortFirstToken(
          token_selected_experts, permuted_row_to_unpermuted_row_, unpermuted_row_to_permuted_row,
          expert_first_token_offset_, num_rows, num_active_tokens_ptr, num_experts_per_node,
          experts_per_token, start_expert, end_expert, enable_pdl, stream);
    }

    if (!fused_prologue_result) {
      TLLM_LOG_TRACE("Falling back to unfused prologue");
      threeStepBuildExpertMapsSortFirstToken(
          token_selected_experts, permuted_token_selected_experts_, permuted_row_to_unpermuted_row_,
          unpermuted_row_to_permuted_row, expert_first_token_offset_, blocked_expert_counts_,
          blocked_expert_counts_cumsum_, blocked_row_to_unpermuted_row_, num_rows,
          num_active_tokens_ptr, num_experts_per_node, experts_per_token, start_expert, enable_pdl,
          stream);
    }

    sync_check_cuda_error(stream);

    bool is_gated_activation = isGatedActivation(fc1_activation_type);

    if (use_lora) {
      std::vector<int>& host_permuted_rows = host_lora_workspace_.host_permuted_rows;
      std::vector<int64_t>& host_expert_first_token_offset =
          host_lora_workspace_.host_expert_first_token_offset;
      host_permuted_rows.resize(expanded_num_rows);
      TLLM_CUDA_CHECK(tensorrt_llm::common::cudaMemcpyAsyncSanitized(
          host_permuted_rows.data(), permuted_row_to_unpermuted_row_,
          expanded_num_rows * sizeof(int), cudaMemcpyDeviceToHost, stream));
      host_expert_first_token_offset.resize(num_experts_per_node + 1);
      TLLM_CUDA_CHECK(tensorrt_llm::common::cudaMemcpyAsyncSanitized(
          host_expert_first_token_offset.data(), expert_first_token_offset_,
          (num_experts_per_node + 1) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
      TLLM_CUDA_CHECK(cudaEventRecord(*(lora_params.memcpy_event_ptr), stream));
    }

    T* gemm1_input_expand =
        use_w4afp8 ? reinterpret_cast<T*>(smoothed_act_) : reinterpret_cast<T*>(permuted_data_);
    float* fp8_token_dequant_scale = nullptr;
    float const* fp8_expert_residual_scale = nullptr;
    int const* humming_permuted_token_selected_experts = nullptr;
    float const** act_fp8_token_scale_ptr_array = nullptr;
    if constexpr (use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0) {
      TLLM_CHECK(quant_params.fp8_mxfp4.fc1.global_scale != nullptr);
      fp8_token_dequant_scale = act_fp8_token_scale_;
      fp8_expert_residual_scale = quant_params.fp8_mxfp4.fc1.global_scale;
      humming_permuted_token_selected_experts = permuted_token_selected_experts_;
      act_fp8_token_scale_ptr_array = alpha_scale_ptr_array_fc1_;
    }
#ifdef ENABLE_FP4
    if constexpr (std::is_same_v<InputType, Fp4Type>) {
      static_assert(std::is_same_v<T, Fp4Type>, "Pre-quantized NVFP4 input expands to NVFP4");
      // Already quantized NVFP4 input: the expansion only gathers the FP4 rows and their SFs
      expandPrequantizedFp4RowsKernelLauncher(
          input_activations, gemm1_input_expand, token_topk_unpermuted_scales,
          permuted_token_final_scales_, permuted_row_to_unpermuted_row_, num_rows, hidden_size,
          experts_per_token, num_experts_per_node, quant_params, expert_first_token_offset_,
          fc1_fp4_act_scale_, input_sf, swizzled_input_sf, enable_pdl, stream);
    } else
#endif
        if (use_fused_block_scale_quant) {
      if constexpr (std::is_same_v<InputType, __nv_bfloat16>) {
        int64_t const packed_rows = std::max<int64_t>(expanded_num_rows, 1);
        int64_t const fc1_scale_leading_dim =
            fp8BlockScaleLeadingDim(packed_rows, num_experts_per_node);
        auto* fp8_a = reinterpret_cast<__nv_fp8_e4m3*>(permuted_data_);
        auto* fp8_scales =
            reinterpret_cast<float*>(reinterpret_cast<char*>(permuted_data_) +
                                     fp8BlockScaleByteOffset(packed_rows, hidden_size));
        // glu_inter_result_ aliases overlapped_gemm1_gemm2_outputs, which is idle until FC1 runs.
        expandInputRowsFp8BlockScaleKernelLauncher(
            input_activations, Fp8BlockScaleActOutput{fp8_a, fp8_scales, fc1_scale_leading_dim},
            token_topk_unpermuted_scales, permuted_token_final_scales_,
            permuted_row_to_unpermuted_row_, num_rows, hidden_size, experts_per_token,
            num_experts_per_node, expert_first_token_offset_, glu_inter_result_,
            parallelism_config.ep_size, enable_pdl, stream);
      } else {
        TLLM_CHECK_WITH_INFO(false, "Prequantized block-scale FC1 assumes BF16 InputType");
      }
    } else {
      // Only NVFP4xNVFP4 supports FC1 per-expert act scale
      bool use_per_expert_act_scale =
          use_fp4 ? quant_params.fp4.fc1.use_per_expert_act_scale : false;
      expandInputRowsKernelLauncher(
          input_activations, gemm1_input_expand, token_topk_unpermuted_scales,
          permuted_token_final_scales_, permuted_row_to_unpermuted_row_,
          humming_permuted_token_selected_experts, num_rows, hidden_size, experts_per_token,
          num_experts_per_node, quant_params, use_per_expert_act_scale, expert_first_token_offset_,
          fc1_fp4_act_scale_, input_sf, swizzled_input_sf,
          (use_w4afp8 && !use_fp8_input) ? quant_params.groupwise.fc1.act_scales : nullptr,
          fp8_token_dequant_scale, fp8_expert_residual_scale, act_fp8_token_scale_ptr_array,
          enable_pdl, stream);
    }

    int64_t* gemm_expert_first_token_offset = expert_first_token_offset_;
    // A device token count can leave a single rank (or an all-to-all rank) with no local row,
    // which the padding below does not cover; the binding rejects the combination.
    TLLM_CHECK_WITH_INFO(!(use_deepseek_fp8_block_scale && num_active_tokens_ptr != nullptr),
                         "num_active_tokens is not supported with DeepSeek FP8 block scaling");
    // Grouped FP8 block-scale GEMMs need at least one local row. For an empty EP
    // rank, pad a zero row using separate GEMM offsets. Preserve routing metadata
    // so the all-gather/reduce-scatter finalizer discards the dummy row. A call
    // with no tokens has no permuted buffer to pad.
    if (use_deepseek_fp8_block_scale && parallelism_config.ep_size > 1 && !enable_alltoall &&
        num_rows > 0) {
      TLLM_CHECK(gemm_expert_first_token_offset_ != nullptr);
      Fp8BlockScaleActOutput fused_pad_out{};
      if (use_fused_block_scale_quant) {
        int64_t const packed_rows = std::max<int64_t>(expanded_num_rows, 1);
        fused_pad_out.fp8_out = reinterpret_cast<__nv_fp8_e4m3*>(permuted_data_);
        fused_pad_out.scales =
            reinterpret_cast<float*>(reinterpret_cast<char*>(permuted_data_) +
                                     fp8BlockScaleByteOffset(packed_rows, hidden_size));
        fused_pad_out.scale_leading_dim =
            fp8BlockScaleLeadingDim(packed_rows, num_experts_per_node);
      }
      padEmptyFp8BlockScaleMoeInput(gemm1_input_expand, expert_first_token_offset_,
                                    gemm_expert_first_token_offset_, num_experts_per_node,
                                    hidden_size, stream, fused_pad_out);
      gemm_expert_first_token_offset = gemm_expert_first_token_offset_;
    }
    auto const* gemm1_input = gemm1_input_expand;

    sync_check_cuda_error(stream);

    auto [gemm1_tma_ws_input, gemm2_tma_ws_input] = setupTmaWarpSpecializedInputs(
        num_rows, expanded_num_rows, fc1_activation_type, hidden_size, unpadded_hidden_size,
        inter_size, num_experts_per_node, input_activations_void, input_sf, final_output,
        fc1_expert_weights, fc2_expert_weights, quant_params, fc1_expert_biases, fc2_expert_biases,
        min_latency_mode, min_latency_params, use_lora, start_expert, parallelism_config,
        enable_pdl, stream);

    auto* gemm1_result = fc1_result_;
    auto* gemm2_result = fc2_result_;
    bool const use_fused_activation_epilogue =
        gemm1_tma_ws_input.fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION;
    if constexpr (use_mxfp8) {
      if (use_fused_activation_epilogue) {
        // Keep the member workspace aliases stable across calls. The fused
        // MXFP8 path reverses their roles for this invocation only.
        gemm1_result = reinterpret_cast<T*>(fc2_result_);
        gemm2_result = static_cast<void*>(fc1_result_);
      }
    }

    if (use_lora) {
      bool all_token_without_lora = setupLoraWorkspace(
          expanded_num_rows, num_rows, inter_size, hidden_size, start_expert, is_gated_activation,
          num_experts_per_node, needs_num_valid, lora_params, stream);

      if (!all_token_without_lora) {
        fc1_expert_biases =
            loraFC1(expanded_num_rows, inter_size, hidden_size, num_experts_per_node, start_expert,
                    num_valid_tokens_ptr, is_gated_activation, fc1_expert_biases, lora_params,
                    input_fp8_dequant, stream);
        sync_check_cuda_error(stream);
      } else {
        use_lora = false;
      }
    }

    if constexpr (!use_w4afp8) {
      gemm1_input =
          applyPrequantScale(smoothed_act_, permuted_data_, quant_params.groupwise.fc1.act_scales,
                             num_valid_tokens_ptr, expanded_num_rows, hidden_size, use_awq, stream);
    }
    sync_check_cuda_error(stream);
    int64_t const expected_tokens_per_expert =
        (expanded_num_rows + full_num_experts - 1) / full_num_experts;
    Self::gemm1(moe_gemm_runner_, blockscale_gemm_runner, gemm1_input, gemm1_result,
                glu_inter_result_, gemm_expert_first_token_offset,
                humming_permuted_token_selected_experts, gemm1_tma_ws_input, fc1_expert_weights,
                fc1_expert_biases, num_valid_tokens_ptr, fc1_int_scales, fc1_fp8_dequant,
                use_wfp4afp8 ? fc2_wfp4afp8_quant_scale : fc2_fp8_quant, act_fp8_token_scale_,
                fc1_fp4_act_scale_, fc2_fp4_act_scale_, quant_params, num_rows, expanded_num_rows,
                hidden_size, inter_size, num_experts_per_node, fc1_activation_type,
                alpha_scale_ptr_array_fc1_, !use_lora, stream, *gemm1_config_, false, nullptr,
                nullptr, enable_pdl, expected_tokens_per_expert);
    sync_check_cuda_error(stream);

    if (use_lora) {
      loraFC2(inter_size, hidden_size, num_experts_per_node, start_expert, num_valid_tokens_ptr,
              expanded_num_rows, lora_params, fc2_fp8_quant, stream);
      sync_check_cuda_error(stream);
    }

    auto gemm2_input =
        applyPrequantScale(smoothed_act_, gemm1_result, quant_params.groupwise.fc2.act_scales,
                           num_valid_tokens_ptr, expanded_num_rows, inter_size, use_awq, stream);
    sync_check_cuda_error(stream);
    void* const fc2_gemm_output = use_fused_block_scale_quant ? glu_inter_result_ : gemm2_result;
    Self::gemm2(moe_gemm_runner_, blockscale_gemm_runner, gemm2_input, fc2_gemm_output,
                final_output, gemm_expert_first_token_offset, gemm2_tma_ws_input,
                fc2_expert_weights, fc2_expert_biases, fc2_int_scales, fc2_fp8_dequant,
                fc2_fp4_act_scale_, quant_params, token_topk_unpermuted_scales,
                permuted_token_final_scales_, unpermuted_row_to_permuted_row,
                permuted_row_to_unpermuted_row_, token_selected_experts, num_valid_tokens_ptr,
                num_rows, expanded_num_rows, hidden_size, unpadded_hidden_size, inter_size,
                num_experts_per_node, experts_per_token, alpha_scale_ptr_array_fc2_, use_lora,
                lora_fc2_result_, stream, parallelism_config, enable_alltoall, *gemm2_config_,
                false, nullptr, nullptr, enable_pdl, num_active_tokens_ptr, fp32_final_output_);
    sync_check_cuda_error(stream);
  }
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
std::pair<TmaWarpSpecializedGroupedGemmInput, TmaWarpSpecializedGroupedGemmInput>
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::
    computeStridesTmaWarpSpecialized(
        int64_t const* expert_first_token_offset, TmaWarpSpecializedGroupedGemmInput layout_info1,
        TmaWarpSpecializedGroupedGemmInput layout_info2, int64_t num_tokens,
        int64_t expanded_num_tokens, int64_t gemm1_n, int64_t gemm1_k, int64_t gemm2_n,
        int64_t gemm2_k, int const num_experts_per_node, T const* gemm1_in, T const* gemm2_in,
        WeightType const* weights1, WeightType const* weights2, float const* fp8_dequant1,
        float const* fp8_dequant2,
        TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat1,
        TmaWarpSpecializedGroupedGemmInput::ElementSF const* fp4_act_flat2,
        QuantParams quant_params, ScaleBiasType const* bias1, ScaleBiasType const* bias2,
        UnfusedGemmOutputType* gemm1_output, UnfusedGemmOutputType* gemm2_output,
        float const* router_scales, int const* permuted_row_to_unpermuted_row, bool enable_pdl,
        cudaStream_t stream) {
  // Always nullptr
  layout_info1.ptr_c = nullptr;
  layout_info1.stride_c = nullptr;
  layout_info2.ptr_c = nullptr;
  layout_info2.stride_c = nullptr;

  layout_info1.fused_finalize_epilogue.ptr_bias = nullptr;
  if (!bias2) {
    layout_info2.fused_finalize_epilogue.ptr_bias = nullptr;
  }

  constexpr bool use_humming_pre_mma =
      use_wfp4afp8 && Sm90Wfp4Afp8Mode == Sm90Wfp4Afp8ScaleMode::kHummingPreMmaE8M0;
  auto alpha_scale_flat1 = use_fp4 ? quant_params.fp4.fc1.global_scale
                           : (use_wfp4afp8 && !use_humming_pre_mma)
                               ? quant_params.fp8_mxfp4.fc1.global_scale
                           : use_fp8 ? fp8_dequant1
                                     : nullptr;
  auto alpha_scale_flat2 = use_fp4 ? quant_params.fp4.fc2.global_scale
                           : (use_wfp4afp8 && !use_humming_pre_mma)
                               ? quant_params.fp8_mxfp4.fc2.global_scale
                           : use_fp8 ? fp8_dequant2
                                     : nullptr;
  if (!alpha_scale_flat1 && !alpha_scale_flat2) {
    layout_info1.alpha_scale_ptr_array = nullptr;
    layout_info2.alpha_scale_ptr_array = nullptr;
  }

  layout_info1.int4_groupwise_params.enabled = use_sm90_mixed_input_gemm;
  layout_info2.int4_groupwise_params.enabled = use_sm90_mixed_input_gemm;
  bool const use_mxfp4_weight_scale = use_wfp4a16 || use_wfp4afp8;
  layout_info1.int4_groupwise_params.use_wfp4a16 = use_mxfp4_weight_scale;
  layout_info2.int4_groupwise_params.use_wfp4a16 = use_mxfp4_weight_scale;

  layout_info1.fpX_block_scaling_type = getScalingType();
  layout_info2.fpX_block_scaling_type = getScalingType();

  // Use a smaller block size to spread work across multiple SMs. Each thread handles one expert,
  // so we only need num_experts_per_node threads total. With 1 warp per block, 128 experts
  // yields 4 blocks across 4 SMs instead of 1 block on 1 SM.
  int const threads = std::min(32, num_experts_per_node);
  int const blocks = (num_experts_per_node + threads - 1) / threads;

  auto* kernel_instance =
      &computeStridesTmaWarpSpecializedKernel<T, WeightType, OutputType, ScaleBiasType>;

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
  cudaLaunchKernelEx(&config, kernel_instance, expert_first_token_offset, layout_info1,
                     layout_info2, num_tokens, expanded_num_tokens, gemm1_n, gemm1_k, gemm2_n,
                     gemm2_k, num_experts_per_node, gemm1_in, gemm2_in, weights1, weights2,
                     alpha_scale_flat1, alpha_scale_flat2, fp4_act_flat1, fp4_act_flat2,
                     quant_params, bias1, bias2, gemm1_output, gemm2_output, router_scales,
                     permuted_row_to_unpermuted_row);

  return std::make_pair(layout_info1, layout_info2);
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
std::pair<TmaWarpSpecializedGroupedGemmInput, TmaWarpSpecializedGroupedGemmInput>
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::
    computeStridesTmaWarpSpecializedLowLatency(
        TmaWarpSpecializedGroupedGemmInput layout_info1,
        TmaWarpSpecializedGroupedGemmInput layout_info2, int64_t num_tokens, int64_t gemm1_n,
        int64_t gemm1_k, int64_t gemm2_n, int64_t gemm2_k, int const num_experts, T const* input1,
        T const* input2, WeightType const* weights1, WeightType const* weights2,
        float const* fp8_dequant1, float const* fp8_dequant2,
        TmaWarpSpecializedGroupedGemmInput::ElementSF const* fc1_fp4_act_flat,
        TmaWarpSpecializedGroupedGemmInput::ElementSF const* fc2_fp4_act_flat,
        QuantParams quant_params, ScaleBiasType const* bias1, ScaleBiasType const* bias2,
        UnfusedGemmOutputType* output1, UnfusedGemmOutputType* output2,
        int const* num_active_experts_per, int const* active_expert_global_ids, int start_expert,
        bool enable_pdl, cudaStream_t stream) {
  TLLM_THROW("Min latency mode is no longer supported");
}

template <class T, class WeightType, class OutputType, class InputType, class BackBoneType,
          bool IsMXFPX, Sm90Wfp4Afp8ScaleMode Sm90Wfp4Afp8Mode, class Enable>
std::pair<TmaWarpSpecializedGroupedGemmInput, TmaWarpSpecializedGroupedGemmInput>
CutlassMoeFCRunner<T, WeightType, OutputType, InputType, BackBoneType, IsMXFPX, Sm90Wfp4Afp8Mode,
                   Enable>::
    setupTmaWarpSpecializedInputs(int64_t num_rows, int64_t expanded_num_rows,
                                  ActivationParams fc1_activation_type, int64_t hidden_size,
                                  int64_t unpadded_hidden_size, int64_t inter_size,
                                  int64_t num_experts_per_node, void const* input_activations_void,
                                  TmaWarpSpecializedGroupedGemmInput::ElementSF const* input_sf,
                                  void* final_output, WeightType const* fc1_expert_weights,
                                  WeightType const* fc2_expert_weights, QuantParams quant_params,
                                  ScaleBiasType const* fc1_expert_biases,
                                  ScaleBiasType const* fc2_expert_biases, bool min_latency_mode,
                                  MoeMinLatencyParams& min_latency_params, bool use_lora,
                                  int start_expert, MOEParallelismConfig parallelism_config,
                                  bool enable_pdl, cudaStream_t stream) {
  auto gemm1_tma_ws_input = tma_ws_grouped_gemm1_input_;
  auto gemm2_tma_ws_input = tma_ws_grouped_gemm2_input_;

  // Set enable_pdl for both GEMM inputs
  gemm1_tma_ws_input.enable_pdl = enable_pdl;
  gemm2_tma_ws_input.enable_pdl = enable_pdl;
  if (!moe_gemm_runner_.isTmaWarpSpecialized(*gemm1_config_) &&
      !moe_gemm_runner_.isTmaWarpSpecialized(*gemm2_config_)) {
    return std::make_pair(gemm1_tma_ws_input, gemm2_tma_ws_input);
  }

  bool use_awq = quant_params.groupwise.fc1.act_scales && quant_params.groupwise.fc2.act_scales &&
                 !use_wfp4a16;

  bool is_gated_activation = isGatedActivation(fc1_activation_type);
  int64_t const fc1_out_size = is_gated_activation ? inter_size * 2 : inter_size;

  bool has_different_gemm_output_type = !std::is_same_v<T, UnfusedGemmOutputType>;
  bool const has_intermediate = has_different_gemm_output_type || is_gated_activation;
  auto* gemm1_output = has_intermediate ? glu_inter_result_ : static_cast<void*>(fc1_result_);

  bool use_prequant_scale_kernel = use_awq && !std::is_same_v<T, WeightType>;
  auto gemm2_input = use_prequant_scale_kernel ? smoothed_act_ : fc1_result_;
  auto* gemm2_output = fc2_result_;

  if (min_latency_mode) {
    auto gemm1_input = input_activations_void;

    gemm1_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE;
    gemm2_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE;
    gemm1_tma_ws_input.swap_ab = true;
    gemm2_tma_ws_input.swap_ab = true;

    TLLM_CHECK_WITH_INFO(gemm1_input != gemm1_output, "Input and output buffers are overlapping");
    return Self::computeStridesTmaWarpSpecializedLowLatency(
        gemm1_tma_ws_input, gemm2_tma_ws_input, num_rows, fc1_out_size, hidden_size, hidden_size,
        inter_size, num_experts_per_node, reinterpret_cast<T const*>(gemm1_input),
        reinterpret_cast<T const*>(gemm2_input), fc1_expert_weights, fc2_expert_weights,
        quant_params.fp8.dequant_fc1, quant_params.fp8.dequant_fc2, input_sf, fc2_fp4_act_scale_,
        quant_params, nullptr, nullptr, reinterpret_cast<UnfusedGemmOutputType*>(gemm1_output),
        reinterpret_cast<UnfusedGemmOutputType*>(fc2_result_),
        min_latency_params.num_active_experts_per_node, min_latency_params.active_expert_global_ids,
        start_expert, enable_pdl, stream);
  } else {
    auto gemm1_input = use_prequant_scale_kernel ? smoothed_act_ : permuted_data_;

    gemm1_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE;
    gemm2_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE;

    gemm1_tma_ws_input.swap_ab = gemm1_config_->swap_ab;
    gemm2_tma_ws_input.swap_ab = gemm2_config_->swap_ab;
    gemm1_tma_ws_input.precomputed_scheduler_total_routed_tokens = expanded_num_rows;
    gemm2_tma_ws_input.precomputed_scheduler_total_routed_tokens = expanded_num_rows;

    bool const activation_fusion_dtype = use_mxfp8 || (std::is_same_v<T, __nv_bfloat16> &&
                                                       std::is_same_v<WeightType, __nv_bfloat16>);
    bool const use_fused_clamped_relu2 =
        activation_fusion_dtype && gemm1_config_->sm_version >= 100 &&
        gemm1_config_->sm_version < 110 &&
        fc1_activation_type.activation_type == ActivationType::ClampedRelu2 &&
        fc1_activation_type.clamped_relu2_limit != nullptr && fc1_expert_biases == nullptr &&
        !use_lora && !gemm1_tma_ws_input.swap_ab;
    if (use_fused_clamped_relu2) {
      gemm1_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION;
      gemm1_tma_ws_input.fused_activation_epilogue.clamp_limit =
          fc1_activation_type.clamped_relu2_limit;
      if constexpr (use_mxfp8) {
        // The ordinary MXFP8 path needs a BF16 GEMM1 intermediate. Reverse the
        // two large scratch roles so the fused epilogue can write MXFP8 without
        // overlapping the permuted input that GEMM1 is still reading.
        gemm1_output = fc2_result_;
        gemm2_input = reinterpret_cast<T*>(fc2_result_);
        gemm2_output = static_cast<void*>(fc1_result_);
        TLLM_CHECK_WITH_INFO(gemm2_input != gemm2_output,
                             "GEMM2 input and output buffers are overlapping");
        TLLM_CHECK_WITH_INFO(fc1_fp4_act_scale_ != fc2_fp4_act_scale_,
                             "Fused GEMM1 input and output scale buffers are overlapping");
      }
    }
    TLLM_CHECK_WITH_INFO(
        (gemm1_tma_ws_input.swap_ab && gemm2_tma_ws_input.swap_ab) || !use_sm90_mixed_input_gemm,
        "Hopper mixed-input grouped GEMM requires swap_ab");

    bool apply_bias = parallelism_config.tp_rank == 0;
    auto* fc2_bias = apply_bias ? fc2_expert_biases : nullptr;
    bool gemm2_using_finalize_fusion =
        gemm2_config_->epilogue_fusion_type ==
        cutlass_extensions::CutlassGemmConfig::EpilogueFusionType::FINALIZE;
    bool using_fused_finalize = use_fused_finalize_ && gemm2_using_finalize_fusion &&
                                !use_sm90_mixed_input_gemm && !use_lora;
    TLLM_CHECK_WITH_INFO(
        using_fused_finalize == gemm2_using_finalize_fusion,
        "GEMM2 tactic requests finalize fusion, but the runner is not configured to use it");
    if (using_fused_finalize) {
      assert(min_latency_mode == false);
      bool use_reduction = expanded_num_rows > num_rows;
      gemm2_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::FINALIZE;
      gemm2_tma_ws_input.setFinalizeFusionParams(final_output, unpadded_hidden_size, num_rows,
                                                 use_reduction);
    }

    TLLM_CHECK_WITH_INFO(gemm1_input != gemm1_output, "Input and output buffers are overlapping");
    return Self::computeStridesTmaWarpSpecialized(
        expert_first_token_offset_, gemm1_tma_ws_input, gemm2_tma_ws_input, num_rows,
        expanded_num_rows, fc1_out_size, hidden_size, hidden_size, inter_size, num_experts_per_node,
        reinterpret_cast<T const*>(gemm1_input), reinterpret_cast<T const*>(gemm2_input),
        fc1_expert_weights, fc2_expert_weights, quant_params.fp8.dequant_fc1,
        quant_params.fp8.dequant_fc2, fc1_fp4_act_scale_, fc2_fp4_act_scale_, quant_params,
        fc1_expert_biases, fc2_bias, reinterpret_cast<UnfusedGemmOutputType*>(gemm1_output),
        reinterpret_cast<UnfusedGemmOutputType*>(gemm2_output), permuted_token_final_scales_,
        permuted_row_to_unpermuted_row_, enable_pdl, stream);
  }
}

// ==================== Helper for getting load balanced routing for profiling
// ==================================

__global__ void prepareFakeRouterBuffers(int* token_selected_experts, int64_t num_tokens, int64_t k,
                                         int64_t num_experts) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t sample = blockIdx.y;
  if (tid >= num_tokens) {
    return;
  }

  // Offset the buffers to the start of the sample
  token_selected_experts += sample * num_tokens * k;

  // This is not perf sensitive we just init the state here every time prepare is called
  // This means the first N tokens will always have the same distribution, regardless of num_tokens
  curandStatePhilox4_32_10_t state;
  curand_init(sample, tid, 0, &state);
  for (int k_idx = 0; k_idx < k; k_idx++) {
    while (true) {
      // curand_uniform includes 1 but not 0, so round up and subtract 1
      int expert = std::ceil(static_cast<float>(num_experts) * curand_uniform(&state)) - 1;

      bool valid = true;
      for (int prev_k = 0; prev_k < k_idx; prev_k++) {
        int prev_expert = token_selected_experts[k * tid + prev_k];
        if (expert == prev_expert) {
          valid = false;
          break;
        }
      }

      if (valid) {
        token_selected_experts[k * tid + k_idx] = expert;
        break;
      }
    }
  }
}

__global__ void populateRandomBufferKernel(void* buffer_void, size_t size) {
  int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= size) {
    return;
  }

  curandStatePhilox4_32_10_t state;
  curand_init(size, tid, 0, &state);

  constexpr int elem_per_thread = 128 / sizeof(uint4);
  auto* buffer = reinterpret_cast<uint4*>(buffer_void);
#pragma unroll
  for (int i = 0; i < elem_per_thread; i++) buffer[tid * elem_per_thread + i] = curand4(&state);
}

__global__ void initializeProfilerClampedRelu2Limit(float* limit) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *limit = 16.0f;
  }
}

template <int BLOCK_SIZE, int NUM_ROUTING_SAMPLES>
__global__ void prepareMinLatencyBuffer(int* num_active_experts_per_node,
                                        int* active_expert_global_ids,
                                        int64_t* expert_first_token_offset, int const num_tokens,
                                        int const num_experts_per_token,
                                        int const num_experts_per_node) {
  int tid = threadIdx.x;
  int bid = blockIdx.x;

  // 0. set offset
  num_active_experts_per_node += bid;
  active_expert_global_ids += bid * num_experts_per_node;
  expert_first_token_offset += bid * (num_experts_per_node + 1);

  // 1. set the num_active_experts_per_node
  int num_active = max(1, (int)(bid * ((float)num_experts_per_node / NUM_ROUTING_SAMPLES)));
  *num_active_experts_per_node = num_active;

  // 2. generate random active experts
  extern __shared__ float s_buf[];
  float* expert_refs = s_buf;
  int* expert_refs_idx = reinterpret_cast<int*>(expert_refs + num_experts_per_node);

  curandState_t local_state;
  curand_init(bid, tid, 0, &local_state);
  for (int i = tid; i < num_experts_per_node; i += BLOCK_SIZE) {
    expert_refs[i] = (float)curand_uniform(&local_state);
    expert_refs_idx[i] = (int)i;
  }
  __syncthreads();

  float thread_key[1];
  int thread_value[1];
  thread_key[0] = std::numeric_limits<float>::max();
  thread_value[0] = num_experts_per_node;

  if (tid < num_experts_per_node) {
    thread_key[0] = expert_refs[tid];
    thread_value[0] = expert_refs_idx[tid];
  }

  using BlockRadixSort = cub::BlockRadixSort<float, BLOCK_SIZE, 1, int>;
  using BlockRadixSortValue = cub::BlockRadixSort<int, BLOCK_SIZE, 1>;

  union TempStorage {
    typename BlockRadixSort::TempStorage key_value;
    typename BlockRadixSortValue::TempStorage value;
  };
  __shared__ union TempStorage temp_storage;

  BlockRadixSort(temp_storage.key_value).Sort(thread_key, thread_value);
  __syncthreads();

  if (tid > num_active) {
    thread_value[0] = std::numeric_limits<int>::max();
  }
  BlockRadixSortValue(temp_storage.value).Sort(thread_value);
  __syncthreads();

  // 3. set the active_expert_global_ids and expert_first_token_offset
  for (int i = tid; i < num_experts_per_node; i += BLOCK_SIZE) {
    if (i < num_active) {
      active_expert_global_ids[i] = thread_value[0];
      expert_first_token_offset[i] = i * num_tokens;
    } else {
      active_expert_global_ids[i] = -1;
      expert_first_token_offset[i] = num_active * num_tokens;
    }
  }
  if (tid == 0) {
    expert_first_token_offset[num_experts_per_node] = num_active * num_tokens;
  }
}

void populateRandomBuffer(void* buffer_void, size_t size, cudaStream_t stream) {
  // Each thread initialises 128 bytes
  TLLM_CHECK_WITH_INFO(size % 128 == 0, "Unexpected size alignment");
  auto threads = size / 128;
  populateRandomBufferKernel<<<ceilDiv(threads, 128), 128, 0, stream>>>(buffer_void, threads);
}

std::map<std::string, std::pair<size_t, size_t>> GemmProfilerBackend::getProfilerWorkspaces(
    int maxM, bool is_tma_ws_input) {
  size_t k = mK;
  size_t num_expanded_tokens = mMinLatencyMode ? maxM * mNumExpertsPerNode : maxM * k;

  TLLM_CHECK(mDType != nvinfer1::DataType::kINT4);
  // nvllm still uses int64 because torch doesn't have fp4 yet.
  bool is_4bit_act = mDType == nvinfer1::DataType::kFP4 || mDType == nvinfer1::DataType::kINT64;
  bool is_4bit_weight = mWType == nvinfer1::DataType::kINT4 || mWType == nvinfer1::DataType::kFP4 ||
                        mWType == nvinfer1::DataType::kINT64;
  TLLM_CHECK_WITH_INFO(!is_4bit_act || is_4bit_weight,
                       "Cannot have 4-bit activation with non-4-bit weight");
  float dtype_bytes = is_4bit_act ? 0.5f
                                  : static_cast<float>((mWType == nvinfer1::DataType::kINT4 ||
                                                        mWType == nvinfer1::DataType::kUINT8)
                                                           ? getDTypeSize(mOType)
                                                           : getDTypeSize(mDType));
  float weight_bytes = is_4bit_weight ? 0.5f : static_cast<float>(getDTypeSize(mWType));
  size_t output_bytes = getDTypeSize(mOType);
  size_t gemm_output_bytes =
      (mOType == nvinfer1::DataType::kFP8)
          ? sizeof(TmaWarpSpecializedGroupedGemmInput::OutputTypeAdaptor_t<__nv_fp8_e4m3>)
          : output_bytes;

  size_t hidden_size = mExpertHiddenSize;
  size_t inter_size = mExpertInterSize;  // Already divided by TP
  size_t num_experts_per_node = mNumExpertsPerNode;

  size_t fc1_out_size = inter_size;
  if (isGatedActivation(mActivationType)) {
    fc1_out_size = inter_size * 2;
  }

  // TODO Needs updated when gather/finalize fusion is integrated
  size_t input_size1 = hidden_size * num_expanded_tokens * dtype_bytes;
  size_t output_size1 = inter_size * num_expanded_tokens * dtype_bytes;

  size_t input_size2 = inter_size * num_expanded_tokens * dtype_bytes;
  size_t output_size2 = hidden_size * output_bytes;

  size_t input_size = mGemmToProfile == GemmToProfile::GEMM_1 ? input_size1 : input_size2;
  size_t output_size = mGemmToProfile == GemmToProfile::GEMM_1 ? output_size1 : output_size2;

  // This may allocate a pointer when not required. That's fine it will be ignored at the cost of
  // some memory
  size_t intermediate_size1 =
      fc1_out_size * num_expanded_tokens * gemm_output_bytes;  // Note gemm_output_bytes
  size_t intermediate_size2 =
      hidden_size * num_expanded_tokens * gemm_output_bytes;  // Note gemm_output_bytes

  size_t intermediate_size =
      mGemmToProfile == GemmToProfile::GEMM_1 ? intermediate_size1 : intermediate_size2;

  size_t weights_1 = hidden_size * fc1_out_size * num_experts_per_node * weight_bytes;
  size_t bias_1 = mBias ? fc1_out_size * num_experts_per_node * dtype_bytes : 0;
  if (mUseLora && !is_tma_ws_input) bias_1 = output_size1;
  size_t weights_2 = hidden_size * inter_size * num_experts_per_node * weight_bytes;
  size_t bias_2 = mBias ? hidden_size * num_experts_per_node * dtype_bytes : 0;

  size_t weights_size =
      mNeedWeights ? (mGemmToProfile == GemmToProfile::GEMM_1 ? weights_1 : weights_2) : 0;
  size_t bias_size = mGemmToProfile == GemmToProfile::GEMM_1 ? bias_1 : bias_2;

  // TODO Make quant 2 & 4 bigger for FP8 if we ever change to scaling per expert
  bool is_int_w_quant =
      (mWType == nvinfer1::DataType::kINT8 || mWType == nvinfer1::DataType::kINT4 ||
       mWType == nvinfer1::DataType::kUINT8) &&
      mGroupSize <= 0;
  bool is_int_groupwise_w_quant =
      (mWType == nvinfer1::DataType::kINT8 || mWType == nvinfer1::DataType::kINT4 ||
       mWType == nvinfer1::DataType::kUINT8) &&
      mGroupSize > 0;
  bool is_fp8_act_quant = mDType == nvinfer1::DataType::kFP8;
  bool is_fp8_w_quant = mWType == nvinfer1::DataType::kFP8;
  bool const is_native_wfp4afp8_family = isNativeWfp4Afp8Family();
  // NVFP4 uses the same six quant workspaces as wfp4afp8 (issue #4003).
  bool const is_native_wfp4afp4_family = isNativeWfp4Afp4Family();
  // This predicate identifies the SM90 FP8 activation x packed-MXFP4 storage
  // family.  Sm90Wfp4Afp8ScaleMode selects Humming/pre-MMA vs future post-MMA
  // semantics; do not infer the semantic path from dtype/layout alone.
  bool const is_sm90_wfp4afp8_family = isSm90Wfp4Afp8Family();
  checkSm90Wfp4Afp8ScaleMode();
  bool is_w4afp8_quant = is_int_groupwise_w_quant && is_fp8_act_quant && !is_sm90_wfp4afp8_family;
  bool is_wfp4a16_quant =
      (mDType == nvinfer1::DataType::kHALF || mDType == nvinfer1::DataType::kBF16) &&
      mWType == nvinfer1::DataType::kUINT8;

  // Int sizes
  size_t quant_1_size = is_int_w_quant ? fc1_out_size * num_experts_per_node * dtype_bytes : 0;
  size_t quant_2_size = is_int_w_quant ? hidden_size * num_experts_per_node * dtype_bytes : 0;
  if (is_int_w_quant) {
    quant_1_size = fc1_out_size * num_experts_per_node * dtype_bytes;
    quant_2_size = hidden_size * num_experts_per_node * dtype_bytes;
  } else if ((is_int_groupwise_w_quant && !is_sm90_wfp4afp8_family) || is_wfp4a16_quant) {
    quant_1_size = fc1_out_size * num_experts_per_node * dtype_bytes * hidden_size / mGroupSize;
    quant_2_size = hidden_size * num_experts_per_node * dtype_bytes * inter_size / mGroupSize;
  }

  // FP8 sizes
  quant_1_size = is_fp8_w_quant ? num_experts_per_node * sizeof(float) : quant_1_size;
  quant_2_size = is_fp8_w_quant ? sizeof(float) : quant_2_size;
  size_t quant_3_size = is_fp8_w_quant ? num_experts_per_node * sizeof(float) : 0;
  size_t quant_4_size = 0;  // Currently ignored by the GEMM
  if (is_int_groupwise_w_quant) {
    quant_3_size = quant_1_size;
    quant_4_size = quant_2_size;
  }

  // FP4 sizes
  bool const use_humming_pre_mma = isHummingPreMmaScaleMode();
  size_t quant_5_size = 0;
  size_t quant_6_size = 0;
  if (is_native_wfp4afp8_family || is_native_wfp4afp4_family) {
    quant_1_size = sizeof(float);
    // fc1 scale factors span fc1_out_size rows (2x inter_size when gated),
    // matching the gemm1_n the profiler consumes them with.
    quant_2_size =
        getOffsetWeightSF(num_experts_per_node, fc1_out_size, hidden_size, mScalingType) *
        sizeof(TmaWarpSpecializedGroupedGemmInput::ElementSF);
    quant_3_size = num_experts_per_node * sizeof(float);
    quant_4_size = sizeof(float);
    quant_5_size = getOffsetWeightSF(num_experts_per_node, hidden_size, inter_size, mScalingType) *
                   sizeof(TmaWarpSpecializedGroupedGemmInput::ElementSF);
    quant_6_size = num_experts_per_node * sizeof(float);
  } else if (is_sm90_wfp4afp8_family) {
    quant_1_size = sizeof(float);
    quant_2_size =
        getOffsetWeightSF(num_experts_per_node, fc1_out_size, hidden_size,
                          TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX) *
        sizeof(TmaWarpSpecializedGroupedGemmInput::ElementSF);
    quant_3_size = num_experts_per_node * sizeof(float);
    quant_4_size = sizeof(float);
    quant_5_size =
        getOffsetWeightSF(num_experts_per_node, hidden_size, inter_size,
                          TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX) *
        sizeof(TmaWarpSpecializedGroupedGemmInput::ElementSF);
    quant_6_size = num_experts_per_node * sizeof(float);
  }

  // MXFP8xMXFP8 sizes: the FP8 branch above only reserves per-tensor float
  // scalars, but block-scaled MXFP8 needs per-expert weight block SFs and
  // global scales (issue #3558). Layout mirrors QuantParams::MXFP8MXFP8:
  // quant_2/quant_5 = fc1/fc2 weight block SFs, quant_3/quant_6 = fc1/fc2
  // per-expert global scales. fc1 N uses fc1_out_size (doubled when gated).
  bool is_mxfp8_quant =
      is_fp8_act_quant && is_fp8_w_quant &&
      mScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX;
  if (is_mxfp8_quant) {
    quant_1_size = 0;
    quant_2_size =
        getOffsetWeightSF(num_experts_per_node, fc1_out_size, hidden_size, mScalingType) *
        sizeof(TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF);
    quant_3_size = num_experts_per_node * sizeof(float);
    quant_4_size = 0;
    quant_5_size = getOffsetWeightSF(num_experts_per_node, hidden_size, inter_size, mScalingType) *
                   sizeof(TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF);
    quant_6_size = num_experts_per_node * sizeof(float);
  }

  size_t tma_ws_input_workspace_size = 0;
  if (is_tma_ws_input) {
    tma_ws_input_workspace_size =
        TmaWarpSpecializedGroupedGemmInput::workspaceSize(num_experts_per_node, mScalingType) *
        (NUM_ROUTING_SAMPLES * NUM_FUSION_TYPES * NUM_SWAP_AB_TYPES + 1);

    if (is_w4afp8_quant || is_wfp4a16_quant) {
      quant_3_size = 0;
      quant_4_size = 0;
    }
  }

  auto act_sf_rows = mMinLatencyMode ? num_expanded_tokens
                                     : std::min(num_expanded_tokens,
                                                static_cast<size_t>(maxM * num_experts_per_node));
  // getOffsetActivationSF returns zero if scaling_type is NONE
  size_t const fc1_fp4_act_scale_size =
      getOffsetActivationSF(num_experts_per_node, act_sf_rows, hidden_size, mScalingType) *
      sizeof(TmaWarpSpecializedGroupedGemmInput::ElementSF);
  size_t const fc2_fp4_act_scale_size =
      getOffsetActivationSF(num_experts_per_node, act_sf_rows, inter_size, mScalingType) *
      sizeof(TmaWarpSpecializedGroupedGemmInput::ElementSF);
  size_t const fp4_act_scale_flat_size = std::max(fc1_fp4_act_scale_size, fc2_fp4_act_scale_size);
  size_t const fused_fc2_fp4_act_scale_size =
      profilesClampedRelu2Epilogue() && is_mxfp8_quant ? fc2_fp4_act_scale_size : 0;

  size_t w4a8_alpha_size =
      (is_w4afp8_quant || is_wfp4a16_quant) ? num_experts_per_node * sizeof(float) : 0;
  size_t alpha_scale_ptr_array_size = num_experts_per_node * sizeof(float**);
  if (use_humming_pre_mma) {
    alpha_scale_ptr_array_size *= NUM_ROUTING_SAMPLES;
  }
  size_t gemm_workspace_size = mInterface->getGemmWorkspaceSize(num_experts_per_node);
  size_t precomputed_scheduler_workspace_size =
      (is_tma_ws_input && isSm90MixedInputFamily())
          ? cutlass_kernels_oss::detail::precomputed_scheduler_workspace_size(
                num_experts_per_node, num_expanded_tokens, std::max(hidden_size, fc1_out_size))
          : 0;

  // Routing info
  size_t expert_first_token_offset_size =
      (num_experts_per_node + 1) * sizeof(int64_t) * NUM_ROUTING_SAMPLES;
  size_t map_size = mMinLatencyMode ? 0 : NUM_ROUTING_SAMPLES * num_expanded_tokens * sizeof(int);
  size_t unpermuted_size =
      mMinLatencyMode ? 0 : NUM_ROUTING_SAMPLES * num_expanded_tokens * sizeof(int);
  size_t permuted_size = mMinLatencyMode ? 0 : num_expanded_tokens * sizeof(int);
  size_t token_topk_unpermuted_scales_size =
      mMinLatencyMode ? 0 : num_expanded_tokens * sizeof(float);
  int64_t const num_tokens_per_block = computeNumTokensPerBlock(maxM, num_experts_per_node);
  int64_t const num_blocks_per_seq = tensorrt_llm::common::ceilDiv(maxM, num_tokens_per_block);
  size_t const blocked_expert_counts_size =
      mMinLatencyMode ? 0 : num_experts_per_node * num_blocks_per_seq * sizeof(int);
  size_t const blocked_expert_counts_cumsum_size = blocked_expert_counts_size;
  size_t const blocked_row_to_unpermuted_row_size =
      mMinLatencyMode ? 0 : num_experts_per_node * maxM * sizeof(int);

  // The follow buffers are used in min_latency_mode
  size_t num_active_experts_per_node_size =
      mMinLatencyMode ? sizeof(int) * NUM_ROUTING_SAMPLES
                      : 0;  // smaller than or equal to num_experts_per_node
  size_t active_expert_global_ids_size =
      mMinLatencyMode ? mNumExpertsPerNode * sizeof(int) * NUM_ROUTING_SAMPLES : 0;

  bool is_swiglu_bias =
      mActivationType == ActivationType::SwigluBias && mGemmToProfile == GemmToProfile::GEMM_1;
  bool const is_clamped_relu2 =
      mActivationType == ActivationType::ClampedRelu2 && mGemmToProfile == GemmToProfile::GEMM_1;
  size_t swiglu_alpha_size = is_swiglu_bias ? num_experts_per_node * sizeof(float) : 0;
  size_t swiglu_beta_size = is_swiglu_bias ? num_experts_per_node * sizeof(float) : 0;
  size_t swiglu_limit_size = is_swiglu_bias ? num_experts_per_node * sizeof(float)
                                            : (is_clamped_relu2 ? sizeof(float) : 0);

  size_t map_offset = 0;
  std::map<std::string, std::pair<size_t, size_t>> out_map;

#define ADD_NAME(name, size)                              \
  do {                                                    \
    auto aligned_size = alignSize(size, kCudaMemAlign);   \
    out_map[#name] = std::pair{aligned_size, map_offset}; \
    map_offset += aligned_size;                           \
  } while (false)
#define ADD(name) ADD_NAME(name, name##_size)

  ADD(expert_first_token_offset);
  ADD_NAME(unpermuted_row_to_permuted_row, map_size);
  ADD_NAME(permuted_row_to_unpermuted_row, map_size);
  ADD_NAME(token_selected_experts, unpermuted_size);
  ADD_NAME(permuted_token_selected_experts, permuted_size);
  ADD(blocked_expert_counts);
  ADD(blocked_expert_counts_cumsum);
  ADD(blocked_row_to_unpermuted_row);
  ADD(token_topk_unpermuted_scales);
  ADD_NAME(act_fp8_token_scale,
           isHummingPreMmaScaleMode() ? num_expanded_tokens * sizeof(float) : 0);
  ADD(num_active_experts_per_node);
  ADD(active_expert_global_ids);
  ADD(input);
  ADD(output);
  ADD(intermediate);
  ADD(weights);
  ADD(bias);
  ADD(quant_1);
  ADD(quant_2);
  ADD(quant_3);
  ADD(quant_4);
  ADD(quant_5);
  ADD(quant_6);
  ADD(tma_ws_input_workspace);
  ADD(w4a8_alpha);
  ADD(alpha_scale_ptr_array);
  ADD(fp4_act_scale_flat);
  ADD(fused_fc2_fp4_act_scale);
  ADD(precomputed_scheduler_workspace);
  ADD(gemm_workspace);
  ADD(swiglu_alpha);
  ADD(swiglu_beta);
  ADD(swiglu_limit);
#undef ADD_NAME
#undef ADD

  return out_map;
}

void GemmProfilerBackend::prepareRouting(int num_tokens, char* workspace_ptr_char, bool enable_pdl,
                                         cudaStream_t stream) {
  auto workspaces = getProfilerWorkspaces(num_tokens, mSM >= 90);
#define GET_WS_PTR_BASE(type, name)                                                   \
  auto* name##_base =                                                                 \
      (workspaces.at(#name).first                                                     \
           ? reinterpret_cast<type>(workspace_ptr_char + workspaces.at(#name).second) \
           : nullptr)
#define GET_WS_PTR(type, name)                                                                 \
  auto* name = (workspaces.at(#name).first                                                     \
                    ? reinterpret_cast<type>(workspace_ptr_char + workspaces.at(#name).second) \
                    : nullptr)

  GET_WS_PTR_BASE(int64_t*, expert_first_token_offset);
  GET_WS_PTR_BASE(int*, unpermuted_row_to_permuted_row);
  GET_WS_PTR_BASE(int*, permuted_row_to_unpermuted_row);
  GET_WS_PTR_BASE(int*, token_selected_experts);
  GET_WS_PTR(int*, permuted_token_selected_experts);
  GET_WS_PTR(int*, blocked_expert_counts);
  GET_WS_PTR(int*, blocked_expert_counts_cumsum);
  GET_WS_PTR(int*, blocked_row_to_unpermuted_row);
  GET_WS_PTR(int*, num_active_experts_per_node);
  GET_WS_PTR(int*, active_expert_global_ids);

#undef GET_WS_PTR_BASE
#undef GET_WS_PTR

  if (mMinLatencyMode) {
    // expert_first_token_offset for each sample
    TLLM_CHECK_WITH_INFO(mNumExpertsPerNode <= 256,
                         "Min latency mode only supports #experts < 256");
    prepareMinLatencyBuffer<256, NUM_ROUTING_SAMPLES>
        <<<NUM_ROUTING_SAMPLES, 256, mNumExpertsPerNode * (sizeof(float) + sizeof(int)), stream>>>(
            num_active_experts_per_node, active_expert_global_ids, expert_first_token_offset_base,
            num_tokens, mK, mNumExpertsPerNode);
  } else {
    int64_t const num_expanded_tokens = num_tokens * mK;
    int const start_expert_id = mNumExpertsPerNode * mParallelismConfig.ep_rank;

    uint32_t num_threads = 256;
    dim3 grid_dim{(num_tokens + num_threads - 1) / num_threads, NUM_ROUTING_SAMPLES, 1};
    prepareFakeRouterBuffers<<<grid_dim, num_threads, 0, stream>>>(token_selected_experts_base,
                                                                   num_tokens, mK, mNumExperts);
    sync_check_cuda_error(stream);

    for (int64_t i = 0; i < NUM_ROUTING_SAMPLES; i++) {
      int64_t* expert_first_token_offset =
          expert_first_token_offset_base + i * (mNumExpertsPerNode + 1);
      int* unpermuted_row_to_permuted_row =
          unpermuted_row_to_permuted_row_base + i * num_expanded_tokens;
      int* permuted_row_to_unpermuted_row =
          permuted_row_to_unpermuted_row_base + i * num_expanded_tokens;
      int* token_selected_experts = token_selected_experts_base + i * num_expanded_tokens;

      threeStepBuildExpertMapsSortFirstToken(
          token_selected_experts, permuted_token_selected_experts, permuted_row_to_unpermuted_row,
          unpermuted_row_to_permuted_row, expert_first_token_offset, blocked_expert_counts,
          blocked_expert_counts_cumsum, blocked_row_to_unpermuted_row, num_tokens,
          /*num_active_tokens_ptr=*/nullptr, mNumExpertsPerNode, mK, start_expert_id, enable_pdl,
          stream);
      sync_check_cuda_error(stream);
    }
  }
}

void GemmProfilerBackend::prepareQuantParams(int num_tokens, char* workspace_ptr_char,
                                             cudaStream_t stream) {
  auto workspaces = getProfilerWorkspaces(num_tokens, mSM >= 90);
#define GET_WS_PTR(type, name)                                                                 \
  auto* name = (workspaces.at(#name).first                                                     \
                    ? reinterpret_cast<type>(workspace_ptr_char + workspaces.at(#name).second) \
                    : nullptr)
  GET_WS_PTR(void const*, quant_1);
  GET_WS_PTR(void const*, quant_2);
  GET_WS_PTR(void const*, quant_3);
  GET_WS_PTR(void const*, quant_4);
  GET_WS_PTR(void const*, quant_5);
  GET_WS_PTR(void const*, quant_6);
  GET_WS_PTR(float const*, w4a8_alpha);
#undef GET_WS_PTR

  checkSm90Wfp4Afp8ScaleMode();

  if (isSm90Wfp4Afp8Family()) {
    TLLM_CHECK(quant_2 && quant_3 && quant_4 && quant_5 && quant_6);
    mQuantParams = QuantParams::FP8MXFP4(
        nullptr, static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_2),
        static_cast<float const*>(quant_3),
        isHummingPreMmaScaleMode() ? nullptr : static_cast<float const*>(quant_4),
        static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_5),
        static_cast<float const*>(quant_6), false, false);
  } else if ((mWType == nvinfer1::DataType::kINT8 || mWType == nvinfer1::DataType::kINT4 ||
              mWType == nvinfer1::DataType::kUINT8) &&
             mGroupSize < 0) {
    TLLM_CHECK(quant_1 && quant_2);
    mQuantParams = QuantParams::Int(quant_1, quant_2);
  } else if (mWType == nvinfer1::DataType::kINT4 || mWType == nvinfer1::DataType::kUINT8) {
    TLLM_CHECK(quant_1 && quant_2);
    if (mDType == nvinfer1::DataType::kFP8 ||
        (mWType == nvinfer1::DataType::kUINT8 &&
         (mDType == nvinfer1::DataType::kHALF || mDType == nvinfer1::DataType::kBF16))) {
      TLLM_CHECK(w4a8_alpha);
      mQuantParams = QuantParams::GroupWise(mGroupSize, quant_1, quant_2, nullptr, nullptr, quant_3,
                                            quant_4, w4a8_alpha, w4a8_alpha);
    } else {
      mQuantParams =
          QuantParams::GroupWise(mGroupSize, quant_1, quant_2, nullptr, nullptr, quant_3, quant_4);
    }
  } else if (mDType == nvinfer1::DataType::kFP8 && mWType == nvinfer1::DataType::kFP8 &&
             mScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX) {
#ifdef USING_OSS_CUTLASS_MOE_GEMM
    // MXFP8xMXFP8 must be matched before the generic FP8 branch below: the
    // storage dtypes are identical and only mScalingType distinguishes them
    // (issue #3558).
    TLLM_CHECK(quant_2 && quant_3 && quant_5 && quant_6);
    // Initialize the weight block-SF buffers to E8M0 1.0 (biased exponent
    // 0x7F): the profiler never fills them with real data, and uninitialized
    // exponents make the timed kernels read nondeterministic scale patterns,
    // which can skew tactic rankings vs real traffic.
    TLLM_CUDA_CHECK(
        cudaMemsetAsync(const_cast<void*>(quant_2), 0x7F, workspaces.at("quant_2").first, stream));
    TLLM_CUDA_CHECK(
        cudaMemsetAsync(const_cast<void*>(quant_5), 0x7F, workspaces.at("quant_5").first, stream));
    mQuantParams = QuantParams::MXFP8MXFP8(
        static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_2),
        static_cast<float const*>(quant_3),
        static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_5),
        static_cast<float const*>(quant_6));
    // Backfill the shared FP8 dequant aliases: prepareTmaWsInputs() and the
    // common GEMM/TMA setup read mQuantParams.fp8.dequant_fc1/fc2 directly,
    // mirroring the WMXFP8AMXFP8 remap that runMoe() performs.
    mQuantParams.fp8.dequant_fc1 = static_cast<float const*>(quant_3);
    mQuantParams.fp8.dequant_fc2 = static_cast<float const*>(quant_6);
#else
    TLLM_CHECK_WITH_INFO(false, "MXFP8 x MXFP8 profiling requires OSS Cutlass MoE GEMM");
#endif
  } else if (mWType == nvinfer1::DataType::kFP8) {
    TLLM_CHECK(quant_1 && quant_2 && quant_3);
    mQuantParams =
        QuantParams::FP8(static_cast<float const*>(quant_1), static_cast<float const*>(quant_2),
                         static_cast<float const*>(quant_3), static_cast<float const*>(quant_4));
  } else if (mDType == nvinfer1::DataType::kFP8 &&
             (mWType == nvinfer1::DataType::kFP4 || mWType == nvinfer1::DataType::kINT64)) {
    TLLM_CHECK(quant_1 && quant_2 && quant_3 && quant_4 && quant_5 && quant_6);
    if (mUseMxfp8ActScaling) {
#ifdef USING_OSS_CUTLASS_MOE_GEMM
      // Normalize the profiler's fabricated weight block scale factors to UE8M0 unity so tactic
      // timing is not driven by random exponents from the workspace.
      TLLM_CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(quant_2), 0x7F,
                                      workspaces.at("quant_2").first, stream));
      TLLM_CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(quant_5), 0x7F,
                                      workspaces.at("quant_5").first, stream));
      mQuantParams = QuantParams::MXFP8MXFP4(
          static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_2),
          static_cast<float const*>(quant_3),
          static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_5),
          static_cast<float const*>(quant_6));
#else
      TLLM_CHECK_WITH_INFO(false, "MXFP8 x MXFP4 profiling requires OSS Cutlass MoE GEMM");
#endif
    } else {
      mQuantParams = QuantParams::FP8MXFP4(
          static_cast<float const*>(quant_1),
          static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_2),
          static_cast<float const*>(quant_3), static_cast<float const*>(quant_4),
          static_cast<TmaWarpSpecializedGroupedGemmInput::MXFPXElementSF const*>(quant_5),
          static_cast<float const*>(quant_6));
    }
  } else if (isNativeWfp4Afp4Family()) {
    // nvllm still uses int64 because torch doesn't have fp4 yet.
    TLLM_CHECK(quant_1 && quant_2 && quant_3 && quant_4 && quant_5 && quant_6);
    mQuantParams = QuantParams::FP4(
        static_cast<float const*>(quant_1),
        static_cast<TmaWarpSpecializedGroupedGemmInput::NVFP4ElementSF const*>(quant_2),
        static_cast<float const*>(quant_3), static_cast<float const*>(quant_4),
        static_cast<TmaWarpSpecializedGroupedGemmInput::NVFP4ElementSF const*>(quant_5),
        static_cast<float const*>(quant_6));
  }
}

void GemmProfilerBackend::prepareTmaWsInputs(
    int num_tokens, char* workspace_ptr_char, void const* expert_weights,
    TmaWarpSpecializedGroupedGemmInput::EpilogueFusion fusion, bool swap_ab, bool enable_pdl,
    cudaStream_t stream) {
  if (mSM < 90) {
    return;
  }

  bool const use_sm90_mixed_input_gemm = isSm90MixedInputFamily();
  bool const use_finalize_fusion =
      fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::FINALIZE;
  bool const use_activation_fusion =
      fusion == TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE && !swap_ab &&
      profilesClampedRelu2Epilogue();
  bool const finalize_fusion_not_supported = !mInterface->use_fused_finalize_ || mMinLatencyMode ||
                                             use_sm90_mixed_input_gemm ||
                                             mGemmToProfile != GemmToProfile::GEMM_2;
  if (use_finalize_fusion && finalize_fusion_not_supported) {
    return;
  }

  if (use_sm90_mixed_input_gemm && !swap_ab) {
    return;
  }

  auto workspaces = getProfilerWorkspaces(num_tokens, mSM >= 90);

#define GET_WS_PTR(type, name)                                                                 \
  auto* name = (workspaces.at(#name).first                                                     \
                    ? reinterpret_cast<type>(workspace_ptr_char + workspaces.at(#name).second) \
                    : nullptr)

  GET_WS_PTR(int64_t*, expert_first_token_offset);
  int64_t* expert_first_token_offset_base = expert_first_token_offset;
  GET_WS_PTR(int*, permuted_row_to_unpermuted_row);
  int* permuted_row_to_unpermuted_row_base = permuted_row_to_unpermuted_row;
  GET_WS_PTR(void*, input);
  GET_WS_PTR(void*, output);
  GET_WS_PTR(void*, intermediate);
  GET_WS_PTR(void*, weights);
  TLLM_CHECK(mNeedWeights == (expert_weights == nullptr));
  void const* weights_sel = mNeedWeights ? weights : expert_weights;
  GET_WS_PTR(void*, bias);
  GET_WS_PTR(float*, token_topk_unpermuted_scales);
  GET_WS_PTR(int8_t*, tma_ws_input_workspace);
  GET_WS_PTR(void*, gemm_workspace);
  GET_WS_PTR(void*, precomputed_scheduler_workspace);
  GET_WS_PTR(float*, alpha_scale_ptr_array);
  GET_WS_PTR(TmaWarpSpecializedGroupedGemmInput::ElementSF*, fp4_act_scale_flat);
  GET_WS_PTR(TmaWarpSpecializedGroupedGemmInput::ElementSF*, fused_fc2_fp4_act_scale);
  GET_WS_PTR(float*, swiglu_limit);
  GET_WS_PTR(int*, num_active_experts_per_node);
  GET_WS_PTR(int*, active_expert_global_ids);

#undef GET_WS_PTR

  // For MXFP8, fill the activation block-SF buffer with E8M0 1.0 (biased
  // exponent 0x7F). The profiler never quantizes real activations into it,
  // and uninitialized exponents give the timed kernels a nondeterministic
  // scale pattern, skewing tactic rankings relative to real traffic.
  if (fp4_act_scale_flat != nullptr &&
      mScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX) {
    TLLM_CUDA_CHECK(cudaMemsetAsync(fp4_act_scale_flat, 0x7F,
                                    workspaces.at("fp4_act_scale_flat").first, stream));
  }
  if (fused_fc2_fp4_act_scale != nullptr) {
    TLLM_CUDA_CHECK(cudaMemsetAsync(fused_fc2_fp4_act_scale, 0x7F,
                                    workspaces.at("fused_fc2_fp4_act_scale").first, stream));
  }
  if (use_activation_fusion) {
    TLLM_CHECK(swiglu_limit != nullptr);
    initializeProfilerClampedRelu2Limit<<<1, 1, 0, stream>>>(swiglu_limit);
  }

  size_t tma_ws_size =
      TmaWarpSpecializedGroupedGemmInput::workspaceSize(mNumExpertsPerNode, mScalingType);

  TmaWarpSpecializedGroupedGemmInput dummy_tma_ws_input;
  dummy_tma_ws_input.configureWorkspace(
      tma_ws_input_workspace, mNumExpertsPerNode, gemm_workspace,
      workspaces.at("gemm_workspace").first, precomputed_scheduler_workspace,
      workspaces.at("precomputed_scheduler_workspace").first, mScalingType);
  dummy_tma_ws_input.enable_pdl = enable_pdl;  // Set enable_pdl for dummy input
  tma_ws_input_workspace += tma_ws_size;

  int workspace_index =
      static_cast<int>(use_finalize_fusion) * (NUM_SWAP_AB_TYPES * NUM_ROUTING_SAMPLES) +
      static_cast<int>(swap_ab) * NUM_ROUTING_SAMPLES;
  tma_ws_input_workspace += workspace_index * tma_ws_size;

  size_t num_expanded_tokens = num_tokens * mK;
  dummy_tma_ws_input.precomputed_scheduler_total_routed_tokens = num_expanded_tokens;
  for (int64_t i = 0; i < NUM_ROUTING_SAMPLES; i++) {
    // Note: Even though we have separate TMA WS inputs for finalize fusion on/off we reuse the same
    // pointers to save space.
    auto& cache_element = mTmaInputCache[use_finalize_fusion][swap_ab][i];
    cache_element.configureWorkspace(
        tma_ws_input_workspace, mNumExpertsPerNode, gemm_workspace,
        workspaces.at("gemm_workspace").first, precomputed_scheduler_workspace,
        workspaces.at("precomputed_scheduler_workspace").first, mScalingType);
    cache_element.enable_pdl = enable_pdl;  // Set enable_pdl for cache element
    cache_element.precomputed_scheduler_total_routed_tokens = num_expanded_tokens;
    tma_ws_input_workspace += tma_ws_size;

    int64_t* expert_first_token_offset =
        expert_first_token_offset_base + i * (mNumExpertsPerNode + 1);
    int* permuted_row_to_unpermuted_row =
        permuted_row_to_unpermuted_row_base + i * num_expanded_tokens;

    auto& gemm1_tma_ws_input =
        mGemmToProfile == GemmToProfile::GEMM_1 ? cache_element : dummy_tma_ws_input;
    auto& gemm2_tma_ws_input =
        mGemmToProfile == GemmToProfile::GEMM_2 ? cache_element : dummy_tma_ws_input;
    if (mSM >= 90) {
      auto fc1_output_size =
          isGatedActivation(mActivationType) ? mExpertInterSize * 2 : mExpertInterSize;

      /* GEMM1 */
      gemm1_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE;
      gemm2_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE;

      gemm1_tma_ws_input.swap_ab = swap_ab;
      gemm2_tma_ws_input.swap_ab = swap_ab;

      if (use_finalize_fusion) {
        assert(!mMinLatencyMode);
        gemm2_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::FINALIZE;
        gemm2_tma_ws_input.setFinalizeFusionParams(output, mExpertUnpaddedHiddenSize, num_tokens,
                                                   mK > 1);
      }
      if (use_activation_fusion) {
        gemm1_tma_ws_input.fusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION;
        gemm1_tma_ws_input.fused_activation_epilogue.clamp_limit = swiglu_limit;
      }

      auto* const fc2_activation_scale = use_activation_fusion && fused_fc2_fp4_act_scale != nullptr
                                             ? fused_fc2_fp4_act_scale
                                             : fp4_act_scale_flat;

      if (mMinLatencyMode) {
        std::tie(gemm1_tma_ws_input, gemm2_tma_ws_input) =
            mInterface->computeStridesTmaWarpSpecializedLowLatencyDispatch(
                gemm1_tma_ws_input, gemm2_tma_ws_input, num_tokens, fc1_output_size,
                mExpertHiddenSize, mExpertHiddenSize, mExpertInterSize, mNumExpertsPerNode, input,
                input, weights_sel, weights_sel, mQuantParams.fp8.dequant_fc1,
                mQuantParams.fp8.dequant_fc2, fp4_act_scale_flat, fc2_activation_scale,
                mQuantParams, nullptr, nullptr, intermediate, intermediate,
                num_active_experts_per_node, active_expert_global_ids, 0, enable_pdl, stream);
      } else {
        std::tie(gemm1_tma_ws_input, gemm2_tma_ws_input) =
            mInterface->computeStridesTmaWarpSpecializedDispatch(
                expert_first_token_offset, gemm1_tma_ws_input, gemm2_tma_ws_input, num_tokens,
                num_tokens * mK, fc1_output_size, mExpertHiddenSize, mExpertHiddenSize,
                mExpertInterSize, mNumExpertsPerNode, input, input, weights_sel, weights_sel,
                mQuantParams.fp8.dequant_fc1, mQuantParams.fp8.dequant_fc2, fp4_act_scale_flat,
                fc2_activation_scale, mQuantParams, nullptr, nullptr, intermediate, intermediate,
                token_topk_unpermuted_scales, permuted_row_to_unpermuted_row, enable_pdl, stream);
      }
      sync_check_cuda_error(stream);
    }
  }
}

void GemmProfilerBackend::prepare(int num_tokens, char* workspace_ptr_char,
                                  void const* expert_weights, bool enable_pdl,
                                  cudaStream_t stream) {
  mSampleIndex = 0;

  auto workspace_size = getWorkspaceSize(num_tokens);
  populateRandomBuffer(workspace_ptr_char, workspace_size, stream);

  prepareRouting(num_tokens, workspace_ptr_char, enable_pdl, stream);
  prepareQuantParams(num_tokens, workspace_ptr_char, stream);
  if (isHummingPreMmaScaleMode()) {
    auto workspaces = getProfilerWorkspaces(num_tokens, mSM >= 90);
    auto* expert_first_token_offset = reinterpret_cast<int64_t*>(
        workspace_ptr_char + workspaces.at("expert_first_token_offset").second);
    auto* act_fp8_token_scale =
        reinterpret_cast<float*>(workspace_ptr_char + workspaces.at("act_fp8_token_scale").second);
    auto* alpha_scale_ptr_array = reinterpret_cast<float const**>(
        workspace_ptr_char + workspaces.at("alpha_scale_ptr_array").second);
    prepareProfilerFP8TokenScalePtrArray(alpha_scale_ptr_array, act_fp8_token_scale,
                                         expert_first_token_offset, mNumExpertsPerNode,
                                         NUM_ROUTING_SAMPLES, stream);
    sync_check_cuda_error(stream);
  }
  for (auto fusion : {TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::NONE,
                      TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::FINALIZE}) {
    for (auto swap_ab : {false, true}) {
      prepareTmaWsInputs(num_tokens, workspace_ptr_char, expert_weights, fusion, swap_ab,
                         enable_pdl, stream);
    }
  }
}

size_t GemmProfilerBackend::getWorkspaceSize(int maxM) {
  auto sizes_map = getProfilerWorkspaces(maxM, mSM >= 90);
  std::vector<size_t> sizes(sizes_map.size());
  std::transform(sizes_map.begin(), sizes_map.end(), sizes.begin(),
                 [](auto& v) { return v.second.first; });
  size_t size = calculateTotalWorkspaceSize(sizes.data(), sizes.size());
  TLLM_LOG_TRACE("MOE profiler workspace size: %zu", size);
  return size;
}

void GemmProfilerBackend::runProfiler(int original_num_tokens, Config const& tactic,
                                      char* workspace_ptr_char, void const* expert_weights,
                                      bool enable_pdl, cudaStream_t const& stream) {
  int64_t expanded_num_tokens = original_num_tokens * mK;
  int64_t num_experts_per_node = mNumExpertsPerNode;

  mSampleIndex = (mSampleIndex + 1) % NUM_ROUTING_SAMPLES;

  auto workspaces = getProfilerWorkspaces(original_num_tokens, tactic.is_tma_warp_specialized);

#define GET_WS_PTR_OFFSET(type, name, offset)                                                    \
  auto* name =                                                                                   \
      (workspaces.at(#name).first                                                                \
           ? reinterpret_cast<type>(workspace_ptr_char + workspaces.at(#name).second) + (offset) \
           : nullptr)
#define GET_WS_PTR(type, name)                                                                 \
  auto* name = (workspaces.at(#name).first                                                     \
                    ? reinterpret_cast<type>(workspace_ptr_char + workspaces.at(#name).second) \
                    : nullptr)

  GET_WS_PTR_OFFSET(int64_t const*, expert_first_token_offset,
                    (mSampleIndex * (mNumExpertsPerNode + 1)));
  GET_WS_PTR_OFFSET(int const*, unpermuted_row_to_permuted_row,
                    (mSampleIndex * expanded_num_tokens));
  GET_WS_PTR_OFFSET(int const*, permuted_row_to_unpermuted_row,
                    (mSampleIndex * expanded_num_tokens));
  GET_WS_PTR_OFFSET(int const*, token_selected_experts, (mSampleIndex * expanded_num_tokens));

  GET_WS_PTR(float const*, token_topk_unpermuted_scales);
  auto const* token_topk_permuted_scales = token_topk_unpermuted_scales;
  GET_WS_PTR(float*, act_fp8_token_scale);

  GET_WS_PTR_OFFSET(int*, num_active_experts_per_node, mSampleIndex);
  GET_WS_PTR_OFFSET(int*, active_expert_global_ids, (mSampleIndex * mNumExpertsPerNode));
  GET_WS_PTR(void const*, input);
  GET_WS_PTR(void*, output);
  GET_WS_PTR(void*, intermediate);
  GET_WS_PTR(void const*, weights);
  TLLM_CHECK(mNeedWeights == (expert_weights == nullptr));
  void const* weights_sel = mNeedWeights ? weights : expert_weights;
  GET_WS_PTR(void const*, bias);

  GET_WS_PTR_OFFSET(float const**, alpha_scale_ptr_array,
                    (isHummingPreMmaScaleMode() ? mSampleIndex * mNumExpertsPerNode : 0));
  GET_WS_PTR(TmaWarpSpecializedGroupedGemmInput::ElementSF*, fp4_act_scale_flat);
  GET_WS_PTR(TmaWarpSpecializedGroupedGemmInput::ElementSF*, fused_fc2_fp4_act_scale);
  GET_WS_PTR(void*, gemm_workspace);

  GET_WS_PTR(float*, swiglu_alpha);
  GET_WS_PTR(float*, swiglu_beta);
  GET_WS_PTR(float*, swiglu_limit);

#undef GET_WS_PTR_OFFSET
#undef GET_WS_PTR

  checkSm90Wfp4Afp8ScaleMode();

  TmaWarpSpecializedGroupedGemmInput tma_ws_input_template;
  if (tactic.is_tma_warp_specialized) {
    // Use non-finalize cache when finalize fusion is not supported for the current GEMM
    bool finalize_supported_this_gemm = (mGemmToProfile == GemmToProfile::GEMM_2) &&
                                        mInterface->use_fused_finalize_ && !mMinLatencyMode &&
                                        !isSm90MixedInputFamily();
    bool request_finalize = tactic.epilogue_fusion_type ==
                            cutlass_extensions::CutlassGemmConfig::EpilogueFusionType::FINALIZE;
    bool use_finalize_index = request_finalize && finalize_supported_this_gemm;

    tma_ws_input_template = mTmaInputCache[use_finalize_index][tactic.swap_ab][mSampleIndex];
    TLLM_CHECK_WITH_INFO(tma_ws_input_template.isValid(),
                         "TMA WS input template is not initialized");
  }

  mInterface->is_profiler = true;
  auto const* profiler_fc2_activation_quant_scale =
      isHummingPreMmaScaleMode() ? nullptr
                                 : (mQuantParams.fp8_mxfp4.fc2.act_global_scale
                                        ? mQuantParams.fp8_mxfp4.fc2.act_global_scale
                                        : mQuantParams.fp8.quant_fc2);
  if (mGemmToProfile == GemmToProfile::GEMM_1) {
    auto* const fc2_activation_scale =
        tma_ws_input_template.fusion ==
                    TmaWarpSpecializedGroupedGemmInput::EpilogueFusion::ACTIVATION &&
                fused_fc2_fp4_act_scale != nullptr
            ? fused_fc2_fp4_act_scale
            : fp4_act_scale_flat;
    auto const activation_params =
        mActivationType == ActivationType::ClampedRelu2
            ? ActivationParams::ClampedRelu2(swiglu_limit)
            : ActivationParams(mActivationType, swiglu_alpha, swiglu_beta, swiglu_limit);
    mInterface->gemm1(input,                                             //
                      output,                                            //
                      intermediate,                                      //
                      expert_first_token_offset,                         //
                      tma_ws_input_template,                             //
                      weights_sel,                                       //
                      bias,                                              //
                      expert_first_token_offset + num_experts_per_node,  //
                      mQuantParams.wo.fc1_weight_scales,                 //
                      mQuantParams.fp8.dequant_fc1,                      //
                      profiler_fc2_activation_quant_scale,               //
                      act_fp8_token_scale,                               //
                      fp4_act_scale_flat,                                //
                      fc2_activation_scale,                              //
                      mQuantParams,                                      //
                      original_num_tokens,                               //
                      expanded_num_tokens,                               //
                      mExpertHiddenSize,                                 //
                      mExpertInterSize,                                  //
                      num_experts_per_node,                              //
                      activation_params,                                 //
                      alpha_scale_ptr_array,                             //
                      !mUseLora,                                         //
                      /*use_deepseek_fp8_block_scale=*/false,            //
                      stream,                                            //
                      tactic,                                            //
                      mMinLatencyMode,                                   //
                      num_active_experts_per_node,                       //
                      active_expert_global_ids,                          //
                      enable_pdl);                                       //
  } else {
    TLLM_CHECK(mGemmToProfile == GemmToProfile::GEMM_2);
    mInterface->gemm2(input,                                           //
                      intermediate,                                    //
                      output,                                          //
                      expert_first_token_offset,                       //
                      tma_ws_input_template,                           //
                      weights_sel,                                     //
                      bias,                                            //
                      mQuantParams.wo.fc2_weight_scales,               //
                      mQuantParams.fp8.dequant_fc2,                    //
                      fp4_act_scale_flat,                              //
                      mQuantParams,                                    //
                      token_topk_unpermuted_scales,                    //
                      token_topk_permuted_scales,                      //
                      unpermuted_row_to_permuted_row,                  //
                      permuted_row_to_unpermuted_row,                  //
                      token_selected_experts,                          //
                      expert_first_token_offset + mNumExpertsPerNode,  //
                      original_num_tokens,                             //
                      expanded_num_tokens,                             //
                      mExpertHiddenSize,                               //
                      mExpertUnpaddedHiddenSize,                       //
                      mExpertInterSize,                                //
                      num_experts_per_node,                            //
                      mK,                                              //
                      alpha_scale_ptr_array,                           //
                      false,                                           //
                      nullptr,                                         //
                      /*use_deepseek_fp8_block_scale=*/false,          //
                      stream,                                          //
                      mParallelismConfig,                              //
                      mEnableAlltoall,                                 //
                      tactic,                                          //
                      mMinLatencyMode,                                 //
                      num_active_experts_per_node,                     //
                      active_expert_global_ids,                        //
                      enable_pdl);                                     //
  }
  mInterface->is_profiler = false;

  sync_check_cuda_error(stream);
}

}  // namespace kernels::cutlass_kernels

TRTLLM_NAMESPACE_END
