/*
 * Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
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
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "flashinfer/fp4_layout.cuh"
#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/quantization.h"
#include "tensorrt_llm/kernels/nvfp4Recipe.h"

TRTLLM_NAMESPACE_BEGIN
using flashinfer::QuantizationSFLayout;

// This denotes the input and output data types of the block scale quantization.
enum class BlockScaleQuantizationType {
  FP16_TO_FP4 = 0,
  FP8_TO_FP4 = 1,
  FP16_TO_MXFP8 = 2,
};

#define PadUpFn(X, Y) ((X + Y - 1) / (Y) * (Y))

// totalCloumn should be in SFMatrix, not activation Matrix, so no sfVecSize needed.
inline int64_t computeSwizzledLayoutSFSize(int totalRow, int totalColumn, int rowSize = 128) {
  int paddedRow = PadUpFn(totalRow, rowSize);
  int paddedColumn = PadUpFn(totalColumn, 4);
  return static_cast<int64_t>(paddedRow) * paddedColumn;
}

inline int64_t computeLinearLayoutSFSize(int totalRow, int totalColumn) {
  return static_cast<int64_t>(totalRow) * totalColumn;
}

namespace kernels {

template <typename T>
void invokeQuantization(int8_t* dst, T const* src, int64_t const size, float const* scalePtr,
                        cudaStream_t stream = 0, int maxGridSize = 0);

template <typename T, typename QuantT>
void invokePerTokenQuantization(QuantT* dst, T const* src, int64_t const numRows,
                                int64_t const numCols, float const* clampPtr, float* scalePtr,
                                float* sumPtr, tensorrt_llm::common::QuantMode quantMode,
                                cudaStream_t stream = 0);

template <typename T>
void invokeRowWiseAmax(uint32_t m, uint32_t n, T const* input, float* output, float scale = 1.0f,
                       int32_t* expanded_idx_to_permuted_idx = nullptr, cudaStream_t stream = 0);

// `recipe` has no default on purpose: a defaulted parameter would let a new call site
// silently drop an explicit recipe. Pass resolveNVFP4Recipe(kNVFP44Over6FromEnv) for
// the legacy env-driven behaviour.
template <typename T, int SF_VEC_SIZE>
void invokeFP4Quantization(int b, int m, int n, T const* input, float const* globalScale,
                           int64_t* output, int32_t* SFOutput, bool useUE8M0,
                           QuantizationSFLayout layout, int multiProcessorCount, bool enable_pdl,
                           bool use_row_wise_scale, bool inverse_scale,
                           NVFP4RecipeSpec const& recipe, cudaStream_t stream = 0);

template <typename T>
void invokeSiluAndMulNVFP4Quantization(void* output, void* output_scale, void* input,
                                       void* input_global_scale, void* mask, bool use_silu_and_mul,
                                       int m_topk, int k, int n_experts,
                                       NVFP4RecipeSpec const& recipe, cudaStream_t stream);

template <typename T>
void invokeNvfp4QuantAndPerTokenScale(uint32_t m, uint32_t n, T const* input, float globalScaleInv,
                                      int32_t* expanded_idx_to_permuted_idx, uint8_t* weightOutput,
                                      uint8_t* scaleOutput, float* perTokenScaleOutput,
                                      QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe,
                                      cudaStream_t stream = 0, bool enable_pdl = false,
                                      float const* globalScaleInvPtr = nullptr);

// Copy the permuted rows written by invokeNvfp4QuantAndPerTokenScale back to expanded
// (token * topK + slot) order with linear block scales. Expanded rows that map to no
// permuted row (expanded_idx_to_permuted_idx < 0, e.g. a non-local expert) are zeroed.
void invokeNvfp4PermutedRowsToExpanded(uint32_t m, uint32_t n,
                                       int32_t const* expanded_idx_to_permuted_idx,
                                       uint8_t const* weight, uint8_t const* scale,
                                       float const* perTokenScale, QuantizationSFLayout sfLayout,
                                       uint8_t* weightOut, uint8_t* scaleOut,
                                       float* perTokenScaleOut, cudaStream_t stream = 0);

template <typename T>
void invokeNvfp4QuantWithStaticScale(uint32_t m, uint32_t n, T const* input,
                                     float globalEncodeScale, int32_t* expanded_idx_to_permuted_idx,
                                     uint8_t* weightOutput, uint8_t* scaleOutput,
                                     QuantizationSFLayout sfLayout, NVFP4RecipeSpec const& recipe,
                                     cudaStream_t stream = 0, bool enable_pdl = false);

template <typename T>
void invokeBlockScaleInterleave(int b, int m, int m_padded, int n, int n_padded, T const* SFIn,
                                T* SFOutput, int multiProcessorCount, cudaStream_t stream = 0);

void invokeBlockScaleInterleaveReverse(int b, int m, int n, uint8_t const* SFIn, uint8_t* SFOutput,
                                       int multiProcessorCount, cudaStream_t stream = 0);

template <typename T>
void invokeMxFP8Quantization(int b, int m, int n, int padded_n, T const* input, int64_t* output,
                             int32_t* SFOutput, QuantizationSFLayout layout,
                             int multiProcessorCount, bool enable_pdl = false,
                             cudaStream_t stream = 0);

// MXFP8 quantization of an expert-major, masked batch, optionally fused with SiLU-and-mul (see
// cvt_fp16_to_mxfp8_expert). n must be a positive multiple of 32 and padded_n a multiple of 128
// that is at least n; input must be aligned to 16 * sizeof(T) bytes and output to 16 bytes.
// numExperts * m must fit in int32 and numExperts be at most 12287.
template <typename T>
void invokeSiluAndMulMxFP8Quantization(int numExperts, int m, int n, int padded_n, T const* input,
                                       int32_t const* mask, bool use_silu_and_mul, uint8_t* output,
                                       uint32_t* SFOutput, int multiProcessorCount,
                                       bool enable_pdl = false, cudaStream_t stream = 0);

}  // namespace kernels
TRTLLM_NAMESPACE_END
