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

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "flashinfer/trtllm/common/config.h"

TRTLLM_NAMESPACE_BEGIN
namespace kernels {
namespace cutlass_kernels {

void interleave_fp4_weights_for_sm90_mixed_gemm(uint8_t* weight, uint8_t* weight_interleaved,
                                                int rows, int cols, cudaStream_t stream = 0);

void interleave_fp4_fp8_weights_for_sm90_mixed_gemm(uint8_t* weight, uint8_t* weight_interleaved,
                                                    int rows, int cols, cudaStream_t stream = 0);

void interleave_int4_weights_for_sm90_mixed_gemm(uint8_t* weight, uint8_t* weight_interleaved,
                                                 int rows, int cols, cudaStream_t stream = 0);

}  // namespace cutlass_kernels
}  // namespace kernels
TRTLLM_NAMESPACE_END
