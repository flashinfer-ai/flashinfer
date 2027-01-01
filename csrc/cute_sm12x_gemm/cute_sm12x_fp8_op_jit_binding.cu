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
#include <string>

#include "tvm_ffi_utils.h"

void CuteFP8GroupwiseMaskedGEMMSM120(TensorView a, TensorView b, TensorView a_scale,
                                     TensorView b_scale, TensorView masked_m, TensorView out,
                                     int64_t expected_m);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(group_gemm_fp8_nt_groupwise_masked, CuteFP8GroupwiseMaskedGEMMSM120);

void CutlassFP8GroupwiseMoeGEMMSM120(TensorView a, TensorView b, TensorView a_scale,
                                     TensorView b_scale, TensorView m_indptr, TensorView out,
                                     std::string scale_major_mode, int64_t scale_granularity_m,
                                     int64_t scale_granularity_n, int64_t scale_granularity_k,
                                     int64_t is_gated);

void CutlassFP8GroupwiseMoeGEMMSM120Tuned(TensorView a, TensorView b, TensorView a_scale,
                                          TensorView b_scale, TensorView m_indptr, TensorView out,
                                          std::string scale_major_mode, int64_t scale_granularity_m,
                                          int64_t scale_granularity_n, int64_t scale_granularity_k,
                                          int64_t is_gated, int64_t tactic_tile_m,
                                          int64_t tactic_tile_n);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_gemm_fp8_nt_groupwise, CutlassFP8GroupwiseMoeGEMMSM120);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_gemm_fp8_nt_groupwise_tuned,
                              CutlassFP8GroupwiseMoeGEMMSM120Tuned);
