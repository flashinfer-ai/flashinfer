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

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

void tiered_sparse_mla_partition(TensorView indices, Optional<TensorView> topk_length,
                                 Optional<TensorView> slot_map, int64_t n_hbm, int64_t n_host,
                                 TensorView hash_keys, TensorView hash_vals, TensorView state_buf,
                                 TensorView hit_indices, TensorView hit_topk_length,
                                 TensorView miss_staging_indices, TensorView miss_topk_length,
                                 TensorView unique_host_rows);

void tiered_sparse_mla_uva_gather(TensorView host_kv_cache, int64_t host_row_stride_bytes,
                                  TensorView staging_kv_cache, int64_t staging_row_stride_bytes,
                                  int64_t row_bytes, TensorView unique_host_rows,
                                  TensorView state_buf, int64_t num_io_ctas);

void tiered_sparse_mla_lse_combine(TensorView out_hit, TensorView lse_hit, TensorView out_miss,
                                   TensorView lse_miss, TensorView hit_topk_length,
                                   TensorView miss_topk_length, Optional<TensorView> attn_sink,
                                   TensorView output, Optional<TensorView> out_lse,
                                   double lse_scale);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(tiered_sparse_mla_partition, tiered_sparse_mla_partition);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tiered_sparse_mla_uva_gather, tiered_sparse_mla_uva_gather);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(tiered_sparse_mla_lse_combine, tiered_sparse_mla_lse_combine);
