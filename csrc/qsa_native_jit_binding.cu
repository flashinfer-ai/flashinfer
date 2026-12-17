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

void QsaNativeSparsePagedAttentionRun(TensorView q, TensorView k_data, TensorView v_data,
                                      TensorView indices, TensorView block_table,
                                      TensorView token_to_req, TensorView gate, TensorView out,
                                      double score_scale, double output_scale, int64_t q_format,
                                      int64_t kv_format, int64_t out_format, int64_t num_splits);

void QsaNativeSparsePagedAttentionRunScalar(TensorView q, TensorView k_data, TensorView v_data,
                                            TensorView indices, TensorView block_table,
                                            TensorView token_to_req, TensorView gate,
                                            TensorView out, double score_scale, double output_scale,
                                            int64_t q_format, int64_t kv_format, int64_t out_format,
                                            int64_t num_splits);

void QsaNativePagedMqaLogitsRun(TensorView q, TensorView k_cache, TensorView page_table,
                                TensorView visible, TensorView logits, int64_t decode_query_len,
                                int64_t q_format, int64_t kv_format);

void QsaNativePagedMqaLogitsRunScalar(TensorView q, TensorView k_cache, TensorView page_table,
                                      TensorView visible, TensorView logits,
                                      int64_t decode_query_len, int64_t q_format,
                                      int64_t kv_format);

void QsaNativePagedMqaPrefillLogitsRun(TensorView q, TensorView k_cache, TensorView page_table,
                                       TensorView query_start_loc, TensorView visible,
                                       TensorView logits, int64_t max_query_len,
                                       int64_t query_offset, int64_t num_queries, int64_t q_format,
                                       int64_t kv_format);

void QsaNativePagedMqaPrefillLogitsRunScalar(TensorView q, TensorView k_cache,
                                             TensorView page_table, TensorView query_start_loc,
                                             TensorView visible, TensorView logits,
                                             int64_t max_query_len, int64_t query_offset,
                                             int64_t num_queries, int64_t q_format,
                                             int64_t kv_format);

int64_t QsaNativeAttnSmemBytes(int64_t kv_format);

int64_t QsaNativeAttnTileTokens();

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, QsaNativeSparsePagedAttentionRun);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_scalar, QsaNativeSparsePagedAttentionRunScalar);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(logits, QsaNativePagedMqaLogitsRun);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(logits_scalar, QsaNativePagedMqaLogitsRunScalar);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(prefill_logits, QsaNativePagedMqaPrefillLogitsRun);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(prefill_logits_scalar, QsaNativePagedMqaPrefillLogitsRunScalar);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_smem_bytes, QsaNativeAttnSmemBytes);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_tile_tokens, QsaNativeAttnTileTokens);
