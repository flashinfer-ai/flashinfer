/*
 * Copyright (c) 2024 by FlashInfer team.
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
#include <cstdint>
#include <flashinfer/sampling.cuh>
#include <flashinfer/topk.cuh>

#include "topk_transform_checks.h"
#include "tvm_ffi_utils.h"

using namespace flashinfer;

using tvm::ffi::Optional;

inline sampling::TopKTieBreak ParseTopKTieBreak(int64_t tie_break) {
  switch (tie_break) {
    case 0:
      return sampling::TopKTieBreak::None;
    case 1:
      return sampling::TopKTieBreak::Small;
    case 2:
      return sampling::TopKTieBreak::Large;
    default:
      TVM_FFI_ICHECK(false)
          << "Invalid tie_break mode " << tie_break
          << ", expected 0 (none), 1 (prefer small indices), or 2 (prefer large indices)";
      return sampling::TopKTieBreak::None;
  }
}

inline void CheckRadixTopKConcurrencyStatus(cudaError_t status, const char* op_name,
                                            const char* dim_name, unsigned int dim_size,
                                            const char* fallback_hint = nullptr) {
  if (status == cudaErrorCooperativeLaunchTooLarge) {
    TVM_FFI_ICHECK(false) << op_name
                          << " cannot launch its multi-CTA kernel because a single row requires "
                             "more CTAs than the GPU can keep resident concurrently ("
                          << dim_name << "=" << dim_size
                          << "), which would deadlock on the inter-CTA software barrier."
                          << (fallback_hint ? fallback_hint : "");
  }
}

void radix_topk(TensorView input, TensorView output_indices,
                Optional<TensorView> maybe_output_values,
                Optional<TensorView> maybe_row_states_buffer, int64_t top_k, bool sorted_output,
                bool deterministic, int64_t tie_break, bool dsa_graph_safe) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_indices);
  CHECK_DIM(2, input);           // input: (batch_size, d)
  CHECK_DIM(2, output_indices);  // output_indices: (batch_size, top_k)
  if (maybe_output_values.has_value()) {
    CHECK_INPUT(maybe_output_values.value());
    CHECK_DIM(2, maybe_output_values.value());  // output_values: (batch_size, top_k)
  }

  unsigned int batch_size = input.size(0);
  unsigned int d = input.size(1);

  cudaSetDevice(input.device().device_id);
  auto stream = get_stream(input.device());

  cudaError_t status;
  auto dtype = input.dtype();
  sampling::TopKTieBreak tie_break_mode = ParseTopKTieBreak(tie_break);
  // Get row_states_buffer if provided (for multi-CTA path)
  sampling::RadixRowState* row_states_ptr = nullptr;
  if (maybe_row_states_buffer.has_value()) {
    row_states_ptr =
        static_cast<sampling::RadixRowState*>(maybe_row_states_buffer.value().data_ptr());
  }

  // Use unified dispatch with heuristics to choose between FilteredTopK and RadixTopK
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, [&] {
    c_type* output_values_ptr = maybe_output_values.has_value()
                                    ? static_cast<c_type*>(maybe_output_values.value().data_ptr())
                                    : nullptr;
    status = sampling::TopKDispatch<c_type, int32_t>(
        static_cast<c_type*>(input.data_ptr()), static_cast<int32_t*>(output_indices.data_ptr()),
        output_values_ptr, batch_size, static_cast<uint32_t>(top_k), d, row_states_ptr,
        sorted_output, deterministic, tie_break_mode, stream, dsa_graph_safe);
    return true;
  });

  CheckRadixTopKConcurrencyStatus(
      status, "top_k", "vocab_size", d,
      " If called via top_k_top_p_sampling_from_probs, use filter_apply_order=\"joint\" or "
      "top_k_sampling_from_probs.");
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopK failed with error code " << cudaGetErrorString(status);
}

void radix_topk_page_table_transform(TensorView input, TensorView output_page_table,
                                     TensorView src_page_table,
                                     Optional<TensorView> maybe_row_to_batch, TensorView lengths,
                                     Optional<TensorView> maybe_row_states_buffer, int64_t top_k,
                                     bool deterministic, int64_t tie_break, int64_t page_size,
                                     bool dsa_graph_safe, Optional<TensorView> maybe_row_starts,
                                     Optional<TensorView> maybe_page_table_row_starts,
                                     Optional<TensorView> maybe_output_raw_indices) {
  CheckPageTableTransformArgs(input, output_page_table, src_page_table, lengths, maybe_row_to_batch,
                              maybe_row_starts, maybe_page_table_row_starts,
                              maybe_output_raw_indices, top_k, page_size);
  if (maybe_row_states_buffer.has_value()) {
    CHECK_DEVICE(maybe_row_states_buffer.value(), input);
  }

  unsigned int num_rows = input.size(0);
  unsigned int max_len = input.size(1);
  int64_t input_stride = input.stride(0);
  int64_t src_stride = src_page_table.stride(0);
  uint32_t page_bits = 0;
  for (int64_t size = page_size; size > 1; size >>= 1) {
    ++page_bits;
  }

  cudaSetDevice(input.device().device_id);
  auto stream = get_stream(input.device());

  cudaError_t status;
  auto dtype = input.dtype();
  sampling::TopKTieBreak tie_break_mode = ParseTopKTieBreak(tie_break);

  sampling::RadixRowState* row_states_ptr = nullptr;
  if (maybe_row_states_buffer.has_value()) {
    row_states_ptr =
        static_cast<sampling::RadixRowState*>(maybe_row_states_buffer.value().data_ptr());
  }

  int32_t* row_to_batch_ptr = nullptr;
  if (maybe_row_to_batch.has_value()) {
    row_to_batch_ptr = static_cast<int32_t*>(maybe_row_to_batch.value().data_ptr());
  }
  int32_t* row_starts_ptr = nullptr;
  if (maybe_row_starts.has_value()) {
    TVM_FFI_ICHECK(static_cast<unsigned int>(maybe_row_starts.value().size(0)) == num_rows)
        << "row_starts must have shape (num_rows,)";
    row_starts_ptr = static_cast<int32_t*>(maybe_row_starts.value().data_ptr());
  }
  int32_t* page_table_row_starts_ptr = nullptr;
  if (maybe_page_table_row_starts.has_value()) {
    TVM_FFI_ICHECK(static_cast<unsigned int>(maybe_page_table_row_starts.value().size(0)) ==
                   num_rows)
        << "page_table_row_starts must have shape (num_rows,)";
    page_table_row_starts_ptr =
        static_cast<int32_t*>(maybe_page_table_row_starts.value().data_ptr());
  }
  int32_t* output_raw_indices_ptr = nullptr;
  if (maybe_output_raw_indices.has_value()) {
    output_raw_indices_ptr = static_cast<int32_t*>(maybe_output_raw_indices.value().data_ptr());
  }
  const bool use_configurable_page_table_policy =
      page_bits != 0 || output_raw_indices_ptr != nullptr ||
      input_stride != static_cast<int64_t>(max_len) ||
      (row_starts_ptr == nullptr && !dsa_graph_safe &&
       reinterpret_cast<std::uintptr_t>(input.data_ptr()) % sampling::TOPK_MAX_VECTOR_BYTES != 0);

  // Use unified dispatch with heuristics to choose between FilteredTopK and RadixTopK
  auto dispatch_with_page_table_policy = [&](auto page_table_policy) {
    using PageTablePolicy = decltype(page_table_policy);
    return DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, [&] {
      status = sampling::TopKPageTableTransformDispatch<c_type, int32_t, PageTablePolicy>(
          static_cast<c_type*>(input.data_ptr()),
          static_cast<int32_t*>(output_page_table.data_ptr()),
          static_cast<const int32_t*>(src_page_table.data_ptr()), src_stride,
          static_cast<int32_t*>(lengths.data_ptr()), row_starts_ptr, row_to_batch_ptr, num_rows,
          static_cast<uint32_t>(top_k), max_len, row_states_ptr, deterministic, tie_break_mode,
          stream, dsa_graph_safe, page_table_row_starts_ptr, page_table_policy);
      return true;
    });
  };
  if (use_configurable_page_table_policy) {
    dispatch_with_page_table_policy(sampling::ConfigurablePageTableKernelPolicy<int32_t>{
        output_raw_indices_ptr, input_stride, page_bits});
  } else {
    dispatch_with_page_table_policy(sampling::DirectPageTableKernelPolicy<int32_t>{});
  }

  CheckRadixTopKConcurrencyStatus(status, "top_k_page_table_transform", "max_len", max_len);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKPageTableTransform failed with error code " << cudaGetErrorString(status);
}

void radix_topk_ragged_transform(TensorView input, TensorView output_indices, TensorView offsets,
                                 TensorView lengths, Optional<TensorView> maybe_row_states_buffer,
                                 int64_t top_k, bool deterministic, int64_t tie_break,
                                 bool dsa_graph_safe, Optional<TensorView> maybe_row_starts) {
  CHECK_INPUT(input);
  CHECK_INPUT(output_indices);
  CHECK_INPUT(offsets);
  CHECK_INPUT(lengths);
  CHECK_DIM(2, input);           // input: (num_rows, max_len)
  CHECK_DIM(2, output_indices);  // output_indices: (num_rows, top_k)
  CHECK_DIM(1, offsets);         // offsets: (num_rows,)
  CHECK_DIM(1, lengths);         // lengths: (num_rows,)
  if (maybe_row_starts.has_value()) {
    CHECK_INPUT(maybe_row_starts.value());
    CHECK_DIM(1, maybe_row_starts.value());
  }

  unsigned int num_rows = input.size(0);
  unsigned int max_len = input.size(1);

  cudaSetDevice(input.device().device_id);
  auto stream = get_stream(input.device());

  cudaError_t status;
  auto dtype = input.dtype();
  sampling::TopKTieBreak tie_break_mode = ParseTopKTieBreak(tie_break);

  sampling::RadixRowState* row_states_ptr = nullptr;
  if (maybe_row_states_buffer.has_value()) {
    row_states_ptr =
        static_cast<sampling::RadixRowState*>(maybe_row_states_buffer.value().data_ptr());
  }
  int32_t* row_starts_ptr = nullptr;
  if (maybe_row_starts.has_value()) {
    TVM_FFI_ICHECK(static_cast<unsigned int>(maybe_row_starts.value().size(0)) == num_rows)
        << "row_starts must have shape (num_rows,)";
    row_starts_ptr = static_cast<int32_t*>(maybe_row_starts.value().data_ptr());
  }

  // Use unified dispatch with heuristics to choose between FilteredTopK and RadixTopK
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, [&] {
    status = sampling::TopKRaggedTransformDispatch<c_type, int32_t>(
        static_cast<c_type*>(input.data_ptr()), static_cast<int32_t*>(output_indices.data_ptr()),
        static_cast<const int32_t*>(offsets.data_ptr()), static_cast<int32_t*>(lengths.data_ptr()),
        row_starts_ptr, num_rows, static_cast<uint32_t>(top_k), max_len, row_states_ptr,
        deterministic, tie_break_mode, stream, dsa_graph_safe);
    return true;
  });

  CheckRadixTopKConcurrencyStatus(status, "top_k_ragged_transform", "max_len", max_len);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKRaggedTransform failed with error code " << cudaGetErrorString(status);
}

bool can_implement_filtered_topk() { return sampling::CanImplementFilteredTopK(); }
