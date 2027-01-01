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
#include <flashinfer/air_top_p.cuh>
#include <flashinfer/sampling.cuh>

#include "sampling_utils.h"
#include "tvm_ffi_utils.h"

using namespace flashinfer;

using tvm::ffi::Optional;

void top_p_renorm_probs(TensorView probs, TensorView renorm_probs,
                        Optional<TensorView> maybe_top_p_arr, double top_p_val,
                        bool is_deterministic, TensorView workspace) {
  CHECK_INPUT(probs);
  CHECK_DIM(2, probs);  // probs: (batch_size, vocab_size)
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);
  check_tensor_param(maybe_top_p_arr, probs);
  bool has_top_p_arr = maybe_top_p_arr.has_value();

  ffi::CUDADeviceGuard device_guard(probs.device().device_id);
  auto stream = get_stream(probs.device());

  float* top_p_arr_ptr =
      has_top_p_arr ? static_cast<float*>(maybe_top_p_arr.value().data_ptr()) : nullptr;

  cudaError_t status;
  // Fallback to ternary search for small vocab where radix precision is insufficient
  if (vocab_size < sampling::air_top_p::NUM_BUCKETS) {
    status = sampling::TopPRenormProb<float>(
        static_cast<float*>(probs.data_ptr()), static_cast<float*>(renorm_probs.data_ptr()),
        top_p_arr_ptr, batch_size, top_p_val, vocab_size, stream);
  } else if (is_deterministic) {
    status = sampling::air_top_p::AirTopPRenormProb<true, float>(
        static_cast<float*>(probs.data_ptr()), static_cast<float*>(renorm_probs.data_ptr()),
        top_p_arr_ptr, batch_size, top_p_val, vocab_size, workspace.data_ptr(), stream);
  } else {
    status = sampling::air_top_p::AirTopPRenormProb<false, float>(
        static_cast<float*>(probs.data_ptr()), static_cast<float*>(renorm_probs.data_ptr()),
        top_p_arr_ptr, batch_size, top_p_val, vocab_size, workspace.data_ptr(), stream);
  }
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopPRenormProb failed with error code " << cudaGetErrorString(status);
}

void top_k_renorm_probs(TensorView probs, TensorView renorm_probs,
                        Optional<TensorView> maybe_top_k_arr, int64_t top_k_val,
                        bool is_deterministic, TensorView row_states_buffer) {
  CHECK_INPUT(probs);
  CHECK_INPUT(row_states_buffer);
  CHECK_DIM(2, probs);  // probs: (batch_size, vocab_size)
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);
  check_tensor_param(maybe_top_k_arr, probs);
  CHECK_MAYBE_INPUT_TYPES(maybe_top_k_arr, dl_int32, dl_int64);
  bool has_top_k_arr = maybe_top_k_arr.has_value();
  if (has_top_k_arr) {
    CHECK_INPUT(maybe_top_k_arr.value());
    CHECK_DEVICE(maybe_top_k_arr.value(), probs);
  }

  ffi::CUDADeviceGuard device_guard(probs.device().device_id);
  auto stream = get_stream(probs.device());

  cudaError_t status = cudaSuccess;
  auto dtype = probs.dtype();
  auto id_dtype = has_top_k_arr ? maybe_top_k_arr.value().dtype() : dl_int32;

  // Use radix-based top-k with dtype dispatch for FP32/FP16/BF16 and int32/int64 top_k_arr
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, [&] {
    return DISPATCH_DLPACK_IDTYPE_TO_CTYPE(id_dtype, id_type, [&] {
      status = sampling::RadixTopKRenormProbMultiCTA<c_type, id_type>(
          static_cast<c_type*>(probs.data_ptr()), static_cast<c_type*>(renorm_probs.data_ptr()),
          has_top_k_arr ? static_cast<id_type*>(maybe_top_k_arr.value().data_ptr()) : nullptr,
          batch_size, sampling::NormalizeTopK(top_k_val, vocab_size), vocab_size,
          static_cast<sampling::RadixRowState*>(row_states_buffer.data_ptr()), is_deterministic,
          stream);
      return true;
    });
  });

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKRenormProb failed with error code " << cudaGetErrorString(status);
}

void top_k_mask_logits(TensorView logits, TensorView mask_logits,
                       Optional<TensorView> maybe_top_k_arr, int64_t top_k_val,
                       TensorView row_states_buffer) {
  CHECK_INPUT(logits);
  CHECK_INPUT(row_states_buffer);
  CHECK_DIM(2, logits);  // logits: (batch_size, vocab_size)
  unsigned int batch_size = logits.size(0);
  unsigned int vocab_size = logits.size(1);
  check_tensor_param(maybe_top_k_arr, logits);
  CHECK_MAYBE_INPUT_TYPES(maybe_top_k_arr, dl_int32, dl_int64);
  bool has_top_k_arr = maybe_top_k_arr.has_value();
  if (has_top_k_arr) {
    CHECK_INPUT(maybe_top_k_arr.value());
    CHECK_DEVICE(maybe_top_k_arr.value(), logits);
  }

  ffi::CUDADeviceGuard device_guard(logits.device().device_id);
  auto stream = get_stream(logits.device());

  cudaError_t status = cudaSuccess;
  auto dtype = logits.dtype();
  auto id_dtype = has_top_k_arr ? maybe_top_k_arr.value().dtype() : dl_int32;

  // Use radix-based top-k with auto-selection (single-CTA for small vocab, multi-CTA for large
  // vocab) and int32/int64 top_k_arr
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, [&] {
    return DISPATCH_DLPACK_IDTYPE_TO_CTYPE(id_dtype, id_type, [&] {
      status = sampling::RadixTopKMaskLogitsMultiCTA<c_type, id_type>(
          static_cast<c_type*>(logits.data_ptr()), static_cast<c_type*>(mask_logits.data_ptr()),
          has_top_k_arr ? static_cast<id_type*>(maybe_top_k_arr.value().data_ptr()) : nullptr,
          batch_size, sampling::NormalizeTopK(top_k_val, vocab_size), vocab_size,
          static_cast<sampling::RadixRowState*>(row_states_buffer.data_ptr()), stream);
      return true;
    });
  });

  if (status == cudaErrorNotSupported) {
    TVM_FFI_ICHECK(false)
        << "top_k_mask_logits does not support multi-CTA execution on GPUs with 16 or fewer "
           "SMs because its cross-CTA software barrier cannot guarantee forward progress "
        << "(vocab_size=" << vocab_size
        << "). Use top_k_top_p_sampling_from_logits(..., filter_apply_order=\"joint\") when "
           "joint filtering semantics are acceptable, or configure another sampling backend.";
  }
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "TopKMaskLogits failed with error code " << cudaGetErrorString(status);
}
