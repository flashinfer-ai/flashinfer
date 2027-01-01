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
#include <flashinfer/sampling_topp_chain.cuh>

#include "tvm_ffi_utils.h"

namespace ctopp = flashinfer::sampling::cluster_topp;
using tvm::ffi::Optional;

namespace {

inline void check_per_request_fp32(const TensorView& t, const char* name, const TensorView& ref) {
  check_cuda_tensor(t, name);
  check_dtype(t, dl_float32, name);
  check_same_device(t, ref, name, "logits");
  TVM_FFI_CHECK(t.ndim() == 1 || (t.ndim() == 2 && t.size(1) == 1), ValueError)
      << name << " must have shape [batch_size] or [batch_size, 1]";
}

inline void check_int32_1d(const TensorView& t, const char* name, const TensorView& ref,
                           int64_t rows) {
  check_cuda_tensor(t, name);
  check_dtype(t, dl_int32, name);
  check_contiguous(t, name);
  check_same_device(t, ref, name, "logits");
  CHECK_DIM(1, t);
  TVM_FFI_CHECK(t.size(0) == rows, ValueError)
      << name << " length (" << t.size(0) << ") must match logits rows (" << rows << ")";
}

}  // namespace

void cluster_top_p_sampling_from_logits(TensorView logits, TensorView temperatures,
                                        Optional<TensorView> maybe_top_ps, TensorView tokens,
                                        Optional<TensorView> maybe_argmax, TensorView state,
                                        int64_t group_size, int64_t seed, bool enable_pdl) {
  check_cuda_tensor(logits, "logits");
  check_dtype(logits, dl_float32, "logits");
  CHECK_DIM(2, logits);
  TVM_FFI_CHECK(logits.stride(1) == 1, ValueError)
      << "logits last dimension must have stride 1, got " << logits.stride(1);

  const int64_t rows = logits.size(0);
  const int64_t vocab = logits.size(1);

  check_per_request_fp32(temperatures, "temperatures", logits);
  const int64_t bs = temperatures.size(0);
  check_int32_1d(tokens, "tokens", logits, rows);

  check_cuda_tensor(state, "state");
  check_dtype(state, dl_int64, "state");
  check_contiguous(state, "state");
  check_same_device(state, logits, "state", "logits");
  CHECK_DIM(1, state);
  TVM_FFI_CHECK(state.size(0) >= 4, ValueError)
      << "state must have at least 4 int64 elements, got " << state.size(0);

  TVM_FFI_CHECK(group_size > 0 && bs * group_size == rows, ValueError)
      << "rows (" << rows << ") must equal batch_size (" << bs << ") * group_size (" << group_size
      << ")";
  TVM_FFI_CHECK(vocab > 0 && vocab <= static_cast<int64_t>(ctopp::kMaxVocab), ValueError)
      << "vocab size (" << vocab << ") must be in [1, " << ctopp::kMaxVocab << "]";
  TVM_FFI_CHECK(rows <= static_cast<int64_t>(ctopp::kMaxRows), ValueError)
      << "rows (" << rows << ") exceeds maximum " << ctopp::kMaxRows;

  const float* top_ps_ptr = nullptr;
  int64_t top_p_stride = 0;
  if (maybe_top_ps.has_value()) {
    const TensorView& top_ps = maybe_top_ps.value();
    check_per_request_fp32(top_ps, "top_ps", logits);
    TVM_FFI_CHECK(top_ps.size(0) == bs, ValueError)
        << "top_ps length (" << top_ps.size(0) << ") must match temperatures batch_size (" << bs
        << ")";
    top_ps_ptr = static_cast<const float*>(top_ps.data_ptr());
    top_p_stride = top_ps.stride(0);
  }

  int32_t* argmax_ptr = nullptr;
  if (maybe_argmax.has_value()) {
    const TensorView& argmax = maybe_argmax.value();
    check_int32_1d(argmax, "argmax", logits, rows);
    argmax_ptr = static_cast<int32_t*>(argmax.data_ptr());
  }

  if (rows == 0) return;

  ctopp::Params params{
      static_cast<const float*>(logits.data_ptr()),
      logits.stride(0),
      static_cast<const float*>(temperatures.data_ptr()),
      temperatures.stride(0),
      top_ps_ptr,
      top_p_stride,
      static_cast<int32_t*>(tokens.data_ptr()),
      argmax_ptr,
      static_cast<unsigned long long*>(state.data_ptr()),
      static_cast<uint32_t>(group_size),
      static_cast<uint32_t>(vocab),
      static_cast<uint64_t>(seed),
  };

  ffi::CUDADeviceGuard device_guard(logits.device().device_id);
  const cudaStream_t stream = get_stream(logits.device());
  cudaError_t status =
      ctopp::ClusterTopPSamplingFromLogits(params, static_cast<uint32_t>(rows), enable_pdl, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "cluster_top_p_sampling_from_logits failed with error code " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(cluster_top_p_sampling_from_logits,
                              cluster_top_p_sampling_from_logits);
