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
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "kernels.cuh"
#include "tvm_ffi_utils.h"

using flashinfer::sm90_ssd_combined::StateDtype;
using tvm::ffi::Optional;

template <typename T>
const T* check_optional_input(Optional<TensorView> input) {
  const T* input_ptr = nullptr;
  if (input.has_value()) {
    CHECK_INPUT(input.value());
    input_ptr = static_cast<const T*>(input.value().data_ptr());
  }
  return input_ptr;
}

inline bool check_dt_is_bf16(const TensorView& t, const char* name) {
  const DLDataType dt = t.dtype();
  TVM_FFI_ICHECK(dt == dl_float32 || dt == dl_bfloat16) << name << " must be float32 or bfloat16";
  return dt == dl_bfloat16;
}

inline StateDtype to_state_dtype(DLDataType dt, const char* name) {
  if (dt == dl_float32) return StateDtype::kFP32;
  if (dt == dl_bfloat16) return StateDtype::kBF16;
  if (dt == dl_float16) return StateDtype::kFP16;
  TVM_FFI_ICHECK(false) << name << " must be float32, bfloat16, or float16";
  return StateDtype::kFP32;
}

void chunk_cumsum(TensorView dt,                 // [batch, seq_len, nheads]
                  TensorView A,                  // [nheads]
                  Optional<TensorView> dt_bias,  // [nheads] or nullptr
                  TensorView dt_proc,            // [batch, nheads, nchunks, 128]
                  TensorView dA_cs,              // [batch, nheads, nchunks, 128]
                  bool dt_softplus, double dt_min, double dt_max) {
  CHECK_INPUT(dt);
  CHECK_INPUT(A);
  CHECK_INPUT(dt_proc);
  CHECK_INPUT(dA_cs);

  const int batch = static_cast<int>(dt.shape()[0]);
  const int seq_len = static_cast<int>(dt.shape()[1]);
  const int nheads = static_cast<int>(dt.shape()[2]);
  const int nchunks = static_cast<int>(dt_proc.shape()[2]);

  const bool dt_is_bf16 = check_dt_is_bf16(dt, "dt");
  const void* dt_bias_ptr = nullptr;
  bool dt_bias_is_bf16 = false;
  if (dt_bias.has_value()) {
    CHECK_INPUT(dt_bias.value());
    dt_bias_is_bf16 = check_dt_is_bf16(dt_bias.value(), "dt_bias");
    dt_bias_ptr = dt_bias.value().data_ptr();
  }

  ffi::CUDADeviceGuard device_guard(dt.device().device_id);
  cudaStream_t stream = get_stream(dt.device());

  cudaError_t status = flashinfer::sm90_ssd_combined::launch_chunk_cumsum(
      dt.data_ptr(), dt_is_bf16, static_cast<const float*>(A.data_ptr()), dt_bias_ptr,
      dt_bias_is_bf16, dt_softplus, static_cast<float>(dt_min), static_cast<float>(dt_max), batch,
      seq_len, nchunks, nheads, static_cast<float*>(dt_proc.data_ptr()),
      static_cast<float*>(dA_cs.data_ptr()), stream);

  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "launch_chunk_cumsum failed: " << cudaGetErrorString(status);
}

void chunk_state(TensorView x,        // [batch, seq_len, nheads, dDim]
                 TensorView B,        // [batch, seq_len, ngroups, nDim]
                 TensorView dt_proc,  // [batch, nheads, nchunks, 128]
                 TensorView dA_cs,    // [batch, nheads, nchunks, 128]
                 TensorView S_local   // [batch, nchunks, nheads, dDim, nDim]
) {
  CHECK_INPUT(x);
  CHECK_INPUT(B);
  CHECK_INPUT(dt_proc);
  CHECK_INPUT(dA_cs);
  CHECK_INPUT(S_local);

  const int batch = static_cast<int>(x.shape()[0]);
  const int seq_len = static_cast<int>(x.shape()[1]);
  const int nheads = static_cast<int>(x.shape()[2]);
  const int dDim = static_cast<int>(x.shape()[3]);
  const int ngroups = static_cast<int>(B.shape()[2]);
  const int nDim = static_cast<int>(B.shape()[3]);
  const int nchunks = static_cast<int>(dt_proc.shape()[2]);

  ffi::CUDADeviceGuard device_guard(x.device().device_id);
  cudaStream_t stream = get_stream(x.device());

  cudaError_t status = flashinfer::sm90_ssd_combined::launch_chunk_state(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(B.data_ptr()),
      static_cast<const float*>(dt_proc.data_ptr()), static_cast<const float*>(dA_cs.data_ptr()),
      batch, seq_len, nchunks, nheads, ngroups, dDim, nDim, static_cast<float*>(S_local.data_ptr()),
      stream);

  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "launch_chunk_state failed: " << cudaGetErrorString(status);
}

void super_chunk_state(TensorView x,                  // [batch, seq_len, nheads, dDim]
                       TensorView B,                  // [batch, seq_len, ngroups, nDim]
                       TensorView dt,                 // [batch, seq_len, nheads]
                       TensorView A,                  // [nheads]
                       Optional<TensorView> dt_bias,  // [nheads] or nullptr
                       bool dt_softplus, double dt_min, double dt_max,
                       TensorView dt_proc,   // [batch, nheads, nchunks, 128]
                       TensorView dA_cs,     // [batch, nheads, nchunks, 128]
                       TensorView S_sc,      // [batch, num_sc, nheads, dDim, nDim]
                       TensorView dA_sc_end  // [batch, nheads, num_sc]
) {
  CHECK_INPUT(x);
  CHECK_INPUT(B);
  CHECK_INPUT(dt);
  CHECK_INPUT(A);
  CHECK_INPUT(dt_proc);
  CHECK_INPUT(dA_cs);
  CHECK_INPUT(S_sc);
  CHECK_INPUT(dA_sc_end);

  const int batch = static_cast<int>(x.shape()[0]);
  const int seq_len = static_cast<int>(x.shape()[1]);
  const int nheads = static_cast<int>(x.shape()[2]);
  const int dDim = static_cast<int>(x.shape()[3]);
  const int ngroups = static_cast<int>(B.shape()[2]);
  const int nDim = static_cast<int>(B.shape()[3]);
  const int nchunks = static_cast<int>(dt_proc.shape()[2]);
  const int num_sc = static_cast<int>(S_sc.shape()[1]);

  const bool dt_is_bf16 = check_dt_is_bf16(dt, "dt");
  const void* dt_bias_ptr = nullptr;
  bool dt_bias_is_bf16 = false;
  if (dt_bias.has_value()) {
    CHECK_INPUT(dt_bias.value());
    dt_bias_is_bf16 = check_dt_is_bf16(dt_bias.value(), "dt_bias");
    dt_bias_ptr = dt_bias.value().data_ptr();
  }
  ffi::CUDADeviceGuard device_guard(x.device().device_id);
  cudaStream_t stream = get_stream(x.device());

  cudaError_t status = flashinfer::sm90_ssd_combined::launch_super_chunk_state(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(B.data_ptr()), dt.data_ptr(), dt_is_bf16,
      static_cast<const float*>(A.data_ptr()), dt_bias_ptr, dt_bias_is_bf16, dt_softplus,
      static_cast<float>(dt_min), static_cast<float>(dt_max), batch, seq_len, nchunks, num_sc,
      nheads, ngroups, dDim, nDim, static_cast<float*>(dt_proc.data_ptr()),
      static_cast<float*>(dA_cs.data_ptr()), static_cast<float*>(S_sc.data_ptr()),
      static_cast<float*>(dA_sc_end.data_ptr()), stream);

  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "launch_super_chunk_state failed: " << cudaGetErrorString(status);
}

void pass_state(TensorView S_local,  // [batch, nchunks, nheads, dDim, nDim]
                TensorView dA_cs,    // [batch, nheads, nchunks, 128] or [batch, nheads, num_sc]
                Optional<TensorView> init_state,  // [batch, nheads, dDim, nDim] or nullptr
                TensorView S_in,                  // [batch, nchunks, nheads, dDim, nDim]
                Optional<TensorView> final_state  // [batch, nheads, dDim, nDim] or nullptr
) {
  CHECK_INPUT(S_local);
  CHECK_INPUT(dA_cs);
  CHECK_INPUT(S_in);

  const int batch = static_cast<int>(S_local.shape()[0]);
  const int nchunks = static_cast<int>(S_local.shape()[1]);
  const int nheads = static_cast<int>(S_local.shape()[2]);
  const int dDim = static_cast<int>(S_local.shape()[3]);
  const int nDim = static_cast<int>(S_local.shape()[4]);
  TVM_FFI_ICHECK(dA_cs.ndim() == 3 || dA_cs.ndim() == 4)
      << "dA_cs must be 3D or 4D, got ndim=" << dA_cs.ndim();
  const int dA_stride = (dA_cs.ndim() == 4) ? static_cast<int>(dA_cs.shape()[3]) : 1;

  const void* init_state_ptr = nullptr;
  void* final_state_ptr = nullptr;
  StateDtype state_dtype = StateDtype::kFP32;
  if (init_state.has_value()) {
    CHECK_INPUT(init_state.value());
    state_dtype = to_state_dtype(init_state.value().dtype(), "init_state");
    init_state_ptr = init_state.value().data_ptr();
  }
  if (final_state.has_value()) {
    CHECK_INPUT(final_state.value());
    const StateDtype fs_dtype = to_state_dtype(final_state.value().dtype(), "final_state");
    if (init_state.has_value()) {
      TVM_FFI_ICHECK(fs_dtype == state_dtype) << "final_state dtype must match init_state dtype";
    }
    state_dtype = fs_dtype;
    final_state_ptr = final_state.value().data_ptr();
  }

  ffi::CUDADeviceGuard device_guard(S_local.device().device_id);
  cudaStream_t stream = get_stream(S_local.device());

  cudaError_t status = flashinfer::sm90_ssd_combined::launch_pass_state(
      static_cast<const float*>(S_local.data_ptr()), static_cast<const float*>(dA_cs.data_ptr()),
      init_state_ptr, batch, nchunks, nheads, dDim, nDim, static_cast<float*>(S_in.data_ptr()),
      final_state_ptr, stream, dA_stride, state_dtype);

  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "launch_pass_state failed: " << cudaGetErrorString(status);
}

void bmm_cb(TensorView B,  // [batch, seq_len, ngroups, nDim]
            TensorView C,  // [batch, seq_len, ngroups, nDim]
            TensorView CB  // [batch, nchunks, ngroups, 128, 128]
) {
  CHECK_INPUT(B);
  CHECK_INPUT(C);
  CHECK_INPUT(CB);

  const int batch = static_cast<int>(B.shape()[0]);
  const int seq_len = static_cast<int>(B.shape()[1]);
  const int ngroups = static_cast<int>(B.shape()[2]);
  const int nDim = static_cast<int>(B.shape()[3]);
  const int nchunks = static_cast<int>(CB.shape()[1]);

  ffi::CUDADeviceGuard device_guard(B.device().device_id);
  cudaStream_t stream = get_stream(B.device());

  cudaError_t status = flashinfer::sm90_ssd_combined::launch_bmm_cb(
      static_cast<const __nv_bfloat16*>(B.data_ptr()),
      static_cast<const __nv_bfloat16*>(C.data_ptr()), batch, seq_len, nchunks, ngroups, nDim,
      static_cast<float*>(CB.data_ptr()), stream);

  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << "launch_bmm_cb failed: " << cudaGetErrorString(status);
}

void chunk_scan(TensorView x,            // [batch, seq_len, nheads, dDim]
                TensorView C,            // [batch, seq_len, ngroups, nDim]
                TensorView CB,           // [batch, nchunks, ngroups, 128, 128]
                TensorView dt_proc,      // [batch, nheads, nchunks, 128]
                TensorView dA_cs,        // [batch, nheads, nchunks, 128]
                TensorView S_in,         // [batch, nchunks, nheads, dDim, nDim]
                Optional<TensorView> D,  // [nheads] or [nheads, dDim] or nullptr
                bool d_has_dDim,
                Optional<TensorView> z,  // [batch, seq_len, nheads, dDim] or nullptr
                TensorView out           // [batch, seq_len, nheads, dDim]
) {
  CHECK_INPUT(x);
  CHECK_INPUT(C);
  CHECK_INPUT(CB);
  CHECK_INPUT(dt_proc);
  CHECK_INPUT(dA_cs);
  CHECK_INPUT(S_in);
  CHECK_INPUT(out);

  const int batch = static_cast<int>(x.shape()[0]);
  const int seq_len = static_cast<int>(x.shape()[1]);
  const int nheads = static_cast<int>(x.shape()[2]);
  const int dDim = static_cast<int>(x.shape()[3]);
  const int ngroups = static_cast<int>(C.shape()[2]);
  const int nDim = static_cast<int>(C.shape()[3]);
  const int nchunks = static_cast<int>(CB.shape()[1]);

  const __nv_bfloat16* D_ptr = nullptr;
  if (D.has_value()) {
    CHECK_INPUT(D.value());
    D_ptr = static_cast<const __nv_bfloat16*>(D.value().data_ptr());
  }

  const __nv_bfloat16* z_ptr = nullptr;
  if (z.has_value()) {
    CHECK_INPUT(z.value());
    z_ptr = static_cast<const __nv_bfloat16*>(z.value().data_ptr());
  }

  ffi::CUDADeviceGuard device_guard(x.device().device_id);
  cudaStream_t stream = get_stream(x.device());

  cudaError_t status = flashinfer::sm90_ssd_combined::launch_chunk_scan(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(C.data_ptr()), static_cast<const float*>(CB.data_ptr()),
      static_cast<const float*>(dt_proc.data_ptr()), static_cast<const float*>(dA_cs.data_ptr()),
      static_cast<const float*>(S_in.data_ptr()), D_ptr, d_has_dDim, z_ptr, batch, seq_len, nchunks,
      nheads, ngroups, dDim, nDim, static_cast<__nv_bfloat16*>(out.data_ptr()), stream);

  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "launch_chunk_scan failed: " << cudaGetErrorString(status);
}

void super_chunk_scan(TensorView x,            // [batch, seq_len, nheads, dDim]
                      TensorView B,            // [batch, seq_len, ngroups, nDim]
                      TensorView C,            // [batch, seq_len, ngroups, nDim]
                      TensorView CB,           // [batch, nchunks, ngroups, 128, 128]
                      TensorView dt_proc,      // [batch, nheads, nchunks, 128]
                      TensorView dA_cs,        // [batch, nheads, nchunks, 128]
                      TensorView S_sc,         // [batch, num_sc, nheads, dDim, nDim] (read-only)
                      Optional<TensorView> D,  // [nheads] or [nheads, dDim] or nullptr
                      bool d_has_dDim,
                      Optional<TensorView> z,  // [batch, seq_len, nheads, dDim] or nullptr
                      TensorView out           // [batch, seq_len, nheads, dDim]
) {
  CHECK_INPUT(x);
  CHECK_INPUT(B);
  CHECK_INPUT(C);
  CHECK_INPUT(CB);
  CHECK_INPUT(dt_proc);
  CHECK_INPUT(dA_cs);
  CHECK_INPUT(S_sc);
  CHECK_INPUT(out);

  const int batch = static_cast<int>(x.shape()[0]);
  const int seq_len = static_cast<int>(x.shape()[1]);
  const int nheads = static_cast<int>(x.shape()[2]);
  const int dDim = static_cast<int>(x.shape()[3]);
  const int ngroups = static_cast<int>(B.shape()[2]);
  const int nDim = static_cast<int>(B.shape()[3]);
  const int nchunks = static_cast<int>(CB.shape()[1]);
  const int num_sc = static_cast<int>(S_sc.shape()[1]);

  const __nv_bfloat16* D_ptr = check_optional_input<__nv_bfloat16>(D);
  const __nv_bfloat16* z_ptr = check_optional_input<__nv_bfloat16>(z);

  ffi::CUDADeviceGuard device_guard(x.device().device_id);
  cudaStream_t stream = get_stream(x.device());

  cudaError_t status = flashinfer::sm90_ssd_combined::launch_super_chunk_scan(
      static_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const __nv_bfloat16*>(B.data_ptr()),
      static_cast<const __nv_bfloat16*>(C.data_ptr()), static_cast<const float*>(CB.data_ptr()),
      static_cast<const float*>(dt_proc.data_ptr()), static_cast<const float*>(dA_cs.data_ptr()),
      static_cast<const float*>(S_sc.data_ptr()), D_ptr, d_has_dDim, z_ptr, batch, seq_len, nchunks,
      num_sc, nheads, ngroups, dDim, nDim, static_cast<__nv_bfloat16*>(out.data_ptr()), stream);

  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "launch_super_chunk_scan failed: " << cudaGetErrorString(status);
}

void ssd_combined_fwd(TensorView x,                     // [batch, seq_len, nheads, dDim]
                      TensorView dt,                    // [batch, seq_len, nheads]
                      TensorView A,                     // [nheads]
                      TensorView B,                     // [batch, seq_len, ngroups, nDim]
                      TensorView C,                     // [batch, seq_len, ngroups, nDim]
                      Optional<TensorView> D,           // [nheads] or [nheads, dDim] or nullptr
                      Optional<TensorView> z,           // [batch, seq_len, nheads, dDim] or nullptr
                      Optional<TensorView> dt_bias,     // [nheads] or nullptr
                      Optional<TensorView> init_state,  // [B|num_seqs, nheads, dDim, nDim] or null
                      bool d_has_dDim, bool dt_softplus, double dt_min, double dt_max,
                      TensorView dt_proc,  // [batch, nheads, nchunks, 128]
                      TensorView dA_cs,    // [batch, nheads, nchunks, 128]
                      TensorView states,   // [batch, nchunks|num_sc, nheads, dDim, nDim]
                      Optional<TensorView> dA_sc_end,    // [batch, nheads, num_sc] or nullptr
                      TensorView CB,                     // [batch, nchunks, ngroups, 128, 128]
                      TensorView out,                    // [batch, seq_len, nheads, dDim]
                      Optional<TensorView> final_state,  // [B|num_seqs, nheads, dDim, nDim] or null
                      Optional<TensorView> cu_seqlens,   // [num_seqs + 1] int32 or nullptr
                      Optional<TensorView> seq_idx,      // [1, seq_len] int32/int64 or nullptr
                      Optional<TensorView> seq_idx_buf,  // [seq_len] int32 scratch or nullptr
                      Optional<TensorView> seq_bounds_buf,  // [num_seqs * 2] int32 scratch or null
                      int num_seqs                          // 0 for batched, >= 1 for varlen
) {
  CHECK_INPUT(x);
  CHECK_INPUT(dt);
  CHECK_INPUT(A);
  CHECK_INPUT(B);
  CHECK_INPUT(C);
  CHECK_INPUT(dt_proc);
  CHECK_INPUT(dA_cs);
  CHECK_INPUT(states);
  CHECK_INPUT(CB);
  CHECK_INPUT(out);

  const int batch = static_cast<int>(x.shape()[0]);
  const int seq_len = static_cast<int>(x.shape()[1]);
  const int nheads = static_cast<int>(x.shape()[2]);
  const int dDim = static_cast<int>(x.shape()[3]);
  const int ngroups = static_cast<int>(B.shape()[2]);
  const int nDim = static_cast<int>(B.shape()[3]);
  const int nchunks = static_cast<int>(dt_proc.shape()[2]);

  const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
  const bool dt_is_bf16 = check_dt_is_bf16(dt, "dt");
  const void* dt_ptr = dt.data_ptr();
  const auto* A_ptr = static_cast<const float*>(A.data_ptr());
  const auto* B_ptr = static_cast<const __nv_bfloat16*>(B.data_ptr());
  const auto* C_ptr = static_cast<const __nv_bfloat16*>(C.data_ptr());

  const __nv_bfloat16* D_ptr = check_optional_input<__nv_bfloat16>(D);
  const __nv_bfloat16* z_ptr = check_optional_input<__nv_bfloat16>(z);
  const void* dt_bias_ptr = nullptr;
  bool dt_bias_is_bf16 = false;
  if (dt_bias.has_value()) {
    CHECK_INPUT(dt_bias.value());
    dt_bias_is_bf16 = check_dt_is_bf16(dt_bias.value(), "dt_bias");
    dt_bias_ptr = dt_bias.value().data_ptr();
  }

  const void* init_state_ptr = nullptr;
  void* final_state_ptr = nullptr;
  StateDtype state_dtype = StateDtype::kFP32;
  if (init_state.has_value()) {
    CHECK_INPUT(init_state.value());
    state_dtype = to_state_dtype(init_state.value().dtype(), "init_state");
    init_state_ptr = init_state.value().data_ptr();
  }
  if (final_state.has_value()) {
    CHECK_INPUT(final_state.value());
    const StateDtype fs_dtype = to_state_dtype(final_state.value().dtype(), "final_state");
    if (init_state.has_value()) {
      TVM_FFI_ICHECK(fs_dtype == state_dtype) << "final_state dtype must match init_state dtype";
    }
    state_dtype = fs_dtype;
    final_state_ptr = final_state.value().data_ptr();
  }

  auto* dt_proc_ptr = static_cast<float*>(dt_proc.data_ptr());
  auto* dA_cs_ptr = static_cast<float*>(dA_cs.data_ptr());
  auto* states_ptr = static_cast<float*>(states.data_ptr());
  auto* CB_ptr = static_cast<float*>(CB.data_ptr());
  auto* out_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());

  ffi::CUDADeviceGuard device_guard(x.device().device_id);
  cudaStream_t stream = get_stream(x.device());
  cudaError_t status;

  const bool is_varlen = cu_seqlens.has_value() || seq_idx.has_value();
  int32_t* seq_idx_i32_ptr = nullptr;
  int32_t* seq_bounds_ptr = nullptr;

  if (is_varlen) {
    TVM_FFI_ICHECK_EQ(batch, 1) << "packed varlen mode requires batch == 1";
    TVM_FFI_ICHECK_GT(num_seqs, 0) << "packed varlen mode requires num_seqs > 0";
    TVM_FFI_ICHECK(seq_idx_buf.has_value() && seq_bounds_buf.has_value())
        << "varlen scratch buffers must be provided";
    CHECK_INPUT(seq_idx_buf.value());
    CHECK_INPUT(seq_bounds_buf.value());
    seq_idx_i32_ptr = static_cast<int32_t*>(seq_idx_buf.value().data_ptr());
    seq_bounds_ptr = static_cast<int32_t*>(seq_bounds_buf.value().data_ptr());

    if (cu_seqlens.has_value()) {
      CHECK_INPUT(cu_seqlens.value());
      TVM_FFI_ICHECK(cu_seqlens.value().dtype() == dl_int32) << "cu_seqlens must be int32";
      status = flashinfer::sm90_ssd_combined::launch_varlen_preprocess_cu_seqlens(
          static_cast<const int32_t*>(cu_seqlens.value().data_ptr()), seq_len, num_seqs,
          seq_idx_i32_ptr, seq_bounds_ptr, stream);
      TVM_FFI_ICHECK_EQ(status, cudaSuccess)
          << "ssd_combined_fwd/preprocess_cu_seqlens failed: " << cudaGetErrorString(status);
    } else {
      CHECK_INPUT(seq_idx.value());
      const DLDataType si_dt = seq_idx.value().dtype();
      TVM_FFI_ICHECK(si_dt == dl_int32 || si_dt == dl_int64) << "seq_idx must be int32 or int64";
      status = flashinfer::sm90_ssd_combined::launch_varlen_preprocess_seq_idx(
          seq_idx.value().data_ptr(), si_dt == dl_int64, seq_len, num_seqs, seq_idx_i32_ptr,
          seq_bounds_ptr, stream);
      TVM_FFI_ICHECK_EQ(status, cudaSuccess)
          << "ssd_combined_fwd/preprocess_seq_idx failed: " << cudaGetErrorString(status);
    }
  }

  if (dA_sc_end.has_value()) {
    CHECK_INPUT(dA_sc_end.value());
    const int num_sc = static_cast<int>(states.shape()[1]);
    auto* dA_sc_end_ptr = static_cast<float*>(dA_sc_end.value().data_ptr());

    status = flashinfer::sm90_ssd_combined::launch_super_chunk_state(
        x_ptr, B_ptr, dt_ptr, dt_is_bf16, A_ptr, dt_bias_ptr, dt_bias_is_bf16, dt_softplus,
        static_cast<float>(dt_min), static_cast<float>(dt_max), batch, seq_len, nchunks, num_sc,
        nheads, ngroups, dDim, nDim, dt_proc_ptr, dA_cs_ptr, states_ptr, dA_sc_end_ptr, stream,
        seq_idx_i32_ptr);
    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
        << "ssd_combined_fwd/super_chunk_state failed: " << cudaGetErrorString(status);

    if (is_varlen) {
      status = flashinfer::sm90_ssd_combined::launch_pass_state_varlen(
          states_ptr, dA_sc_end_ptr, init_state_ptr, seq_idx_i32_ptr, seq_len, nchunks, num_sc,
          num_seqs, nheads, dDim, nDim, states_ptr, final_state_ptr, stream, /*dA_stride=*/1,
          state_dtype);
    } else {
      status = flashinfer::sm90_ssd_combined::launch_pass_state(
          states_ptr, dA_sc_end_ptr, init_state_ptr, batch, num_sc, nheads, dDim, nDim, states_ptr,
          final_state_ptr, stream, /*dA_stride=*/1, state_dtype);
    }
    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
        << "ssd_combined_fwd/pass_state_sc failed: " << cudaGetErrorString(status);

    status = flashinfer::sm90_ssd_combined::launch_bmm_cb(B_ptr, C_ptr, batch, seq_len, nchunks,
                                                          ngroups, nDim, CB_ptr, stream);
    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
        << "ssd_combined_fwd/bmm_cb failed: " << cudaGetErrorString(status);

    status = flashinfer::sm90_ssd_combined::launch_super_chunk_scan(
        x_ptr, B_ptr, C_ptr, CB_ptr, dt_proc_ptr, dA_cs_ptr, states_ptr, D_ptr, d_has_dDim, z_ptr,
        batch, seq_len, nchunks, num_sc, nheads, ngroups, dDim, nDim, out_ptr, stream,
        /*has_init_state=*/init_state_ptr != nullptr, seq_idx_i32_ptr, init_state_ptr,
        final_state_ptr, num_seqs, state_dtype);
    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
        << "ssd_combined_fwd/super_chunk_scan failed: " << cudaGetErrorString(status);

    if (is_varlen && final_state_ptr != nullptr) {
      status = flashinfer::sm90_ssd_combined::launch_varlen_boundary_final_state(
          x_ptr, B_ptr, dt_proc_ptr, dA_cs_ptr, nullptr, init_state_ptr, seq_bounds_ptr, seq_len,
          nchunks, num_seqs, nheads, ngroups, dDim, nDim, state_dtype, /*only_empty=*/true,
          final_state_ptr, stream);
      TVM_FFI_ICHECK_EQ(status, cudaSuccess)
          << "ssd_combined_fwd/varlen_empty_final_state failed: " << cudaGetErrorString(status);
    }
    return;
  }

  status = flashinfer::sm90_ssd_combined::launch_chunk_cumsum_state(
      x_ptr, B_ptr, dt_ptr, dt_is_bf16, A_ptr, dt_bias_ptr, dt_bias_is_bf16, dt_softplus,
      static_cast<float>(dt_min), static_cast<float>(dt_max), batch, seq_len, nchunks, nheads,
      ngroups, dDim, nDim, dt_proc_ptr, dA_cs_ptr, states_ptr, stream, seq_idx_i32_ptr);
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "ssd_combined_fwd/chunk_cumsum_state failed: " << cudaGetErrorString(status);

  if (is_varlen) {
    status = flashinfer::sm90_ssd_combined::launch_pass_state_varlen(
        states_ptr, dA_cs_ptr, init_state_ptr, seq_idx_i32_ptr, seq_len, nchunks, nchunks, num_seqs,
        nheads, dDim, nDim, states_ptr, final_state_ptr, stream,
        flashinfer::sm90_ssd_combined::kChunkSize, state_dtype);
  } else {
    status = flashinfer::sm90_ssd_combined::launch_pass_state(
        states_ptr, dA_cs_ptr, init_state_ptr, batch, nchunks, nheads, dDim, nDim, states_ptr,
        final_state_ptr, stream, flashinfer::sm90_ssd_combined::kChunkSize, state_dtype);
  }
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "ssd_combined_fwd/pass_state failed: " << cudaGetErrorString(status);

  status = flashinfer::sm90_ssd_combined::launch_bmm_cb(B_ptr, C_ptr, batch, seq_len, nchunks,
                                                        ngroups, nDim, CB_ptr, stream);
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "ssd_combined_fwd/bmm_cb failed: " << cudaGetErrorString(status);

  status = flashinfer::sm90_ssd_combined::launch_chunk_scan(
      x_ptr, C_ptr, CB_ptr, dt_proc_ptr, dA_cs_ptr, states_ptr, D_ptr, d_has_dDim, z_ptr, batch,
      seq_len, nchunks, nheads, ngroups, dDim, nDim, out_ptr, stream, seq_idx_i32_ptr,
      init_state_ptr, num_seqs, state_dtype);
  TVM_FFI_ICHECK_EQ(status, cudaSuccess)
      << "ssd_combined_fwd/chunk_scan failed: " << cudaGetErrorString(status);

  if (is_varlen && final_state_ptr != nullptr) {
    status = flashinfer::sm90_ssd_combined::launch_varlen_boundary_final_state(
        x_ptr, B_ptr, dt_proc_ptr, dA_cs_ptr, states_ptr, init_state_ptr, seq_bounds_ptr, seq_len,
        nchunks, num_seqs, nheads, ngroups, dDim, nDim, state_dtype, /*only_empty=*/false,
        final_state_ptr, stream);
    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
        << "ssd_combined_fwd/varlen_boundary_final_state failed: " << cudaGetErrorString(status);
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(chunk_cumsum, chunk_cumsum);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(chunk_state, chunk_state);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(super_chunk_state, super_chunk_state);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pass_state, pass_state);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(bmm_cb, bmm_cb);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(chunk_scan, chunk_scan);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(super_chunk_scan, super_chunk_scan);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ssd_combined_fwd, ssd_combined_fwd);
