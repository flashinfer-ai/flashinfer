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
#include <limits.h>
#include <stdint.h>

#include <cmath>
#include <flashinfer/attention/qsa_sparse_paged_sm90_nvfp4.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;
using namespace flashinfer::qsa_sparse_paged_sm90;

namespace {

inline bool is_aligned_16(const TensorView& t) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0;
}

}  // namespace

// Returns true if the SM90 NVFP4 G=8 prefill fast path executed the call, or
// false to fall back to the general SparsePagedAttentionKernel<kNVFP4>.
// All metadata guards run before any allocation or modification of `out`.
bool QsaSparsePagedSm90Nvfp4TryRun(TensorView q, TensorView k_data, TensorView v_data,
                                   TensorView k_sf, TensorView v_sf, TensorView indices,
                                   TensorView block_table, TensorView token_to_req, TensorView gate,
                                   TensorView out, double k_scale, double v_scale) {
  if (q.ndim() != 3 || k_data.ndim() != 4 || v_data.ndim() != 4 || k_sf.ndim() != 4 ||
      v_sf.ndim() != 4 || indices.ndim() != 2 || block_table.ndim() != 2 ||
      token_to_req.ndim() != 1) {
    return false;
  }
  if (!std::isfinite(k_scale) || !std::isfinite(v_scale) || k_scale <= 0.0 || v_scale <= 0.0) {
    return false;
  }
  // Apply the softmax scale factor (log2(e) / sqrt(256)) in FP64 before narrowing
  // to FP32 so large finite k_scale matches the generic path, and decline scales
  // that overflow or underflow outside finite positive FP32.
  constexpr double kLog2eOverSqrtHeadDim = 1.44269504088896340736 / 16.0;
  const float score_scale = static_cast<float>(k_scale * kLog2eOverSqrtHeadDim);
  const float output_scale = static_cast<float>(v_scale);
  if (!std::isfinite(score_scale) || !std::isfinite(output_scale) || score_scale <= 0.0f ||
      output_scale <= 0.0f) {
    return false;
  }

  // Bound transient scratch to at most 1 KiB per active token-head (<= 160 MiB
  // before 12-bit compaction and single-head L2 staging).
  constexpr int64_t kCap = 160 * 1024;
  const int64_t n = q.size(0);
  const int64_t nh = k_data.size(2);
  const int64_t p = k_data.size(1);
  const int64_t nb = k_data.size(0);
  const int64_t num_requests = block_table.size(0);
  const int64_t table_width = block_table.size(1);
  if (p <= 0 || p > kCap || nb <= 0 || nb > INT_MAX || num_requests <= 0 ||
      num_requests > INT_MAX || table_width <= 0 || table_width > INT_MAX ||
      table_width * p > INT_MAX || indices.size(1) <= 1 || indices.size(1) >= (1LL << 30)) {
    return false;
  }

  const int64_t table_numel = num_requests * table_width;
  const bool logical = table_numel > 0 && table_numel < nb;
  const int64_t slots = logical ? table_numel : nb;
  if (n < 128 || n >= (1LL << 30) || nh <= 0 || nh >= 65536 || q.size(1) != 8 * nh ||
      q.size(2) != 256 || k_data.size(3) != 128 || slots > kCap || (slots * p + 3) * nh > kCap ||
      n * (indices.size(1) - 1) < 4 * slots * p) {
    return false;
  }

  if (!q.IsContiguous() || !gate.IsContiguous() || !out.IsContiguous() || !indices.IsContiguous() ||
      !block_table.IsContiguous() || !token_to_req.IsContiguous()) {
    return false;
  }
  if (out.data_ptr() == q.data_ptr() || out.data_ptr() == gate.data_ptr()) {
    return false;
  }
  if (!is_aligned_16(q) || !is_aligned_16(gate) || !is_aligned_16(out) || !is_aligned_16(k_data) ||
      !is_aligned_16(v_data) || !is_aligned_16(k_sf) || !is_aligned_16(v_sf)) {
    return false;
  }
  if (k_data.strides()[3] != 1 || k_sf.strides()[3] != 1) {
    return false;
  }
  for (int d = 0; d < 3; ++d) {
    if (k_data.strides()[d] < 0 || k_sf.strides()[d] < 0 ||
        ((k_data.strides()[d] | k_sf.strides()[d]) & 15)) {
      return false;
    }
  }

  const int device_id = q.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  int sms = 132;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id);
  if (sms <= 0) sms = 132;

  Args args{
      q.data_ptr(),
      gate.data_ptr(),
      out.data_ptr(),
      nullptr,
      static_cast<const unsigned char*>(k_data.data_ptr()),
      static_cast<const unsigned char*>(v_data.data_ptr()),
      static_cast<const unsigned char*>(k_sf.data_ptr()),
      static_cast<const unsigned char*>(v_sf.data_ptr()),
      {static_cast<long long>(k_data.strides()[0]), static_cast<long long>(k_data.strides()[1]),
       static_cast<long long>(k_data.strides()[2])},
      {static_cast<long long>(k_sf.strides()[0]), static_cast<long long>(k_sf.strides()[1]),
       static_cast<long long>(k_sf.strides()[2])},
      static_cast<const int*>(indices.data_ptr()),
      static_cast<const int*>(block_table.data_ptr()),
      static_cast<const int*>(token_to_req.data_ptr()),
      static_cast<int>(n),
      static_cast<int>(nh),
      static_cast<int>(slots),
      static_cast<int>(p),
      static_cast<int>(indices.size(1) - 1),
      static_cast<int>(num_requests),
      static_cast<int>(table_width),
      score_scale,
      output_scale,
      0,
      0,
      logical ? static_cast<int>(nb) : 0,
      static_cast<int>(nh),
      sms,
  };

  Packing packing = packing_for(args);
  // Stage one KV head at a time when the compact KV workspace would exceed
  // Hopper's L2 capacity and one head still saturates four full CTA waves.
  if (packing == Packing::KV && nh <= 8 && n >= 4LL * sms * 8 &&
      workspace_vectors(args, packing) > 48LL * 1024 * 1024 / 16) {
    args.active = 1;
  }
  const int64_t elements =
      8LL * workspace_vectors(args, packing) + (logical ? 2LL * args.blocks : 0LL);
  ffi::Tensor workspace = alloc_tensor({elements}, dl_bfloat16, q.device());
  args.workspace = workspace.data_ptr();

  const cudaError_t status = launch_qsa(args, get_stream(q.device()), device_id);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "QSA SM90 NVFP4 prefill kernel failed: " << cudaGetErrorString(status);
  return true;
}
