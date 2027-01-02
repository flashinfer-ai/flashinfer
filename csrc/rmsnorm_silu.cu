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

// clang-format off
// Include order matters: headers → config (defines Ktraits) → kernel (uses Ktraits)
#include <algorithm>
#include <limits>
#include <flashinfer/norm/ln_silu_headers.cuh>
#include "rmsnorm_silu_config.inc"
#include <flashinfer/norm/ln_fwd_silu_kernel.cuh>
// clang-format on

#include "tvm_ffi_utils.h"

void rmsnorm_silu(TensorView output, TensorView input, TensorView weight, double eps,
                  TensorView workspace, TensorView scale_row_out, int64_t sm_count) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(input);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(output);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(weight);
  CHECK_DEVICE(input, weight);
  CHECK_DEVICE(input, output);
  CHECK_DIM(2, input);
  CHECK_DIM(2, output);
  CHECK_DIM(1, weight);

  const int64_t rows = input.size(0);
  const int64_t cols = input.size(1);
  TVM_FFI_ICHECK_LE(rows, std::numeric_limits<int>::max()) << "rows exceeds INT_MAX";
  TVM_FFI_ICHECK_LE(cols, std::numeric_limits<int>::max()) << "cols exceeds INT_MAX";
  TVM_FFI_ICHECK_EQ(cols, HIDDEN_SIZE) << "Input cols must match compiled HIDDEN_SIZE";
  TVM_FFI_ICHECK_EQ(output.size(0), rows) << "Output rows must match input rows";
  TVM_FFI_ICHECK_EQ(weight.size(0), cols) << "Weight size must match input cols";
  TVM_FFI_ICHECK_GT(sm_count, 0) << "sm_count must be positive";
  const int64_t out_cols = isFP4Out ? (cols / 2) : cols;
  if constexpr (isFP4Out) {
    TVM_FFI_ICHECK_EQ(output.size(1), out_cols) << "NVFP4 output cols must equal input cols / 2";
  } else {
    TVM_FFI_ICHECK_EQ(output.size(1), out_cols) << "Output cols must match input cols";
  }

  if (rows == 0) {
    return;
  }

  constexpr int kEltsPerLdg = Ktraits::ELTS_PER_LDG;
  constexpr int kInVecBytes = Ktraits::BYTES_PER_LDG;
  constexpr int kOutVecBytes = (isFP4Out || isFP8Out) ? kEltsPerLdg : kInVecBytes;
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % kInVecBytes == 0)
      << "input pointer must be aligned to " << kInVecBytes << " bytes";
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(weight.data_ptr()) % kInVecBytes == 0)
      << "weight pointer must be aligned to " << kInVecBytes << " bytes";
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(output.data_ptr()) % kOutVecBytes == 0)
      << "output pointer must be aligned to " << kOutVecBytes << " bytes";
  TVM_FFI_ICHECK(rows == 1 || (input.stride(0) >= cols && input.stride(0) % kEltsPerLdg == 0))
      << "input row stride must be at least cols and divisible by " << kEltsPerLdg;
  TVM_FFI_ICHECK(rows == 1 ||
                 (output.stride(0) >= out_cols && output.stride(0) % kEltsPerLdg == 0))
      << "output row stride must be at least out_cols and divisible by " << kEltsPerLdg;

  ffi::CUDADeviceGuard device_guard(input.device().device_id);
  const cudaStream_t stream = get_stream(input.device());

  // Grid dimensions (same logic as Sm100RmsNormSiluEngine::execute)
  const int64_t ctas_per_col_max = (rows + WARPS_M - 1) / WARPS_M;
  int64_t ctas_per_col;
  if (KERNEL_CFG == 2) {
    ctas_per_col = ctas_per_col_max;
  } else {
    ctas_per_col = std::min(static_cast<int64_t>(sm_count) * DESIRED_OCCUPANCY / CTAS_PER_ROW,
                            ctas_per_col_max);
  }
  ctas_per_col = std::max<int64_t>(ctas_per_col, 1);
  TVM_FFI_ICHECK_LE(ctas_per_col, std::numeric_limits<int>::max() / CTAS_PER_ROW)
      << "grid size exceeds INT_MAX";

  dim3 grid(static_cast<unsigned int>(CTAS_PER_ROW * ctas_per_col));
  dim3 block(WARPS_M * WARPS_N * 32);

  // Pack kernel params
  PersistentLnFwdParams params{};
  params.rows = static_cast<int>(rows);
  params.cols = static_cast<int>(cols);
  params.ctas_per_col = static_cast<int>(ctas_per_col);
  params.isRMSNorm = true;
  params.noScale = false;
  params.noBias = true;
  params.isBatchFirst = true;
  params.batchSize = 1;
  params.seqLen = static_cast<int>(rows);
  params.epsilon = static_cast<float>(eps);
  params.x = input.data_ptr();
  params.z = output.data_ptr();
  params.gamma = weight.data_ptr();
  params.x_row_stride_vecs = (rows > 1) ? (input.stride(0) / kEltsPerLdg) : Ktraits::VEC_COLS;
  params.z_row_stride_vecs =
      (rows > 1) ? (isFP4Out ? (output.stride(0) / kEltsPerLdg) * 2
                             : (output.stride(0) / kEltsPerLdg))
                 : Ktraits::VEC_COLS;
  // Forward inference kernel does not expose rs; leave nullptr to skip dead writes.
  params.rs = nullptr;

  // FP8 output uses unit scale by default; kernel defaults scale = 1.0f when nullptr,
  // avoiding a per-call pageable H2D cudaMemcpyAsync (and remaining CUDA-graph safe).
  if (isFP8Out) {
    params.fp8_out = true;
    params.scale = nullptr;
  }

  // scale_row: passed as separate output tensor (NVFP4 only)
  if (isFP4Out) {
    CHECK_INPUT(scale_row_out);
    CHECK_DEVICE(input, scale_row_out);
    TVM_FFI_ICHECK(scale_row_out.ndim() == 2 && scale_row_out.size(0) == rows &&
                   scale_row_out.size(1) == cols / 16)
        << "scale_row_out shape mismatch for NVFP4";
    constexpr int kSFVecBytes = 2 * kEltsPerLdg;
    TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(scale_row_out.data_ptr()) % kSFVecBytes == 0)
        << "scale_row_out pointer must be aligned to " << kSFVecBytes << " bytes";
    params.scale_row = scale_row_out.data_ptr();
  }

  // [aligned] cooperative workspace + barriers (multi-CTA only)
  if (CTAS_PER_ROW > 1) {
    CHECK_INPUT(workspace);
    CHECK_DEVICE(input, workspace);
    int64_t off = 0;
    const int64_t coop_ws_size =
        ctas_per_col * WARPS_M * CTAS_PER_ROW * static_cast<int64_t>(sizeof(float)) * 2 * 2;
    off += coop_ws_size;
    off = ((off + 127) / 128) * 128;
    const int64_t barrier_bytes = 2 * ctas_per_col * static_cast<int64_t>(sizeof(int32_t));
    TVM_FFI_ICHECK_GE(static_cast<int64_t>(workspace.size(0)), off + barrier_bytes)
        << "workspace buffer too small for multi-CTA rmsnorm_silu";

    char* ws_ptr = static_cast<char*>(workspace.data_ptr());
    params.workspace = ws_ptr;
    params.barrier = reinterpret_cast<int*>(ws_ptr + off);
    cudaMemsetAsync(params.barrier, 0, barrier_bytes, stream);
  }

  // Skip host division computation when isAdaLN is false.
  reduced_divisor divisor(Ktraits::isAdaLN ? static_cast<int32_t>(rows) : 1);

  const bool is_contiguous = (params.x_row_stride_vecs == Ktraits::VEC_COLS) &&
                             (params.z_row_stride_vecs == Ktraits::VEC_COLS);
  if (is_contiguous) {
    ln_fwd_kernel<true><<<grid, block, 0, stream>>>(params, divisor);
  } else {
    ln_fwd_kernel<false><<<grid, block, 0, stream>>>(params, divisor);
  }
  const cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "rmsnorm_silu kernel launch failed: " << cudaGetErrorString(err);
}
