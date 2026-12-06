/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "flashinfer/gemm/fp4_gemm_gelu_quantize_sm120.h"
#include "tvm_ffi_utils.h"

namespace {

void fp4_gemm_gelu_quantize(TensorView a, TensorView b, TensorView a_descale, TensorView b_descale,
                            TensorView alpha, TensorView bias, TensorView output_global_scale,
                            TensorView out, TensorView out_scale) {
  const auto device = a.device();
  ffi::CUDADeviceGuard guard(device.device_id);
  const auto stream = get_stream(device);
  const int m = a.size(0);
  const int n = b.size(0);
  const int k = a.size(1) * 2;

  const auto status = flashinfer::gemm::fp4_gemm_gelu_quantize_sm120(
      a.data_ptr(), b.data_ptr(), a_descale.data_ptr(), b_descale.data_ptr(),
      static_cast<const float*>(alpha.data_ptr()), bias.data_ptr(),
      static_cast<const float*>(output_global_scale.data_ptr()), out.data_ptr(),
      out_scale.data_ptr(), m, n, k, device.device_id, stream);
  TVM_FFI_ICHECK(status == cutlass::Status::kSuccess) << cutlassGetStatusString(status);

  // A CUTLASS scale-store vector can include padded rows. Clear only those
  // rows after the GEMM so the physical scale tensor matches nvfp4_quantize.
  if (m % 128 != 0) {
    const auto error =
        flashinfer::gemm::clear_fp4_gelu_scale_padding(out_scale.data_ptr(), m, n, stream);
    TVM_FFI_ICHECK_EQ(error, cudaSuccess) << cudaGetErrorString(error);
  }
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_gemm_gelu_quantize, fp4_gemm_gelu_quantize);
