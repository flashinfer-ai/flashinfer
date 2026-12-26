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
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <flashinfer/gemm/fp8_decode_sm120.cuh>
#include <limits>
#include <type_traits>

#include "tvm_ffi_utils.h"

void CutlassGemmGroupwiseScaledSM120(TensorView float_workspace_buffer, TensorView A, TensorView B,
                                     TensorView SFA, TensorView SFB, TensorView C,
                                     int64_t scale_granularity_m, int64_t scale_granularity_n,
                                     int64_t scale_granularity_k, std::string scale_major_mode);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gemm_fp8_nt_groupwise, CutlassGemmGroupwiseScaledSM120);

void Fp8DecodeSM120(TensorView x, TensorView weight, TensorView scale_x, TensorView scale_w,
                    TensorView out) {
  CHECK_INPUT_AND_TYPE(x, dl_float8_e4m3fn);
  CHECK_INPUT_AND_TYPE(weight, dl_float8_e4m3fn);
  CHECK_INPUT_AND_TYPE(scale_x, dl_float32);
  CHECK_INPUT_AND_TYPE(scale_w, dl_float32);
  CHECK_INPUT(out);
  CHECK_DEVICE(x, weight);
  CHECK_DEVICE(x, scale_x);
  CHECK_DEVICE(x, scale_w);
  CHECK_DEVICE(x, out);
  CHECK_DIM(3, x);
  CHECK_DIM(3, weight);
  CHECK_DIM(3, out);
  TVM_FFI_ICHECK(x.size(0) == 1 && weight.size(0) == 1 && out.size(0) == 1);
  const int64_t m = x.size(1), n = weight.size(1), k = x.size(2);
  TVM_FFI_ICHECK(m > 0 && m <= 8);
  TVM_FFI_ICHECK(n > 0 && n % 8 == 0 && n <= std::numeric_limits<int>::max());
  TVM_FFI_ICHECK(k > 0 && k % 16 == 0 && k <= std::numeric_limits<int>::max());
  TVM_FFI_ICHECK(weight.size(2) == k && out.size(1) == m && out.size(2) == n);
  TVM_FFI_ICHECK(scale_x.numel() == 1 && scale_w.numel() == 1);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(x.data_ptr()) % 4, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);

  ffi::CUDADeviceGuard device_guard(x.device().device_id);
  auto stream = get_stream(x.device());
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(out.dtype(), DTypeOut, [&] {
    auto launch = [&](auto tail) {
      flashinfer::gemm::Sm120Fp8Decode<DTypeOut, decltype(tail)::value>
          <<<(n + 15) / 16, 32, 0, stream>>>(static_cast<const uint8_t*>(x.data_ptr()),
                                             static_cast<const uint8_t*>(weight.data_ptr()),
                                             static_cast<const float*>(scale_x.data_ptr()),
                                             static_cast<const float*>(scale_w.data_ptr()),
                                             static_cast<DTypeOut*>(out.data_ptr()), m, n, k);
    };
    if (n % 16 == 0 && k % 128 == 0) {
      launch(std::false_type{});
    } else {
      launch(std::true_type{});
    }
    const auto status = cudaGetLastError();
    TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
    return true;
  });
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp8_decode, Fp8DecodeSM120);
