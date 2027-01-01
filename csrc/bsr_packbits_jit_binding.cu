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
#include <flashinfer/bsr_packbits.cuh>

#include "tvm_ffi_utils.h"

void bsr_packbits(TensorView mask, TensorView ptr, TensorView out, TensorView offsets) {
  CHECK_INPUT(mask);
  CHECK_INPUT(ptr);
  CHECK_INPUT(out);
  CHECK_INPUT(offsets);
  CHECK_DEVICE(mask, ptr);
  CHECK_DEVICE(mask, out);
  CHECK_DEVICE(mask, offsets);
  CHECK_INPUT_TYPE(mask, dl_bool);
  CHECK_INPUT_TYPE(ptr, dl_int32);
  CHECK_INPUT_TYPE(out, dl_uint8);
  CHECK_INPUT_TYPE(offsets, dl_int32);
  CHECK_DIM(3, mask);
  CHECK_DIM(1, ptr);
  TVM_FFI_ICHECK_GT(ptr.numel(), 1);
  TVM_FFI_ICHECK_EQ(offsets.numel(), ptr.numel());
  TVM_FFI_ICHECK_GT(mask.size(1), 0);
  TVM_FFI_ICHECK_GT(mask.size(2), 0);
  TVM_FFI_ICHECK_EQ(mask.size(2) % 8, 0);
  TVM_FFI_ICHECK_LE(mask.numel(), INT32_MAX - 32);
  TVM_FFI_ICHECK_EQ(out.numel(), mask.numel() / 8);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(mask.data_ptr()) % alignof(uint2), 0);
  TVM_FFI_ICHECK_LE(mask.size(1), 65535 * 8);
  const dim3 grid(ptr.numel() - 1, (mask.size(1) + 7) / 8);
  auto launch = [&](auto width) {
    flashinfer::quantization::BsrPackBits<decltype(width)::value>
        <<<grid, 256, 0, get_stream(mask.device())>>>(
            static_cast<const uint8_t*>(mask.data_ptr()),
            static_cast<const int32_t*>(ptr.data_ptr()), static_cast<uint8_t*>(out.data_ptr()),
            static_cast<int32_t*>(offsets.data_ptr()), mask.size(1), mask.size(2), mask.size(0));
  };
  if (mask.size(2) == 16) {
    launch(std::integral_constant<int, 2>{});
  } else if (mask.size(2) == 64) {
    launch(std::integral_constant<int, 8>{});
  } else {
    launch(std::integral_constant<int, 0>{});
  }
  const auto status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(bsr_packbits, bsr_packbits);
