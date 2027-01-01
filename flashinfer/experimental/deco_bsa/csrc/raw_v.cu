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
#include <cuda_fp8.h>

#include "tvm_ffi_utils.h"

namespace flashinfer::deco_bsa {
namespace {

using bf16 = __nv_bfloat16;

void check_cuda(cudaError_t err) {
  TVM_FFI_ICHECK(err == cudaSuccess) << "sparse DeCo: " << cudaGetErrorString(err);
}

// Each input row consists of 16 aligned vectors. The two passes use a
// single power-of-two scale over the entire uncentered V tensor.
struct alignas(16) Vector {
  bf16 x[8];
};

template <bool Scan>
__global__ void raw_v_kernel(const Vector* v, uint2* codes, float* scale) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const Vector data = v[i];
  if constexpr (Scan) {
    unsigned peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) peak = max(peak, __bfloat16_as_ushort(data.x[j]) & 0x7fffu);
    peak = __reduce_max_sync(0xffffffff, peak);
    if (threadIdx.x % 32 == 0) {
      float ratio = fmaxf(0x1p-100f, __uint_as_float(peak << 16) / 448.f);
      unsigned bits = (__float_as_uint(ratio) + 0x7fffffu) & 0xff800000u;
      atomicMax(reinterpret_cast<unsigned*>(scale), bits);
    }
  } else {
    float inv = 1.f / (*scale);
    unsigned words[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      auto* x = data.x + j * 4;
      float4 y =
          make_float4(float(x[0]) * inv, float(x[1]) * inv, float(x[2]) * inv, float(x[3]) * inv);
      words[j] = __nv_fp8x4_e4m3(y).__x;
    }
    codes[i] = make_uint2(words[0], words[1]);
  }
}

void encode_raw_v(TensorView v, TensorView codes, TensorView scale) {
  CHECK_INPUT_AND_TYPE(v, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(codes, dl_uint8);
  CHECK_INPUT_AND_TYPE(scale, dl_float32);
  CHECK_DEVICE(v, codes);
  CHECK_DEVICE(v, scale);
  TVM_FFI_ICHECK(v.numel() > 0 && v.numel() % 2048 == 0 && v.numel() / 2048 <= INT_MAX);
  TVM_FFI_ICHECK_EQ(codes.numel(), v.numel());
  TVM_FFI_ICHECK_EQ(scale.numel(), 1);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(v.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(codes.data_ptr()) % 8, 0);
  ffi::CUDADeviceGuard guard(v.device().device_id);
  auto stream = get_stream(v.device());
  auto src = static_cast<const Vector*>(v.data_ptr());
  auto dst = static_cast<uint2*>(codes.data_ptr());
  auto s = static_cast<float*>(scale.data_ptr());
  check_cuda(cudaMemsetAsync(s, 0, sizeof(float), stream));
  int grid = v.numel() / 2048;
  raw_v_kernel<true><<<grid, 256, 0, stream>>>(src, dst, s);
  check_cuda(cudaGetLastError());
  raw_v_kernel<false><<<grid, 256, 0, stream>>>(src, dst, s);
  check_cuda(cudaGetLastError());
}

}  // namespace
}  // namespace flashinfer::deco_bsa

TVM_FFI_DLL_EXPORT_TYPED_FUNC(encode_raw_v, flashinfer::deco_bsa::encode_raw_v);
