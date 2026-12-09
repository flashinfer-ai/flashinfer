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

#include <cuda_runtime.h>

#include "cake_ffi_checks.h"

#include <cstdint>

#ifndef CAKE_KERNEL_SYMBOL
#error "cake_concat_mla_k binding: the loader must pass -DCAKE_KERNEL_SYMBOL=<kernel symbol of the program>"
#endif

#define CAKE_BINDING_NAMESPACE_(symbol) cake_binding_kernel_##symbol
#define CAKE_BINDING_NAMESPACE_EXPAND(symbol) CAKE_BINDING_NAMESPACE_(symbol)
#define CAKE_BINDING_NAMESPACE CAKE_BINDING_NAMESPACE_EXPAND(CAKE_KERNEL_SYMBOL)

#define CAKE_KERNEL_(symbol) kernel_##symbol
#define CAKE_KERNEL_EXPAND(symbol) CAKE_KERNEL_(symbol)
#define CAKE_KERNEL CAKE_KERNEL_EXPAND(CAKE_KERNEL_SYMBOL)

#define CAKE_STRINGIFY_(x) #x
#define CAKE_STRINGIFY(x) CAKE_STRINGIFY_(x)
#define CAKE_KERNEL_STRING CAKE_STRINGIFY(CAKE_KERNEL)

extern "C" __global__ void CAKE_KERNEL(uint8_t* __restrict__ k, uint8_t* __restrict__ k_nope, uint8_t* __restrict__ k_rope, int element_bytes, long long k_stride_0_bytes, long long k_stride_1_bytes, long long k_nope_stride_0_bytes, long long k_nope_stride_1_bytes, long long k_rope_stride_0_bytes, int tokens);

namespace CAKE_BINDING_NAMESPACE {

using tvm::ffi::TensorView;

void CheckCuda(cudaError_t status, const char* what) {
  TVM_FFI_CHECK(status == cudaSuccess, RuntimeError)
      << CAKE_KERNEL_STRING << ": " << what << " failed: " << cudaGetErrorString(status);
}

void* DataPtr(const TensorView& t) { return static_cast<char*>(t.data_ptr()) + t.byte_offset(); }

int64_t NonZero(int64_t divisor) {
  TVM_FFI_CHECK(divisor != 0, ValueError) << CAKE_KERNEL_STRING << ": a descriptor formula divides by zero";
  return divisor;
}

int64_t CMod(int64_t a, int64_t b) { return a % NonZero(b); }

void Run(TensorView a_k, TensorView a_k_nope, TensorView a_k_rope, int64_t a_element_bytes, int64_t a_k_stride_0_bytes, int64_t a_k_stride_1_bytes, int64_t a_k_nope_stride_0_bytes, int64_t a_k_nope_stride_1_bytes, int64_t a_k_rope_stride_0_bytes, int64_t a_tokens, int64_t grid_x, int64_t grid_y, int64_t grid_z) {
  DLDevice dev = a_k.device();
  tvm::ffi::CUDADeviceGuard device_guard(dev.device_id);
  check_cuda_tensor(a_k, "k");
  check_dtype(a_k, DLDataType{kDLUInt, 8, 1}, "k");
  check_cuda_tensor(a_k_nope, "k_nope");
  check_dtype(a_k_nope, DLDataType{kDLUInt, 8, 1}, "k_nope");
  check_cuda_tensor(a_k_rope, "k_rope");
  check_dtype(a_k_rope, DLDataType{kDLUInt, 8, 1}, "k_rope");
  TVM_FFI_CHECK(a_element_bytes >= -2147483648LL && a_element_bytes <= 2147483647LL, ValueError)
      << CAKE_KERNEL_STRING << ": 'element_bytes' = " << a_element_bytes
      << " is outside the i32 range [-2147483648, 2147483647]";
  TVM_FFI_CHECK(a_tokens >= -2147483648LL && a_tokens <= 2147483647LL, ValueError)
      << CAKE_KERNEL_STRING << ": 'tokens' = " << a_tokens
      << " is outside the i32 range [-2147483648, 2147483647]";
  check_same_device(a_k_nope, a_k, "k_nope", "k");
  check_same_device(a_k_rope, a_k, "k_rope", "k");
  TVM_FFI_CHECK((CMod(a_k_stride_0_bytes, 16) == 0), ValueError)
      << CAKE_KERNEL_STRING << ": requires (CMod(k_stride_0_bytes, 16) == 0)";
  TVM_FFI_CHECK((CMod(a_k_stride_1_bytes, 16) == 0), ValueError)
      << CAKE_KERNEL_STRING << ": requires (CMod(k_stride_1_bytes, 16) == 0)";
  TVM_FFI_CHECK((CMod(a_k_nope_stride_0_bytes, 16) == 0), ValueError)
      << CAKE_KERNEL_STRING << ": requires (CMod(k_nope_stride_0_bytes, 16) == 0)";
  TVM_FFI_CHECK((CMod(a_k_nope_stride_1_bytes, 16) == 0), ValueError)
      << CAKE_KERNEL_STRING << ": requires (CMod(k_nope_stride_1_bytes, 16) == 0)";
  TVM_FFI_CHECK((CMod(a_k_rope_stride_0_bytes, 16) == 0), ValueError)
      << CAKE_KERNEL_STRING << ": requires (CMod(k_rope_stride_0_bytes, 16) == 0)";
  TVM_FFI_CHECK(grid_x > 0 && grid_y > 0 && grid_z > 0, ValueError)
      << CAKE_KERNEL_STRING << ": the grid (" << grid_x << ", " << grid_y << ", " << grid_z << ") must be positive";
  TVM_FFI_CHECK(grid_x <= 2147483647 && grid_y <= 65535 && grid_z <= 65535, ValueError)
      << CAKE_KERNEL_STRING << ": the grid (" << grid_x << ", " << grid_y << ", " << grid_z << ") exceeds CUDA's limits";
  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(dev.device_type, dev.device_id));
  void* v_k = DataPtr(a_k);
  void* v_k_nope = DataPtr(a_k_nope);
  void* v_k_rope = DataPtr(a_k_rope);
  int32_t v_element_bytes = static_cast<int32_t>(a_element_bytes);
  int64_t v_k_stride_0_bytes = static_cast<int64_t>(a_k_stride_0_bytes);
  int64_t v_k_stride_1_bytes = static_cast<int64_t>(a_k_stride_1_bytes);
  int64_t v_k_nope_stride_0_bytes = static_cast<int64_t>(a_k_nope_stride_0_bytes);
  int64_t v_k_nope_stride_1_bytes = static_cast<int64_t>(a_k_nope_stride_1_bytes);
  int64_t v_k_rope_stride_0_bytes = static_cast<int64_t>(a_k_rope_stride_0_bytes);
  int32_t v_tokens = static_cast<int32_t>(a_tokens);
  void* kernel_args[] = {&v_k, &v_k_nope, &v_k_rope, &v_element_bytes, &v_k_stride_0_bytes, &v_k_stride_1_bytes, &v_k_nope_stride_0_bytes, &v_k_nope_stride_1_bytes, &v_k_rope_stride_0_bytes, &v_tokens};
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y), static_cast<unsigned>(grid_z));
  config.blockDim = dim3(512, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  CheckCuda(cudaLaunchKernelExC(&config, reinterpret_cast<const void*>(CAKE_KERNEL), kernel_args),
            "cudaLaunchKernelExC");
}

}  // namespace CAKE_BINDING_NAMESPACE

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, CAKE_BINDING_NAMESPACE::Run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(build_cuda_version, cake_ffi_build_cuda_version);
