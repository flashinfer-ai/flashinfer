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
#include <tvm/ffi/extra/c_env_api.h>

#include <flashinfer/activation.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;

namespace {
__device__ __forceinline__ float scaled_tanh(float x, float scale) {
  // Fast math flushes subnormal quotients to zero. In this limit the
  // scaled tanh rounds to x, even for nonzero inputs.
  // For very large scales the fast reciprocal itself can underflow,
  // even when x / scale is near one.
  const float ratio = scale >= 0x1p126f ? __fdiv_rn(x, scale) : x / scale;
  return ratio == 0.f ? x : scale * math::tanh(ratio);
}

template <typename T, int V>
__global__ void SituAndMul(T* out, const T* input, int64_t width, int64_t count, float beta,
                           float linear_beta) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * V;
  if (i < count) {
    const int64_t off = i + (i / width) * width;
    vec_t<float, V> gate, up, result;
    gate.cast_load(input + off);
    up.cast_load(input + off + width);
#pragma unroll
    for (int j = 0; j < V; ++j) {
      const float x = gate[j];
      const float y = linear_beta > 0 ? scaled_tanh(up[j], linear_beta) : up[j];
      result[j] = scaled_tanh(x, beta) / (1.f + __expf(-x)) * y;
    }
    result.cast_store(out + i);
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
}  // namespace

void situ_and_mul(TensorView out, TensorView input, double beta, double linear_beta,
                  bool enable_pdl) {
  CHECK_INPUT(input);
  CHECK_INPUT(out);
  CHECK_DEVICE(input, out);
  CHECK_SAME_DTYPE(input, out);
  TVM_FFI_ICHECK(input.ndim() > 0 && input.size(input.ndim() - 1) % 2 == 0);
  TVM_FFI_ICHECK_EQ(input.numel(), 2 * out.numel());
  if (!out.numel()) return;
  const uintptr_t src = reinterpret_cast<uintptr_t>(input.data_ptr());
  const uintptr_t dst = reinterpret_cast<uintptr_t>(out.data_ptr());
  TVM_FFI_ICHECK(dst >= src + input.numel() * sizeof(half) ||
                 src >= dst + out.numel() * sizeof(half))
      << "SiTU output must not overlap input";
  ffi::CUDADeviceGuard guard(input.device().device_id);
  const int64_t width = input.size(input.ndim() - 1) / 2;
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, [&] {
    cudaLaunchConfig_t config{};
    config.stream = get_stream(input.device());
    config.blockDim = 128;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = enable_pdl;
    config.attrs = &attr;
    config.numAttrs = 1;
    // A contiguous slice can start at a non-vector-aligned storage offset.
    const bool aligned = width % 8 == 0 && src % 16 == 0 && dst % 16 == 0;
    const int elements = config.blockDim.x * (aligned ? 8 : 1);
    config.gridDim = (out.numel() + elements - 1) / elements;
    auto kernel = aligned ? SituAndMul<c_type, 8> : SituAndMul<c_type, 1>;
    auto status = cudaLaunchKernelEx(&config, kernel, static_cast<c_type*>(out.data_ptr()),
                                     static_cast<const c_type*>(input.data_ptr()), width,
                                     int64_t(out.numel()), float(beta), float(linear_beta));
    TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
    return true;
  });
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(situ_and_mul, situ_and_mul);
