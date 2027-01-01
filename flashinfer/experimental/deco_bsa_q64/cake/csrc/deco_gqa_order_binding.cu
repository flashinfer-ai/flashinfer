// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <limits>

#include "cake_ffi_checks.h"

__global__ void deco_gqa_group_order(int* order, unsigned units, unsigned q_tiles, unsigned group);

namespace {

void Run(tvm::ffi::TensorView order, int64_t q_tiles, int64_t group) {
  const auto device = order.device();
  check_cuda_tensor(order, "order");
  check_dtype(order, DLDataType{kDLInt, 32, 1}, "order");
  check_contiguous(order, "order");
  TVM_FFI_CHECK(order.ndim() == 1, ValueError) << "Cake GQA order must be one-dimensional";
  const auto units = order.size(0);
  TVM_FFI_CHECK(q_tiles > 0 && group > 0 && units > 0 &&
                    units <= std::numeric_limits<int32_t>::max() && units % q_tiles == 0 &&
                    (units / q_tiles) % group == 0,
                ValueError)
      << "Invalid Cake GQA order dimensions";
  tvm::ffi::CUDADeviceGuard device_guard(device.device_id);
  const auto stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
  auto* data = reinterpret_cast<int*>(static_cast<char*>(order.data_ptr()) + order.byte_offset());
  constexpr unsigned threads = 128;
  const auto blocks = (static_cast<unsigned>(units) + threads - 1) / threads;
  deco_gqa_group_order<<<blocks, threads, 0, stream>>>(data, static_cast<unsigned>(units),
                                                       static_cast<unsigned>(q_tiles),
                                                       static_cast<unsigned>(group));
  const auto status = cudaGetLastError();
  TVM_FFI_CHECK(status == cudaSuccess, RuntimeError)
      << "Cake GQA order launch failed: " << cudaGetErrorString(status);
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Run);
