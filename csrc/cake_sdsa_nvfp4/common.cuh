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
#pragma once
// Shared host helpers of the SDSA NVFP4 core-attention kernels (flashinfer.cake_sdsa_nvfp4).
//
// Every kernel takes the same arguments: query FP8 E4M3 [R, 32, 256]; the NVFP4 cache uint8
// [pages, 2, 64, 144]; key positions int32 [R, 2048] (positions in the request, -1 padded);
// block table int32 [B, width]; BF16 output [R, 32, 256]. Every request has R / B rows. Scratch
// comes from the caller's workspace, so a call allocates nothing and is CUDA-graph safe.
#include <cuda.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <cstdint>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>

#if !defined(__CUDACC_VER_MAJOR__) || \
    (__CUDACC_VER_MAJOR__ < 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ < 4))
// The kernels dequantize NVFP4 with mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4, which needs the
// CUDA 13.4 assembler. flashinfer.cake_sdsa_nvfp4 runs every call on trtllm-gen without it.
#error "The SDSA NVFP4 core-attention kernels need CUDA 13.4 or newer"
#endif

namespace flashinfer {
namespace sdsa_nvfp4 {

using tvm::ffi::TensorView;

inline void CheckCuda(cudaError_t error, const char* what) {
  TVM_FFI_CHECK(error == cudaSuccess, RuntimeError) << what << ": " << cudaGetErrorString(error);
}

template <typename T>
T* Ptr(const TensorView& t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

inline cudaStream_t Stream(int device) {
  return static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
}

// Raises a kernel's dynamic shared memory limit, once per kernel and device.
inline void SetMaxDynamicSmem(const void* kernel, int bytes, int device) {
  static std::mutex mutex;
  static std::set<std::pair<const void*, int>> done;
  std::lock_guard<std::mutex> lock(mutex);
  if (done.count({kernel, device})) return;
  CheckCuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
            "cudaFuncSetAttribute");
  done.insert({kernel, device});
}

inline int SmCount(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, int> counts;
  std::lock_guard<std::mutex> lock(mutex);
  auto found = counts.find(device);
  if (found != counts.end()) return found->second;
  int sms = 0;
  CheckCuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
            "cudaDeviceGetAttribute");
  counts[device] = sms;
  return sms;
}

// Makes a device current for the scope of a call and restores the caller's device after it.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    CheckCuda(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device) CheckCuda(cudaSetDevice(device), "cudaSetDevice");
  }
  ~DeviceGuard() {
    int current = previous_;
    cudaGetDevice(&current);
    if (current != previous_) cudaSetDevice(previous_);
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_ = 0;
};

// Scratch offsets are rounded up to this many bytes.
constexpr int64_t kWorkspaceAlign = 256;
constexpr int64_t AlignUp(int64_t bytes) {
  return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

}  // namespace sdsa_nvfp4
}  // namespace flashinfer

// One kernel of a module: its entry point and the scratch bytes it needs from the workspace.
#define SDSA_NVFP4_DECLARE_KERNEL(name)                                             \
  void name##_run(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,        \
                  tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table, \
                  double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,   \
                  char* workspace);                                                 \
  int64_t name##_workspace_bytes();
