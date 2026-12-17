/*
 * Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <tvm/ffi/container/tensor.h>

#include "../../../tvm_ffi_utils.h"

#define CHECK_CPU_INPUT(x, st) \
  CHECK_CPU(x)                 \
  CHECK_CONTIGUOUS(x)          \
  CHECK_INPUT_TYPE(x, st)

inline int getCachedMultiProcessorCount(int device_id) {
  static thread_local int cached_device_id = -1;
  static thread_local int cached_sm_count = 0;
  if (device_id != cached_device_id) {
    cudaError_t const status =
        cudaDeviceGetAttribute(&cached_sm_count, cudaDevAttrMultiProcessorCount, device_id);
    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
        << "cudaDeviceGetAttribute failed: " << cudaGetErrorString(status);
    cached_device_id = device_id;
  }
  return cached_sm_count;
}
