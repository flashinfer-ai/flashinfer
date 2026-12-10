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
// TVM-FFI entry points of one module (sm100/binding.cu or sm103/binding.cu). The Python side picks
// the kernel (flashinfer/cake_sdsa_nvfp4.py); these check the call and launch it.
//
//   run(kernel, query, kv_cache, positions, block_table, workspace, bmm1_scale, bmm2_scale, out)
//   workspace_bytes(kernel) -> the workspace bytes the kernel needs (0 or more); -1 if the
//                              module does not have that kernel
//
// kernel: 0 "mtp0", 1 "small", 2 "large", 3 "prefill", 4 "small_fp8", 5 "prefill_fp8". Query and
// out have 32 heads (1 to 32 for a kernel with any_heads). The *_fp8 kernels (fp8_kv) take an FP8
// E4M3 cache [pages, 64, 512] (per token: K then V) instead of the NVFP4 one.
#include <tvm/ffi/function.h>

#include "common.cuh"

namespace flashinfer {
namespace sdsa_nvfp4 {

constexpr int64_t kHeads = 32;
constexpr int64_t kHeadDim = 256;
constexpr int64_t kTopK = 2048;
constexpr int64_t kPageSize = 64;
constexpr int64_t kPageRowBytes = 144;  // 128 B of E2M1 values and 16 E4M3 scales per token

struct Kernel {
  void (*run)(TensorView, TensorView, TensorView, TensorView, double, double, TensorView, char*);
  int64_t (*workspace_bytes)();
  // Optional: run, also told the workspace's size (a kernel that uses more of the workspace than
  // workspace_bytes() when it has it). Run calls it instead of run when set.
  void (*run_sized)(TensorView, TensorView, TensorView, TensorView, double, double, TensorView,
                    char*, int64_t) = nullptr;
  // Takes query and out of 1 to 32 heads (else exactly 32).
  bool any_heads = false;
  // Takes an FP8 E4M3 cache [pages, 64, 512] (else NVFP4 [pages, 2, 64, 144]).
  bool fp8_kv = false;
};

inline bool HasDtype(const TensorView& t, uint8_t code, uint8_t bits) {
  return t.dtype().code == code && t.dtype().bits == bits && t.dtype().lanes == 1;
}

inline void CheckCall(const TensorView& query, const TensorView& kv_cache,
                      const TensorView& positions, const TensorView& block_table,
                      const TensorView& workspace, const TensorView& out, bool any_heads,
                      bool fp8_kv) {
  TVM_FFI_CHECK(
      query.ndim() == 3 && query.size(2) == kHeadDim &&
          (any_heads ? query.size(1) >= 1 && query.size(1) <= kHeads : query.size(1) == kHeads),
      ValueError)
      << (any_heads ? "query must be [rows, 1-32, 256]" : "query must be [rows, 32, 256]");
  TVM_FFI_CHECK(HasDtype(query, kDLFloat8_e4m3fn, 8), TypeError) << "query must be float8_e4m3fn";
  if (fp8_kv) {
    TVM_FFI_CHECK(
        kv_cache.ndim() == 3 && kv_cache.size(1) == kPageSize && kv_cache.size(2) == 2 * kHeadDim,
        ValueError)
        << "kv_cache must be [pages, 64, 512]";
    TVM_FFI_CHECK(HasDtype(kv_cache, kDLFloat8_e4m3fn, 8), TypeError)
        << "kv_cache must be float8_e4m3fn";
  } else {
    TVM_FFI_CHECK(kv_cache.ndim() == 4 && kv_cache.size(1) == 2 && kv_cache.size(2) == kPageSize &&
                      kv_cache.size(3) == kPageRowBytes,
                  ValueError)
        << "kv_cache must be [pages, 2, 64, 144]";
    TVM_FFI_CHECK(HasDtype(kv_cache, kDLUInt, 8), TypeError) << "kv_cache must be uint8";
  }
  TVM_FFI_CHECK(
      positions.ndim() == 2 && positions.size(0) == query.size(0) && positions.size(1) == kTopK,
      ValueError)
      << "positions must be [rows, 2048]";
  TVM_FFI_CHECK(HasDtype(positions, kDLInt, 32), TypeError) << "positions must be int32";
  TVM_FFI_CHECK(block_table.ndim() == 2 && block_table.size(0) > 0 && block_table.size(1) > 0,
                ValueError)
      << "block_table must be [batch, width]";
  TVM_FFI_CHECK(HasDtype(block_table, kDLInt, 32), TypeError) << "block_table must be int32";
  TVM_FFI_CHECK(query.size(0) % block_table.size(0) == 0, ValueError)
      << "every request needs rows / batch query rows";
  TVM_FFI_CHECK(out.ndim() == 3 && out.size(0) == query.size(0) && out.size(1) == query.size(1) &&
                    out.size(2) == kHeadDim,
                ValueError)
      << "out must be [rows, heads, 256] like query";
  TVM_FFI_CHECK(HasDtype(out, kDLBfloat, 16), TypeError) << "out must be bfloat16";
  TVM_FFI_CHECK(HasDtype(workspace, kDLUInt, 8) && workspace.ndim() == 1, TypeError)
      << "workspace must be a 1-D uint8 tensor";
  const int device = query.device().device_id;
  for (const TensorView* t : {&query, &kv_cache, &positions, &block_table, &workspace, &out}) {
    TVM_FFI_CHECK(t->device().device_type == kDLCUDA && t->device().device_id == device, ValueError)
        << "all tensors must be on the query's CUDA device";
    TVM_FFI_CHECK(t->IsContiguous(), ValueError) << "all tensors must be contiguous";
  }
}

template <size_t N>
void Run(const Kernel (&kernels)[N], int64_t kernel, TensorView query, TensorView kv_cache,
         TensorView positions, TensorView block_table, TensorView workspace, double bmm1_scale,
         double bmm2_scale, TensorView out) {
  TVM_FFI_CHECK(kernel >= 0 && kernel < static_cast<int64_t>(N) && kernels[kernel].run != nullptr,
                ValueError)
      << "this module has no SDSA NVFP4 kernel " << kernel;
  CheckCall(query, kv_cache, positions, block_table, workspace, out, kernels[kernel].any_heads,
            kernels[kernel].fp8_kv);
  const int64_t need = kernels[kernel].workspace_bytes();
  TVM_FFI_CHECK(workspace.size(0) >= need, ValueError)
      << "the kernel needs a workspace of " << need << " bytes, got " << workspace.size(0);
  if (query.size(0) == 0) return;
  DeviceGuard guard(query.device().device_id);
  if (kernels[kernel].run_sized != nullptr) {
    kernels[kernel].run_sized(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out,
                              Ptr<char>(workspace), workspace.size(0));
    return;
  }
  kernels[kernel].run(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out,
                      Ptr<char>(workspace));
}

template <size_t N>
int64_t WorkspaceBytes(const Kernel (&kernels)[N], int64_t kernel) {
  if (kernel < 0 || kernel >= static_cast<int64_t>(N) || kernels[kernel].run == nullptr) return -1;
  return kernels[kernel].workspace_bytes();
}

}  // namespace sdsa_nvfp4
}  // namespace flashinfer
