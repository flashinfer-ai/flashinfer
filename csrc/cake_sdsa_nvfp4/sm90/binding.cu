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
// The sm_90a module: kernels tuned on H100. "small" (CUDA) serves decode calls of few query rows,
// "large" (Cake) the other decode calls, "prefill" (Cake) prefill chunks. It has no "mtp0". All
// three take 1 to 32 query heads (tensor parallel shards) with no padding copy. "small_fp8" and
// "prefill_fp8" are small and prefill over an FP8 E4M3 KV cache.
#include "../binding.cuh"

SDSA_NVFP4_DECLARE_KERNEL(small)
SDSA_NVFP4_DECLARE_KERNEL(large)
SDSA_NVFP4_DECLARE_KERNEL(prefill)
SDSA_NVFP4_DECLARE_KERNEL(small_fp8)
SDSA_NVFP4_DECLARE_KERNEL(prefill_fp8)
// small checks its scratch for the call; prefill takes as many requests per pass as the workspace
// holds
void small_run_sized(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                     tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                     double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,
                     char* workspace, int64_t workspace_bytes);
void prefill_run_sized(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                       tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                       double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,
                       char* workspace, int64_t workspace_bytes);
void small_fp8_run_sized(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                         tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                         double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,
                         char* workspace, int64_t workspace_bytes);
void prefill_fp8_run_sized(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                           tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                           double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,
                           char* workspace, int64_t workspace_bytes);

namespace {
using flashinfer::sdsa_nvfp4::Kernel;
using tvm::ffi::TensorView;

const Kernel kKernels[] = {
    {nullptr, nullptr},
    {small_run, small_workspace_bytes, small_run_sized, true},
    {large_run, large_workspace_bytes, nullptr, true},
    {prefill_run, prefill_workspace_bytes, prefill_run_sized, true},
    {small_fp8_run, small_fp8_workspace_bytes, small_fp8_run_sized, true, true},
    {prefill_fp8_run, prefill_fp8_workspace_bytes, prefill_fp8_run_sized, true, true},
};

void run(int64_t kernel, TensorView query, TensorView kv_cache, TensorView positions,
         TensorView block_table, TensorView workspace, double bmm1_scale, double bmm2_scale,
         TensorView out) {
  TVM_FFI_CHECK(
      reinterpret_cast<uintptr_t>(flashinfer::sdsa_nvfp4::Ptr<int>(positions)) % alignof(int4) == 0,
      ValueError)
      << "the sm_90a kernels need positions at a 16-byte aligned address";
  flashinfer::sdsa_nvfp4::Run(kKernels, kernel, query, kv_cache, positions, block_table, workspace,
                              bmm1_scale, bmm2_scale, out);
}

int64_t workspace_bytes(int64_t kernel) {
  return flashinfer::sdsa_nvfp4::WorkspaceBytes(kKernels, kernel);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(workspace_bytes, workspace_bytes);
