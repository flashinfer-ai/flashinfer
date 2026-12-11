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
// The sm_100a module: kernels tuned on GB200. It has no "prefill" kernel: on GB200, prefill chunks
// that would take it run faster on trtllm-gen.
#include "../binding.cuh"

SDSA_NVFP4_DECLARE_KERNEL(mtp0)
SDSA_NVFP4_DECLARE_KERNEL(small)
SDSA_NVFP4_DECLARE_KERNEL(large)

namespace {
using flashinfer::sdsa_nvfp4::Kernel;
using tvm::ffi::TensorView;

// clang-format off
const Kernel kKernels[] = {
    {mtp0_run, mtp0_workspace_bytes},
    {small_run, small_workspace_bytes},
    {large_run, large_workspace_bytes},
    {nullptr, nullptr},
};
// clang-format on

void run(int64_t kernel, TensorView query, TensorView kv_cache, TensorView positions,
         TensorView block_table, TensorView workspace, double bmm1_scale, double bmm2_scale,
         TensorView out) {
  flashinfer::sdsa_nvfp4::Run(kKernels, kernel, query, kv_cache, positions, block_table, workspace,
                              bmm1_scale, bmm2_scale, out);
}

int64_t workspace_bytes(int64_t kernel) {
  return flashinfer::sdsa_nvfp4::WorkspaceBytes(kKernels, kernel);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(workspace_bytes, workspace_bytes);
