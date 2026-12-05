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
// The sm_103a module: kernels tuned on GB300. It has no "small" kernel: on GB300 it is never the
// fastest choice.
#include "../binding.cuh"

SDSA_NVFP4_DECLARE_KERNEL(mtp0)
SDSA_NVFP4_DECLARE_KERNEL(large)
SDSA_NVFP4_DECLARE_KERNEL(prefill)
// prefill converts as many requests' keys per pass as the workspace holds
void prefill_run_sized(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                       tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                       double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,
                       char* workspace, int64_t workspace_bytes);

namespace {
using flashinfer::sdsa_nvfp4::Kernel;
using tvm::ffi::TensorView;

const Kernel kKernels[] = {
    {mtp0_run, mtp0_workspace_bytes},
    {nullptr, nullptr},
    {large_run, large_workspace_bytes},
    {prefill_run, prefill_workspace_bytes, prefill_run_sized},
};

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
