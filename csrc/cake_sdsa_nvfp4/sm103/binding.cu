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

#if !defined(__CUDACC_VER_MAJOR__) || \
    (__CUDACC_VER_MAJOR__ < 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ < 4))
// The kernels dequantize NVFP4 with mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4, which needs the
// CUDA 13.4 assembler. flashinfer.cake_sdsa_nvfp4 runs every call on trtllm-gen without it.
#error "The sm_100a and sm_103a SDSA NVFP4 core-attention kernels need CUDA 13.4 or newer"
#endif

SDSA_NVFP4_DECLARE_KERNEL(mtp0)
void mtp0_run_lse(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                  tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                  double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out, char* workspace,
                  float* lse, int* lengths);
SDSA_NVFP4_DECLARE_KERNEL(large)
SDSA_NVFP4_DECLARE_KERNEL(prefill)
// prefill converts as many requests' keys per pass as the workspace holds
void prefill_run_sized(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                       tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                       double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,
                       char* workspace, int64_t workspace_bytes);

bool prefill_run_lse(tvm::ffi::TensorView query, tvm::ffi::TensorView kv_cache,
                     tvm::ffi::TensorView positions, tvm::ffi::TensorView block_table,
                     double bmm1_scale, double bmm2_scale, tvm::ffi::TensorView out,
                     char* workspace, int64_t workspace_bytes, float* lse);

namespace {
using flashinfer::sdsa_nvfp4::Kernel;
using tvm::ffi::TensorView;

// The kernels write lse densely ([rows, 32] fp32) and read lengths ([rows] int32) by row, from the
// tensor's data pointer: a strided view, another device or the wrong type would be written or read
// at the wrong elements.
void CheckLse(const TensorView& query, const TensorView& lse) {
  TVM_FFI_CHECK(lse.ndim() == 2 && lse.size(0) == query.size(0) && lse.size(1) == 32 &&
                    flashinfer::sdsa_nvfp4::HasDtype(lse, kDLFloat, 32),
                ValueError)
      << "lse must be float32 [rows, 32]";
  TVM_FFI_CHECK(
      lse.device().device_type == kDLCUDA && lse.device().device_id == query.device().device_id,
      ValueError)
      << "lse must be on the query's CUDA device";
  TVM_FFI_CHECK(lse.IsContiguous(), ValueError) << "lse must be contiguous";
}

void CheckLengths(const TensorView& query, const TensorView& lengths) {
  if (lengths.numel() == 0) return;
  TVM_FFI_CHECK(lengths.ndim() == 1 && lengths.size(0) == query.size(0) &&
                    flashinfer::sdsa_nvfp4::HasDtype(lengths, kDLInt, 32),
                ValueError)
      << "lengths must be int32 [rows]";
  TVM_FFI_CHECK(lengths.device().device_type == kDLCUDA &&
                    lengths.device().device_id == query.device().device_id,
                ValueError)
      << "lengths must be on the query's CUDA device";
  TVM_FFI_CHECK(lengths.IsContiguous(), ValueError) << "lengths must be contiguous";
}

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

// mtp0 only: also writes the base-2 LSE [rows, 32] fp32, and skips key tiles past lengths ([rows]
// int32; numel 0: all 2048 keys).
void run_lse(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
             TensorView workspace, double bmm1_scale, double bmm2_scale, TensorView out,
             TensorView lse, TensorView lengths) {
  flashinfer::sdsa_nvfp4::CheckCall(query, kv_cache, positions, block_table, workspace, out,
                                    /*any_heads=*/false, /*fp8_kv=*/false);
  TVM_FFI_CHECK(workspace.size(0) >= mtp0_workspace_bytes(), ValueError) << "workspace too small";
  CheckLse(query, lse);
  CheckLengths(query, lengths);
  if (query.size(0) == 0) return;
  flashinfer::sdsa_nvfp4::DeviceGuard guard(query.device().device_id);
  mtp0_run_lse(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out,
               flashinfer::sdsa_nvfp4::Ptr<char>(workspace),
               flashinfer::sdsa_nvfp4::Ptr<float>(lse),
               lengths.numel() == 0 ? nullptr : flashinfer::sdsa_nvfp4::Ptr<int>(lengths));
}

// prefill only (tcgen05 path): also writes the base-2 LSE [rows, 32] fp32. Returns false when the
// block table is wider than the workspace's key capacity (the caller runs another route).
bool run_prefill_lse(TensorView query, TensorView kv_cache, TensorView positions,
                     TensorView block_table, TensorView workspace, double bmm1_scale,
                     double bmm2_scale, TensorView out, TensorView lse) {
  flashinfer::sdsa_nvfp4::CheckCall(query, kv_cache, positions, block_table, workspace, out,
                                    /*any_heads=*/false, /*fp8_kv=*/false);
  TVM_FFI_CHECK(workspace.size(0) >= prefill_workspace_bytes(), ValueError)
      << "workspace too small";
  CheckLse(query, lse);
  if (query.size(0) == 0) return true;
  flashinfer::sdsa_nvfp4::DeviceGuard guard(query.device().device_id);
  return prefill_run_lse(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out,
                         flashinfer::sdsa_nvfp4::Ptr<char>(workspace), workspace.size(0),
                         flashinfer::sdsa_nvfp4::Ptr<float>(lse));
}

int64_t workspace_bytes(int64_t kernel) {
  return flashinfer::sdsa_nvfp4::WorkspaceBytes(kKernels, kernel);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_lse, run_lse);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_prefill_lse, run_prefill_lse);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(workspace_bytes, workspace_bytes);
