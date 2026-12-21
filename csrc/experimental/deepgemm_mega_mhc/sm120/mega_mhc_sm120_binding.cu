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

// TVM-FFI launcher for the SM120a Mega mHC kernel. Compiled once per
// (MEGA_MHC_HIDDEN, MEGA_MHC_SHIFTED, MEGA_MHC_PRODUCER, MEGA_MHC_RES_BOUND, MEGA_MHC_USE_TMA).

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

#include "mega_mhc_sm120.cuh"
#include "tvm_ffi_utils.h"

#ifndef MEGA_MHC_HIDDEN
#error "MEGA_MHC_HIDDEN must be defined"
#endif
#ifndef MEGA_MHC_SHIFTED
#error "MEGA_MHC_SHIFTED must be defined (0 or 1)"
#endif
#ifndef MEGA_MHC_PRODUCER
#error "MEGA_MHC_PRODUCER must be defined (0=chunk, 1=wg_k, 2=warp_k)"
#endif
#ifndef MEGA_MHC_RES_BOUND
#error "MEGA_MHC_RES_BOUND must be defined"
#endif
#ifndef MEGA_MHC_USE_TMA
#define MEGA_MHC_USE_TMA 0
#endif

namespace flashinfer::mega_mhc_sm120_binding {

namespace {

constexpr int kHidden = MEGA_MHC_HIDDEN;
constexpr bool kShifted = (MEGA_MHC_SHIFTED != 0);
constexpr int kProducer = MEGA_MHC_PRODUCER;
constexpr int kResBound = MEGA_MHC_RES_BOUND;
constexpr bool kUseTma = (MEGA_MHC_USE_TMA != 0);

static_assert(sizeof(CUtensorMap) == sizeof(mhc::TensorMap), "TensorMap size mismatch");

void ensure_smem_configured(int device_id) {
  static std::atomic<uint64_t> configured_mask{0};
  const uint64_t bit = (device_id >= 0 && device_id < 64) ? (uint64_t{1} << device_id) : 0;
  if (bit != 0 && (configured_mask.load(std::memory_order_acquire) & bit) != 0) {
    return;
  }
  cudaError_t err;
  if constexpr (kUseTma) {
    err = cudaFuncSetAttribute(mega_mhc_sm120_tma<kHidden, kShifted, kProducer, kResBound>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, mhc::SMEM_BYTES);
  } else {
    err = cudaFuncSetAttribute(mega_mhc_sm120<kHidden, kShifted, kProducer, kResBound>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, mhc::SMEM_BYTES);
  }
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "cudaFuncSetAttribute(MaxDynamicSharedMemorySize=" << mhc::SMEM_BYTES
      << ") failed: " << cudaGetErrorString(err);
  if (bit != 0) {
    configured_mask.fetch_or(bit, std::memory_order_release);
  }
}

mhc::TensorMap encode_fn_tma(const void* fn_ptr) {
  CUtensorMap tm{};
  uint64_t global_dim[3] = {static_cast<uint64_t>(kHidden), static_cast<uint64_t>(mhc::NOUT),
                            static_cast<uint64_t>(mhc::HC)};
  uint64_t global_strides[2] = {static_cast<uint64_t>(mhc::HC) * kHidden * sizeof(float),
                                static_cast<uint64_t>(kHidden) * sizeof(float)};
  uint32_t box_dim[3] = {static_cast<uint32_t>(mhc::CHUNK), static_cast<uint32_t>(mhc::NOUT),
                         static_cast<uint32_t>(mhc::HC)};
  uint32_t elem_strides[3] = {1u, 1u, 1u};
  CUresult r = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, const_cast<void*>(fn_ptr), global_dim,
      global_strides, box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK(r == CUDA_SUCCESS)
      << "cuTensorMapEncodeTiled(3D fn) failed: CUresult=" << static_cast<int>(r);
  mhc::TensorMap out{};
  std::memcpy(out.bytes, &tm, sizeof(tm));
  return out;
}

}  // namespace

void run(TensorView x, TensorView residual, TensorView post_mix, TensorView comb_res_mix,
         TensorView prev_mix, TensorView fn, TensorView mix_scales, TensorView mix_bases,
         TensorView rmsnorm_weight, TensorView new_residual, TensorView new_prev_mix,
         TensorView new_post_mix, TensorView new_comb_res_mix, TensorView y_bf16,
         TensorView scratch, TensorView split_barriers, TensorView launch_epochs,
         int64_t num_tokens, int64_t num_splits, int64_t num_norm_parts, double hc_norm_eps,
         double hc_pre_eps, double hc_post_scale, double sinkhorn_eps, int64_t num_sinkhorn_iters,
         double rmsnorm_eps, double rmsnorm_scale, int64_t grid_x) {
  const int device_id = x.device().device_id;
  ffi::CUDADeviceGuard device_guard(device_id);
  ensure_smem_configured(device_id);

  const int64_t num_m_blocks = (num_tokens + mhc::BLOCK_M - 1) / mhc::BLOCK_M;
  const int64_t num_partial_rows = num_m_blocks * num_splits * mhc::BLOCK_M;
  float* scratch_ptr = static_cast<float*>(scratch.data_ptr());

  mhc::Args args{};
  args.x = static_cast<const mhc::u16*>(x.data_ptr());
  args.residual = static_cast<const mhc::u16*>(residual.data_ptr());
  args.post_mix = static_cast<const float*>(post_mix.data_ptr());
  args.comb = static_cast<const float*>(comb_res_mix.data_ptr());
  args.prev_mix = static_cast<const float*>(prev_mix.data_ptr());
  args.fn = static_cast<const float*>(fn.data_ptr());
  args.mix_scales = static_cast<const float*>(mix_scales.data_ptr());
  args.mix_bases = static_cast<const float*>(mix_bases.data_ptr());
  args.weight = static_cast<const mhc::u16*>(rmsnorm_weight.data_ptr());
  args.new_residual = static_cast<mhc::u16*>(new_residual.data_ptr());
  args.new_prev_mix = static_cast<float*>(new_prev_mix.data_ptr());
  args.new_post_mix = static_cast<float*>(new_post_mix.data_ptr());
  args.new_comb = static_cast<float*>(new_comb_res_mix.data_ptr());
  args.y = static_cast<mhc::u16*>(y_bf16.data_ptr());
  args.gemm_partials = scratch_ptr;
  args.hc_partials = scratch_ptr + num_partial_rows * mhc::NOUT;
  args.x1_partials = scratch_ptr + num_partial_rows * (mhc::NOUT + 1);
  args.barriers = static_cast<char*>(split_barriers.data_ptr());
  args.launch_epochs = static_cast<mhc::u64*>(launch_epochs.data_ptr());
  args.num_tokens = static_cast<int>(num_tokens);
  args.num_splits = static_cast<int>(num_splits);
  args.num_norm_parts = static_cast<int>(num_norm_parts);
  args.hc_norm_eps = static_cast<float>(hc_norm_eps);
  args.hc_pre_eps = static_cast<float>(hc_pre_eps);
  args.hc_post_scale = static_cast<float>(hc_post_scale);
  args.sinkhorn_eps = static_cast<float>(sinkhorn_eps);
  args.num_sinkhorn_iters = static_cast<int>(num_sinkhorn_iters);
  args.rmsnorm_eps = static_cast<float>(rmsnorm_eps);
  args.rmsnorm_scale = static_cast<float>(rmsnorm_scale);

  cudaStream_t stream = get_stream(x.device());
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned int>(grid_x));
  config.blockDim = dim3(mhc::NUM_THREADS);
  config.dynamicSmemBytes = mhc::SMEM_BYTES;
  config.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeCooperative;
  attr.val.cooperative = 1;
  config.attrs = &attr;
  config.numAttrs = 1;

  cudaError_t status;
  if constexpr (kUseTma) {
    const mhc::TensorMap fn_map = encode_fn_tma(fn.data_ptr());
    status = cudaLaunchKernelEx(
        &config, mega_mhc_sm120_tma<kHidden, kShifted, kProducer, kResBound>, args, fn_map);
  } else {
    status = cudaLaunchKernelEx(
        &config, mega_mhc_sm120<kHidden, kShifted, kProducer, kResBound>, args);
  }

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "mega_mhc_sm120 launch failed: " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, flashinfer::mega_mhc_sm120_binding::run);

}  // namespace flashinfer::mega_mhc_sm120_binding
