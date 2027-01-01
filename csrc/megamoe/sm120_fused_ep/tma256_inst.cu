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
#ifndef _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#define _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#endif
#if defined(__CUDA_ARCH__)
#define NCCL_GIN_PROXY_ENABLE 0
#define NCCL_GIN_GPI_ENABLE 0
#endif

#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

#define FUSED_EP_ONLY_TMA256
#include <flashinfer/megamoe/sm120_fused_ep/fused_ep.cuh>

namespace fused_ep_tma256 {

namespace fe = fused_ep;

template <bool kHasGin, fe::ActDtype kAct, bool kRetFp6, bool kHwUnpack = false>
static cudaError_t cfg_one() {
  return cudaFuncSetAttribute(fe::fused_ep_tma256_kernel<kHasGin, kAct, false, kRetFp6, kHwUnpack>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              fe::FusedEpTma256Geo<kAct, kHwUnpack>::kSmemBytes);
}

cudaError_t configure_all_smem() {
  cudaError_t err;
  if ((err = cfg_one<true, fe::ActDtype::kMXFP4, false, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<true, fe::ActDtype::kFP8, false, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<true, fe::ActDtype::kFP8, false, true>()) != cudaSuccess) return err;
  if ((err = cfg_one<true, fe::ActDtype::kMXFP4, true, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<true, fe::ActDtype::kFP8, true, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<true, fe::ActDtype::kFP8, true, true>()) != cudaSuccess) return err;
  if ((err = cfg_one<false, fe::ActDtype::kMXFP4, false, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<false, fe::ActDtype::kFP8, false, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<false, fe::ActDtype::kFP8, false, true>()) != cudaSuccess) return err;
  if ((err = cfg_one<false, fe::ActDtype::kMXFP4, true, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<false, fe::ActDtype::kFP8, true, false>()) != cudaSuccess) return err;
  if ((err = cfg_one<false, fe::ActDtype::kFP8, true, true>()) != cudaSuccess) return err;
  return cudaSuccess;
}

template <bool kHasGin, fe::ActDtype kAct, bool kRetFp6, bool kHwUnpack = false>
static cudaError_t launch_one(int sm_count, void** params, cudaStream_t stream) {
  return cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(
          fe::fused_ep_tma256_kernel<kHasGin, kAct, false, kRetFp6, kHwUnpack>),
      dim3(sm_count), dim3(fe::kTmaThreads), params,
      fe::FusedEpTma256Geo<kAct, kHwUnpack>::kSmemBytes, stream);
}

cudaError_t launch(bool has_gin, int act_dtype, bool use_fp6, bool use_hw_unpack, int sm_count,
                   void** params, cudaStream_t stream) {
  if (has_gin && use_fp6 && act_dtype == 0)
    return launch_one<true, fe::ActDtype::kMXFP4, true, false>(sm_count, params, stream);
  if (has_gin && use_fp6 && act_dtype == 1) {
    return use_hw_unpack
               ? launch_one<true, fe::ActDtype::kFP8, true, true>(sm_count, params, stream)
               : launch_one<true, fe::ActDtype::kFP8, true, false>(sm_count, params, stream);
  }
  if (has_gin && act_dtype == 0)
    return launch_one<true, fe::ActDtype::kMXFP4, false, false>(sm_count, params, stream);
  if (has_gin && act_dtype == 1) {
    return use_hw_unpack
               ? launch_one<true, fe::ActDtype::kFP8, false, true>(sm_count, params, stream)
               : launch_one<true, fe::ActDtype::kFP8, false, false>(sm_count, params, stream);
  }
  if (!has_gin && use_fp6 && act_dtype == 0)
    return launch_one<false, fe::ActDtype::kMXFP4, true, false>(sm_count, params, stream);
  if (!has_gin && use_fp6 && act_dtype == 1) {
    return use_hw_unpack
               ? launch_one<false, fe::ActDtype::kFP8, true, true>(sm_count, params, stream)
               : launch_one<false, fe::ActDtype::kFP8, true, false>(sm_count, params, stream);
  }
  if (!has_gin && act_dtype == 0)
    return launch_one<false, fe::ActDtype::kMXFP4, false, false>(sm_count, params, stream);
  return use_hw_unpack
             ? launch_one<false, fe::ActDtype::kFP8, false, true>(sm_count, params, stream)
             : launch_one<false, fe::ActDtype::kFP8, false, false>(sm_count, params, stream);
}

}  // namespace fused_ep_tma256
