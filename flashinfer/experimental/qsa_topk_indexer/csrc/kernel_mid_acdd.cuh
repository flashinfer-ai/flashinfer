// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
// QSA stage-1 token top-k indexer, SM107 (Rubin): host launch for the
// short-request regime (at most four requests averaging at most 2051 tokens).
//
// One CTA owns one packed row.  Rows with at most 512 visible blocks are the
// ascending identity interval; the rest are scored per block, selected with a
// three-round radix histogram over the fp32 score bits, and emitted through a
// ballot/popcount compaction (see qsa_indexer_kernel in v18_device.cuh).
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "tvm_ffi_utils.h"
#include "v18_device.cuh"

// Precondition (enforced by the dispatcher in qsa_topk_indexer.cu):
// 2051 < T <= 6000, B <= 4 and ceil(T / B) <= 2051.
void Run(ffi::TensorView qi, ffi::TensorView ck_cache, ffi::TensorView cu_seqlens,
         ffi::TensorView cpage_base, ffi::TensorView packed) {
  const int T = (int)qi.shape()[0];
  const int B = (int)cpage_base.shape()[0];
  if (T <= 0) return;
  // qsa_indexer_kernel buffers kMaxFastBlocks scores per row, i.e. a request
  // of at most 4 * kMaxFastBlocks + 3 tokens.
  TVM_FFI_ICHECK(T <= 4 * kMaxFastBlocks + 3)
      << "qsa_topk_indexer: short-request regime launched with T=" << T;

  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, qi.device().device_id));
  qsa_indexer_kernel<<<T, kThreads, 0, stream>>>(
      (const __nv_fp8_e4m3*)qi.data_ptr(), (const __nv_fp8_e4m3*)ck_cache.data_ptr(),
      (const int*)cu_seqlens.data_ptr(), (const int*)cpage_base.data_ptr(), (int*)packed.data_ptr(),
      T, B);
}
