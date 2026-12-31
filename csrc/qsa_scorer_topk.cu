// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <flashinfer/attention/qsa_scorer_topk.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer::qsa_scorer;
using tvm::ffi::Optional;

namespace {
template <typename T, int Dim>
void Launch(const Params& p, const T* q, const T* k, cudaStream_t stream) {
  // Leave room for at least 512 new candidates on each merge.
  const int blocks = std::max(1, p.rows);
  if (p.top_k <= 512) {
    ScorerTopk<T, Dim, 4><<<blocks, kThreads, 0, stream>>>(p, q, k);
  } else {
    ScorerTopk<T, Dim, 16><<<blocks, kThreads, 0, stream>>>(p, q, k);
  }
}
}  // namespace

void QsaScorerTopk(TensorView q, TensorView k_cache, TensorView page_indices, TensorView indptr,
                   TensorView seq_lens, Optional<TensorView> token_to_req,
                   Optional<TensorView> blk_base, int64_t reduction, TensorView indices,
                   Optional<TensorView> bitmap, Optional<TensorView> error) {
  ffi::CUDADeviceGuard guard(q.device().device_id);
  TVM_FFI_ICHECK_GT(indices.size(1), 0);
  TVM_FFI_ICHECK_LE(indices.size(1), INT32_MAX);
  TVM_FFI_ICHECK_EQ(q.dtype(), k_cache.dtype());
  TVM_FFI_ICHECK_EQ(q.size(2), k_cache.size(3));
  const auto as_int = [](TensorView x) { return static_cast<int32_t*>(x.data_ptr()); };
  Params p{};
  p.pages = as_int(page_indices);
  p.indptr = as_int(indptr);
  p.lengths = as_int(seq_lens);
  p.requests = token_to_req ? as_int(token_to_req.value()) : nullptr;
  p.block_bases = blk_base ? as_int(blk_base.value()) : nullptr;
  p.indices = as_int(indices);
  p.error = error ? as_int(error.value()) : nullptr;
  p.bitmap = bitmap ? static_cast<uint8_t*>(bitmap.value().data_ptr()) : nullptr;
  p.q_row = q.stride(0);
  p.q_head = q.stride(1);
  p.k_page = k_cache.stride(0);
  p.k_token = k_cache.stride(1);
  p.k_head = k_cache.stride(2);
  p.rows = q.size(0);
  p.num_requests = indptr.size(0) - 1;
  p.num_pages = k_cache.size(0);
  p.num_entries = page_indices.size(0);
  p.page_size = k_cache.size(1);
  p.kv_heads = k_cache.size(2);
  p.group_size = q.size(1) / p.kv_heads;
  p.top_k = indices.size(1);
  p.num_blocks = bitmap ? bitmap.value().size(1) : 0;
  p.reduction = static_cast<Reduction>(reduction);
  auto stream = get_stream(q.device());
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), T, [&] {
    auto* query = static_cast<const T*>(q.data_ptr());
    auto* keys = static_cast<const T*>(k_cache.data_ptr());
    switch (q.size(2)) {
      case 64:
        Launch<T, 64>(p, query, keys, stream);
        break;
      case 128:
        Launch<T, 128>(p, query, keys, stream);
        break;
      case 256:
        Launch<T, 256>(p, query, keys, stream);
        break;
      default:
        TVM_FFI_THROW(ValueError) << "Unsupported QSA head dimension";
    }
    return true;
  });
  cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << "QSA scorer failed: " << cudaGetErrorString(status);
}
