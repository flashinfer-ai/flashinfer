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

#include <climits>
#include <cmath>

#include "attend.cuh"
#include "merge.cuh"
#include "tvm_ffi_utils.h"

namespace flashinfer::shared_kv_decode {

using tvm::ffi::Optional;

template <typename T, int D>
void Launch(const Params<T>& params, T* out, float* lse, int blocks, int num_rows,
            cudaStream_t stream) {
  Attend<T, D><<<blocks, kWarps * 32, 0, stream>>>(params);
  auto status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  int heads = params.kv_heads * params.group * params.q_len;
  Merge<T, D><<<(num_rows + 3) / 4, 128, 0, stream>>>(params.partial, params.stats, params.spans,
                                                      out, lse, heads, params.splits, num_rows);
  status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
}

// Only consumes metadata created by Plan for this runner. Strides and
// offsets of the paged cache are measured in elements, not bytes.
void Decode(TensorView q, TensorView k, TensorView v, TensorView count, TensorView headers,
            TensorView rows, TensorView snapshot, TensorView spans, TensorView partial,
            TensorView stats, TensorView out, Optional<TensorView> lse, int64_t q_len,
            double sm_scale, int64_t blocks) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  CHECK_DIM(3, q);
  CHECK_DIM(4, k);
  CHECK_DIM(4, v);
  CHECK_SHAPE(k, v);
  CHECK_INPUT(out);
  CHECK_SAME_DTYPE(q, out);
  CHECK_DEVICE(q, out);
  CHECK_SHAPE(q, out);
  CHECK_DIM(2, spans);
  CHECK_DIM(2, snapshot);
  CHECK_DIM(2, rows);
  CHECK_DIM(2, headers);
  CHECK_DIM(1, count);
  CHECK_DIM(3, partial);
  CHECK_DIM(3, stats);

  for (const auto& t : {k, v}) {
    CHECK_DEVICE(q, t);
    CHECK_SAME_DTYPE(q, t);
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(t);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16, 0);
    for (int i = 0; i < 3; ++i) {
      TVM_FFI_ICHECK_EQ(t.stride(i) % 8, 0);
      TVM_FFI_ICHECK_EQ(t.stride(i), k.stride(i));
    }
  }
  for (const auto& t : {count, headers, rows, snapshot, spans}) {
    CHECK_INPUT_AND_TYPE(t, dl_int32);
    CHECK_DEVICE(q, t);
  }
  for (const auto& t : {partial, stats}) {
    CHECK_INPUT_AND_TYPE(t, dl_float32);
    CHECK_DEVICE(q, t);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(t.data_ptr()) % 8, 0);
  }
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(partial.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(headers.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(q.data_ptr()) % 4, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) % 4, 0);
  TVM_FFI_ICHECK_EQ(q.stride(0) % 2, 0);
  TVM_FFI_ICHECK_EQ(q.stride(1), q.size(2));
  const int64_t b = spans.size(0), splits = spans.size(1);
  const int64_t h = q.size(1), kv_heads = k.size(2), dim = q.size(2);
  const int64_t page = k.size(1);
  TVM_FFI_ICHECK(b > 0 && b <= INT_MAX && splits > 0 && splits <= INT_MAX);
  TVM_FFI_ICHECK(q_len >= 1 && q_len <= 8 && q.size(0) == b * q_len);
  TVM_FFI_ICHECK(h > 0 && kv_heads > 0 && h <= INT_MAX && h % kv_heads == 0);
  TVM_FFI_ICHECK((dim == 64 || dim == 128) && dim == k.size(3));
  TVM_FFI_ICHECK(page >= 1 && page <= 128 && !(page & (page - 1)));
  TVM_FFI_ICHECK(k.size(0) > 0 && k.size(0) <= INT_MAX);
  TVM_FFI_ICHECK(blocks > 0 && blocks <= INT_MAX);
  const float scale = static_cast<float>(sm_scale * math::log2e_d);
  TVM_FFI_ICHECK(std::isfinite(scale) && scale > 0);
  TVM_FFI_ICHECK(b * q_len <= (INT_MAX - 3) / h);
  TVM_FFI_ICHECK(b * splits <= INT_MAX / kv_heads);
  const int64_t num_rows = b * q_len * h;
  TVM_FFI_ICHECK_EQ(count.size(0), 1);
  TVM_FFI_ICHECK_EQ(headers.size(0), b * splits);
  TVM_FFI_ICHECK_EQ(headers.size(1), 4);
  TVM_FFI_ICHECK_EQ(rows.size(0), b * splits);
  TVM_FFI_ICHECK(rows.size(1) > 0 && rows.size(1) <= 32);
  TVM_FFI_ICHECK_LE(rows.size(1) * (h / kv_heads) * q_len, kWarps * 16);
  TVM_FFI_ICHECK_EQ(snapshot.size(0), b * splits);
  TVM_FFI_ICHECK(snapshot.size(1) >= 1 && snapshot.size(1) <= (INT_MAX - 31) / page);
  TVM_FFI_ICHECK_EQ(partial.size(0), num_rows);
  TVM_FFI_ICHECK_EQ(partial.size(1), splits);
  TVM_FFI_ICHECK_EQ(partial.size(2), dim);
  TVM_FFI_ICHECK_EQ(stats.size(0), num_rows);
  TVM_FFI_ICHECK_EQ(stats.size(1), splits);
  TVM_FFI_ICHECK_EQ(stats.size(2), 2);
  float* logsumexp = nullptr;
  if (lse.has_value()) {
    const auto& t = lse.value();
    CHECK_INPUT_AND_TYPE(t, dl_float32);
    CHECK_DEVICE(q, t);
    CHECK_DIM(2, t);
    TVM_FFI_ICHECK_EQ(t.size(0), q.size(0));
    TVM_FFI_ICHECK_EQ(t.size(1), h);
    logsumexp = static_cast<float*>(t.data_ptr());
  }

  int log_page = 0;
  while ((1 << log_page) < page) ++log_page;
  ffi::CUDADeviceGuard guard(q.device().device_id);
  auto stream = get_stream(q.device());
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), T, [&] {
    Params<T> p{static_cast<T*>(q.data_ptr()),
                static_cast<T*>(k.data_ptr()),
                static_cast<T*>(v.data_ptr()),
                static_cast<int*>(count.data_ptr()),
                static_cast<int*>(headers.data_ptr()),
                static_cast<int*>(rows.data_ptr()),
                static_cast<int*>(snapshot.data_ptr()),
                static_cast<int*>(spans.data_ptr()),
                static_cast<float*>(partial.data_ptr()),
                static_cast<float2*>(stats.data_ptr()),
                q.stride(0),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                log_page,
                int(splits),
                int(kv_heads),
                int(h / kv_heads),
                int(q_len),
                int(rows.size(1)),
                scale};
    auto* output = static_cast<T*>(out.data_ptr());
    if (dim == 128) {
      Launch<T, 128>(p, output, logsumexp, blocks, num_rows, stream);
    } else {
      Launch<T, 64>(p, output, logsumexp, blocks, num_rows, stream);
    }
    return true;
  });
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(decode, Decode);

}  // namespace flashinfer::shared_kv_decode
