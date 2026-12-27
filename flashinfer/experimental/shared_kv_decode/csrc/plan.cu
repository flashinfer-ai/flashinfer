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

#include <algorithm>
#include <climits>

#include "plan.cuh"
#include "tvm_ffi_utils.h"

namespace flashinfer::shared_kv_decode {

void Plan(TensorView table, TensorView lengths, tvm::ffi::Optional<TensorView> indptr,
          int64_t width, int64_t page_size, int64_t num_pages, bool adaptive, TensorView count,
          TensorView headers, TensorView rows, TensorView snapshot, TensorView spans,
          tvm::ffi::Optional<TensorView> order, tvm::ffi::Optional<TensorView> scratch) {
  CHECK_INPUT_TYPE(table, dl_int32);
  CHECK_DIM(1, lengths);
  const int64_t b = lengths.size(0), w = width;
  const int* offsets = nullptr;
  int64_t stride;
  if (indptr.has_value()) {
    const auto& ptr = indptr.value();
    CHECK_INPUT_AND_TYPE(ptr, dl_int32);
    CHECK_DEVICE(table, ptr);
    CHECK_DIM(1, ptr);
    CHECK_DIM(1, table);
    CHECK_INPUT(table);
    TVM_FFI_ICHECK_EQ(ptr.size(0), b + 1);
    TVM_FFI_ICHECK_LE(table.size(0), INT_MAX);
    offsets = static_cast<int*>(ptr.data_ptr());
    stride = table.size(0);
  } else {
    CHECK_DIM(2, table);
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(table);
    TVM_FFI_ICHECK_EQ(table.size(0), b);
    TVM_FFI_ICHECK_EQ(table.size(1), w);
    stride = table.stride(0);
  }
  for (const auto& t : {lengths, count, headers, rows, snapshot, spans}) {
    CHECK_INPUT_AND_TYPE(t, dl_int32);
    CHECK_DEVICE(table, t);
  }
  CHECK_DIM(1, count);
  CHECK_DIM(2, rows);
  CHECK_DIM(2, headers);
  CHECK_DIM(2, snapshot);
  CHECK_DIM(2, spans);
  int64_t pages = snapshot.size(1);
  TVM_FFI_ICHECK(b > 0 && b <= 65535 * 32 && w > 0 && page_size > 0 && page_size <= 128);
  TVM_FFI_ICHECK(w <= (INT_MAX - 31) / page_size && num_pages > 0 && num_pages <= INT_MAX);
  TVM_FFI_ICHECK(pages >= (adaptive ? 4 : 1) && pages <= (INT_MAX - 31) / page_size);
  const bool bundled =
      pages > 32 && pages <= 512 && !(pages & (pages - 1)) && pages * page_size >= 256;
  TVM_FFI_ICHECK(!adaptive || (pages <= 32 && page_size >= 8) || bundled);
  int64_t splits = spans.size(1);
  TVM_FFI_ICHECK(splits >= (w + pages - 1) / pages && splits <= INT_MAX);
  TVM_FFI_ICHECK((splits - 1) * pages * page_size <= INT_MAX);
  TVM_FFI_ICHECK(b * splits * std::max<int64_t>(32, pages) <= INT_MAX);
  TVM_FFI_ICHECK_EQ(count.size(0), 1);
  TVM_FFI_ICHECK_EQ(headers.size(0), b * splits);
  TVM_FFI_ICHECK_EQ(headers.size(1), 4);
  TVM_FFI_ICHECK_EQ(rows.size(0), b * splits);
  TVM_FFI_ICHECK(rows.size(1) >= 1 && rows.size(1) <= 32);
  TVM_FFI_ICHECK_EQ(snapshot.size(0), b * splits);
  TVM_FFI_ICHECK_EQ(spans.size(0), b);
  TVM_FFI_ICHECK_EQ(spans.size(1), splits);

  int* mapping = nullptr;
  int* wide = nullptr;
  int4* choices = nullptr;
  TVM_FFI_ICHECK_EQ(scratch.has_value(), order.has_value());
  if (order.has_value()) {
    const auto& t = order.value();
    CHECK_INPUT_AND_TYPE(t, dl_int32);
    CHECK_DEVICE(table, t);
    CHECK_DIM(2, t);
    TVM_FFI_ICHECK_EQ(t.size(0), splits);
    TVM_FFI_ICHECK_EQ(t.size(1), b);
    mapping = static_cast<int*>(t.data_ptr());
    const auto& buf = scratch.value();
    CHECK_INPUT_AND_TYPE(buf, dl_float32);
    CHECK_DEVICE(table, buf);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(buf.data_ptr()) % 16, 0);
    // Two int4 candidates, or three plus the parent row order.
    TVM_FFI_ICHECK_GE(buf.numel(), b * splits * (b > kPool ? 13 : 8));
    if (b > kPool) wide = static_cast<int*>(buf.data_ptr()) + b * splits * 12;
    choices = static_cast<int4*>(buf.data_ptr());
  }
  ffi::CUDADeviceGuard device_guard(table.device().device_id);
  auto stream = get_stream(table.device());
  ResetCount<<<1, 1, 0, stream>>>(static_cast<int*>(count.data_ptr()));
  auto status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  PlanParams a{static_cast<int*>(table.data_ptr()),
               static_cast<int*>(lengths.data_ptr()),
               offsets,
               stride,
               int(b),
               int(w),
               int(page_size),
               int(num_pages),
               int(pages),
               int(splits),
               int(rows.size(1)),
               static_cast<int*>(count.data_ptr()),
               static_cast<int*>(headers.data_ptr()),
               static_cast<int*>(rows.data_ptr()),
               static_cast<int*>(snapshot.data_ptr()),
               static_cast<int*>(spans.data_ptr()),
               mapping,
               wide,
               choices};
  dim3 grid(adaptive ? (splits + 1) / 2 : splits, (b + 31) / 32,
            (mapping ? 2 : 1) + (wide ? 1 : 0));
  if (mapping) {
    if (wide) {
      Cluster<kParent>
          <<<dim3(grid.x, (b + kParent - 1) / kParent), kParent, 0, stream>>>(a, adaptive ? 2 : 1);
    } else {
      Cluster<kPool>
          <<<dim3(grid.x, (b + kPool - 1) / kPool), kPool, 0, stream>>>(a, adaptive ? 2 : 1);
    }
    status = cudaGetLastError();
    TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  }
  if (!adaptive) {
    BuildTiles<0><<<grid, kPlanWarps * 32, 0, stream>>>(a);
  } else if (pages <= 32) {
    BuildTiles<1><<<grid, kPlanWarps * 32, 0, stream>>>(a);
  } else if (pages == 64) {
    BuildTiles<2><<<grid, kPlanWarps * 32, 0, stream>>>(a);
  } else if (pages == 128) {
    BuildTiles<4><<<grid, kPlanWarps * 32, 0, stream>>>(a);
  } else if (pages == 256) {
    BuildTiles<8><<<grid, kPlanWarps * 32, 0, stream>>>(a);
  } else {
    BuildTiles<16><<<grid, kPlanWarps * 32, 0, stream>>>(a);
  }
  status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  if (mapping) {
    if (wide) {
      Select<kParent>
          <<<dim3(grid.x, (b + kParent - 1) / kParent), kParent*(adaptive ? 2 : 1), 0, stream>>>(a);
    } else {
      Select<kPool>
          <<<dim3(grid.x, (b + kPool - 1) / kPool), kPool*(adaptive ? 2 : 1), 0, stream>>>(a);
    }
    status = cudaGetLastError();
    TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(plan, Plan);
}  // namespace flashinfer::shared_kv_decode
