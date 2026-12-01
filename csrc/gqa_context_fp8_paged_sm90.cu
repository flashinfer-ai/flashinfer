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

#include "flashinfer/attention/gqa_context_fp8_paged_sm90.cuh"
#include "tvm_ffi_utils.h"

// Caller-owned workspace validation and TVM-FFI launch boundary.
namespace {
constexpr int kSmemBytes =
    KSTAGE * BN * DIMH + VSTAGE * VPITCH + 2 * BN * 64 * sizeof(__half) + 2 * 16384;
static_assert(kSmemBytes == 114688 && PART_SPLIT_MAX == 32);
static_assert(sizeof(unsigned) == 4 && sizeof(GState) == 20 && alignof(GState) == 4);
static_assert(offsetof(GState, e) == 0 && offsetof(GState, qnorm) == 4 &&
              offsetof(GState, depth) == 8 && offsetof(GState, tiles) == 12 &&
              offsetof(GState, bad) == 16);

void checked_cuda(cudaError_t status, const char* operation) {
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "gqa_context_fp8_paged_sm90: " << operation << ": " << cudaGetErrorString(status);
}

void check_rows_batch(int64_t rows, int64_t batch) {
  TVM_FFI_ICHECK(rows >= 0 && rows <= INT_MAX - (BQ - 1));
  TVM_FFI_ICHECK(batch > 0 && batch <= 65535);
}

void check_columns(int64_t columns) {
  TVM_FFI_ICHECK(columns > 0 && columns <= (INT_MAX - BN) / PAGE);
}

struct Region {
  uintptr_t begin, end;
  int64_t elements;
};

// Validate suffix products before calling the contiguity helper.
Region region(TensorView t, int bytes, int alignment) {
  TVM_FFI_ICHECK(t.ndim() >= 0);
  int64_t n = 1;
  for (int i = t.ndim(); i > 0; --i) {
    const int64_t d = t.size(i - 1);
    TVM_FFI_ICHECK(d >= 0 && (d == 0 || n <= INT64_MAX / d));
    n *= d;
  }
  TVM_FFI_ICHECK(n <= INT64_MAX / bytes);
  const uint64_t length = uint64_t(n * bytes);
  const uintptr_t p = reinterpret_cast<uintptr_t>(t.data_ptr());
  TVM_FFI_ICHECK(n == 0 || p != 0);
  TVM_FFI_ICHECK_EQ(p % alignment, 0) << "misaligned tensor view";
  TVM_FFI_ICHECK(length <= UINTPTR_MAX - p);
  return {p, p + static_cast<uintptr_t>(length), n};
}

void require_separate(Region a, Region b) {
  TVM_FFI_ICHECK(a.begin == a.end || b.begin == b.end || a.end <= b.begin || b.end <= a.begin)
      << "written tensor overlaps another argument";
}
}  // namespace

int64_t gqa_context_fp8_paged_sm90_plan_num_tasks(int64_t rows, int64_t batch) {
  check_rows_batch(rows, batch);
  const int64_t n = (rows + (BQ - 1) * batch) / BQ;
  TVM_FFI_ICHECK(n <= INT_MAX - 128);
  return n ? n : 1;
}

int64_t gqa_context_fp8_paged_sm90_plan_psplit(int64_t total_q, int64_t maxq, int64_t batch,
                                               int64_t columns) {
  check_rows_batch(total_q, batch);
  TVM_FFI_ICHECK(maxq >= 0 && maxq <= INT_MAX - (BQ - 1));
  check_columns(columns);
  if (maxq <= BQ) return 1;
  // The checked row and column envelopes bound both products in int64_t.
  constexpr int64_t bytes_per_row = int64_t(HQ) * DIMH * int64_t(sizeof(float));
  constexpr int64_t keys_per_part = int64_t(BN) * PART_TILES;
  constexpr int64_t budget = int64_t(3072) * 1024 * 1024;
  const int64_t per_split = total_q * bytes_per_row;
  const int64_t keys = columns * int64_t(PAGE);
  const int64_t key_cap = 1 + (keys - 1) / keys_per_part;
  int64_t cap = per_split ? budget / per_split : PART_SPLIT_MAX;
  if (cap > PART_SPLIT_MAX) cap = PART_SPLIT_MAX;
  if (cap > key_cap) cap = key_cap;
  return cap < 1 ? 1 : cap;
}

void gqa_context_fp8_paged_sm90_init(int64_t device_id) {
  TVM_FFI_ICHECK(device_id >= 0 && device_id <= INT_MAX);
  int count = 0;
  checked_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  TVM_FFI_ICHECK_LT(device_id, count);
  const int id = static_cast<int>(device_id);
  ffi::CUDADeviceGuard device_guard(id);
  cudaStreamCaptureStatus capture;
  checked_cuda(cudaStreamIsCapturing(get_stream(DLDevice{kDLCUDA, id}), &capture),
               "cudaStreamIsCapturing");
  TVM_FFI_ICHECK(capture == cudaStreamCaptureStatusNone) << "init must run outside graph capture";
  using Fn = decltype(&attn_kernel<0, false, 0>);
  const Fn kernels[] = {attn_kernel<0, false>, attn_kernel<1, false>, attn_kernel<2, false>,
                        attn_kernel<3, false>, attn_kernel<0, true>,  attn_kernel<1, true>,
                        attn_kernel<2, true>,  attn_kernel<3, true>};
  for (Fn fn : kernels) {
    checked_cuda(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes),
                 "cudaFuncSetAttribute");
  }
}

void gqa_context_fp8_paged_sm90_run(TensorView q, TensorView k, TensorView v, TensorView bt,
                                    TensorView sl, TensorView cu, TensorView qd, TensorView kd,
                                    TensorView vd, int64_t maxq, TensorView out, TensorView vt,
                                    TensorView po, TensorView pml, TensorView po2, TensorView pml2,
                                    TensorView tasks, int64_t psplit, TensorView guard_dec,
                                    TensorView guard_pre, TensorView guard_ext,
                                    TensorView repair_flags) {
  CHECK_DIM(3, q);
  CHECK_DIM(4, k);
  CHECK_DIM(4, v);
  CHECK_DIM(2, bt);
  CHECK_DIM(1, sl);
  CHECK_DIM(1, cu);
  CHECK_DIM(3, out);
  const int64_t rows = q.size(0), batch = sl.size(0), columns = bt.size(1);
  const int64_t ntiles = gqa_context_fp8_paged_sm90_plan_num_tasks(rows, batch);
  TVM_FFI_ICHECK(maxq >= 0 && maxq <= INT_MAX - (BQ - 1));
  TVM_FFI_ICHECK(psplit >= 1 && psplit <= PART_SPLIT_MAX);
  check_columns(columns);
  TVM_FFI_ICHECK_EQ(bt.size(0), batch);
  TVM_FFI_ICHECK_GE(cu.size(0), batch + 1);
  TVM_FFI_ICHECK_EQ(q.size(1), HQ);
  TVM_FFI_ICHECK_EQ(q.size(2), DIMH);
  TVM_FFI_ICHECK_EQ(out.size(0), rows);
  TVM_FFI_ICHECK_EQ(out.size(1), HQ);
  TVM_FFI_ICHECK_EQ(out.size(2), DIMH);
  for (auto cache : {k, v}) {
    TVM_FFI_ICHECK_EQ(cache.size(1), PAGE);
    TVM_FFI_ICHECK_EQ(cache.size(2), 1);
    TVM_FFI_ICHECK_EQ(cache.size(3), DIMH);
    TVM_FFI_ICHECK_EQ(cache.stride(3), 1);
    TVM_FFI_ICHECK_EQ(cache.stride(2), DIMH);
    TVM_FFI_ICHECK_EQ(cache.stride(1), DIMH);
    TVM_FFI_ICHECK_EQ(cache.stride(0), PAGE * DIMH);
  }

  // Counts in row/head records. rows is the Q/O launch extent, not a live prefix.
  const int64_t D = NSPLIT_MAX * batch * BQ * HQ;
  const int64_t F = psplit * rows * HQ;
  auto view = [&](TensorView t, DLDataType dtype, int align, int64_t minimum) -> Region {
    CHECK_CUDA(t);
    CHECK_DEVICE(q, t);
    CHECK_INPUT_TYPE(t, dtype);
    Region r = region(t, dtype.bits / 8, align);
    TVM_FFI_ICHECK(t.IsContiguous());
    TVM_FFI_ICHECK_GE(r.elements, minimum) << "tensor view too small";
    return r;
  };
  const Region inputs[] = {view(q, dl_float8_e4m3fn, 4, 0),  view(k, dl_float8_e4m3fn, 16, 0),
                           view(v, dl_float8_e4m3fn, 16, 0), view(bt, dl_int32, 4, 0),
                           view(sl, dl_int32, 4, batch),     view(cu, dl_int32, 4, batch + 1),
                           view(qd, dl_float32, 4, batch),   view(kd, dl_float32, 4, batch),
                           view(vd, dl_float32, 4, batch)};
  const Region vt_region = view(vt, dl_uint8, 16, 2048);
  TVM_FFI_ICHECK_EQ(vt_region.elements % 2048, 0);
  const int64_t pages = vt_region.elements / 2048;
  TVM_FFI_ICHECK_LE(pages, INT_MAX);
  TVM_FFI_ICHECK_GE(k.size(0), pages);
  TVM_FFI_ICHECK_GE(v.size(0), pages);
  const Region writes[] = {view(out, dl_bfloat16, 4, 0),
                           vt_region,
                           view(po, dl_float32, 16, D * DIMH),
                           view(pml, dl_float32, 8, 2 * D),
                           view(po2, dl_float32, 16, psplit > 1 ? F * DIMH : 0),
                           view(pml2, dl_float32, 8, psplit > 1 ? 2 * F : 0),
                           view(tasks, dl_int32, 8, 2 * ntiles),
                           view(guard_dec, dl_uint8, 4, 20 * D),
                           view(guard_pre, dl_uint8, 4, psplit > 1 ? 20 * F : 0),
                           view(guard_ext, dl_uint8, 4, 12 * batch),
                           view(repair_flags, dl_uint8, 1, rows * HQ)};
  for (size_t i = 0; i < sizeof(writes) / sizeof(writes[0]); ++i) {
    for (Region input : inputs) require_separate(writes[i], input);
    for (size_t j = 0; j < i; ++j) require_separate(writes[i], writes[j]);
  }

  const int L = int(rows), B = int(batch), NB = int(columns), S = int(psplit), N = int(ntiles);
  const bool wide = pages > int64_t(UINT32_MAX) / 2048;
  const uint8_t *qp = static_cast<const uint8_t*>(q.data_ptr()),
                *kp = static_cast<const uint8_t*>(k.data_ptr()),
                *vp = static_cast<const uint8_t*>(v.data_ptr());
  const int *table = static_cast<const int*>(bt.data_ptr()),
            *lens = static_cast<const int*>(sl.data_ptr()),
            *cum = static_cast<const int*>(cu.data_ptr());
  const float *qs = static_cast<const float*>(qd.data_ptr()),
              *ks = static_cast<const float*>(kd.data_ptr()),
              *vs = static_cast<const float*>(vd.data_ptr());
  auto* dst = static_cast<__nv_bfloat16*>(out.data_ptr());
  auto* transposed = static_cast<uint8_t*>(vt.data_ptr());
  auto* dec = static_cast<float*>(po.data_ptr());
  auto* ml = static_cast<float2*>(pml.data_ptr());
  auto* pre = static_cast<float*>(po2.data_ptr());
  auto* ml2 = static_cast<float2*>(pml2.data_ptr());
  auto* list = static_cast<int2*>(tasks.data_ptr());
  Guard g{static_cast<GState*>(guard_dec.data_ptr()), static_cast<GState*>(guard_pre.data_ptr()),
          static_cast<unsigned*>(guard_ext.data_ptr()),
          static_cast<uint8_t*>(repair_flags.data_ptr())};
  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaStream_t s = get_stream(q.device());
  checked_cuda(cudaMemsetAsync(g.ext, 0, size_t(batch * 12), s), "zero extrema");
  if (L) checked_cuda(cudaMemsetAsync(g.flags, 1, size_t(rows * HQ), s), "initialize repair flags");
  vt_build<<<int(pages), 128, 0, s>>>(vp, transposed, cum, list, B, N);
  checked_cuda(cudaGetLastError(), "vt_build");
  live_kv_summary<<<dim3((columns + KVSUM_PPB - 1) / KVSUM_PPB, B), 128, 0, s>>>(
      kp, vp, table, lens, cum, NB, g.ext);
  checked_cuda(cudaGetLastError(), "live_kv_summary");

#define ATTN_ARGS \
  qp, kp, transposed, table, lens, cum, qs, ks, vs, dst, dec, ml, NB, B, pre, ml2, L, S, list, g
#define LAUNCH_MODE(M, grid, block)                                     \
  do {                                                                  \
    if (wide)                                                           \
      attn_kernel<M, true><<<grid, block, kSmemBytes, s>>>(ATTN_ARGS);  \
    else                                                                \
      attn_kernel<M, false><<<grid, block, kSmemBytes, s>>>(ATTN_ARGS); \
    checked_cuda(cudaGetLastError(), "attn_kernel mode " #M);           \
  } while (0)
  // Live cu, not B and L, determines which requests need decode work.
  LAUNCH_MODE(3, dim3(NSPLIT_MAX, B), 128);
  LAUNCH_MODE(2, dim3(NSPLIT_MAX, B), NTHREAD);
  if (S > 1) {
    LAUNCH_MODE(1, dim3(N, 1, S), NTHREAD);
    combine_prefill<<<dim3(N, BQ), 256, 0, s>>>(pre, ml2, lens, cum, qs, ks, vs, dst, L, B, list, g,
                                                S);
    checked_cuda(cudaGetLastError(), "combine_prefill");
  } else {
    LAUNCH_MODE(0, dim3(N), NTHREAD);
  }
#undef LAUNCH_MODE
#undef ATTN_ARGS
  combine_kernel<<<dim3(BQ, B), 256, 0, s>>>(dec, ml, lens, cum, qs, ks, vs, dst, B, g);
  checked_cuda(cudaGetLastError(), "combine_kernel");
  checked_cuda(pr9576_repair::launch_repair_rows_fp64(qp, kp, vp, table, lens, cum, qs, ks, vs,
                                                      g.flags, dst, L, B, NB, s),
               "repair_rows_fp64");
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, gqa_context_fp8_paged_sm90_run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(init, gqa_context_fp8_paged_sm90_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(plan_psplit, gqa_context_fp8_paged_sm90_plan_psplit);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(plan_num_tasks, gqa_context_fp8_paged_sm90_plan_num_tasks);
