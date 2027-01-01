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

#include "sparse_deco.cuh"
#include "tvm_ffi_utils.h"

namespace flashinfer::deco_bsa {
namespace {

void check_cuda(cudaError_t err) {
  TVM_FFI_ICHECK(err == cudaSuccess) << "sparse DeCo: " << cudaGetErrorString(err);
}

template <bool SkipMass, bool SkipMean, bool Paired = false, bool Tagged = !kSm103 && !SkipMass>
void launch(Params p, int bh, cudaStream_t stream) {
  using Storage = Shared<kPerLane<SkipMass, SkipMean, Paired>>;
  check_cuda(cudaFuncSetAttribute(sparse_kernel<SkipMass, SkipMean, Paired, Tagged>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Storage)));
  sparse_kernel<SkipMass, SkipMean, Paired, Tagged>
      <<<dim3(p.blocks, bh), kThreads<Paired>, sizeof(Storage), stream>>>(p);
  check_cuda(cudaGetLastError());
}

void encode_tile(CUtensorMap& map, TensorView tensor, int heads, int64_t tokens) {
  static const auto encode = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult status;
    check_cuda(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000,
                                                cudaEnableDefault, &status));
    TVM_FFI_ICHECK(status == cudaDriverEntryPointSuccess && ptr);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  cuuint64_t dims[] = {128, cuuint64_t(heads), cuuint64_t(tokens)};
  cuuint64_t strides[] = {128, cuuint64_t(heads) * 128};
  cuuint32_t box[] = {128, 1, 128}, steps[] = {1, 1, 1};
  auto status = encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, tensor.data_ptr(), dims, strides,
                       box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK_EQ(status, CUDA_SUCCESS);
}

void run(TensorView q, TensorView k, TensorView qs, TensorView ks, TensorView v, TensorView mean,
         TensorView sc, TensorView vs, TensorView ids, TensorView out, TensorView lse,
         bool skip_mass, bool skip_mean) {
  CHECK_INPUT_AND_TYPE(ids, dl_int32);
  CHECK_DIM(4, ids);
  int64_t b = ids.size(0), h = ids.size(1), n = ids.size(2), keep = ids.size(3);
  TVM_FFI_ICHECK(b > 0 && h > 0 && b <= 65535 / h && n > 0 && n <= INT_MAX / 128 && keep > 0 &&
                 keep <= n);
  auto check = [&](TensorView x, DLDataType dtype, int64_t count) {
    CHECK_INPUT_AND_TYPE(x, dtype);
    CHECK_DEVICE(x, ids);
    TVM_FFI_ICHECK_EQ(x.numel(), count);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16, 0);
  };
  int64_t tiles = b * h * n;
  for (auto x : {q, k, v}) check(x, dl_uint8, tiles * 128 * 128);
  for (auto x : {qs, ks}) check(x, dl_uint8, tiles * 1536);
  for (auto x : {sc, vs}) check(x, dl_float32, 1);
  check(mean, dl_bfloat16, tiles * 128);
  check(out, dl_bfloat16, tiles * 128 * 128);
  check(lse, dl_float32, tiles * 128);
  ffi::CUDADeviceGuard guard(ids.device().device_id);
  Params p{static_cast<uint8_t*>(q.data_ptr()),
           static_cast<uint8_t*>(qs.data_ptr()),
           static_cast<uint8_t*>(ks.data_ptr()),
           static_cast<bf16*>(mean.data_ptr()),
           static_cast<float*>(sc.data_ptr()),
           static_cast<float*>(vs.data_ptr()),
           static_cast<int*>(ids.data_ptr()),
           static_cast<bf16*>(out.data_ptr()),
           static_cast<float*>(lse.data_ptr()),
           int(n),
           int(h),
           int(keep)};
  TVM_FFI_ICHECK_LE(b * n * 128, INT_MAX);
  encode_tile(p.k_map, k, h, b * n * 128);
  encode_tile(p.v_map, v, h, b * n * 128);
  auto fn = skip_mass ? (skip_mean ? launch<true, true> : launch<true, false>)
                      : (skip_mean ? launch<false, true> : launch<false, false>);
  // On SM100, one issuer for K and V improves sustained throughput on
  // long, independently permuted single-head inputs. Keep both optional
  // approximations and native multi-head layouts on their original paths.
  if constexpr (!kSm103) {
    if (b >= 8 && h == 1 && n >= 3072 && !skip_mass && !skip_mean) fn = launch<false, false, true>;
  } else if (!skip_mass && !skip_mean && h == 1 && (b == 1 || (b == 8 && n < 2560))) {
    // On SM103 a tagged row maximum reduces synchronization for one head.
    // For long batches the original per-warp handoff is faster.
    fn = launch<false, false, false, true>;
  }
  fn(p, b * h, get_stream(ids.device()));
}
}  // namespace
}  // namespace flashinfer::deco_bsa

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, flashinfer::deco_bsa::run);
