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

void encode_raw_v(TensorView v, TensorView codes, TensorView scale) {
  CHECK_INPUT_AND_TYPE(v, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(codes, dl_uint8);
  CHECK_INPUT_AND_TYPE(scale, dl_float32);
  CHECK_DEVICE(v, codes);
  CHECK_DEVICE(v, scale);
  TVM_FFI_ICHECK(v.numel() > 0 && v.numel() % 2048 == 0 && v.numel() / 2048 <= INT_MAX);
  TVM_FFI_ICHECK_EQ(codes.numel(), v.numel());
  TVM_FFI_ICHECK_EQ(scale.numel(), 1);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(v.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(codes.data_ptr()) % 8, 0);
  ffi::CUDADeviceGuard guard(v.device().device_id);
  auto stream = get_stream(v.device());
  auto src = static_cast<const Vector*>(v.data_ptr());
  auto dst = static_cast<uint2*>(codes.data_ptr());
  auto s = static_cast<float*>(scale.data_ptr());
  check_cuda(cudaMemsetAsync(s, 0, sizeof(float), stream));
  int grid = v.numel() / 2048;
  raw_v_kernel<true><<<grid, 256, 0, stream>>>(src, dst, s);
  check_cuda(cudaGetLastError());
  raw_v_kernel<false><<<grid, 256, 0, stream>>>(src, dst, s);
  check_cuda(cudaGetLastError());
}

template <bool SkipMass, bool SkipMean>
void launch(Params p, int bh, cudaStream_t stream) {
  check_cuda(cudaFuncSetAttribute(sparse_kernel<SkipMass, SkipMean>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared)));
  sparse_kernel<SkipMass, SkipMean><<<dim3(p.blocks, bh), 256, sizeof(Shared), stream>>>(p);
  check_cuda(cudaGetLastError());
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
           static_cast<uint8_t*>(k.data_ptr()),
           static_cast<uint8_t*>(qs.data_ptr()),
           static_cast<uint8_t*>(ks.data_ptr()),
           static_cast<uint8_t*>(v.data_ptr()),
           static_cast<bf16*>(mean.data_ptr()),
           static_cast<float*>(sc.data_ptr()),
           static_cast<float*>(vs.data_ptr()),
           static_cast<int*>(ids.data_ptr()),
           static_cast<bf16*>(out.data_ptr()),
           static_cast<float*>(lse.data_ptr()),
           int(n),
           int(h),
           int(keep)};
  auto fn = skip_mass ? (skip_mean ? launch<true, true> : launch<true, false>)
                      : (skip_mean ? launch<false, true> : launch<false, false>);
  fn(p, b * h, get_stream(ids.device()));
}
}  // namespace
}  // namespace flashinfer::deco_bsa

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, flashinfer::deco_bsa::run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(encode_raw_v, flashinfer::deco_bsa::encode_raw_v);
