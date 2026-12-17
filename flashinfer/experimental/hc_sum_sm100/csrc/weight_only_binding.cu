// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <initializer_list>

#include "tvm_ffi_utils.h"
#include "weight_only.cuh"
#include "weight_only_down_nt.cuh"
#include "weight_only_up.cuh"

namespace {
constexpr int H = HC_HIDDEN;
constexpr DLDataType kUInt8{kDLUInt, 8, 1};

void check(TensorView t, DLDataType dtype, std::initializer_list<int64_t> shape, TensorView like) {
  CHECK_INPUT(t);
  CHECK_DEVICE(t, like);
  TVM_FFI_ICHECK_EQ(t.ndim(), shape.size());
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(t.dtype()), encode_dlpack_dtype(dtype));
  int i = 0;
  for (auto extent : shape) TVM_FFI_ICHECK_EQ(t.size(i++), extent);
}

// legacy selects the register-ring kernel; otherwise the cluster kernel with
// every token tile in one CTA, which falls back to it for H > 11264 or when a
// 16-CTA cluster cannot be scheduled. Outputs agree up to FP32 summation order.
void down_impl(bool legacy, TensorView r, TensorView sums, TensorView q, TensorView scale,
               TensorView z, TensorView alpha, int64_t lowrank, double eps) {
  CHECK_DIM(2, r);
  CHECK_DIM(3, q);
  CHECK_DIM(2, z);
  const auto rows = r.size(0);
  TVM_FFI_ICHECK_LE(rows, flashinfer::hc_sum::w8a16::down_nt::small_rows_cap<H>());
  TVM_FFI_ICHECK_GT(lowrank, 0);
  TVM_FFI_ICHECK_LT(lowrank, int64_t(1) << 31);
  const auto npad = q.size(1);
  TVM_FFI_ICHECK_GE(npad, lowrank + 4);
  TVM_FFI_ICHECK_LT(npad, int64_t(1) << 31);
  TVM_FFI_ICHECK_GE(z.size(1), lowrank);
  TVM_FFI_ICHECK_LT(z.size(1), int64_t(1) << 31);
  check(r, dl_bfloat16, {rows, 4 * H}, r);
  check(sums, dl_float32, {rows, 4}, r);
  check(q, kUInt8, {4, npad, H}, r);
  check(scale, dl_float32, {4, npad}, r);
  check(z, dl_bfloat16, {rows, z.size(1)}, r);
  check(alpha, dl_float32, {rows, 4}, r);
  if (!rows) return;
  ffi::CUDADeviceGuard guard(r.device().device_id);
  const auto launch = legacy ? flashinfer::hc_sum::w8a16::down_nt::launch_fallback<H>
                             : flashinfer::hc_sum::w8a16::down_nt::launch_down<H>;
  TVM_FFI_ICHECK_EQ(
      launch(static_cast<const nv_bfloat16*>(r.data_ptr()),
             static_cast<const float*>(sums.data_ptr()), static_cast<const uint8_t*>(q.data_ptr()),
             static_cast<const float*>(scale.data_ptr()), static_cast<nv_bfloat16*>(z.data_ptr()),
             static_cast<float*>(alpha.data_ptr()), rows, lowrank, npad, z.size(1), eps,
             get_stream(r.device())),
      cudaSuccess);
}

void down(TensorView r, TensorView sums, TensorView q, TensorView scale, TensorView z,
          TensorView alpha, int64_t lowrank, double eps) {
  down_impl(false, r, sums, q, scale, z, alpha, lowrank, eps);
}

void down_legacy(TensorView r, TensorView sums, TensorView q, TensorView scale, TensorView z,
                 TensorView alpha, int64_t lowrank, double eps) {
  down_impl(true, r, sums, q, scale, z, alpha, lowrank, eps);
}

// legacy selects the register-fed kernel; otherwise the shared-memory staging
// kernel, which falls back to it outside its L envelope. Outputs are identical.
void up_impl(bool legacy, TensorView z, TensorView q, TensorView scale, TensorView r,
             TensorView norm, TensorView sums, TensorView mixed, TensorView next_sums,
             int64_t lowrank, double eps) {
  CHECK_DIM(2, r);
  CHECK_DIM(3, q);
  CHECK_DIM(2, z);
  const auto rows = r.size(0), weight_stride = q.size(2);
  TVM_FFI_ICHECK_LE(rows, legacy ? 24 : flashinfer::hc_sum::w8a16::smem_up::kMaxSmallRows);
  TVM_FFI_ICHECK_GT(lowrank, 0);
  TVM_FFI_ICHECK_LT(lowrank, int64_t(1) << 31);
  TVM_FFI_ICHECK_GE(weight_stride, lowrank);
  TVM_FFI_ICHECK_LT(weight_stride, int64_t(1) << 31);
  TVM_FFI_ICHECK_GE(z.size(1), lowrank);
  TVM_FFI_ICHECK_LT(z.size(1), int64_t(1) << 31);
  check(r, dl_bfloat16, {rows, 4 * H}, r);
  check(z, dl_bfloat16, {rows, z.size(1)}, r);
  check(q, kUInt8, {4, H, weight_stride}, r);
  check(scale, dl_float32, {4, H}, r);
  check(norm, dl_bfloat16, {H, 4}, r);
  check(sums, dl_float32, {rows, 4}, r);
  check(mixed, dl_bfloat16, {rows, H}, r);
  check(next_sums, dl_float32, {rows, 4}, r);
  if (!rows) return;
  ffi::CUDADeviceGuard guard(r.device().device_id);
  const auto launch = legacy ? flashinfer::hc_sum::w8a16::launch_up<H>
                             : flashinfer::hc_sum::w8a16::smem_up::launch_up<H>;
  TVM_FFI_ICHECK_EQ(
      launch(static_cast<const nv_bfloat16*>(z.data_ptr()),
             static_cast<const uint8_t*>(q.data_ptr()), static_cast<const float*>(scale.data_ptr()),
             static_cast<const nv_bfloat16*>(r.data_ptr()),
             static_cast<const nv_bfloat16*>(norm.data_ptr()),
             static_cast<const float*>(sums.data_ptr()),
             static_cast<nv_bfloat16*>(mixed.data_ptr()), static_cast<float*>(next_sums.data_ptr()),
             rows, lowrank, z.size(1), weight_stride, eps, get_stream(r.device())),
      cudaSuccess);
}

void up(TensorView z, TensorView q, TensorView scale, TensorView r, TensorView norm,
        TensorView sums, TensorView mixed, TensorView next_sums, int64_t lowrank, double eps) {
  up_impl(false, z, q, scale, r, norm, sums, mixed, next_sums, lowrank, eps);
}

void up_legacy(TensorView z, TensorView q, TensorView scale, TensorView r, TensorView norm,
               TensorView sums, TensorView mixed, TensorView next_sums, int64_t lowrank,
               double eps) {
  up_impl(true, z, q, scale, r, norm, sums, mixed, next_sums, lowrank, eps);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(down, down);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(down_legacy, down_legacy);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(up, up);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(up_legacy, up_legacy);
