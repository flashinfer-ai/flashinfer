// SPDX-License-Identifier: Apache-2.0
#include "native_qk.cuh"
#include "tvm_ffi_utils.h"

namespace {
using tvm::ffi::Optional;
using tvm::ffi::TensorView;
namespace kernel = flashinfer::native_qk;

template <class T>
T* data(TensorView t, size_t alignment = alignof(T)) {
  const auto addr = reinterpret_cast<uintptr_t>(t.data_ptr()) + t.byte_offset();
  TVM_FFI_ICHECK_EQ(addr % alignment, 0) << "Misaligned tensor storage";
  return reinterpret_cast<T*>(addr);
}

template <int N>
cudaError_t dispatch(const kernel::Params& p, int tokens, cudaStream_t stream, bool fp4_pv) {
  return fp4_pv ? kernel::launch<N, true>(p, tokens, stream)
                : kernel::launch<N, false>(p, tokens, stream);
}

void run_impl(TensorView q, TensorView kv, TensorView indices, Optional<TensorView> lengths,
              TensorView out, Optional<TensorView> lse, Optional<TensorView> workspace,
              double sm_scale, int64_t splits, bool fp4_pv, int64_t prefix) {
  CHECK_INPUT(q);
  TVM_FFI_ICHECK(q.dtype() == dl_bfloat16 || q.dtype() == dl_float8_e4m3fn)
      << "q must be bfloat16 or float8_e4m3fn";
  CHECK_CUDA(kv);
  CHECK_INPUT_TYPE(kv, dl_uint8);
  CHECK_CUDA(indices);
  CHECK_INPUT_TYPE(indices, dl_int32);
  CHECK_INPUT_AND_TYPE(out, dl_bfloat16);
  CHECK_DEVICE(q, kv);
  CHECK_DEVICE(q, indices);
  CHECK_DEVICE(q, out);
  CHECK_DIM(3, q);
  TVM_FFI_ICHECK(kv.ndim() == 2 || kv.ndim() == 3);
  CHECK_DIM(2, indices);
  CHECK_DIM(3, out);
  const int64_t t = q.size(0), h = q.size(1);
  TVM_FFI_ICHECK_LE(t, INT32_MAX);
  TVM_FFI_ICHECK(h == 12 || h == 16 || h == 64 || h == 96 || h == 128);
  TVM_FFI_ICHECK(q.size(2) == 576 && kv.size(-1) == 352 && kv.stride(-1) == 1);
  TVM_FFI_ICHECK(indices.size(0) == t && indices.size(1) == kernel::kTopK);
  // The DLPack fallback can report stride 1 for any singleton dimension.
  TVM_FFI_ICHECK(indices.stride(1) == 1 && (t <= 1 || indices.stride(0) >= kernel::kTopK));
  TVM_FFI_ICHECK(out.size(0) == t && out.size(1) == h && out.size(2) == kernel::kValue);
  TVM_FFI_ICHECK(splits == 1 || splits == 2 || splits == 3 || splits == 4 || splits == 6 ||
                 splits == 8 || splits == 16);
  if (prefix) {
    TVM_FFI_ICHECK(fp4_pv && (h == 12 || h == 96) && splits == 2);
    TVM_FFI_ICHECK(prefix >= 148 && prefix < t && t - prefix <= INT32_MAX - t);
    TVM_FFI_ICHECK(t - prefix >= 50 && t - prefix <= 74);
  }
  if (t == 0) return;

  kernel::Params p{};
  p.prefix = static_cast<int>(prefix);
  p.q = data<const uint8_t>(q, 16);
  p.q_fp8 = q.dtype() == dl_float8_e4m3fn;
  p.kv = data<const uint8_t>(kv, 16);
  p.indices = data<const int32_t>(indices);
  p.out = data<__nv_bfloat16>(out, 16);
  p.index_stride = indices.stride(0);
  if (kv.ndim() == 3) {
    TVM_FFI_ICHECK(kv.size(1) > 0 && kv.size(1) <= INT32_MAX);
    TVM_FFI_ICHECK(kv.size(1) == 1 || kv.stride(1) == 352);
    if (kv.size(0) > 1) {
      TVM_FFI_ICHECK(kv.stride(0) >= kv.size(1) * 352 && kv.stride(0) % 16 == 0);
    }
    p.page_size = static_cast<int>(kv.size(1));
    p.page_stride = kv.stride(0);  // uint8 KV strides are in bytes
    p.capacity = kv.size(0) * kv.size(1);
  } else {
    TVM_FFI_ICHECK(kv.size(0) <= 1 || kv.stride(0) == 352);
    p.capacity = kv.size(0);
  }
  p.heads = static_cast<int>(h);
  p.splits = static_cast<int>(splits);
  p.scale_log2 = static_cast<float>(sm_scale) * kernel::kLog2E;
  if (lengths.has_value()) {
    auto len = lengths.value();
    CHECK_INPUT_AND_TYPE(len, dl_int32);
    CHECK_DEVICE(q, len);
    CHECK_DIM(1, len);
    TVM_FFI_ICHECK_EQ(len.size(0), t);
    p.lengths = data<const int32_t>(len);
  }
  if (lse.has_value()) {
    auto stats = lse.value();
    CHECK_INPUT_AND_TYPE(stats, dl_float32);
    CHECK_DEVICE(q, stats);
    CHECK_DIM(2, stats);
    TVM_FFI_ICHECK(stats.size(0) == t && stats.size(1) == h);
    p.lse = data<float>(stats);
  }
  if (splits > 1) {
    TVM_FFI_ICHECK(workspace.has_value());
    auto buffer = workspace.value();
    CHECK_INPUT_AND_TYPE(buffer, dl_uint8);
    CHECK_DEVICE(q, buffer);
    CHECK_DIM(1, buffer);
    int64_t parts = (t - prefix) * h * splits;
    TVM_FFI_ICHECK_GE(buffer.size(0), parts * (kernel::kValue * 2 + 8));
    p.partial = data<__nv_bfloat16>(buffer, 16);
    p.maxima = reinterpret_cast<float*>(p.partial + parts * kernel::kValue);
    p.masses = p.maxima + parts;
  }
  tvm::ffi::CUDADeviceGuard guard(q.device().device_id);
  auto stream = get_stream(q.device());
  // At low occupancy a narrower head tile trades redundant KV reads for
  // parallelism. Once a full wave is available, share the gather across heads.
  cudaError_t status;
  if (h <= 16) {
    status = dispatch<16>(p, t, stream, fp4_pv);
  } else if (h == 96) {
    // Aim for one wave on 148 SMs, keeping a whole number of head tiles.
    if (t == 1 && splits == 16) {
      status = dispatch<16>(p, t, stream, fp4_pv);
    } else if (t * splits <= 48) {
      status = dispatch<32>(p, t, stream, fp4_pv);
    } else if (t * splits <= 74) {
      status = dispatch<48>(p, t, stream, fp4_pv);
    } else {
      status = dispatch<96>(p, t, stream, fp4_pv);
    }
  } else {
    status = dispatch<64>(p, t, stream, fp4_pv);
  }
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
}
void run(TensorView q, TensorView kv, TensorView indices, Optional<TensorView> lengths,
         TensorView out, Optional<TensorView> lse, Optional<TensorView> workspace, double sm_scale,
         int64_t splits, bool fp4_pv) {
  run_impl(q, kv, indices, lengths, out, lse, workspace, sm_scale, splits, fp4_pv, 0);
}

void run_mixed(TensorView q, TensorView kv, TensorView indices, Optional<TensorView> lengths,
               TensorView out, Optional<TensorView> lse, TensorView workspace, double sm_scale,
               int64_t prefix) {
  TVM_FFI_ICHECK(prefix > 0);
  run_impl(q, kv, indices, lengths, out, lse, workspace, sm_scale, 2, true, prefix);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_mixed, run_mixed);
