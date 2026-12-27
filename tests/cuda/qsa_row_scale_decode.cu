// Test-only: the production E4M3 row-scale decode of the QSA kernel over arbitrary (code, scale)
// pairs. Each thread decodes four E4M3 codes with one FP32 scale and stores the two BF16 pairs the
// MMA would consume.
#include <flashinfer/attention/qsa_sparse_paged.cuh>

#include "tvm_ffi_utils.h"

namespace qsa = flashinfer::qsa_sparse_paged;

__global__ void decode_kernel(const uint32_t* codes, const uint32_t* scales, uint32_t* out,
                              int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const qsa::RowScale scale = qsa::make_row_scale(scales[i]);
  uint2 d = qsa::dequant_e4m3x4_row_scaled<false>(codes[i], scale);
  if (scale.b == qsa::kUnitScalePair) {
    // A warp whose rows all have b == 1 decodes with one multiply: it must give the same pairs. A
    // difference becomes an all-ones output that no reference matches.
    const uint2 single = qsa::dequant_e4m3x4_row_scaled<true>(codes[i], scale);
    if (single.x != d.x || single.y != d.y) d = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
  }
  out[2 * i] = d.x;
  out[2 * i + 1] = d.y;
}

// codes: uint32 [n] (four E4M3 codes each), scales: uint32 [n] (FP32 bits), out: uint32 [n, 2].
void decode(tvm::ffi::TensorView codes, tvm::ffi::TensorView scales, tvm::ffi::TensorView out) {
  CHECK_INPUT(codes);
  CHECK_INPUT(scales);
  CHECK_INPUT(out);
  CHECK_DEVICE(codes, scales);
  CHECK_DEVICE(codes, out);
  const int64_t n = codes.size(0);
  TVM_FFI_ICHECK(codes.ndim() == 1 && scales.ndim() == 1 && scales.size(0) == n &&
                 out.ndim() == 2 && out.size(0) == n && out.size(1) == 2);
  TVM_FFI_ICHECK(codes.dtype().code == kDLInt && codes.dtype().bits == 32 &&
                 scales.dtype().code == kDLInt && scales.dtype().bits == 32 &&
                 out.dtype().code == kDLInt && out.dtype().bits == 32);
  tvm::ffi::CUDADeviceGuard device_guard(codes.device().device_id);
  if (n == 0) return;
  constexpr int kThreads = 256;
  decode_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, get_stream(codes.device())>>>(
      static_cast<const uint32_t*>(codes.data_ptr()),
      static_cast<const uint32_t*>(scales.data_ptr()), static_cast<uint32_t*>(out.data_ptr()), n);
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(decode, decode);
