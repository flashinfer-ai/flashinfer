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

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <flashinfer/vec_dtypes.cuh>

#include "tvm_ffi_utils.h"

namespace {

inline bool byte_elems(const TensorView& t) { return t.dtype().bits * t.dtype().lanes == 8; }

inline bool aligned(const TensorView& t, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) & (a - 1)) == 0;
}

inline bool transposed_2d(const TensorView& t) {
  return t.ndim() == 2 && (t.size(0) == 1 || t.stride(0) == 1) &&
         (t.size(1) == 1 || t.stride(1) == t.size(0));
}

inline int64_t align_up_256(int64_t bytes) { return (bytes + 255) & ~int64_t{255}; }

// Exact software E4M3 -> FP32 (matches tensorrt_llm::kernels::e4m3_to_fp32_sw).
__device__ __forceinline__ float e4m3_to_fp32_sw(uint8_t v) {
  float f;  // exponent and mantissa in FP32 places times 2^120, not FTZ (subnormal codes)
  asm("mul.rn.f32 %0, %1, 0f7B800000;" : "=f"(f) : "f"(__uint_as_float((v & 0x7Fu) << 20)));
  return (v & 0x7Fu) == 0x7Fu ? __uint_as_float(0x7FFFFFFFu)
                              : __uint_as_float(__float_as_uint(f) | (v & 0x80u) << 24);
}

__device__ __forceinline__ void restore_nvfp4x8_bf16(uint32_t codes, __nv_bfloat162 s2,
                                                     uint32_t* out) {
  flashinfer::e2m1x8_to_bf16x8(codes, out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162& v = reinterpret_cast<__nv_bfloat162&>(out[i]);
    v = __hmul2(v, s2);
  }
}

// Restores NVFP4 [rows, K/2] with 128x4-swizzled E4M3 block scales (1 scale per 16 values)
// into contiguous BF16 [rows, K] in standard linear K order.
// Callers must pass row-aligned slices (row_offset % 128 == 0) so x_sf starts on a 128-row tile.
__global__ void dequant_nvfp4_128x4_bf16_kernel(const uint8_t* __restrict__ x_fp4,
                                                const uint8_t* __restrict__ x_sf,
                                                __nv_bfloat16* __restrict__ out, int64_t rows,
                                                int64_t kb, int64_t nka) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= kb) return;
  const int64_t g_hi = g >> 2;
  const int64_t g_lo = g & 3;
  for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const int64_t sf_idx =
        ((r >> 7) * nka + g_hi) * 512 + ((r & 31) << 4) + (((r & 127) >> 5) << 2) + g_lo;
    const uint8_t sf = __ldg(x_sf + sf_idx);
    const float sf_f = e4m3_to_fp32_sw(sf);
    const uint32_t sf_bits = __float_as_uint(sf_f);
    const uint16_t sf_bf16 =
        static_cast<uint16_t>((sf_bits + 0x7FFFu + ((sf_bits >> 16) & 1u)) >> 16);
    const uint32_t s2_bits =
        static_cast<uint32_t>(sf_bf16) | (static_cast<uint32_t>(sf_bf16) << 16);
    const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&s2_bits);

    const int64_t blk_idx = r * kb + g;
    const uint2 codes = __ldg(reinterpret_cast<const uint2*>(x_fp4) + blk_idx);
    uint4 o0, o1;
    restore_nvfp4x8_bf16(codes.x, s2, reinterpret_cast<uint32_t*>(&o0));
    restore_nvfp4x8_bf16(codes.y, s2, reinterpret_cast<uint32_t*>(&o1));
    uint4* dst = reinterpret_cast<uint4*>(out) + blk_idx * 2;
    dst[0] = o0;
    dst[1] = o1;
  }
}

void launch_dequant(const uint8_t* x_fp4, const uint8_t* x_sf, __nv_bfloat16* out, int64_t rows,
                    int64_t k, cudaStream_t stream) {
  const int64_t kb = k / 16;
  if (rows == 0 || kb == 0) return;
  const int64_t nka = (k + 63) / 64;
  constexpr int kThreads = 256;
  const dim3 grid(static_cast<unsigned int>((kb + kThreads - 1) / kThreads),
                  static_cast<unsigned int>(std::min<int64_t>(rows, 65535)));
  dequant_nvfp4_128x4_bf16_kernel<<<grid, kThreads, 0, stream>>>(x_fp4, x_sf, out, rows, kb, nka);
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "dequant_nvfp4_128x4_bf16_kernel launch failed: " << cudaGetErrorString(err);
}

struct StreamGuard {
  cublasHandle_t handle;
  cudaStream_t prev = nullptr;
  bool changed = false;
  StreamGuard(cublasHandle_t h, cudaStream_t next) : handle(h) {
    cublasStatus_t s1 = cublasGetStream(handle, &prev);
    TVM_FFI_ICHECK(s1 == CUBLAS_STATUS_SUCCESS) << "cublasGetStream failed: " << (int)s1;
    if (prev != next) {
      cublasStatus_t s2 = cublasSetStream(handle, next);
      TVM_FFI_ICHECK(s2 == CUBLAS_STATUS_SUCCESS) << "cublasSetStream failed: " << (int)s2;
      changed = true;
    }
  }
  ~StreamGuard() {
    if (changed) (void)cublasSetStream(handle, prev);
  }
};

struct PointerModeGuard {
  cublasHandle_t handle;
  cublasPointerMode_t prev = CUBLAS_POINTER_MODE_HOST;
  PointerModeGuard(cublasHandle_t h, cublasPointerMode_t next) : handle(h) {
    cublasStatus_t s1 = cublasGetPointerMode(handle, &prev);
    TVM_FFI_ICHECK(s1 == CUBLAS_STATUS_SUCCESS) << "cublasGetPointerMode failed: " << (int)s1;
    if (prev != next) {
      cublasStatus_t s2 = cublasSetPointerMode(handle, next);
      TVM_FFI_ICHECK(s2 == CUBLAS_STATUS_SUCCESS) << "cublasSetPointerMode failed: " << (int)s2;
    }
  }
  ~PointerModeGuard() { (void)cublasSetPointerMode(handle, prev); }
};

struct MathModeGuard {
  cublasHandle_t handle;
  cublasMath_t prev = CUBLAS_DEFAULT_MATH;
  bool changed = false;
  MathModeGuard(cublasHandle_t h, bool disallow_rpr) : handle(h) {
    if (!disallow_rpr) return;
    cublasStatus_t s1 = cublasGetMathMode(handle, &prev);
    TVM_FFI_ICHECK(s1 == CUBLAS_STATUS_SUCCESS) << "cublasGetMathMode failed: " << (int)s1;
    auto next = static_cast<cublasMath_t>(prev | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
    if (next != prev) {
      cublasStatus_t s2 = cublasSetMathMode(handle, next);
      TVM_FFI_ICHECK(s2 == CUBLAS_STATUS_SUCCESS) << "cublasSetMathMode failed: " << (int)s2;
      changed = true;
    }
  }
  ~MathModeGuard() {
    if (changed) (void)cublasSetMathMode(handle, prev);
  }
};

// Reuses `workspace` only outside CUDA graph capture (same rule as w4a16_moe_sm80.cu).
char* get_scratch(const tvm::ffi::Optional<TensorView>& workspace, DLDevice dev, int64_t bytes,
                  ffi::Tensor& own, cudaStream_t st) {
  if (workspace.has_value()) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t query = cudaStreamIsCapturing(st, &capture);
    TVM_FFI_ICHECK(query == cudaSuccess)
        << "mm_fp4_dequant_cublas_sm8x: cudaStreamIsCapturing failed: "
        << cudaGetErrorString(query);
    const TensorView ws = workspace.value();
    if (capture == cudaStreamCaptureStatusNone && ws.device().device_type == dev.device_type &&
        ws.device().device_id == dev.device_id && byte_elems(ws) && ws.IsContiguous() &&
        aligned(ws, 256) && ws.numel() >= bytes) {
      return static_cast<char*>(ws.data_ptr());
    }
  }
  own = alloc_tensor({bytes}, dl_uint8, dev);
  return static_cast<char*>(own.data_ptr());
}

}  // namespace

// SM80 NVFP4 dense GEMM via BF16 dequantization + cuBLAS BF16 Tensor Core GEMM (FP32 compute).
// Operands match mm_fp4:
//   a: [M, K/2] row-major packed NVFP4 (uint8 / float4_e2m1fn_x2)
//   b: [K/2, N] column-major packed NVFP4 (transpose of [N, K/2] row-major weights)
//   a_sf, b_sf: 128x4-swizzled E4M3 scales (contiguous or 2D transpose-contiguous)
//   alpha, beta_zero: CUDA FP32 scalar device pointers
//   out: [M, N] BF16 contiguous, 16 B aligned, N % 8 == 0
//   n_chunk_rows: positive multiple of 128 bounding the weight dequantization workspace
// Returns false (launching nothing) when operand layout or alignment needs normalization.
// Note: `cublas_handle` is passed from `torch.cuda.current_blas_handle()`, sharing the
// toolkit's `libcublas` (`-lcublas`, same precedent as FlashInfer's cublaslt modules).
// Transient `a_ws` (M * K * 2 bytes) matches `w4a16_moe_sm80_mm_fp4`'s existing BF16 `act`
// buffer; the net workspace delta over `Sm8xMmFp4Runner` is bounded by `w_ws` (<= 128 MiB).
bool mm_fp4_dequant_cublas_sm8x(TensorView a, TensorView b, TensorView a_sf, TensorView b_sf,
                                TensorView alpha, TensorView beta_zero, TensorView out,
                                int64_t cublas_handle, int64_t n_chunk_rows,
                                bool disallow_reduced_precision_reduction,
                                tvm::ffi::Optional<TensorView> workspace) {
  CHECK_CUDA(a);
  CHECK_CUDA(b);
  CHECK_CUDA(a_sf);
  CHECK_CUDA(b_sf);
  CHECK_CUDA(alpha);
  CHECK_CUDA(beta_zero);
  CHECK_CUDA(out);
  TVM_FFI_ICHECK(a.ndim() == 2 && b.ndim() == 2 && out.ndim() == 2)
      << "mm_fp4_dequant_cublas_sm8x: expected 2D a, b, out";
  TVM_FFI_ICHECK(a.size(1) == b.size(0)) << "mm_fp4_dequant_cublas_sm8x: K mismatch";
  TVM_FFI_ICHECK(out.size(0) == a.size(0) && out.size(1) == b.size(1))
      << "mm_fp4_dequant_cublas_sm8x: out shape mismatch";
  TVM_FFI_ICHECK(out.dtype() == dl_bfloat16) << "mm_fp4_dequant_cublas_sm8x: out must be bfloat16";
  TVM_FFI_ICHECK(alpha.dtype() == dl_float32 && alpha.numel() == 1 && alpha.IsContiguous())
      << "mm_fp4_dequant_cublas_sm8x: alpha must be contiguous float32 scalar";
  TVM_FFI_ICHECK(beta_zero.dtype() == dl_float32 && beta_zero.numel() == 1 &&
                 beta_zero.IsContiguous())
      << "mm_fp4_dequant_cublas_sm8x: beta_zero must be contiguous float32 scalar";
  TVM_FFI_ICHECK(n_chunk_rows > 0 && n_chunk_rows % 128 == 0)
      << "mm_fp4_dequant_cublas_sm8x: n_chunk_rows must be positive multiple of 128";
  TVM_FFI_ICHECK(cublas_handle != 0) << "mm_fp4_dequant_cublas_sm8x: null cublas handle";

  const int64_t M = a.size(0);
  const int64_t kh = a.size(1);
  const int64_t K = kh * 2;
  const int64_t N = b.size(1);
  if (M == 0 || N == 0) return true;
  TVM_FFI_ICHECK(K % 32 == 0) << "mm_fp4_dequant_cublas_sm8x: K must be multiple of 32";

  if (!byte_elems(a) || !a.IsContiguous() || !aligned(a, 16) || !byte_elems(b) ||
      !(kh == 1 || b.stride(0) == 1) || !(N == 1 || b.stride(1) == kh) || !aligned(b, 16) ||
      !byte_elems(a_sf) || !(a_sf.IsContiguous() || transposed_2d(a_sf)) || !aligned(a_sf, 4) ||
      !byte_elems(b_sf) || !(b_sf.IsContiguous() || transposed_2d(b_sf)) || !aligned(b_sf, 16) ||
      N % 8 != 0 || !out.IsContiguous() || !aligned(out, 16)) {
    return false;
  }

  const int64_t nka = (K + 63) / 64;
  const int64_t a_sf_need = ((M + 127) / 128) * nka * 512;
  const int64_t b_sf_need = ((N + 127) / 128) * nka * 512;
  TVM_FFI_ICHECK(a_sf.numel() >= a_sf_need) << "mm_fp4_dequant_cublas_sm8x: a_sf too small ("
                                            << a_sf.numel() << " < " << a_sf_need << ")";
  TVM_FFI_ICHECK(b_sf.numel() >= b_sf_need) << "mm_fp4_dequant_cublas_sm8x: b_sf too small ("
                                            << b_sf.numel() << " < " << b_sf_need << ")";

  const DLDevice dev = a.device();
  TVM_FFI_ICHECK(
      b.device().device_id == dev.device_id && a_sf.device().device_id == dev.device_id &&
      b_sf.device().device_id == dev.device_id && alpha.device().device_id == dev.device_id &&
      beta_zero.device().device_id == dev.device_id && out.device().device_id == dev.device_id)
      << "mm_fp4_dequant_cublas_sm8x: all tensors must be on the same device";

  ffi::CUDADeviceGuard device_guard(dev.device_id);
  const cudaStream_t stream = get_stream(dev);

  const int64_t chunk_n = std::min(N, n_chunk_rows);
  const int64_t a_ws_bytes = align_up_256(M * K * 2);
  const int64_t w_ws_bytes = align_up_256(chunk_n * K * 2);
  ffi::Tensor own;
  char* base = get_scratch(workspace, dev, a_ws_bytes + w_ws_bytes, own, stream);
  auto* a_ws_ptr = reinterpret_cast<__nv_bfloat16*>(base);
  auto* w_ws_ptr = reinterpret_cast<__nv_bfloat16*>(base + a_ws_bytes);

  const auto* a_ptr = static_cast<const uint8_t*>(a.data_ptr());
  const auto* asf_ptr = static_cast<const uint8_t*>(a_sf.data_ptr());
  const auto* b_ptr = static_cast<const uint8_t*>(b.data_ptr());
  const auto* bsf_ptr = static_cast<const uint8_t*>(b_sf.data_ptr());
  auto* out_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());
  const auto* alpha_ptr = static_cast<const float*>(alpha.data_ptr());
  const auto* beta_ptr = static_cast<const float*>(beta_zero.data_ptr());

  launch_dequant(a_ptr, asf_ptr, a_ws_ptr, M, K, stream);

  auto handle = reinterpret_cast<cublasHandle_t>(cublas_handle);
  StreamGuard st_guard(handle, stream);
  PointerModeGuard pm_guard(handle, CUBLAS_POINTER_MODE_DEVICE);
  MathModeGuard mm_guard(handle, disallow_reduced_precision_reduction);

  for (int64_t n0 = 0; n0 < N; n0 += n_chunk_rows) {
    const int64_t ns = std::min(n_chunk_rows, N - n0);
    const uint8_t* b_chunk = b_ptr + n0 * kh;
    const uint8_t* bsf_chunk = bsf_ptr + (n0 / 128) * nka * 512;
    launch_dequant(b_chunk, bsf_chunk, w_ws_ptr, ns, K, stream);

    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(ns), static_cast<int>(M),
        static_cast<int>(K), alpha_ptr, w_ws_ptr, CUDA_R_16BF, static_cast<int>(K), a_ws_ptr,
        CUDA_R_16BF, static_cast<int>(K), beta_ptr, out_ptr + n0, CUDA_R_16BF, static_cast<int>(N),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TVM_FFI_ICHECK(st == CUBLAS_STATUS_SUCCESS)
        << "mm_fp4_dequant_cublas_sm8x: cublasGemmEx failed: " << (int)st << " at M=" << M
        << " N=" << N << " K=" << K << " n0=" << n0 << " ns=" << ns;
  }
  return true;
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(mm_fp4_dequant_cublas_sm8x, mm_fp4_dequant_cublas_sm8x);
