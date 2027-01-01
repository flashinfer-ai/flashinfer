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

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "tvm_ffi_utils.h"

namespace flashinfer::deco_bsa {
namespace {

using bf16 = __nv_bfloat16;

void check_cuda(cudaError_t err) {
  TVM_FFI_ICHECK(err == cudaSuccess) << "sparse DeCo: " << cudaGetErrorString(err);
}

// Each input row consists of 16 aligned vectors. The two passes use a
// single power-of-two scale over the entire uncentered V tensor.
struct alignas(16) Vector {
  bf16 x[8];
};

template <bool Scan>
__global__ void raw_v_kernel(const Vector* v, uint2* codes, float* scale) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const Vector data = v[i];
  if constexpr (Scan) {
    unsigned peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) peak = max(peak, __bfloat16_as_ushort(data.x[j]) & 0x7fffu);
    peak = __reduce_max_sync(0xffffffff, peak);
    if (threadIdx.x % 32 == 0) {
      float ratio = fmaxf(0x1p-100f, __uint_as_float(peak << 16) / 448.f);
      unsigned bits = (__float_as_uint(ratio) + 0x7fffffu) & 0xff800000u;
      atomicMax(reinterpret_cast<unsigned*>(scale), bits);
    }
  } else {
    float inv = 1.f / (*scale);
    unsigned words[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      auto* x = data.x + j * 4;
      float4 y =
          make_float4(float(x[0]) * inv, float(x[1]) * inv, float(x[2]) * inv, float(x[3]) * inv);
      words[j] = __nv_fp8x4_e4m3(y).__x;
    }
    codes[i] = make_uint2(words[0], words[1]);
  }
}

// The generic V scan assigns 16 lanes per head and loops over many
// blocks. For BSHD with few heads, distribute (block, head, channel)
// across the single-head grid. Keep the token reduction sequential to match dense
// DeCo's FP32 rounding, even when cancellation changes the BF16 mean.
__global__ void scan_centered(const __nv_bfloat162* v, __nv_bfloat162* means, unsigned* scale,
                              int tiles) {
  const int tile = blockIdx.x * 4 + threadIdx.x / 64;
  if (tile >= tiles) return;
  const int ch = threadIdx.x % 64;
  const size_t offset = size_t(tile) * 128 * 64 + ch;
  float2 sum = {}, lo = {3.e38f, 3.e38f}, hi = {-3.e38f, -3.e38f};
#pragma unroll 8
  for (int t = 0; t < 128; ++t) {
    float2 x = __bfloat1622float2(v[offset + t * 64]);
    sum.x += x.x;
    sum.y += x.y;
    lo.x = fminf(lo.x, x.x);
    lo.y = fminf(lo.y, x.y);
    hi.x = fmaxf(hi.x, x.x);
    hi.y = fmaxf(hi.y, x.y);
  }
  auto packed = __floats2bfloat162_rn(sum.x / 128, sum.y / 128);
  means[size_t(tile) * 64 + ch] = packed;
  float2 m = __bfloat1622float2(packed);
  float peak = fmaxf(fmaxf(m.x - lo.x, hi.x - m.x), fmaxf(m.y - lo.y, hi.y - m.y));
  peak = fmaxf(peak, fmaxf(fabsf(m.x), fabsf(m.y)) * 0x1p-90f);
  unsigned bits = __reduce_max_sync(0xffffffff, __float_as_uint(peak));
  if (!(ch % 32)) {
    float ratio = fmaxf(1.e-30f, __uint_as_float(bits) * (1.f / 448.f));
    atomicMax(scale, (__float_as_uint(ratio) + 0x7fffffu) & 0x7f800000u);
  }
}

__global__ void encode_centered(const Vector* v, uint2* codes, Vector* means, const float* scale) {
  int tile = blockIdx.x, ch = threadIdx.x % 16;
  size_t offset = size_t(tile) * 128 * 16 + threadIdx.x;
  size_t mpos = size_t(tile) * 16 + ch;
  const Vector mean = means[mpos];
  float inv = 1.f / *scale;
  // All threads must read the unscaled mean before it is replaced.
  __syncthreads();
  if (threadIdx.x < 16) {
    Vector scaled;
#pragma unroll
    for (int j = 0; j < 8; ++j) scaled.x[j] = bf16(float(mean.x[j]) * inv);
    means[mpos] = scaled;
  }
#pragma unroll
  for (int t = 0; t < 128; t += 16) {
    size_t i = offset + t * 16;
    Vector x = v[i];
    unsigned words[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float y[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int c = 4 * j + k;
        y[k] = (float(x.x[c]) - float(mean.x[c])) * inv;
      }
      words[j] = __nv_fp8x4_e4m3(make_float4(y[0], y[1], y[2], y[3])).__x;
    }
    codes[i] = make_uint2(words[0], words[1]);
  }
}

void encode_v(TensorView v, TensorView codes, TensorView means, TensorView scale, bool raw) {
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
  if (!raw) {
    CHECK_DIM(4, v);
    CHECK_INPUT_AND_TYPE(means, dl_bfloat16);
    CHECK_DEVICE(v, means);
    TVM_FFI_ICHECK(v.size(3) == 128 && v.size(1) % 128 == 0 && v.size(2) == 1);
    TVM_FFI_ICHECK_EQ(means.numel(), v.numel() / 128);
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(means.data_ptr()) % 16, 0);
  }
  ffi::CUDADeviceGuard guard(v.device().device_id);
  auto stream = get_stream(v.device());
  auto src = static_cast<const Vector*>(v.data_ptr());
  auto dst = static_cast<uint2*>(codes.data_ptr());
  auto s = static_cast<float*>(scale.data_ptr());
  check_cuda(cudaMemsetAsync(s, 0, sizeof(float), stream));
  if (raw) {
    int grid = v.numel() / 2048;
    raw_v_kernel<true><<<grid, 256, 0, stream>>>(src, dst, s);
    check_cuda(cudaGetLastError());
    raw_v_kernel<false><<<grid, 256, 0, stream>>>(src, dst, s);
    check_cuda(cudaGetLastError());
  } else {
    int tiles = v.numel() / 16384;
    scan_centered<<<(tiles - 1) / 4 + 1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(v.data_ptr()),
        static_cast<__nv_bfloat162*>(means.data_ptr()), reinterpret_cast<unsigned*>(s), tiles);
    check_cuda(cudaGetLastError());
    encode_centered<<<tiles, 256, 0, stream>>>(src, dst, static_cast<Vector*>(means.data_ptr()), s);
    check_cuda(cudaGetLastError());
  }
}

}  // namespace
}  // namespace flashinfer::deco_bsa

TVM_FFI_DLL_EXPORT_TYPED_FUNC(encode_v, flashinfer::deco_bsa::encode_v);
