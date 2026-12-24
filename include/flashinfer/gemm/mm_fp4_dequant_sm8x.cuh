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
#ifndef FLASHINFER_GEMM_MM_FP4_DEQUANT_SM8X_CUH_
#define FLASHINFER_GEMM_MM_FP4_DEQUANT_SM8X_CUH_

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <flashinfer/vec_dtypes.cuh>

namespace flashinfer {
namespace gemm {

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
// Internal linkage avoids duplicate-symbol errors if more than one TU includes this header.
static __global__ void dequant_nvfp4_128x4_bf16_kernel(const uint8_t* __restrict__ x_fp4,
                                                       const uint8_t* __restrict__ x_sf,
                                                       __nv_bfloat16* __restrict__ out,
                                                       int64_t rows, int64_t kb, int64_t nka) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= kb) return;
  const int64_t g_hi = g >> 2;
  const int64_t g_lo = g & 3;
  for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const int64_t sf_idx =
        ((r >> 7) * nka + g_hi) * 512 + ((r & 31) << 4) + (((r & 127) >> 5) << 2) + g_lo;
    const uint8_t sf = __ldg(x_sf + sf_idx);
    const float sf_f = e4m3_to_fp32_sw(sf);
    const __nv_bfloat16 sf_bf16 = __float2bfloat16_rn(sf_f);
    const __nv_bfloat162 s2 = __bfloat162bfloat162(sf_bf16);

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

}  // namespace gemm
}  // namespace flashinfer

#endif  // FLASHINFER_GEMM_MM_FP4_DEQUANT_SM8X_CUH_
