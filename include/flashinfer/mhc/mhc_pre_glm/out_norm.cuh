#pragma once
// GLM-5.3 hyper-connection (mHC) PRE op: output RMSNorm of the collapsed
// stream as a separate launch.
//
// Framework-independent device code (raw pointers only). Included by exactly
// one TU, csrc/mhc_pre_glm/mhc_pre_glm_sm103.cu, which decides per token
// count whether the norm is folded into the epilogue or runs through this
// kernel.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Optional output RMSNorm of the collapsed stream, applied in place as one
// trailing launch on the same stream (one CTA per token):
//   layer_input[t] = bf16(float(layer_input[t]) * rsqrt(mean_sq + norm_eps) * weight)
// Used where the norm is not folded into the epilogue: the persistent
// kernels, and the split-K configurations whose epilogue is not faster with
// it folded in (see mhc_select_path in the dispatcher TU).
__global__ __launch_bounds__(128) void mhc_out_norm_kernel(__nv_bfloat16* __restrict__ layer_input,
                                                           const __nv_bfloat16* __restrict__ weight,
                                                           float norm_eps) {
  constexpr int kHidden = 4096;
  constexpr int kChunks = kHidden / (128 * 8);  // 16-byte chunks per thread
  const int tid = static_cast<int>(threadIdx.x);
  __nv_bfloat16* row = layer_input + static_cast<size_t>(blockIdx.x) * kHidden;
  float2 x[kChunks * 4];
  float sq = 0.0f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + (c * 128 + tid) * 8);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[c * 4 + e] = __bfloat1622float2(h[e]);
      sq = fmaf(x[c * 4 + e].x, x[c * 4 + e].x, sq);
      sq = fmaf(x[c * 4 + e].y, x[c * 4 + e].y, sq);
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, offset);
  __shared__ float warp_sq[4];
  if ((tid & 31) == 0) warp_sq[tid >> 5] = sq;
  __syncthreads();
  const float scale =
      rsqrtf(((warp_sq[0] + warp_sq[1]) + (warp_sq[2] + warp_sq[3])) * (1.0f / kHidden) + norm_eps);
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const uint4 wv = *reinterpret_cast<const uint4*>(weight + (c * 128 + tid) * 8);
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 out;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 w = __bfloat1622float2(wh[e]);
      oh[e] = __floats2bfloat162_rn(x[c * 4 + e].x * scale * w.x, x[c * 4 + e].y * scale * w.y);
    }
    *reinterpret_cast<uint4*>(row + (c * 128 + tid) * 8) = out;
  }
}
