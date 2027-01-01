// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "../arch/common.cuh"
#include "../common/lse.cuh"
#include "../compute/mega.cuh"

namespace flashinfer::sparse_mla_sm120 {

template <int NUM_HEADS, int D_V_VAL, int BLOCK_THREADS, int DIMS_PER_THREAD,
          bool WarpReduction = false, int FixedSplits = 0>
static __global__ void __launch_bounds__(BLOCK_THREADS, 8)
    sparse_mla_decode_dsv4_merge_kernel(const bf16* __restrict__ mid_out,
                                        const float* __restrict__ mid_lse,
                                        bf16* __restrict__ output, float* __restrict__ out_lse,
                                        const float* __restrict__ attn_sink, int num_tokens,
                                        int num_splits, int num_heads, int mid_heads,
                                        size_t stride_out_lse, float lse_scale,
                                        SparseMlaMegaParams mega = {}) {
  static_assert(BLOCK_THREADS % 32 == 0, "BLOCK_THREADS must be multiple of 32");
  static_assert(DIMS_PER_THREAD % 8 == 0, "DIMS_PER_THREAD must be multiple of 8 (uint4)");
  static_assert(BLOCK_THREADS * DIMS_PER_THREAD == D_V_VAL, "block must cover the full D_V row");
  // Fixed counts select plain BF16 stores. The warp-only Mega path keeps
  // its dynamic count and fused store, even for short reductions.
  static_assert(FixedSplits >= 0 && FixedSplits <= 32);
  static_assert(!WarpReduction || FixedSplits == 0);
  if constexpr (FixedSplits != 0) num_splits = FixedSplits;
  constexpr int VECS_PER_THREAD = DIMS_PER_THREAD / 8;
  const int q_heads = (NUM_HEADS == 0) ? num_heads : NUM_HEADS;
  const int m_heads = (NUM_HEADS == 0) ? mid_heads : NUM_HEADS;

  const int t_idx = blockIdx.x;
  const int h = blockIdx.y;
  if (t_idx >= num_tokens || h >= q_heads) return;
  const int tid = threadIdx.x;

  extern __shared__ __align__(16) unsigned char merge_smem_raw[];
  float* sm_lse = reinterpret_cast<float*>(merge_smem_raw);
  __shared__ float sm_gmax;
  __shared__ float sm_inv_gsum;
  __shared__ float sm_glse;

  const float* lse_ptr = mid_lse + (size_t)t_idx * m_heads * num_splits + (size_t)h * num_splits;

  // Up to 32 splits fit in one warp. Reduce their LSEs in registers to avoid
  // the shared-memory reduction and its two CTA barriers.
  float warp_lse = -1e30f;
  float global_max, inv_global_sum, global_lse;
  if constexpr (WarpReduction || FixedSplits != 0) {
    const int lane = tid & 31;
    if (lane < num_splits) warp_lse = lse_ptr[lane];
    float local_max = fmaxf(-1e30f, warp_lse);
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1)
      local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, s));
    local_max = __shfl_sync(0xffffffff, local_max, 0);
    global_max = local_max > -1e29f ? local_max : 0.f;
    float sink_log2 = 0.f;
    if (attn_sink != nullptr) {
      sink_log2 = __ldg(attn_sink + h) * LOG2E;
      global_max = local_max > -1e29f ? fmaxf(global_max, sink_log2) : sink_log2;
    }
    float local_sum = warp_lse > -1e29f ? exp2f(warp_lse - global_max) : 0.f;
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) local_sum += __shfl_xor_sync(0xffffffff, local_sum, s);
    // Broadcast lane zero to match the shared-memory path's rounding;
    // other lanes' XOR sums visit the operands in a different order.
    float total_sum = __shfl_sync(0xffffffff, local_sum, 0);
    if (attn_sink != nullptr) total_sum += exp2f(sink_log2 - global_max);
    inv_global_sum = total_sum > 0.f ? 1.f / total_sum : 0.f;
    global_lse = total_sum > 0.f ? log2f(total_sum) + global_max : -INFINITY;
  } else {
    for (int sp = tid; sp < num_splits; sp += BLOCK_THREADS) {
      sm_lse[sp] = lse_ptr[sp];
    }
    __syncthreads();

    if (tid < 32) {
      float local_max = -1e30f;
      for (int sp = tid; sp < num_splits; sp += 32) {
        local_max = fmaxf(local_max, sm_lse[sp]);
      }
#pragma unroll
      for (int s = 16; s >= 1; s >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, s));
      }
      float gmax = (local_max > -1e29f) ? local_max : 0.f;
      float sink_log2 = 0.f;
      if (attn_sink != nullptr) {
        sink_log2 = __ldg(attn_sink + h) * LOG2E;
        gmax = local_max > -1e29f ? fmaxf(gmax, sink_log2) : sink_log2;
      }

      float local_sum = 0.f;
      for (int sp = tid; sp < num_splits; sp += 32) {
        float lse_sp = sm_lse[sp];
        if (lse_sp > -1e29f) local_sum += exp2f(lse_sp - gmax);
      }
#pragma unroll
      for (int s = 16; s >= 1; s >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, s);
      }
      if (tid == 0) {
        float total_sum = local_sum;
        if (attn_sink != nullptr) total_sum += exp2f(sink_log2 - gmax);
        sm_gmax = gmax;
        sm_inv_gsum = (total_sum > 0.f) ? (1.f / total_sum) : 0.f;
        sm_glse = (total_sum > 0.f) ? (log2f(total_sum) + gmax) : -INFINITY;
      }
    }
    __syncthreads();
    global_max = sm_gmax;
    inv_global_sum = sm_inv_gsum;
    global_lse = sm_glse;
  }

  const bf16* mid_base = mid_out + ((size_t)t_idx * m_heads + h) * (size_t)num_splits * D_V_VAL;
  bf16* out_ptr = output + ((size_t)t_idx * q_heads + h) * D_V_VAL;
  const int dim_base = tid * DIMS_PER_THREAD;

  float acc[DIMS_PER_THREAD];
#pragma unroll
  for (int d = 0; d < DIMS_PER_THREAD; d++) acc[d] = 0.f;

  for (int sp = 0; sp < num_splits; sp++) {
    float lse_sp;
    if constexpr (WarpReduction || FixedSplits != 0)
      lse_sp = __shfl_sync(0xffffffff, warp_lse, sp);
    else
      lse_sp = sm_lse[sp];
    if (lse_sp <= -1e29f) continue;
    const float weight = exp2f(lse_sp - global_max);
    const bf16* row_base = mid_base + (size_t)sp * D_V_VAL + dim_base;
#pragma unroll
    for (int v = 0; v < VECS_PER_THREAD; v++) {
      const uint4 packed = *reinterpret_cast<const uint4*>(row_base + v * 8);
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
      for (int p = 0; p < 4; p++) {
        const float2 f = __bfloat1622float2(pairs[p]);
        acc[v * 8 + p * 2 + 0] += weight * f.x;
        acc[v * 8 + p * 2 + 1] += weight * f.y;
      }
    }
  }

#pragma unroll
  for (int v = 0; v < VECS_PER_THREAD; v++) {
    uint4 packed;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int p = 0; p < 4; p++) {
      pairs[p] = __floats2bfloat162_rn(acc[v * 8 + p * 2 + 0] * inv_global_sum,
                                       acc[v * 8 + p * 2 + 1] * inv_global_sum);
    }
    if (FixedSplits == 0 && (WarpReduction || mega.output)) {
      mega_store8(packed, ((size_t)t_idx * q_heads + h) * D_V_VAL + dim_base + v * 8, t_idx, mega);
    } else {
      *reinterpret_cast<uint4*>(out_ptr + dim_base + v * 8) = packed;
    }
  }
  if (out_lse != nullptr && tid == 0) {
    out_lse[(size_t)t_idx * stride_out_lse + h] = scale_output_lse(global_lse, lse_scale);
  }
}

}  // namespace flashinfer::sparse_mla_sm120
