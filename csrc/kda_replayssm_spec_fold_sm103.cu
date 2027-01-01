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

// SM103 CUDA kernel for KDA ReplaySSM exact state fold across all layers.
//
// Design:
//   - Launches 1 CTA per (req, hv, layer) in non-camping grid(B, HV, num_layers)
//     order, eliminating redundant rawk/gk/beta loads and L2-norm/exp recomputation
//     across V tiles.
//   - Compact 12 KiB static shared-memory fast path (kMaxSteps=8; fallback 16)
//     for high CTA residency.
//   - Vectorized 64-bit BF16/FP16 and 128-bit FP32 loads/stores, interleaved
//     warp-butterfly dot reductions, compile-time dead-code elimination when
//     track snapshots are absent, and support for separate ring_indices.
//
// Numerical contract (exact KDA recurrent fold):
//   for t in 0..n_commit-1:
//     k_t = float(rawk[t])
//     if use_qk_l2norm: k_t = k_t / sqrtf(sum(k_t^2) + 1e-6f)
//     g_t = expf(gk[t])   // (__expf in streaming variants 4 and 6)
//     h[v, :] *= g_t
//     dot_v   = sum_k(h[v, k] * k_t[k])
//     dv      = (float(rawv[t, v]) - dot_v) * beta[t]
//     h[v, :] = fmaf(k_t, dv, h[v, :])
//     if kHasTrack && t == track_step && track_idx > null_block_id:
//       h0[layer, track_idx, hv, v, :] = h[v, :]
//   h0[layer, state_idx, hv, v, :] = h[v, :]

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "tvm_ffi_utils.h"

namespace flashinfer::kda {
namespace {

constexpr int kDimK = 128;
constexpr int kDimV = 128;

template <typename T>
__device__ __forceinline__ float4 load4_to_fp32(const T* ptr);

template <>
__device__ __forceinline__ float4 load4_to_fp32<float>(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load4_to_fp32<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float2 f0 = __bfloat1622float2(b2[0]);
  float2 f1 = __bfloat1622float2(b2[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <>
__device__ __forceinline__ float4 load4_to_fp32<__half>(const __half* ptr) {
  uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
  float2 f0 = __half22float2(h2[0]);
  float2 f1 = __half22float2(h2[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

template <bool kStreaming>
__device__ __forceinline__ float4 ld_h_f4(const float* ptr) {
  if constexpr (kStreaming) {
    float4 out;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "l"(ptr));
    return out;
  } else {
    return *reinterpret_cast<const float4*>(ptr);
  }
}

template <bool kStreaming>
__device__ __forceinline__ void st_h_f4(float* ptr, float4 val) {
  if constexpr (kStreaming) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w));
  } else {
    *reinterpret_cast<float4*>(ptr) = val;
  }
}

template <typename IdxT>
__device__ __forceinline__ int64_t load_idx(const void* ptr, int64_t off) {
  return static_cast<int64_t>(reinterpret_cast<const IdxT*>(ptr)[off]);
}

// ---------------------------------------------------------------------------
// Kernel A: Full-warp (32 threads/row) fold kernel
//   kMode:
//     0 = standard (shared-memory k/g, kRowsPerIter rows/iter)
//     1 = register-pinned k_reg[6]/g_reg[6] for n_commit <= 6
//     2 = double-buffered h_next prefetch across V iterations
//     3 = streaming cs loads/stores + __expf
// ---------------------------------------------------------------------------
template <typename KV_T, typename IdxT, int kMaxSteps, int kNumWarps, int kRowsPerIter, int kMode,
          bool kHasTrack>
__global__ __launch_bounds__(kNumWarps * 32) void kda_fold_warp32_sm103_kernel(
    float* __restrict__ h0, const KV_T* __restrict__ rawv_cache,
    const KV_T* __restrict__ rawk_cache, const float* __restrict__ gk_cache,
    const float* __restrict__ beta_cache, const void* __restrict__ ssm_state_indices,
    const void* __restrict__ accept_lens, const void* __restrict__ track_indices,
    const void* __restrict__ steps_to_track, const void* __restrict__ ring_indices,
    int64_t stride_state_slot, int64_t stride_rawv_slot, int64_t stride_rawk_slot,
    int64_t stride_gk_slot, int64_t stride_beta_slot, int64_t stride_state_layer,
    int64_t stride_rawv_layer, int64_t stride_rawk_layer, int64_t stride_gk_layer,
    int64_t stride_beta_layer, int64_t stride_indices, int64_t stride_accept, int64_t stride_track,
    int64_t stride_steps, int64_t stride_ring, int H, int HV, int max_cache_len,
    int64_t null_block_id, bool use_l2norm, bool separate_ring) {
  static_assert(kDimV % (kNumWarps * kRowsPerIter) == 0);
  constexpr int kIters = kDimV / (kNumWarps * kRowsPerIter);
  constexpr bool kStreaming = (kMode == 3);

  // Non-camping launch order: blockIdx.x = req, blockIdx.y = hv, blockIdx.z = layer
  const int i_n = static_cast<int>(blockIdx.x);
  const int i_hv = static_cast<int>(blockIdx.y);
  const int64_t i_layer = static_cast<int64_t>(blockIdx.z);

  const int64_t state_idx = load_idx<IdxT>(ssm_state_indices, i_n * stride_indices);
  if (state_idx <= null_block_id) return;

  int64_t ring_idx = state_idx;
  if (separate_ring) {
    ring_idx = load_idx<IdxT>(ring_indices, i_n * stride_ring);
    if (ring_idx < 0) return;
  }

  const int n_commit = static_cast<int>(load_idx<IdxT>(accept_lens, i_n * stride_accept));
  if (n_commit <= 0) return;

  int64_t track_idx = null_block_id;
  int track_step = -1;
  if constexpr (kHasTrack) {
    track_idx = load_idx<IdxT>(track_indices, i_n * stride_track);
    track_step = static_cast<int>(load_idx<IdxT>(steps_to_track, i_n * stride_steps));
  }

  const int i_h = i_hv / (HV / H);
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane_id = static_cast<int>(threadIdx.x & 31);
  const int k_base = lane_id * 4;

  // Static SMEM: kMaxSteps=8 -> 3 * 8 * 128 * 4 + 32 = 12,320 B (12.0 KiB)
  __shared__ float smem_k[kMaxSteps][kDimK];
  __shared__ float smem_g[kMaxSteps][kDimK];
  __shared__ float smem_v[kMaxSteps][kDimV];
  __shared__ float smem_beta[kMaxSteps];

  const KV_T* rawk_base = rawk_cache + i_layer * stride_rawk_layer + ring_idx * stride_rawk_slot +
                          static_cast<int64_t>(i_h) * max_cache_len * kDimK;
  const KV_T* rawv_base = rawv_cache + i_layer * stride_rawv_layer + ring_idx * stride_rawv_slot +
                          static_cast<int64_t>(i_hv) * max_cache_len * kDimV;
  const float* gk_base = gk_cache + i_layer * stride_gk_layer + ring_idx * stride_gk_slot +
                         static_cast<int64_t>(i_hv) * max_cache_len * kDimK;
  const float* beta_base = beta_cache + i_layer * stride_beta_layer + ring_idx * stride_beta_slot +
                           static_cast<int64_t>(i_hv) * max_cache_len;

  // Cooperative staging with vectorized 64-bit BF16/FP16 or 128-bit FP32 loads
  for (int t = warp_id; t < n_commit; t += kNumWarps) {
    float4 kv = load4_to_fp32<KV_T>(&rawk_base[t * kDimK + k_base]);
    if (use_l2norm) {
      float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
      sq = warp_reduce_sum(sq);
      float denom = sqrtf(sq + 1e-6f);
      kv.x /= denom;
      kv.y /= denom;
      kv.z /= denom;
      kv.w /= denom;
    }
    *reinterpret_cast<float4*>(&smem_k[t][k_base]) = kv;

    float4 gv = *reinterpret_cast<const float4*>(&gk_base[t * kDimK + k_base]);
    if constexpr (kStreaming) {
      gv.x = __expf(gv.x);
      gv.y = __expf(gv.y);
      gv.z = __expf(gv.z);
      gv.w = __expf(gv.w);
    } else {
      gv.x = expf(gv.x);
      gv.y = expf(gv.y);
      gv.z = expf(gv.z);
      gv.w = expf(gv.w);
    }
    *reinterpret_cast<float4*>(&smem_g[t][k_base]) = gv;

    float4 vv = load4_to_fp32<KV_T>(&rawv_base[t * kDimV + k_base]);
    *reinterpret_cast<float4*>(&smem_v[t][k_base]) = vv;

    if (lane_id == 0) {
      smem_beta[t] = beta_base[t];
    }
  }

  __syncthreads();

  float* h0_head = h0 + i_layer * stride_state_layer + state_idx * stride_state_slot +
                   static_cast<int64_t>(i_hv) * (kDimV * kDimK);

  float* track_head = nullptr;
  const bool do_track =
      kHasTrack && (track_idx > null_block_id) && (track_step >= 0) && (track_step < n_commit);
  if constexpr (kHasTrack) {
    if (do_track) {
      track_head = h0 + i_layer * stride_state_layer + track_idx * stride_state_slot +
                   static_cast<int64_t>(i_hv) * (kDimV * kDimK);
    }
  }

  if constexpr (kMode == 1) {
    // Register-pinned k_reg[6], g_reg[6], beta_reg[6] for n_commit <= 6
    if (n_commit <= 6) {
      float4 k_reg[6];
      float4 g_reg[6];
      float b_reg[6];
#pragma unroll
      for (int t = 0; t < 6; ++t) {
        if (t < n_commit) {
          k_reg[t] = *reinterpret_cast<const float4*>(&smem_k[t][k_base]);
          g_reg[t] = *reinterpret_cast<const float4*>(&smem_g[t][k_base]);
          b_reg[t] = smem_beta[t];
        }
      }

#pragma unroll
      for (int it = 0; it < kIters; ++it) {
        const int lv_base = (it * kNumWarps + warp_id) * kRowsPerIter;
        float4 h[kRowsPerIter];
#pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          h[r] = ld_h_f4<false>(&h0_head[(lv_base + r) * kDimK + k_base]);
        }

#pragma unroll
        for (int t = 0; t < 6; ++t) {
          if (t < n_commit) {
            const float4 kv = k_reg[t];
            const float4 gv = g_reg[t];
            const float beta_t = b_reg[t];

            float dots[kRowsPerIter];
#pragma unroll
            for (int r = 0; r < kRowsPerIter; ++r) {
              h[r].x *= gv.x;
              h[r].y *= gv.y;
              h[r].z *= gv.z;
              h[r].w *= gv.w;
              dots[r] = fmaf(h[r].x, kv.x, fmaf(h[r].y, kv.y, fmaf(h[r].z, kv.z, h[r].w * kv.w)));
            }

#pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
#pragma unroll
              for (int r = 0; r < kRowsPerIter; ++r) {
                dots[r] += __shfl_xor_sync(0xffffffffu, dots[r], offset);
              }
            }

#pragma unroll
            for (int r = 0; r < kRowsPerIter; ++r) {
              const float dv = (smem_v[t][lv_base + r] - dots[r]) * beta_t;
              h[r].x = fmaf(kv.x, dv, h[r].x);
              h[r].y = fmaf(kv.y, dv, h[r].y);
              h[r].z = fmaf(kv.z, dv, h[r].z);
              h[r].w = fmaf(kv.w, dv, h[r].w);
            }

            if constexpr (kHasTrack) {
              if (do_track && t == track_step) {
#pragma unroll
                for (int r = 0; r < kRowsPerIter; ++r) {
                  st_h_f4<false>(&track_head[(lv_base + r) * kDimK + k_base], h[r]);
                }
              }
            }
          }
        }

#pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          st_h_f4<false>(&h0_head[(lv_base + r) * kDimK + k_base], h[r]);
        }
      }
      return;
    }
  }

  if constexpr (kMode == 2 && kIters > 1) {
    // Double-buffered h_next prefetch across V iterations
    float4 h_cur[kRowsPerIter];
    {
      const int lv0 = warp_id * kRowsPerIter;
#pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        h_cur[r] = ld_h_f4<false>(&h0_head[(lv0 + r) * kDimK + k_base]);
      }
    }

#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int lv_base = (it * kNumWarps + warp_id) * kRowsPerIter;
      float4 h_next[kRowsPerIter];
      if (it + 1 < kIters) {
        const int lv_nxt = ((it + 1) * kNumWarps + warp_id) * kRowsPerIter;
#pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          h_next[r] = ld_h_f4<false>(&h0_head[(lv_nxt + r) * kDimK + k_base]);
        }
      }

      for (int t = 0; t < n_commit; ++t) {
        const float4 kv = *reinterpret_cast<const float4*>(&smem_k[t][k_base]);
        const float4 gv = *reinterpret_cast<const float4*>(&smem_g[t][k_base]);
        const float beta_t = smem_beta[t];

        float dots[kRowsPerIter];
#pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          h_cur[r].x *= gv.x;
          h_cur[r].y *= gv.y;
          h_cur[r].z *= gv.z;
          h_cur[r].w *= gv.w;
          dots[r] = fmaf(h_cur[r].x, kv.x,
                         fmaf(h_cur[r].y, kv.y, fmaf(h_cur[r].z, kv.z, h_cur[r].w * kv.w)));
        }

#pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
#pragma unroll
          for (int r = 0; r < kRowsPerIter; ++r) {
            dots[r] += __shfl_xor_sync(0xffffffffu, dots[r], offset);
          }
        }

#pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          const float dv = (smem_v[t][lv_base + r] - dots[r]) * beta_t;
          h_cur[r].x = fmaf(kv.x, dv, h_cur[r].x);
          h_cur[r].y = fmaf(kv.y, dv, h_cur[r].y);
          h_cur[r].z = fmaf(kv.z, dv, h_cur[r].z);
          h_cur[r].w = fmaf(kv.w, dv, h_cur[r].w);
        }

        if constexpr (kHasTrack) {
          if (do_track && t == track_step) {
#pragma unroll
            for (int r = 0; r < kRowsPerIter; ++r) {
              st_h_f4<false>(&track_head[(lv_base + r) * kDimK + k_base], h_cur[r]);
            }
          }
        }
      }

#pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        st_h_f4<false>(&h0_head[(lv_base + r) * kDimK + k_base], h_cur[r]);
        if (it + 1 < kIters) {
          h_cur[r] = h_next[r];
        }
      }
    }
    return;
  }

  // Standard / Streaming path (kMode == 0 or 3, or fallback n_commit > 6)
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int lv_base = (it * kNumWarps + warp_id) * kRowsPerIter;
    float4 h[kRowsPerIter];
#pragma unroll
    for (int r = 0; r < kRowsPerIter; ++r) {
      h[r] = ld_h_f4<kStreaming>(&h0_head[(lv_base + r) * kDimK + k_base]);
    }

    for (int t = 0; t < n_commit; ++t) {
      const float4 kv = *reinterpret_cast<const float4*>(&smem_k[t][k_base]);
      const float4 gv = *reinterpret_cast<const float4*>(&smem_g[t][k_base]);
      const float beta_t = smem_beta[t];

      float dots[kRowsPerIter];
#pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        h[r].x *= gv.x;
        h[r].y *= gv.y;
        h[r].z *= gv.z;
        h[r].w *= gv.w;
        dots[r] = fmaf(h[r].x, kv.x, fmaf(h[r].y, kv.y, fmaf(h[r].z, kv.z, h[r].w * kv.w)));
      }

#pragma unroll
      for (int offset = 16; offset >= 1; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < kRowsPerIter; ++r) {
          dots[r] += __shfl_xor_sync(0xffffffffu, dots[r], offset);
        }
      }

#pragma unroll
      for (int r = 0; r < kRowsPerIter; ++r) {
        const float dv = (smem_v[t][lv_base + r] - dots[r]) * beta_t;
        h[r].x = fmaf(kv.x, dv, h[r].x);
        h[r].y = fmaf(kv.y, dv, h[r].y);
        h[r].z = fmaf(kv.z, dv, h[r].z);
        h[r].w = fmaf(kv.w, dv, h[r].w);
      }

      if constexpr (kHasTrack) {
        if (do_track && t == track_step) {
#pragma unroll
          for (int r = 0; r < kRowsPerIter; ++r) {
            st_h_f4<kStreaming>(&track_head[(lv_base + r) * kDimK + k_base], h[r]);
          }
        }
      }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerIter; ++r) {
      st_h_f4<kStreaming>(&h0_head[(lv_base + r) * kDimK + k_base], h[r]);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel B: 12 KiB SMEM 8-threads/row sub-warp kernel
// ---------------------------------------------------------------------------
template <typename KV_T, typename IdxT, int kMaxSteps, int kNumWarps, bool kHasTrack>
__global__ __launch_bounds__(kNumWarps * 32) void kda_fold_subwarp8_sm103_kernel(
    float* __restrict__ h0, const KV_T* __restrict__ rawv_cache,
    const KV_T* __restrict__ rawk_cache, const float* __restrict__ gk_cache,
    const float* __restrict__ beta_cache, const void* __restrict__ ssm_state_indices,
    const void* __restrict__ accept_lens, const void* __restrict__ track_indices,
    const void* __restrict__ steps_to_track, const void* __restrict__ ring_indices,
    int64_t stride_state_slot, int64_t stride_rawv_slot, int64_t stride_rawk_slot,
    int64_t stride_gk_slot, int64_t stride_beta_slot, int64_t stride_state_layer,
    int64_t stride_rawv_layer, int64_t stride_rawk_layer, int64_t stride_gk_layer,
    int64_t stride_beta_layer, int64_t stride_indices, int64_t stride_accept, int64_t stride_track,
    int64_t stride_steps, int64_t stride_ring, int H, int HV, int max_cache_len,
    int64_t null_block_id, bool use_l2norm, bool separate_ring) {
  constexpr int kRowsPerIter = kNumWarps * 4;
  constexpr int kIters = kDimV / kRowsPerIter;

  const int i_n = static_cast<int>(blockIdx.x);
  const int i_hv = static_cast<int>(blockIdx.y);
  const int64_t i_layer = static_cast<int64_t>(blockIdx.z);

  const int64_t state_idx = load_idx<IdxT>(ssm_state_indices, i_n * stride_indices);
  if (state_idx <= null_block_id) return;

  int64_t ring_idx = state_idx;
  if (separate_ring) {
    ring_idx = load_idx<IdxT>(ring_indices, i_n * stride_ring);
    if (ring_idx < 0) return;
  }

  const int n_commit = static_cast<int>(load_idx<IdxT>(accept_lens, i_n * stride_accept));
  if (n_commit <= 0) return;

  int64_t track_idx = null_block_id;
  int track_step = -1;
  if constexpr (kHasTrack) {
    track_idx = load_idx<IdxT>(track_indices, i_n * stride_track);
    track_step = static_cast<int>(load_idx<IdxT>(steps_to_track, i_n * stride_steps));
  }

  const int i_h = i_hv / (HV / H);
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane_id = static_cast<int>(threadIdx.x & 31);
  const int k_stage_base = lane_id * 4;

  __shared__ float smem_k[kMaxSteps][kDimK];
  __shared__ float smem_g[kMaxSteps][kDimK];
  __shared__ float smem_v[kMaxSteps][kDimV];
  __shared__ float smem_beta[kMaxSteps];

  const KV_T* rawk_base = rawk_cache + i_layer * stride_rawk_layer + ring_idx * stride_rawk_slot +
                          static_cast<int64_t>(i_h) * max_cache_len * kDimK;
  const KV_T* rawv_base = rawv_cache + i_layer * stride_rawv_layer + ring_idx * stride_rawv_slot +
                          static_cast<int64_t>(i_hv) * max_cache_len * kDimV;
  const float* gk_base = gk_cache + i_layer * stride_gk_layer + ring_idx * stride_gk_slot +
                         static_cast<int64_t>(i_hv) * max_cache_len * kDimK;
  const float* beta_base = beta_cache + i_layer * stride_beta_layer + ring_idx * stride_beta_slot +
                           static_cast<int64_t>(i_hv) * max_cache_len;

  for (int t = warp_id; t < n_commit; t += kNumWarps) {
    float4 kv = load4_to_fp32<KV_T>(&rawk_base[t * kDimK + k_stage_base]);
    if (use_l2norm) {
      float sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
      sq = warp_reduce_sum(sq);
      float denom = sqrtf(sq + 1e-6f);
      kv.x /= denom;
      kv.y /= denom;
      kv.z /= denom;
      kv.w /= denom;
    }
    *reinterpret_cast<float4*>(&smem_k[t][k_stage_base]) = kv;

    float4 gv = *reinterpret_cast<const float4*>(&gk_base[t * kDimK + k_stage_base]);
    gv.x = expf(gv.x);
    gv.y = expf(gv.y);
    gv.z = expf(gv.z);
    gv.w = expf(gv.w);
    *reinterpret_cast<float4*>(&smem_g[t][k_stage_base]) = gv;

    float4 vv = load4_to_fp32<KV_T>(&rawv_base[t * kDimV + k_stage_base]);
    *reinterpret_cast<float4*>(&smem_v[t][k_stage_base]) = vv;

    if (lane_id == 0) smem_beta[t] = beta_base[t];
  }
  __syncthreads();

  float* h0_head = h0 + i_layer * stride_state_layer + state_idx * stride_state_slot +
                   static_cast<int64_t>(i_hv) * (kDimV * kDimK);

  float* track_head = nullptr;
  const bool do_track =
      kHasTrack && (track_idx > null_block_id) && (track_step >= 0) && (track_step < n_commit);
  if constexpr (kHasTrack) {
    if (do_track) {
      track_head = h0 + i_layer * stride_state_layer + track_idx * stride_state_slot +
                   static_cast<int64_t>(i_hv) * (kDimV * kDimK);
    }
  }

  const int g_lane = lane_id & 7;
  const int g_row = lane_id >> 3;
  const int row_base = warp_id * 4 + g_row;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int v_row = it * kRowsPerIter + row_base;
    float* row_ptr = h0_head + static_cast<int64_t>(v_row) * kDimK;
    float4 h0v = *reinterpret_cast<const float4*>(row_ptr + (0 * 8 + g_lane) * 4);
    float4 h1v = *reinterpret_cast<const float4*>(row_ptr + (1 * 8 + g_lane) * 4);
    float4 h2v = *reinterpret_cast<const float4*>(row_ptr + (2 * 8 + g_lane) * 4);
    float4 h3v = *reinterpret_cast<const float4*>(row_ptr + (3 * 8 + g_lane) * 4);

    for (int t = 0; t < n_commit; ++t) {
      const float4 k0 = *reinterpret_cast<const float4*>(&smem_k[t][(0 * 8 + g_lane) * 4]);
      const float4 g0 = *reinterpret_cast<const float4*>(&smem_g[t][(0 * 8 + g_lane) * 4]);
      const float4 k1 = *reinterpret_cast<const float4*>(&smem_k[t][(1 * 8 + g_lane) * 4]);
      const float4 g1 = *reinterpret_cast<const float4*>(&smem_g[t][(1 * 8 + g_lane) * 4]);
      const float4 k2 = *reinterpret_cast<const float4*>(&smem_k[t][(2 * 8 + g_lane) * 4]);
      const float4 g2 = *reinterpret_cast<const float4*>(&smem_g[t][(2 * 8 + g_lane) * 4]);
      const float4 k3 = *reinterpret_cast<const float4*>(&smem_k[t][(3 * 8 + g_lane) * 4]);
      const float4 g3 = *reinterpret_cast<const float4*>(&smem_g[t][(3 * 8 + g_lane) * 4]);

      h0v.x *= g0.x;
      h0v.y *= g0.y;
      h0v.z *= g0.z;
      h0v.w *= g0.w;
      h1v.x *= g1.x;
      h1v.y *= g1.y;
      h1v.z *= g1.z;
      h1v.w *= g1.w;
      h2v.x *= g2.x;
      h2v.y *= g2.y;
      h2v.z *= g2.z;
      h2v.w *= g2.w;
      h3v.x *= g3.x;
      h3v.y *= g3.y;
      h3v.z *= g3.z;
      h3v.w *= g3.w;

      float dot = fmaf(h0v.x, k0.x, fmaf(h0v.y, k0.y, fmaf(h0v.z, k0.z, h0v.w * k0.w)));
      dot = fmaf(h1v.x, k1.x, fmaf(h1v.y, k1.y, fmaf(h1v.z, k1.z, fmaf(h1v.w, k1.w, dot))));
      dot = fmaf(h2v.x, k2.x, fmaf(h2v.y, k2.y, fmaf(h2v.z, k2.z, fmaf(h2v.w, k2.w, dot))));
      dot = fmaf(h3v.x, k3.x, fmaf(h3v.y, k3.y, fmaf(h3v.z, k3.z, fmaf(h3v.w, k3.w, dot))));

      dot = subwarp8_reduce_sum(dot);
      const float dv = (smem_v[t][v_row] - dot) * smem_beta[t];

      h0v.x = fmaf(k0.x, dv, h0v.x);
      h0v.y = fmaf(k0.y, dv, h0v.y);
      h0v.z = fmaf(k0.z, dv, h0v.z);
      h0v.w = fmaf(k0.w, dv, h0v.w);
      h1v.x = fmaf(k1.x, dv, h1v.x);
      h1v.y = fmaf(k1.y, dv, h1v.y);
      h1v.z = fmaf(k1.z, dv, h1v.z);
      h1v.w = fmaf(k1.w, dv, h1v.w);
      h2v.x = fmaf(k2.x, dv, h2v.x);
      h2v.y = fmaf(k2.y, dv, h2v.y);
      h2v.z = fmaf(k2.z, dv, h2v.z);
      h2v.w = fmaf(k2.w, dv, h2v.w);
      h3v.x = fmaf(k3.x, dv, h3v.x);
      h3v.y = fmaf(k3.y, dv, h3v.y);
      h3v.z = fmaf(k3.z, dv, h3v.z);
      h3v.w = fmaf(k3.w, dv, h3v.w);

      if constexpr (kHasTrack) {
        if (do_track && t == track_step) {
          float* trk_ptr = track_head + static_cast<int64_t>(v_row) * kDimK;
          *reinterpret_cast<float4*>(trk_ptr + (0 * 8 + g_lane) * 4) = h0v;
          *reinterpret_cast<float4*>(trk_ptr + (1 * 8 + g_lane) * 4) = h1v;
          *reinterpret_cast<float4*>(trk_ptr + (2 * 8 + g_lane) * 4) = h2v;
          *reinterpret_cast<float4*>(trk_ptr + (3 * 8 + g_lane) * 4) = h3v;
        }
      }
    }

    *reinterpret_cast<float4*>(row_ptr + (0 * 8 + g_lane) * 4) = h0v;
    *reinterpret_cast<float4*>(row_ptr + (1 * 8 + g_lane) * 4) = h1v;
    *reinterpret_cast<float4*>(row_ptr + (2 * 8 + g_lane) * 4) = h2v;
    *reinterpret_cast<float4*>(row_ptr + (3 * 8 + g_lane) * 4) = h3v;
  }
}

template <typename KV_T, typename IdxT, int kMaxSteps>
void dispatch_variant_ms(int variant, float* h0, const KV_T* rawv, const KV_T* rawk,
                         const float* gk, const float* beta, const void* ssm_idx,
                         const void* acc_lens, const void* track_idx, const void* track_steps,
                         const void* ring_idx, int64_t stride_state_slot, int64_t stride_rawv_slot,
                         int64_t stride_rawk_slot, int64_t stride_gk_slot, int64_t stride_beta_slot,
                         int64_t stride_state_layer, int64_t stride_rawv_layer,
                         int64_t stride_rawk_layer, int64_t stride_gk_layer,
                         int64_t stride_beta_layer, int64_t stride_indices, int64_t stride_accept,
                         int64_t stride_track, int64_t stride_steps, int64_t stride_ring,
                         int num_layers, int B, int H, int HV, int max_cache_len,
                         int64_t null_block_id, bool use_l2norm, bool has_track, bool separate_ring,
                         cudaStream_t stream) {
  dim3 grid(B, HV, num_layers);

  auto launch_w32 = [&](auto warps_c, auto rows_c, auto mode_c) {
    constexpr int W = decltype(warps_c)::value;
    constexpr int R = decltype(rows_c)::value;
    constexpr int M = decltype(mode_c)::value;
    dim3 block(W * 32);
    if (has_track) {
      kda_fold_warp32_sm103_kernel<KV_T, IdxT, kMaxSteps, W, R, M, true>
          <<<grid, block, 0, stream>>>(h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx,
                                       track_steps, ring_idx, stride_state_slot, stride_rawv_slot,
                                       stride_rawk_slot, stride_gk_slot, stride_beta_slot,
                                       stride_state_layer, stride_rawv_layer, stride_rawk_layer,
                                       stride_gk_layer, stride_beta_layer, stride_indices,
                                       stride_accept, stride_track, stride_steps, stride_ring, H,
                                       HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    } else {
      kda_fold_warp32_sm103_kernel<KV_T, IdxT, kMaxSteps, W, R, M, false>
          <<<grid, block, 0, stream>>>(h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx,
                                       track_steps, ring_idx, stride_state_slot, stride_rawv_slot,
                                       stride_rawk_slot, stride_gk_slot, stride_beta_slot,
                                       stride_state_layer, stride_rawv_layer, stride_rawk_layer,
                                       stride_gk_layer, stride_beta_layer, stride_indices,
                                       stride_accept, stride_track, stride_steps, stride_ring, H,
                                       HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    }
  };

  auto launch_sub8 = [&](auto warps_c) {
    constexpr int W = decltype(warps_c)::value;
    dim3 block(W * 32);
    if (has_track) {
      kda_fold_subwarp8_sm103_kernel<KV_T, IdxT, kMaxSteps, W, true><<<grid, block, 0, stream>>>(
          h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx, track_steps, ring_idx,
          stride_state_slot, stride_rawv_slot, stride_rawk_slot, stride_gk_slot, stride_beta_slot,
          stride_state_layer, stride_rawv_layer, stride_rawk_layer, stride_gk_layer,
          stride_beta_layer, stride_indices, stride_accept, stride_track, stride_steps, stride_ring,
          H, HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    } else {
      kda_fold_subwarp8_sm103_kernel<KV_T, IdxT, kMaxSteps, W, false><<<grid, block, 0, stream>>>(
          h0, rawv, rawk, gk, beta, ssm_idx, acc_lens, track_idx, track_steps, ring_idx,
          stride_state_slot, stride_rawv_slot, stride_rawk_slot, stride_gk_slot, stride_beta_slot,
          stride_state_layer, stride_rawv_layer, stride_rawk_layer, stride_gk_layer,
          stride_beta_layer, stride_indices, stride_accept, stride_track, stride_steps, stride_ring,
          H, HV, max_cache_len, null_block_id, use_l2norm, separate_ring);
    }
  };

  // Variants (all using 12 KiB SMEM for max_cache_len <= 8, grid(B, HV, L)):
  //   0: 32t/row, 8 warps, 2 rows/iter, standard
  //   1: 32t/row, 8 warps, 4 rows/iter, standard
  //   2: 32t/row, 4 warps, 2 rows/iter, standard
  //   3: 32t/row, 4 warps, 4 rows/iter, standard
  //   4: 32t/row, 4 warps, 4 rows/iter, streaming cs loads/stores + __expf (default)
  //   5: 8t/row sub-warp, 8 warps, 12 KiB SMEM
  //   6: 32t/row, 8 warps, 4 rows/iter, streaming cs loads/stores + __expf
  if constexpr (kMaxSteps == 16) {
    launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{},
               std::integral_constant<int, 0>{});
    return;
  }
  switch (variant) {
    case 0:
      launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{},
                 std::integral_constant<int, 0>{});
      break;
    case 1:
      launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{},
                 std::integral_constant<int, 0>{});
      break;
    case 2:
      launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                 std::integral_constant<int, 0>{});
      break;
    case 3:
      launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                 std::integral_constant<int, 0>{});
      break;
    case 4:
      launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                 std::integral_constant<int, 3>{});
      break;
    case 5:
      launch_sub8(std::integral_constant<int, 8>{});
      break;
    case 6:
      launch_w32(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{},
                 std::integral_constant<int, 3>{});
      break;
    default:
      launch_w32(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                 std::integral_constant<int, 0>{});
      break;
  }
}

}  // namespace

void kda_replayssm_fold_sm103_run(TensorView checkpoint_state, TensorView rawv_cache,
                                  TensorView rawk_cache, TensorView gk_cache, TensorView beta_cache,
                                  TensorView ssm_state_indices, TensorView accept_lens,
                                  tvm::ffi::Optional<TensorView> track_state_indices,
                                  tvm::ffi::Optional<TensorView> track_steps,
                                  tvm::ffi::Optional<TensorView> ring_indices,
                                  int64_t max_cache_len, int64_t num_k_heads, int64_t null_block_id,
                                  bool use_qk_l2norm, int64_t variant) {
  check_cuda_tensor(checkpoint_state, "checkpoint_state");
  check_cuda_tensor(rawv_cache, "rawv_cache");
  check_cuda_tensor(rawk_cache, "rawk_cache");
  check_cuda_tensor(gk_cache, "gk_cache");
  check_cuda_tensor(beta_cache, "beta_cache");
  check_cuda_tensor(ssm_state_indices, "ssm_state_indices");
  check_cuda_tensor(accept_lens, "accept_lens");

  check_same_device(rawv_cache, checkpoint_state, "rawv_cache", "checkpoint_state");
  check_same_device(rawk_cache, checkpoint_state, "rawk_cache", "checkpoint_state");
  check_same_device(gk_cache, checkpoint_state, "gk_cache", "checkpoint_state");
  check_same_device(beta_cache, checkpoint_state, "beta_cache", "checkpoint_state");
  check_same_device(ssm_state_indices, checkpoint_state, "ssm_state_indices", "checkpoint_state");
  check_same_device(accept_lens, checkpoint_state, "accept_lens", "checkpoint_state");

  check_dtype(checkpoint_state, dl_float32, "checkpoint_state");
  check_dtype(gk_cache, dl_float32, "gk_cache");
  check_dtype(beta_cache, dl_float32, "beta_cache");

  const int64_t rawv_code = encode_dlpack_dtype(rawv_cache.dtype());
  const int64_t rawk_code = encode_dlpack_dtype(rawk_cache.dtype());
  TVM_FFI_CHECK(rawv_code == rawk_code, TypeError)
      << "rawv_cache and rawk_cache must have the same dtype";
  TVM_FFI_CHECK(
      rawv_code == bfloat16_code || rawv_code == float16_code || rawv_code == float32_code,
      TypeError)
      << "rawv_cache/rawk_cache must be bfloat16, float16, or float32";

  TVM_FFI_CHECK(checkpoint_state.ndim() == 5, ValueError)
      << "checkpoint_state must be 5D [num_layers, num_slots, HV, V, K]";
  TVM_FFI_CHECK(rawv_cache.ndim() == 5, ValueError)
      << "rawv_cache must be 5D [num_layers, num_slots_r, HV, L, V]";
  TVM_FFI_CHECK(rawk_cache.ndim() == 5, ValueError)
      << "rawk_cache must be 5D [num_layers, num_slots_r, H, L, K]";
  TVM_FFI_CHECK(gk_cache.ndim() == 5, ValueError)
      << "gk_cache must be 5D [num_layers, num_slots_r, HV, L, K]";
  TVM_FFI_CHECK(beta_cache.ndim() == 4, ValueError)
      << "beta_cache must be 4D [num_layers, num_slots_r, HV, L]";
  TVM_FFI_CHECK(ssm_state_indices.ndim() == 1, ValueError) << "ssm_state_indices must be 1D";
  TVM_FFI_CHECK(accept_lens.ndim() == 1, ValueError) << "accept_lens must be 1D";

  const int64_t num_layers = checkpoint_state.size(0);
  const int64_t HV = checkpoint_state.size(2);
  const int64_t V = checkpoint_state.size(3);
  const int64_t K = checkpoint_state.size(4);
  const int64_t B = ssm_state_indices.size(0);
  const int64_t ring_slots = rawv_cache.size(1);

  TVM_FFI_CHECK(K == kDimK && V == kDimV, ValueError)
      << "Expected K=V=128, got K=" << K << ", V=" << V;
  TVM_FFI_CHECK(max_cache_len >= 1 && max_cache_len <= 16, ValueError)
      << "max_cache_len must be in [1, 16], got " << max_cache_len;
  TVM_FFI_CHECK(num_k_heads > 0 && HV > 0 && (HV % num_k_heads == 0), ValueError)
      << "HV=" << HV << " must be a positive multiple of num_k_heads=" << num_k_heads;
  TVM_FFI_CHECK(accept_lens.size(0) == B, ValueError)
      << "accept_lens length must match ssm_state_indices";
  TVM_FFI_CHECK(rawv_cache.size(0) == num_layers && rawv_cache.size(2) == HV &&
                    rawv_cache.size(3) == max_cache_len && rawv_cache.size(4) == kDimV,
                ValueError)
      << "rawv_cache shape mismatch";
  TVM_FFI_CHECK(rawk_cache.size(0) == num_layers && rawk_cache.size(1) == ring_slots &&
                    rawk_cache.size(2) == num_k_heads && rawk_cache.size(3) == max_cache_len &&
                    rawk_cache.size(4) == kDimK,
                ValueError)
      << "rawk_cache shape mismatch";
  TVM_FFI_CHECK(gk_cache.size(0) == num_layers && gk_cache.size(1) == ring_slots &&
                    gk_cache.size(2) == HV && gk_cache.size(3) == max_cache_len &&
                    gk_cache.size(4) == kDimK,
                ValueError)
      << "gk_cache shape mismatch";
  TVM_FFI_CHECK(beta_cache.size(0) == num_layers && beta_cache.size(1) == ring_slots &&
                    beta_cache.size(2) == HV && beta_cache.size(3) == max_cache_len,
                ValueError)
      << "beta_cache shape mismatch";

  const int64_t ring_head_stride = max_cache_len * kDimK;
  TVM_FFI_CHECK(checkpoint_state.stride(4) == 1 && checkpoint_state.stride(3) == kDimK &&
                    checkpoint_state.stride(2) == kDimV * kDimK &&
                    checkpoint_state.stride(1) % 4 == 0 && checkpoint_state.stride(0) % 4 == 0,
                ValueError)
      << "checkpoint_state inner [HV, V, K] dims must be contiguous and outer strides 16B-aligned";
  TVM_FFI_CHECK(rawv_cache.stride(4) == 1 && rawv_cache.stride(3) == kDimV &&
                    rawv_cache.stride(2) == ring_head_stride && rawv_cache.stride(1) % 4 == 0 &&
                    rawv_cache.stride(0) % 4 == 0,
                ValueError)
      << "rawv_cache inner [HV, L, V] dims must be contiguous and outer strides aligned";
  TVM_FFI_CHECK(rawk_cache.stride(4) == 1 && rawk_cache.stride(3) == kDimK &&
                    rawk_cache.stride(2) == ring_head_stride && rawk_cache.stride(1) % 4 == 0 &&
                    rawk_cache.stride(0) % 4 == 0,
                ValueError)
      << "rawk_cache inner [H, L, K] dims must be contiguous and outer strides aligned";
  TVM_FFI_CHECK(gk_cache.stride(4) == 1 && gk_cache.stride(3) == kDimK &&
                    gk_cache.stride(2) == ring_head_stride && gk_cache.stride(1) % 4 == 0 &&
                    gk_cache.stride(0) % 4 == 0,
                ValueError)
      << "gk_cache inner [HV, L, K] dims must be contiguous and outer strides 16B-aligned";
  TVM_FFI_CHECK(beta_cache.stride(3) == 1 && beta_cache.stride(2) == max_cache_len, ValueError)
      << "beta_cache inner [HV, L] dims must be contiguous";

  const uintptr_t kv_align = (rawv_code == float32_code) ? 16u : 8u;
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(checkpoint_state.data_ptr()) % 16u == 0u, ValueError)
      << "checkpoint_state must be 16-byte aligned";
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(gk_cache.data_ptr()) % 16u == 0u, ValueError)
      << "gk_cache must be 16-byte aligned";
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(rawv_cache.data_ptr()) % kv_align == 0u, ValueError)
      << "rawv_cache must be vector-load aligned";
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(rawk_cache.data_ptr()) % kv_align == 0u, ValueError)
      << "rawk_cache must be vector-load aligned";

  const int64_t idx_code = encode_dlpack_dtype(ssm_state_indices.dtype());
  const bool idx_is_i64 = (idx_code == int64_code);
  TVM_FFI_CHECK(idx_is_i64 || idx_code == int32_code, TypeError)
      << "ssm_state_indices must be int32 or int64";
  TVM_FFI_CHECK(encode_dlpack_dtype(accept_lens.dtype()) == idx_code, TypeError)
      << "accept_lens dtype must match ssm_state_indices";

  TVM_FFI_CHECK(track_state_indices.has_value() == track_steps.has_value(), ValueError)
      << "track_state_indices and track_steps must be provided together";
  const bool has_track = track_state_indices.has_value();
  const bool separate_ring = ring_indices.has_value();

  const void* track_ptr = nullptr;
  const void* steps_ptr = nullptr;
  const void* ring_ptr = nullptr;
  int64_t stride_track = 0;
  int64_t stride_steps = 0;
  int64_t stride_ring = 0;

  auto validate_opt_idx = [&](const TensorView& t, const char* name, const void*& ptr_out,
                              int64_t& stride_out) {
    check_cuda_tensor(t, name);
    check_same_device(t, checkpoint_state, name, "checkpoint_state");
    TVM_FFI_CHECK(t.ndim() == 1 && t.size(0) == B, ValueError)
        << name << " must be 1D with length B";
    TVM_FFI_CHECK(encode_dlpack_dtype(t.dtype()) == idx_code, TypeError)
        << name << " dtype must match ssm_state_indices";
    ptr_out = t.data_ptr();
    stride_out = t.stride(0);
  };
  if (has_track) {
    validate_opt_idx(track_state_indices.value(), "track_state_indices", track_ptr, stride_track);
    validate_opt_idx(track_steps.value(), "track_steps", steps_ptr, stride_steps);
  }
  if (separate_ring) {
    validate_opt_idx(ring_indices.value(), "ring_indices", ring_ptr, stride_ring);
  }

  if (B == 0 || num_layers == 0) return;

  ffi::CUDADeviceGuard device_guard(checkpoint_state.device().device_id);
  const cudaStream_t stream = get_stream(checkpoint_state.device());

  float* h0_ptr = static_cast<float*>(checkpoint_state.data_ptr());
  const float* gk_ptr = static_cast<const float*>(gk_cache.data_ptr());
  const float* beta_ptr = static_cast<const float*>(beta_cache.data_ptr());

  auto launch_all = [&](auto kv_tag, auto idx_tag) {
    using KV_T = decltype(kv_tag);
    using IdxT = decltype(idx_tag);
    const KV_T* rawv_ptr = static_cast<const KV_T*>(rawv_cache.data_ptr());
    const KV_T* rawk_ptr = static_cast<const KV_T*>(rawk_cache.data_ptr());
    auto launch_ms = [&](auto ms_tag) {
      dispatch_variant_ms<KV_T, IdxT, decltype(ms_tag)::value>(
          static_cast<int>(variant), h0_ptr, rawv_ptr, rawk_ptr, gk_ptr, beta_ptr,
          ssm_state_indices.data_ptr(), accept_lens.data_ptr(), track_ptr, steps_ptr, ring_ptr,
          checkpoint_state.stride(1), rawv_cache.stride(1), rawk_cache.stride(1),
          gk_cache.stride(1), beta_cache.stride(1), checkpoint_state.stride(0),
          rawv_cache.stride(0), rawk_cache.stride(0), gk_cache.stride(0), beta_cache.stride(0),
          ssm_state_indices.stride(0), accept_lens.stride(0), stride_track, stride_steps,
          stride_ring, static_cast<int>(num_layers), static_cast<int>(B),
          static_cast<int>(num_k_heads), static_cast<int>(HV), static_cast<int>(max_cache_len),
          null_block_id, use_qk_l2norm, has_track, separate_ring, stream);
    };
    if (max_cache_len <= 8) {
      launch_ms(std::integral_constant<int, 8>{});
    } else {
      launch_ms(std::integral_constant<int, 16>{});
    }
  };

  auto dispatch_kv = [&](auto kv_tag) {
    if (idx_is_i64) {
      launch_all(kv_tag, int64_t{});
    } else {
      launch_all(kv_tag, int32_t{});
    }
  };

  if (rawv_code == bfloat16_code) {
    dispatch_kv(__nv_bfloat16{});
  } else if (rawv_code == float16_code) {
    dispatch_kv(__half{});
  } else {
    dispatch_kv(float{});
  }

  cudaError_t status = cudaGetLastError();
  TVM_FFI_CHECK(status == cudaSuccess, RuntimeError)
      << "kda_replayssm_fold_sm103_run kernel launch failed: " << cudaGetErrorString(status);
}

}  // namespace flashinfer::kda

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kda_replayssm_fold_sm103_run,
                              flashinfer::kda::kda_replayssm_fold_sm103_run);
