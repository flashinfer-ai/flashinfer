/*
 * Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace flashinfer::trtllm_dsv3_router_gemm {

struct RouterGemmTileConfig {
  int sub_threads;  // Threads along K per M-group (128 or 256)
  int m_groups;     // Independent M-groups per CTA (1 or 2)
  int tn;           // Experts (output columns) per CTA
  int min_blocks;   // __launch_bounds__ minBlocksPerMultiprocessor
  bool prefetch_b;  // Software-pipeline next K-tile of mat_b across iterations
};

template <int kNumExperts, int kNumTokens>
constexpr RouterGemmTileConfig select_router_gemm_config() {
  if constexpr (kNumExperts == 128) {
    if constexpr (kNumTokens <= 4) {
      return {128, 1, 1, 4, false};
    } else {
      return {128, 2, 1, 2, false};
    }
  } else if constexpr (kNumExperts == 256) {
    if constexpr (kNumTokens <= 4) {
      return {256, 1, 4, 2, false};
    } else {
      return {128, 2, 4, 2, false};
    }
  } else if constexpr (kNumExperts == 384) {
    if constexpr (kNumTokens <= 4) {
      return {256, 1, 4, 2, false};
    } else if constexpr (kNumTokens <= 8) {
      return {256, 1, 2, 2, false};
    } else {
      return {128, 2, 4, 2, false};
    }
  } else if constexpr (kNumExperts == 896) {
    return {128, 1, 2, (kNumTokens <= 8 ? 4 : 2), true};
  } else if constexpr (kNumExperts % 4 == 0) {
    return {128, 1, 4, 2, false};
  } else {
    return {128, 1, 1, 2, true};
  }
}

struct float8_t {
  float2 v0;
  float2 v1;
  float2 v2;
  float2 v3;
};

__device__ __forceinline__ void fma2(float2& d, float2 const& a, float2 const& b,
                                     float2 const& c) {
  d.x = fmaf(a.x, b.x, c.x);
  d.y = fmaf(a.y, b.y, c.y);
}

// Convert 8 bfloat16 values packed in a uint4 to 4 float2 pairs using packed bf16x2 -> fp32x2.
__device__ __forceinline__ float8_t bf16_uint4_to_float8(uint4 const& vec) {
  float8_t r;
  r.v0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&vec.x));
  r.v1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&vec.y));
  r.v2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&vec.z));
  r.v3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&vec.w));
  return r;
}

// Dual-chain 8-element dot-product accumulation to hide FP32 FMA latency.
__device__ __forceinline__ void fma8(float& acc, float8_t const& a, float8_t const& b) {
  float2 c0 = make_float2(acc, 0.0f);
  float2 c1 = make_float2(0.0f, 0.0f);
  fma2(c0, a.v0, b.v0, c0);
  fma2(c1, a.v1, b.v1, c1);
  fma2(c0, a.v2, b.v2, c0);
  fma2(c1, a.v3, b.v3, c1);
  acc = (c0.x + c0.y) + (c1.x + c1.y);
}

template <typename Tin, typename Tout, int kNumTokens, int kNumExperts, int kHiddenDim>
__global__ __launch_bounds__(
    select_router_gemm_config<kNumExperts, kNumTokens>().sub_threads *
        select_router_gemm_config<kNumExperts, kNumTokens>().m_groups,
    select_router_gemm_config<kNumExperts, kNumTokens>().min_blocks) void router_gemm_kernel(
    Tout* __restrict__ out, Tin const* __restrict__ mat_a, Tin const* __restrict__ mat_b) {
  static_assert(std::is_same_v<Tin, __nv_bfloat16>, "router_gemm_kernel requires bfloat16 input");
  constexpr int VPT = 8;
  static_assert(kHiddenDim % VPT == 0, "kHiddenDim must be a multiple of 8");
  constexpr RouterGemmTileConfig kCfg = select_router_gemm_config<kNumExperts, kNumTokens>();
  static_assert(kNumExperts % kCfg.tn == 0, "kNumExperts must be divisible by TN");
  static_assert(kCfg.sub_threads % 32 == 0, "kCfg.sub_threads must be a multiple of warp size");

  constexpr int kSubThreads = kCfg.sub_threads;
  constexpr int kMGroups = kCfg.m_groups;
  constexpr int TN = kCfg.tn;
  constexpr int kSubWarps = kSubThreads / 32;
  constexpr int kElemsPerIter = VPT * kSubThreads;
  constexpr int kFullIters = kHiddenDim / kElemsPerIter;
  constexpr int kTailElems = kHiddenDim - kFullIters * kElemsPerIter;
  constexpr bool kHasTail = (kTailElems > 0);
  constexpr int kTailThreads = kTailElems / VPT;

  constexpr int kMPerGrpMax = (kNumTokens + kMGroups - 1) / kMGroups;
  constexpr int kMPairs = kMPerGrpMax / 2;
  constexpr bool kHasOddM = (kMPerGrpMax % 2 == 1);
  constexpr bool kNeedBoundsCheck = (kMGroups > 1) && (kNumTokens % kMGroups != 0);

  int const tid = threadIdx.x;
  int const wg = (kMGroups == 1) ? 0 : (tid / kSubThreads);
  int const local_tid = (kMGroups == 1) ? tid : (tid % kSubThreads);
  int const n_base = static_cast<int>(blockIdx.x) * TN;

  int const m_start = (kMGroups == 1) ? 0 : (wg * kMPerGrpMax);
  int const m_end = (kMGroups == 1)
                        ? kNumTokens
                        : ((m_start + kMPerGrpMax < kNumTokens) ? (m_start + kMPerGrpMax) : kNumTokens);
  int const m_count = (kMGroups == 1) ? kNumTokens : ((m_start < kNumTokens) ? (m_end - m_start) : 0);

  float acc[TN][kMPerGrpMax];
#pragma unroll
  for (int e = 0; e < TN; e++) {
#pragma unroll
    for (int m = 0; m < kMPerGrpMax; m++) {
      acc[e][m] = 0.0f;
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  auto load_b = [&](int e, int k_off) -> uint4 {
    return *reinterpret_cast<uint4 const*>(
        mat_b + static_cast<int64_t>(n_base + e) * kHiddenDim + k_off);
  };
  auto load_a = [&](int m_global, int k_off) -> uint4 {
    return *reinterpret_cast<uint4 const*>(
        mat_a + static_cast<int64_t>(m_global) * kHiddenDim + k_off);
  };

  if constexpr (kFullIters > 0) {
    int k_off = local_tid * VPT;
    uint4 b_cur[TN];
    if constexpr (kCfg.prefetch_b) {
#pragma unroll
      for (int e = 0; e < TN; e++) {
        b_cur[e] = load_b(e, k_off);
      }
    }

#pragma unroll
    for (int ki = 0; ki < kFullIters; ki++) {
      uint4 b_next[TN];
      if constexpr (kCfg.prefetch_b) {
        if (ki + 1 < kFullIters) {
          int const next_off = (ki + 1) * kElemsPerIter + local_tid * VPT;
#pragma unroll
          for (int e = 0; e < TN; e++) {
            b_next[e] = load_b(e, next_off);
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < TN; e++) {
          b_cur[e] = load_b(e, k_off);
        }
      }

      float8_t b_f[TN];
#pragma unroll
      for (int e = 0; e < TN; e++) {
        b_f[e] = bf16_uint4_to_float8(b_cur[e]);
      }

#pragma unroll
      for (int p = 0; p < kMPairs; p++) {
        int const m0 = p * 2;
        uint4 const a0 = load_a(m_start + m0, k_off);
        uint4 const a1 = (kNeedBoundsCheck && (m_start + m0 + 1 >= kNumTokens))
                             ? make_uint4(0, 0, 0, 0)
                             : load_a(m_start + m0 + 1, k_off);
        float8_t const af0 = bf16_uint4_to_float8(a0);
        float8_t const af1 = bf16_uint4_to_float8(a1);
#pragma unroll
        for (int e = 0; e < TN; e++) {
          fma8(acc[e][m0], af0, b_f[e]);
          fma8(acc[e][m0 + 1], af1, b_f[e]);
        }
      }
      if constexpr (kHasOddM) {
        int const m0 = kMPairs * 2;
        uint4 const a0 = (kNeedBoundsCheck && (m_start + m0 >= kNumTokens))
                             ? make_uint4(0, 0, 0, 0)
                             : load_a(m_start + m0, k_off);
        float8_t const af0 = bf16_uint4_to_float8(a0);
#pragma unroll
        for (int e = 0; e < TN; e++) {
          fma8(acc[e][m0], af0, b_f[e]);
        }
      }

      if constexpr (kCfg.prefetch_b) {
        if (ki + 1 < kFullIters) {
          k_off += kElemsPerIter;
#pragma unroll
          for (int e = 0; e < TN; e++) {
            b_cur[e] = b_next[e];
          }
        }
      } else {
        k_off += kElemsPerIter;
      }
    }
  }

  if constexpr (kHasTail) {
    if (local_tid < kTailThreads) {
      int const tail_off = kFullIters * kElemsPerIter + local_tid * VPT;
      float8_t b_f[TN];
#pragma unroll
      for (int e = 0; e < TN; e++) {
        b_f[e] = bf16_uint4_to_float8(load_b(e, tail_off));
      }
#pragma unroll
      for (int m = 0; m < kMPerGrpMax; m++) {
        if constexpr (kNeedBoundsCheck) {
          if (m_start + m < kNumTokens) {
            float8_t const af = bf16_uint4_to_float8(load_a(m_start + m, tail_off));
#pragma unroll
            for (int e = 0; e < TN; e++) {
              fma8(acc[e][m], af, b_f[e]);
            }
          }
        } else {
          float8_t const af = bf16_uint4_to_float8(load_a(m_start + m, tail_off));
#pragma unroll
          for (int e = 0; e < TN; e++) {
            fma8(acc[e][m], af, b_f[e]);
          }
        }
      }
    }
  }

  // Parallel warp-level reduction into shared memory; each M-group owns kSubWarps rows.
  constexpr int kSlotOut = kMPerGrpMax * TN;
  __shared__ float sm_red[kSubWarps * kMGroups][kSlotOut];
  int const subWarp = local_tid >> 5;
  int const laneId = local_tid & 31;

#pragma unroll
  for (int m = 0; m < kMPerGrpMax; m++) {
#pragma unroll
    for (int e = 0; e < TN; e++) {
      float sum = acc[e][m];
      sum += __shfl_xor_sync(0xffffffff, sum, 16);
      sum += __shfl_xor_sync(0xffffffff, sum, 8);
      sum += __shfl_xor_sync(0xffffffff, sum, 4);
      sum += __shfl_xor_sync(0xffffffff, sum, 2);
      sum += __shfl_xor_sync(0xffffffff, sum, 1);
      if (laneId == 0) {
        sm_red[wg * kSubWarps + subWarp][m * TN + e] = sum;
      }
    }
  }

  __syncthreads();

  // Parallel final reduction and coalesced stores across local_tid < kSlotOut.
  if (local_tid < kSlotOut && (kMGroups == 1 || m_count > 0)) {
    int const m_local = local_tid / TN;
    int const e = local_tid % TN;
    if (kMGroups == 1 || m_local < m_count) {
      float final_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kSubWarps; w++) {
        final_sum += sm_red[wg * kSubWarps + w][local_tid];
      }
      int const m_global = m_start + m_local;
      int64_t const out_idx = static_cast<int64_t>(m_global) * kNumExperts + n_base + e;
      if constexpr (std::is_same_v<Tout, __nv_bfloat16>) {
        out[out_idx] = __float2bfloat16(final_sum);
      } else {
        out[out_idx] = final_sum;
      }
    }
  }

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace flashinfer::trtllm_dsv3_router_gemm
