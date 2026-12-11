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

/// \file sampling_topp_chain.cuh
/// \brief Deterministic 8-CTA thread-block-cluster top-p sampling from FP32 logits.
///
/// One 8-CTA cluster per row holds the row in registers.
/// Round 0: every CTA publishes its local max of logit / T, its sum of
/// exp(. - max), and its raw-logit argmax to every CTA in the cluster via
/// distributed shared memory (DSMEM push + one cluster barrier). Every CTA then
/// holds the row max M, the normalizer Z, and every CTA's exclusive mass prefix
/// in fixed CTA order.
///
/// A Philox4x32-10 coin picks the token whose running mass crosses u * Z in
/// fixed (CTA, thread, item) order; its owner pushes (token, mass) to the
/// cluster. When top_p < 1, every CTA sums the mass strictly above the picked
/// token: the sample is accepted iff that mass is strictly below top_p * Z
/// (matching the nucleus v >= v* where v* is the largest value with
/// S(>= v*) >= top_p * Z). On rejection, the picked mass becomes a strict lower
/// bound for the next round; past kMaxRounds, the row falls back to its
/// raw-logit argmax (which is always in the nucleus).
///
/// Every reduction uses a fixed order and the coins come from Philox4x32-10
/// keyed by the caller seed and a persistent device step counter advanced by
/// the last CTA of each launch, so equal inputs produce bitwise-identical
/// outputs across devices/ranks, both eagerly and under CUDA-graph replay.

#pragma once

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "utils.cuh"

namespace flashinfer {
namespace sampling {
namespace cluster_topp {

namespace cg = cooperative_groups;

/// CTAs per row (one portable SM90+ cluster).
inline constexpr uint32_t kCluster = 8;
inline constexpr uint32_t kWarpThreads = 32;
inline constexpr uint32_t kFullMask = 0xffffffffu;
inline constexpr uint32_t kThreads = 1024;
inline constexpr uint32_t kMaxItems = 32;
inline constexpr uint32_t kMaxVocab = kCluster * kThreads * kMaxItems;
inline constexpr uint32_t kMaxRows = 65535;
/// Bound on rejection-sampling rounds per row; raw-logit argmax is taken past it.
inline constexpr uint32_t kMaxRounds = 32;
inline constexpr int32_t kNone = INT32_MAX;

/// Persistent per-device state (int64 [4]):
///   kStep       - coin-stream step counter, advanced once per launch
///   kArrive     - CTA arrival counter for the active launch (zero between calls)
///   kMultiRound - cumulative rows needing > 1 sampling round
///   kCapped     - cumulative rows reaching kMaxRounds and falling back to argmax
enum StateSlot : int { kStep = 0, kArrive = 1, kMultiRound = 2, kCapped = 3 };

struct Params {
  const float* __restrict__ logits;
  int64_t row_stride;
  const float* __restrict__ temperatures;
  int64_t temperature_stride;
  const float* __restrict__ top_ps;  ///< nullptr: top_p = 1.0f on every row
  int64_t top_p_stride;
  int32_t* __restrict__ tokens;  ///< [rows]: sampled token id
  int32_t* __restrict__ argmax;  ///< [rows] or nullptr: raw-logit argmax
  unsigned long long* __restrict__ state;
  uint32_t group_size;  ///< consecutive rows per request (request = row / group_size)
  uint32_t vocab;
  uint64_t seed;
};

/// Per-CTA round-0 summary pushed to every CTA of the cluster.
struct alignas(16) Publish {
  float max_scaled;  ///< max of logit / T over the CTA's tokens (-inf if none)
  float sum_exp;     ///< sum of exp(logit / T - max_scaled)
  float max_logit;   ///< raw-logit argmax value (torch.argmax order)
  int32_t argmax;    ///< raw-logit argmax index
};

/// Whether (a, ai) precedes (b, bi) in torch.argmax order: NaN first, then
/// larger values, ties to the lower index.
__device__ __forceinline__ bool argmax_before(float a, int32_t ai, float b, int32_t bi) {
  const bool a_nan = a != a;
  const bool b_nan = b != b;
  if (a_nan != b_nan) return a_nan;
  if (a_nan || a == b) return ai < bi;
  return a > b;
}

/// Philox4x32-10 (Random123).
__device__ __forceinline__ uint4 philox4x32_10(uint4 counter, uint2 key) {
  constexpr uint32_t kM0 = 0xD2511F53u;
  constexpr uint32_t kM1 = 0xCD9E8D57u;
  constexpr uint32_t kW0 = 0x9E3779B9u;
  constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const uint32_t hi0 = __umulhi(kM0, counter.x);
    const uint32_t lo0 = kM0 * counter.x;
    const uint32_t hi1 = __umulhi(kM1, counter.z);
    const uint32_t lo1 = kM1 * counter.z;
    counter = make_uint4(hi1 ^ counter.y ^ key.x, lo1, hi0 ^ counter.w ^ key.y, lo0);
    key.x += kW0;
    key.y += kW1;
  }
  return counter;
}

/// Uniform coin in [0, 1 - 2^-24] for (seed, step, row, round).
__device__ __forceinline__ float philox_coin(uint64_t seed, uint64_t step, uint32_t row,
                                             uint32_t round) {
  const uint4 bits = philox4x32_10(
      make_uint4(static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32), row, round >> 2),
      make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)));
  const uint32_t lane = round & 3u;
  const uint32_t word = lane == 0 ? bits.x : (lane == 1 ? bits.y : (lane == 2 ? bits.z : bits.w));
  return static_cast<float>(word >> 8) * 0x1p-24f;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (uint32_t mask = kWarpThreads / 2; mask >= 1; mask >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(kFullMask, val, mask));
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (uint32_t mask = kWarpThreads / 2; mask >= 1; mask >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, mask);
  }
  return val;
}

__device__ __forceinline__ float warp_inclusive_sum(float val, uint32_t lane) {
#pragma unroll
  for (uint32_t offset = 1; offset < kWarpThreads; offset <<= 1) {
    const float other = __shfl_up_sync(kFullMask, val, offset);
    if (lane >= offset) {
      val += other;
    }
  }
  return val;
}

template <bool kUsePDL>
__device__ __forceinline__ void pdl_wait_primary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
}

/// Cluster-wide values every CTA reads after an exchange (written by thread 0).
struct RowView {
  float mass[kCluster];    ///< each CTA's mass in the row scale (masked after round 0)
  float prefix[kCluster];  ///< exclusive prefix of `mass` in CTA order
  float total;
  float scale;  ///< this CTA's local-to-row scale exp(cta_max - row_max)
};

__device__ __forceinline__ void fill_view(RowView& view, const float* mass, float scale) {
  float total = 0.0f;
#pragma unroll
  for (uint32_t r = 0; r < kCluster; ++r) {
    view.mass[r] = mass[r];
    view.prefix[r] = total;
    total += mass[r];
  }
  view.total = total;
  view.scale = scale;
}

/**
 * \brief One deterministic top-p sample per row (and optional raw-logit argmax).
 *
 * Grid (kCluster, rows), cluster (kCluster, 1, 1), kNumThreads threads.
 * CTA c owns tokens c * kChunk + k * kNumThreads + tid (k < kItems); the
 * inverse-CDF sampling order is (c, tid, k).
 */
template <uint32_t kNumThreads, uint32_t kItems, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads, 1)
    cluster_top_p_sampling_from_logits_kernel(const Params p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr uint32_t kWarps = kNumThreads / kWarpThreads;
  constexpr uint32_t kChunk = kItems * kNumThreads;
  static_assert(kNumThreads % kWarpThreads == 0 && kWarps <= kWarpThreads);

  __shared__ Publish s_pub[kCluster];  // round-0 summaries, pushed by every CTA
  __shared__ float s_w[kCluster];      // masked masses of rounds > 0, pushed
  __shared__ float s_g[kCluster];      // mass strictly above the sample, pushed
  __shared__ int32_t s_pick_token;     // pushed by the round's owner CTA
  __shared__ float s_pick_value;
  __shared__ RowView s_view;
  __shared__ int32_t s_amax;
  __shared__ float s_wmax[kWarps];
  __shared__ float s_wval[kWarps];
  __shared__ float s_wscan[kWarps];
  __shared__ float s_wsum[kWarps];
  __shared__ int32_t s_widx[kWarps];
  __shared__ int32_t s_first;
  __shared__ int32_t s_last;

  cg::cluster_group cluster = cg::this_cluster();
  const uint32_t crank = cluster.block_rank();
  const uint32_t row = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % kWarpThreads;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t request = row / p.group_size;
  const uint32_t base = crank * kChunk;
  if (tid == 0) {
    s_first = kNone;
    s_last = -1;
    s_pick_token = -1;
  }
  // A CTA may write another CTA's shared memory only once every CTA of the
  // cluster has started: arrive now and wait before the first DSMEM push.
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  pdl_wait_primary<kUsePDL>();

  const uint64_t step =
      static_cast<uint64_t>(reinterpret_cast<volatile unsigned long long*>(p.state)[kStep]);
  const float temperature = p.temperatures[static_cast<int64_t>(request) * p.temperature_stride];
  const float top_p =
      p.top_ps != nullptr ? p.top_ps[static_cast<int64_t>(request) * p.top_p_stride] : 1.0f;
  const float* src = p.logits + static_cast<int64_t>(row) * p.row_stride;
  const bool unit_temperature = temperature == 1.0f;

  // ---- load, scale, local max, raw-logit argmax (round-cap fallback) ----
  float e[kItems];
  float local_max = -INFINITY;
  float best_value = -INFINITY;
  int32_t best_index = kNone;
#pragma unroll
  for (uint32_t k = 0; k < kItems; ++k) {
    const uint32_t idx = base + k * kNumThreads + tid;
    float scaled = -INFINITY;
    if (idx < p.vocab) {
      const float raw = src[idx];
      if (argmax_before(raw, static_cast<int32_t>(idx), best_value, best_index)) {
        best_value = raw;
        best_index = static_cast<int32_t>(idx);
      }
      // IEEE round-to-nearest division matching logits / temperature (exact at T = 1).
      scaled = unit_temperature ? raw : __fdiv_rn(raw, temperature);
    }
    e[k] = scaled;
    local_max = fmaxf(local_max, scaled);
  }
  // CTA barrier 1: warp max and warp argmax.
  local_max = warp_reduce_max(local_max);
#pragma unroll
  for (uint32_t mask = kWarpThreads / 2; mask >= 1; mask >>= 1) {
    const float other_value = __shfl_xor_sync(kFullMask, best_value, mask);
    const int32_t other_index = __shfl_xor_sync(kFullMask, best_index, mask);
    if (argmax_before(other_value, other_index, best_value, best_index)) {
      best_value = other_value;
      best_index = other_index;
    }
  }
  if (lane == 0) {
    s_wmax[warp_id] = local_max;
    s_wval[warp_id] = best_value;
    s_widx[warp_id] = best_index;
  }
  __syncthreads();
  float cta_max = -INFINITY;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    cta_max = fmaxf(cta_max, s_wmax[w]);
  }

  // CTA barrier 2: exclusive prefix (thread order) of the local masses.
  float thread_mass = 0.0f;
#pragma unroll
  for (uint32_t k = 0; k < kItems; ++k) {
    e[k] = (cta_max == -INFINITY || e[k] == -INFINITY) ? 0.0f : __expf(e[k] - cta_max);
    thread_mass += e[k];
  }
  float excl;
  float cta_sum;
  {
    const float inclusive = warp_inclusive_sum(thread_mass, lane);
    const float in_warp = __shfl_up_sync(kFullMask, inclusive, 1);
    if (lane == kWarpThreads - 1) s_wscan[warp_id] = inclusive;
    __syncthreads();
    float before = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
      const float v = s_wscan[w];
      if (w < warp_id) before += v;
      sum += v;
    }
    excl = before + (lane == 0 ? 0.0f : in_warp);
    cta_sum = sum;
  }

  // ---- round-0 exchange (cluster barrier 1) ----
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (tid == 0) {
    float amax_value = s_wval[0];
    int32_t amax_index = s_widx[0];
#pragma unroll
    for (uint32_t w = 1; w < kWarps; ++w) {
      if (argmax_before(s_wval[w], s_widx[w], amax_value, amax_index)) {
        amax_value = s_wval[w];
        amax_index = s_widx[w];
      }
    }
    const Publish pub{cta_max, cta_sum, amax_value, amax_index};
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      *cluster.map_shared_rank(&s_pub[crank], r) = pub;
    }
  }
  cluster.sync();
  // CTA barrier 3: build cluster row view.
  if (tid == 0) {
    float row_max = -INFINITY;
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      row_max = fmaxf(row_max, s_pub[r].max_scaled);
    }
    float mass[kCluster];
    float scale = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      const float m = s_pub[r].max_scaled;
      const float f = m == -INFINITY ? 0.0f : expf(m - row_max);
      if (r == crank) scale = f;
      mass[r] = s_pub[r].sum_exp * f;
    }
    fill_view(s_view, mass, scale);
    float amax_value = s_pub[0].max_logit;
    int32_t amax_index = s_pub[0].argmax;
#pragma unroll
    for (uint32_t r = 1; r < kCluster; ++r) {
      if (argmax_before(s_pub[r].max_logit, s_pub[r].argmax, amax_value, amax_index)) {
        amax_value = s_pub[r].max_logit;
        amax_index = s_pub[r].argmax;
      }
    }
    s_amax = amax_index;
  }
  __syncthreads();
  const float norm = s_view.total;  // Z, reference mass for the top-p test
  const float scale = s_view.scale;

  // ---- sampling rounds ----
  int32_t token = -1;
  float lower = -1.0f;  // round > 0: masses <= lower are excluded
  bool accepted = false;
  uint32_t round = 0;
  for (; round < kMaxRounds; ++round) {
    if (round > 0) {
      float masked = 0.0f;
#pragma unroll
      for (uint32_t k = 0; k < kItems; ++k) {
        masked += e[k] > lower ? e[k] : 0.0f;
      }
      const float inclusive = warp_inclusive_sum(masked, lane);
      const float in_warp = __shfl_up_sync(kFullMask, inclusive, 1);
      if (lane == kWarpThreads - 1) s_wscan[warp_id] = inclusive;
      if (tid == 0) {
        s_first = kNone;
        s_last = -1;
      }
      __syncthreads();
      float before = 0.0f;
      float sum = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) {
        const float v = s_wscan[w];
        if (w < warp_id) before += v;
        sum += v;
      }
      excl = before + (lane == 0 ? 0.0f : in_warp);
      if (tid == 0) {
#pragma unroll
        for (uint32_t r = 0; r < kCluster; ++r) {
          *cluster.map_shared_rank(&s_w[crank], r) = sum;
        }
      }
      cluster.sync();
      if (tid == 0) fill_view(s_view, s_w, scale);
      __syncthreads();
    }
    const float target = philox_coin(p.seed, step, row, round) * s_view.total;
    // Owner CTA: first CTA whose running mass passes target, else (rounding)
    // the last CTA with positive mass. Identical across all CTAs.
    int32_t owner = -1;
    int32_t last_owner = -1;
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      if (s_view.mass[r] > 0.0f) {
        last_owner = static_cast<int32_t>(r);
        if (owner < 0 && s_view.prefix[r] + s_view.mass[r] > target) {
          owner = static_cast<int32_t>(r);
        }
      }
    }
    const bool clamp = owner < 0;
    if (clamp) owner = last_owner;
    if (owner < 0) break;  // no positive mass anywhere: fall back to argmax

    if (static_cast<int32_t>(crank) == owner) {
      // In CTA-local scale on round 0, row scale on subsequent rounds.
      const float local_target =
          clamp ? INFINITY
                : (round == 0 ? (target - s_view.prefix[owner]) / scale
                              : target - s_view.prefix[owner]);
      float running = excl;
      int32_t first = kNone;
      int32_t last = -1;
#pragma unroll
      for (uint32_t k = 0; k < kItems; ++k) {
        const float m = (round == 0 || e[k] > lower) ? e[k] : 0.0f;
        if (m > 0.0f) {
          const int32_t pos = static_cast<int32_t>(tid * kItems + k);
          last = pos;
          running += m;
          if (first == kNone && running > local_target) first = pos;
        }
      }
      if (first != kNone) atomicMin(&s_first, first);
      if (last >= 0) atomicMax(&s_last, last);
      // CTA barrier 4 (owner only).
      __syncthreads();
      const int32_t pos = s_first != kNone ? s_first : s_last;
      if (pos >= 0 && static_cast<uint32_t>(pos) / kItems == tid) {
        const uint32_t k_pick = static_cast<uint32_t>(pos) % kItems;
        float value = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kItems; ++k) {
          if (k == k_pick) value = e[k];
        }
        const int32_t picked_token = static_cast<int32_t>(base + k_pick * kNumThreads + tid);
        const float picked_value = round == 0 ? value * scale : value;
#pragma unroll
        for (uint32_t r = 0; r < kCluster; ++r) {
          *cluster.map_shared_rank(&s_pick_token, r) = picked_token;
          *cluster.map_shared_rank(&s_pick_value, r) = picked_value;
        }
      }
    }
    // Cluster barrier 2.
    cluster.sync();
    token = s_pick_token;
    const float picked = s_pick_value;
    if (top_p >= 1.0f || token < 0) {
      accepted = token >= 0;
      break;
    }
    // Top-p test: total mass strictly above the picked token in row scale.
    float above = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < kItems; ++k) {
      const float m = round == 0 ? e[k] * scale : e[k];
      above += m > picked ? m : 0.0f;
    }
    above = warp_reduce_sum(above);
    if (lane == 0) s_wsum[warp_id] = above;
    __syncthreads();
    if (tid == 0) {
      float cta_above = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) {
        cta_above += s_wsum[w];
      }
#pragma unroll
      for (uint32_t r = 0; r < kCluster; ++r) {
        *cluster.map_shared_rank(&s_g[crank], r) = cta_above;
      }
    }
    cluster.sync();
    float mass_above = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      mass_above += s_g[r];
    }
    if (mass_above < top_p * norm) {
      accepted = true;
      break;
    }
    if (round == 0) {
#pragma unroll
      for (uint32_t k = 0; k < kItems; ++k) {
        e[k] *= scale;
      }
    }
    lower = picked;
  }

  if (crank == 0 && tid == 0) {
    const int32_t amax = s_amax != kNone ? s_amax : 0;
    p.tokens[row] = accepted ? token : amax;
    if (p.argmax != nullptr) {
      p.argmax[row] = amax;
    }
    if (round > 0) atomicAdd(&p.state[kMultiRound], 1ull);
    if (!accepted) atomicAdd(&p.state[kCapped], 1ull);
  }
  // Last CTA of the launch advances the coin stream; every CTA read `step`
  // before arriving here.
  if (tid == 0) {
    __threadfence();
    const unsigned long long ctas = static_cast<unsigned long long>(gridDim.x) * gridDim.y;
    if (atomicAdd(&p.state[kArrive], 1ull) == ctas - 1) {
      p.state[kArrive] = 0;
      atomicAdd(&p.state[kStep], 1ull);
      __threadfence();
    }
  }
#endif
}

template <uint32_t kItems, bool kUsePDL>
inline cudaError_t launch_cluster_top_p_kernel(const Params& params, uint32_t rows,
                                               cudaStream_t stream) {
  auto kernel = cluster_top_p_sampling_from_logits_kernel<kThreads, kItems, kUsePDL>;
  cudaFuncAttributes func_attr;
  FLASHINFER_CUDA_CALL(cudaFuncGetAttributes(&func_attr, kernel));
  if (func_attr.ptxVersion < 90) {
    return cudaErrorNotSupported;
  }

  cudaLaunchAttribute attrs[2];
  int num_attrs = 0;
  attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
  attrs[num_attrs].val.clusterDim.x = kCluster;
  attrs[num_attrs].val.clusterDim.y = 1;
  attrs[num_attrs].val.clusterDim.z = 1;
  ++num_attrs;
  if constexpr (kUsePDL) {
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++num_attrs;
  }

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kCluster, rows, 1);
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = num_attrs;
  return cudaLaunchKernelEx(&config, kernel, params);
}

template <bool kUsePDL>
inline cudaError_t dispatch_items(uint32_t items_needed, const Params& params, uint32_t rows,
                                  cudaStream_t stream) {
  if (items_needed <= 1) return launch_cluster_top_p_kernel<1, kUsePDL>(params, rows, stream);
  if (items_needed <= 2) return launch_cluster_top_p_kernel<2, kUsePDL>(params, rows, stream);
  if (items_needed <= 4) return launch_cluster_top_p_kernel<4, kUsePDL>(params, rows, stream);
  if (items_needed <= 6) return launch_cluster_top_p_kernel<6, kUsePDL>(params, rows, stream);
  if (items_needed <= 8) return launch_cluster_top_p_kernel<8, kUsePDL>(params, rows, stream);
  if (items_needed <= 12) return launch_cluster_top_p_kernel<12, kUsePDL>(params, rows, stream);
  if (items_needed <= 16) return launch_cluster_top_p_kernel<16, kUsePDL>(params, rows, stream);
  if (items_needed <= 20) return launch_cluster_top_p_kernel<20, kUsePDL>(params, rows, stream);
  if (items_needed <= 24) return launch_cluster_top_p_kernel<24, kUsePDL>(params, rows, stream);
  if (items_needed <= 32) return launch_cluster_top_p_kernel<32, kUsePDL>(params, rows, stream);
  return cudaErrorInvalidValue;
}

inline cudaError_t ClusterTopPSamplingFromLogits(const Params& params, uint32_t rows,
                                                 bool enable_pdl, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if (rows > kMaxRows || params.vocab == 0 || params.vocab > kMaxVocab) {
    return cudaErrorInvalidValue;
  }
  const uint32_t items_needed =
      (params.vocab + kCluster * kThreads - 1) / (kCluster * kThreads);
  if (enable_pdl) {
    return dispatch_items<true>(items_needed, params, rows, stream);
  }
  return dispatch_items<false>(items_needed, params, rows, stream);
}

}  // namespace cluster_topp
}  // namespace sampling
}  // namespace flashinfer
