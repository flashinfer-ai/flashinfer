/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include "mma_utils.cuh"
#include "scheduler.cuh"
#include "tma_utils.cuh"
#include "utils.cuh"

namespace deep_gemm {

enum class Layout { RowMajor, ColMajor };

template <uint32_t kNumTMAThreads, uint32_t kNumMathThreadsPerGroup>
__device__ __host__ constexpr int get_num_threads_per_sm(int block_m) {
  DG_STATIC_ASSERT(kNumMathThreadsPerGroup == 128, "Only support 128 threads per math group");
  return (block_m == 64 ? 1 : 2) * kNumMathThreadsPerGroup + kNumTMAThreads;
}

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t NUM_WARPS_PER_BLOCK>
static __device__ __forceinline__ void write_result_to_gmem(
    __nv_bfloat16* gmem_d_this_block, __nv_bfloat16 const* smem_d, uint32_t const m_offset,
    uint32_t const m_boundary, uint32_t const n_offset, uint32_t const shape_n,
    uint32_t const ld_output) {
  uint32_t const warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  uint32_t const lane_idx = get_lane_id();
  constexpr uint32_t int4_per_tile_line = BLOCK_N * sizeof(__nv_bfloat16) / sizeof(int4);
  uint32_t const int4_per_line = min(BLOCK_N, shape_n - n_offset) / 8;
  auto const* smem_d_int4 = reinterpret_cast<int4 const*>(smem_d);
  // Cover 128-column rows with half a warp and 64-column rows with a quarter warp.
  constexpr uint32_t rows_per_warp =
      int4_per_tile_line == 16 ? 2 : (int4_per_tile_line == 8 ? 4 : 1);
  constexpr uint32_t lanes_per_row = 32 / rows_per_warp;
  uint32_t const first_row = rows_per_warp * warp_idx + lane_idx / lanes_per_row;
  uint32_t const first_elem = lane_idx % lanes_per_row;
  for (uint32_t row = first_row; row < BLOCK_M && m_offset + row < m_boundary;
       row += rows_per_warp * NUM_WARPS_PER_BLOCK) {
    auto* dst = reinterpret_cast<int4*>(gmem_d_this_block + uint64_t(row) * ld_output + n_offset);
    for (uint32_t elem = first_elem; elem < int4_per_line; elem += lanes_per_row) {
      dst[elem] = ld_shared(smem_d_int4 + row * int4_per_tile_line + elem);
    }
  }
}

namespace detail {

using Barrier = cutlass::arch::ClusterTransactionBarrier;

template <uint32_t kNumStages>
struct PipelineState {
  uint32_t stage_idx = 0;
  uint32_t stage_phase = 0;

  __device__ __forceinline__ void advance() {
    if (++stage_idx == kNumStages) {
      stage_idx = 0;
      stage_phase ^= 1;
    }
  }
};

template <uint32_t kNumStages, uint32_t kNumKBlocks>
constexpr bool kLoopPeelsFirstBlock =
    (kNumKBlocks == kNumStages) || (kNumKBlocks < kNumStages && kNumStages % kNumKBlocks == 0) ||
    (kNumKBlocks % kNumStages != 0 && kNumKBlocks <= 4);

// Advances `pipe` across tile boundaries while keeping stage indices compile-time constants
// whenever kNumKBlocks is divisible by kNumStages (or in the aligned body of long-K loops).
// The 40-register TMA producer sets kUnrollStages=false so 7-8 unrolled TMA copies cannot spill.
template <uint32_t kNumStages, uint32_t kNumKBlocks, bool kUnrollStages = true, typename Body>
__device__ __forceinline__ void for_each_k_stage(PipelineState<kNumStages>& pipe,
                                                 Body const& body) {
  if constexpr (!kUnrollStages) {
    if constexpr (kNumKBlocks % kNumStages == 0) {
      constexpr uint32_t kNumIters = kNumKBlocks / kNumStages;
#pragma unroll 1
      for (uint32_t k_iter = 0; k_iter < kNumIters; ++k_iter) {
        uint32_t const phase = pipe.stage_phase;
#pragma unroll 1
        for (uint32_t s = 0; s < kNumStages; ++s) {
          body.template operator()<false>(k_iter * kNumStages + s, s, phase);
        }
        pipe.stage_phase = phase ^ 1;
      }
    } else {
#pragma unroll 1
      for (uint32_t k_block = 0; k_block < kNumKBlocks; ++k_block) {
        body.template operator()<false>(k_block, pipe.stage_idx, pipe.stage_phase);
        pipe.advance();
      }
    }
    return;
  }
  if constexpr (kNumKBlocks % kNumStages == 0) {
    // Stage is guaranteed 0 at every tile boundary; inner loop uses compile-time stage s.
    constexpr uint32_t kNumIters = kNumKBlocks / kNumStages;
    if constexpr (kNumIters == 1) {
      uint32_t const phase = pipe.stage_phase;
      body.template operator()<true>(0, 0, phase);
      if constexpr (kNumStages > 1) {
#pragma unroll
        for (uint32_t s = 1; s < kNumStages; ++s) {
          body.template operator()<false>(s, s, phase);
        }
      }
      pipe.stage_phase = phase ^ 1;
    } else {
#pragma unroll 1
      for (uint32_t k_iter = 0; k_iter < kNumIters; ++k_iter) {
        uint32_t const phase = pipe.stage_phase;
#pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) {
          body.template operator()<false>(k_iter * kNumStages + s, s, phase);
        }
        pipe.stage_phase = phase ^ 1;
      }
    }
  } else if constexpr (kNumKBlocks < kNumStages && kNumStages % kNumKBlocks == 0) {
    // Tile never wraps mid-tile (e.g. K=128/256/512 with 8 stages); phase is constant within tile.
    uint32_t const base_stage = pipe.stage_idx;
    uint32_t const phase = pipe.stage_phase;
    body.template operator()<true>(0, base_stage, phase);
    if constexpr (kNumKBlocks > 1) {
#pragma unroll
      for (uint32_t k_block = 1; k_block < kNumKBlocks; ++k_block) {
        body.template operator()<false>(k_block, base_stage + k_block, phase);
      }
    }
    uint32_t next_stage = base_stage + kNumKBlocks;
    if (next_stage == kNumStages) {
      next_stage = 0;
      pipe.stage_phase = phase ^ 1;
    }
    pipe.stage_idx = next_stage;
  } else if constexpr (kNumKBlocks <= 4) {
    body.template operator()<true>(0, pipe.stage_idx, pipe.stage_phase);
    pipe.advance();
    if constexpr (kNumKBlocks > 1) {
#pragma unroll
      for (uint32_t k_block = 1; k_block < kNumKBlocks; ++k_block) {
        body.template operator()<false>(k_block, pipe.stage_idx, pipe.stage_phase);
        pipe.advance();
      }
    }
  } else if constexpr (kNumKBlocks >= 2 * kNumStages) {
    // Align to stage 0, run compile-time unrolled full-ring chunks, then finish the wrap-free tail.
    uint32_t k_block = 0;
#pragma unroll 1
    while (pipe.stage_idx != 0) {
      body.template operator()<false>(k_block, pipe.stage_idx, pipe.stage_phase);
      pipe.advance();
      ++k_block;
    }
#pragma unroll 1
    while (k_block + kNumStages <= kNumKBlocks) {
      uint32_t const phase = pipe.stage_phase;
#pragma unroll
      for (uint32_t s = 0; s < kNumStages; ++s) {
        body.template operator()<false>(k_block + s, s, phase);
      }
      pipe.stage_phase = phase ^ 1;
      k_block += kNumStages;
    }
    uint32_t const tail_phase = pipe.stage_phase;
    uint32_t tail_stage = 0;
#pragma unroll 1
    for (; k_block < kNumKBlocks; ++k_block, ++tail_stage) {
      body.template operator()<false>(k_block, tail_stage, tail_phase);
    }
    pipe.stage_idx = tail_stage;
  } else {
#pragma unroll 1
    for (uint32_t k_block = 0; k_block < kNumKBlocks; ++k_block) {
      body.template operator()<false>(k_block, pipe.stage_idx, pipe.stage_phase);
      pipe.advance();
    }
  }
}

template <bool kSwapAB, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t kNumStages,
          uint32_t kNumTMAMulticast>
struct TmaStep {
  static constexpr GemmSmemLayout kLayout{kNumStages, BLOCK_M, BLOCK_N, BLOCK_K, kSwapAB};
  static constexpr uint32_t kScaleStride = kLayout.scale_stride_bytes / sizeof(float);
  static constexpr uint32_t kTxBytes =
      kLayout.a_stage_bytes + kLayout.b_stage_bytes + kLayout.scale_bytes;

  Barrier* full_barriers_base;
  Barrier* empty_barriers_base;
  __nv_fp8_e4m3* smem_a;
  __nv_fp8_e4m3* smem_b;
  float* smem_scales;
  CUtensorMap const* tensor_map_a;
  CUtensorMap const* tensor_map_b;
  CUtensorMap const* tensor_map_act_scales;
  uint32_t a_idx, b_idx, scale_row, scale_k;
  bool evict_first_weight;

  template <bool /*kFirst*/>
  __device__ __forceinline__ void operator()(uint32_t k_block, uint32_t stage,
                                             uint32_t phase) const {
    empty_barriers_base[stage].wait(phase ^ 1);
    auto* bar = reinterpret_cast<uint64_t*>(full_barriers_base + stage);
    constexpr uint64_t kEvictNormal = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
    constexpr uint64_t kEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST);
    uint64_t const weight_hint = evict_first_weight ? kEvictFirst : kEvictNormal;
    tma_copy<kSwapAB ? 1 : kNumTMAMulticast>(
        tensor_map_a, bar, smem_a + stage * kLayout.a_stage_bytes, k_block * BLOCK_K, a_idx,
        kSwapAB ? weight_hint : kEvictNormal);
    tma_copy<kSwapAB ? kNumTMAMulticast : 1>(
        tensor_map_b, bar, smem_b + stage * kLayout.b_stage_bytes, k_block * BLOCK_K, b_idx,
        kSwapAB ? kEvictNormal : weight_hint);
    tma_copy<kNumTMAMulticast>(tensor_map_act_scales, bar, smem_scales + stage * kScaleStride,
                               scale_row, scale_k + k_block);
    // Scale slots are padded to 128 bytes, but TMA transfers exactly kRows floats.
    full_barriers_base[stage].arrive_and_expect_tx(kTxBytes);
  }
};

template <bool kSwapAB, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t kNumStages,
          uint32_t kNumKBlocks, uint32_t kNumTMAMulticast>
struct TileMma {
  static constexpr GemmSmemLayout kLayout{kNumStages, BLOCK_M, BLOCK_N, BLOCK_K, kSwapAB};
  static constexpr uint32_t kScaleStride = kLayout.scale_stride_bytes / sizeof(float);
  static constexpr bool kMustUseUniformedScaleB = BLOCK_K % BLOCK_N == 0;
  static constexpr bool kPingPong =
      (BLOCK_M == 128 && BLOCK_N >= 72 && kNumKBlocks >= 8 && kNumStages >= 2);
  using MMA = typename FP8MMASelector<BLOCK_N>::type;
  static constexpr int kNumAccum = MMA::kNumAccum;
  static constexpr int kNumScales = kSwapAB ? kNumAccum / 4 : (kMustUseUniformedScaleB ? 1 : 2);
  static constexpr uint64_t kADescStageStep = kLayout.a_stage_bytes >> 4;
  static constexpr uint64_t kBDescStageStep = kLayout.b_stage_bytes >> 4;
  static constexpr uint64_t kDescKStep = MMA::K >> 4;

  static_assert(kLayout.size() <= GemmSmemLayout::kCapacity &&
                    GemmSmemLayout::kCapacity < (1 << 18),
                "SMEM descriptor offset must fit within 14-bit start_address");
  static_assert(MMA::K % 16 == 0 && (BLOCK_K - MMA::K) / 16 < 64, "Invalid WGMMA K step");

  Barrier* full_barriers_base;
  Barrier* empty_barriers_base;
  float const* smem_scales;
  float const* weight_scales;
  uint64_t desc_a_root;
  uint64_t desc_b_root;
  uint32_t num_former_iters;
  bool has_second_scale_b;
  uint32_t warp_idx, lane_idx;

  __device__ __forceinline__ float2 load_weight_scales(uint32_t k_block) const {
    float2 scales{__ldg(weight_scales + k_block), 0.0f};
    if constexpr (!kSwapAB && !kMustUseUniformedScaleB) {
      if (has_second_scale_b) scales.y = __ldg(weight_scales + kNumKBlocks + k_block);
    }
    return scales;
  }

  __device__ __forceinline__ void load_scales(uint32_t stage, float2 weight, float2* scales) const {
    auto const* act = smem_scales + stage * kScaleStride;
    if constexpr (kSwapAB) {
      uint32_t const scale_offset = (lane_idx & 3u) * 2;
#pragma unroll
      for (int i = 0; i < kNumScales; ++i) {
        auto const b = ld_shared(reinterpret_cast<float2 const*>(act + i * 8 + scale_offset));
        scales[i] = {weight.x * b.x, weight.x * b.y};
      }
    } else {
      uint32_t const row = warp_idx * 16 + (lane_idx >> 2);
      float const a0 = ld_shared(act + row), a1 = ld_shared(act + row + 8);
      scales[0] = {a0 * weight.x, a1 * weight.x};
      if constexpr (!kMustUseUniformedScaleB) scales[1] = {a0 * weight.y, a1 * weight.y};
    }
  }

  template <bool kFirst>
  __device__ __forceinline__ void step(uint32_t k_block, uint32_t stage, uint32_t phase,
                                       float (&accum)[kNumAccum],
                                       float (&final_accum)[kNumAccum]) const {
    // Issue CTA-uniform weight scale load before TMA wait; consumed while WGMMA executes.
    auto const weight = load_weight_scales(k_block);
    full_barriers_base[stage].wait(phase);

    if constexpr (kPingPong) {
      // Stagger the two math warpgroups so one warpgroup's FP32 scale promotion overlaps
      // the other warpgroup's WGMMA execution without contending on FP32 cores.
      cutlass::arch::NamedBarrier::sync(256u, 1u + (warp_idx >> 2));
    }
    uint64_t const desc_a_stage = desc_a_root + uint64_t(stage) * kADescStageStep;
    uint64_t const desc_b_stage = desc_b_root + uint64_t(stage) * kBDescStageStep;
#pragma unroll
    for (int i = 0; i < kNumAccum; ++i) warpgroup_fence_operand(accum[i]);
    warpgroup_arrive();
#pragma unroll
    for (uint32_t k = 0; k < BLOCK_K / MMA::K; ++k) {
      MMA::wgmma(desc_a_stage + k * kDescKStep, desc_b_stage + k * kDescKStep, accum, k != 0);
    }
    warpgroup_commit_batch();
    if constexpr (kPingPong) {
      cutlass::arch::NamedBarrier::arrive(256u, 1u + ((warp_idx >> 2) ^ 1u));
    }

    // Overlap act-scale SMEM load and scale multiplication with WGMMA execution.
    // `stage` stays pinned until empty_barriers_base[stage] arrives below.
    float2 scales[kNumScales];
    load_scales(stage, weight, scales);

    warpgroup_wait<0>();
#pragma unroll
    for (int i = 0; i < kNumAccum; ++i) warpgroup_fence_operand(accum[i]);

    auto release_stage = [&]() {
      // Order all lanes' generic-proxy ld_shared(smem_scales[stage]) before releasing the stage
      // barrier to the async-proxy TMA producer (PTX async-proxy ordering).
      cutlass::arch::fence_view_async_shared();
      __syncwarp();
      if constexpr (kNumTMAMulticast == 1) {
        if (lane_idx == 0) empty_barriers_base[stage].arrive();
      } else {
        if (lane_idx < kNumTMAMulticast) empty_barriers_base[stage].arrive(lane_idx);
      }
    };
    if constexpr (kPingPong) {
      // Ping-pong warpgroups already stagger WGMMA and scale promotion; releasing before promotion
      // avoids keeping the stage barrier live across large accumulators (e.g. BLOCK_N=80) and
      // prevents register spilling under __launch_bounds__(384, 1).
      release_stage();
    }

#pragma unroll
    for (int i = 0; i < kNumAccum / 4; ++i) {
      float2 scale;
      if constexpr (kSwapAB) {
        scale = scales[i];
      } else if constexpr (kNumScales == 1) {
        scale = scales[0];
      } else {
        scale = static_cast<uint32_t>(i) < num_former_iters ? scales[0] : scales[1];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // Normal scales two rows per lane, SwapAB scales two adjacent columns.
        float const factor = (kSwapAB ? (j & 1) : (j >> 1)) ? scale.y : scale.x;
        int const idx = i * 4 + j;
        if constexpr (kFirst) {
          final_accum[idx] = factor * accum[idx];
        } else {
          final_accum[idx] += factor * accum[idx];
        }
      }
    }

    if constexpr (!kPingPong) {
      release_stage();
    }
  }

  struct Step {
    TileMma const& self;
    float (&accum)[kNumAccum];
    float (&final_accum)[kNumAccum];

    template <bool kFirst>
    __device__ __forceinline__ void operator()(uint32_t k_block, uint32_t stage,
                                               uint32_t phase) const {
      self.template step<kFirst>(k_block, stage, phase, accum, final_accum);
    }
  };

  __device__ __forceinline__ void compute(PipelineState<kNumStages>& pipe,
                                          float (&final_accum)[kNumAccum]) const {
    float accum[kNumAccum];
    if constexpr (!kLoopPeelsFirstBlock<kNumStages, kNumKBlocks>) {
#pragma unroll
      for (int i = 0; i < kNumAccum; ++i) final_accum[i] = 0.0f;
    }
    for_each_k_stage<kNumStages, kNumKBlocks>(pipe, Step{*this, accum, final_accum});
  }
};

template <bool kSwapAB, uint32_t BLOCK_M, uint32_t BLOCK_N>
__device__ __forceinline__ void store_fragment(__nv_bfloat16* smem_d, float const* final_accum,
                                               uint32_t warp_idx, uint32_t lane_idx) {
  using WGMMA = typename FP8MMASelector<BLOCK_N>::type;
  static_assert(WGMMA::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");
  auto dest = [&](int i) {
    if constexpr (kSwapAB) {
      auto const row = (lane_idx % 8) + (i < WGMMA::kNumAccum / 8 ? 8 * (lane_idx / 16) : 0);
      return smem_d + (i * 16 + row) * BLOCK_M + warp_idx * 16 + (lane_idx & 8);
    } else {
      auto const col = i * 16 + (i < WGMMA::kNumAccum / 8 ? 8 * (lane_idx / 16) : 0);
      return smem_d + (warp_idx * 16 + lane_idx % 16) * BLOCK_N + col;
    }
  };
  auto pack = [&](int i) { return __float22bfloat162_rn({final_accum[i], final_accum[i + 1]}); };
#pragma unroll
  for (int i = 0; i < WGMMA::kNumAccum / 8; ++i) {
    if constexpr (kSwapAB) {
      SM90_U32x4_STSM_T<nv_bfloat162>::copy(pack(i * 8), pack(i * 8 + 2), pack(i * 8 + 4),
                                            pack(i * 8 + 6), dest(i));
    } else {
      SM90_U32x4_STSM_N<nv_bfloat162>::copy(pack(i * 8), pack(i * 8 + 2), pack(i * 8 + 4),
                                            pack(i * 8 + 6), dest(i));
    }
  }
  if constexpr (WGMMA::kNumAccum % 8 != 0) {
    constexpr int i = WGMMA::kNumAccum / 8;
    if constexpr (kSwapAB) {
      SM90_U32x2_STSM_T<nv_bfloat162>::copy(pack(i * 8), pack(i * 8 + 2), dest(i));
    } else {
      SM90_U32x2_STSM_N<nv_bfloat162>::copy(pack(i * 8), pack(i * 8 + 2), dest(i));
    }
  }
}

// BLOCK_M and BLOCK_N are the MMA dimensions. Output rows always index activations,
// so SwapAB transposes the result and interchanges the scheduler's row and column indices.
template <bool kSwapAB, uint32_t kShapeCols, uint32_t SHAPE_K, uint32_t BLOCK_M, uint32_t BLOCK_N,
          uint32_t BLOCK_K, uint32_t kNumStages, uint32_t kNumTMAThreads,
          uint32_t kNumMathThreadsPerGroup, uint32_t kNumTMAMulticast, typename SchedulerType,
          typename InputType, int kCtasPerSm = 1>
__device__ __forceinline__ void fp8_gemm_impl(__nv_bfloat16* gmem_d, float const* weight_scales,
                                              InputType& problem_input,
                                              CUtensorMap const* tensor_map_a,
                                              CUtensorMap const* tensor_map_b,
                                              CUtensorMap const* tensor_map_act_scales,
                                              CUtensorMap const* tensor_map_d) {
  constexpr uint32_t kRows = kSwapAB ? BLOCK_N : BLOCK_M;
  constexpr uint32_t kCols = kSwapAB ? BLOCK_M : BLOCK_N;
  constexpr uint32_t kNumKBlocks = ceil_div(SHAPE_K, BLOCK_K);
  constexpr uint32_t kNumMathThreads =
      get_num_threads_per_sm<kNumTMAThreads, kNumMathThreadsPerGroup>(BLOCK_M) - kNumTMAThreads;
  constexpr bool kGrouped = SchedulerType::gemm_type == GemmType::GroupedWithOffset;
  constexpr bool kStrided = SchedulerType::gemm_type == GemmType::StridedBatched;
  static_assert(BLOCK_K == 128 && kCols <= BLOCK_K, "Only support per-128-channel FP8 scaling");
  static_assert(!kSwapAB || BLOCK_K % BLOCK_M == 0, "SwapAB requires uniform weight scales");
  static_assert(kShapeCols % 8 == 0 && kNumKBlocks > 0, "Invalid GEMM shape");
  static_assert(kNumStages > 0, "At least one TMA stage is required");
  static_assert(kNumTMAMulticast <= 32, "Too many TMA multicast");
  static_assert(kNumTMAMulticast == 1 || SchedulerType::gemm_type == GemmType::Normal,
                "TMA multicast requires uniform per-CTA block counts (GemmType::Normal)");

  if (threadIdx.x == kNumMathThreads) {
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(tensor_map_a));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(tensor_map_b));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(tensor_map_act_scales));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(tensor_map_d));
  }
  __syncwarp();

  constexpr GemmSmemLayout layout(kNumStages, BLOCK_M, BLOCK_N, BLOCK_K, kSwapAB);
  constexpr int kNumDBuffers = layout.num_d_buffers;
  static_assert(sizeof(__nv_fp8_e4m3) == 1 && sizeof(__nv_bfloat16) == 2 && sizeof(Barrier) == 8);
  static_assert(layout.d_bytes % 1024 == 0 && layout.a_stage_bytes % 1024 == 0 &&
                    layout.b_stage_bytes % 1024 == 0,
                "TMA swizzle alignment");
  static_assert(layout.size() <= GemmSmemLayout::kCapacity, "Shared memory capacity exceeded");

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  auto* smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
  auto* smem_a = reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + kNumDBuffers * layout.d_bytes);
  auto* smem_b = smem_a + kNumStages * layout.a_stage_bytes;
  auto* smem_scales = reinterpret_cast<float*>(smem_b + kNumStages * layout.b_stage_bytes);
  constexpr uint32_t kScaleStride = layout.scale_stride_bytes / sizeof(float);
  auto* full_barriers_base = reinterpret_cast<Barrier*>(smem_scales + kNumStages * kScaleStride);
  auto* empty_barriers_base = full_barriers_base + kNumStages;

  if (threadIdx.x == kNumMathThreads) {
#pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i) {
      full_barriers_base[i].init(1);
      empty_barriers_base[i].init(kNumTMAMulticast * kNumMathThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
    if constexpr (kNumTMAMulticast > 1) cutlass::arch::fence_barrier_init();
  }
  if constexpr (kNumTMAMulticast > 1)
    cute::cluster_sync();
  else
    __syncthreads();

  // Each side advances once per real K block, including across tile boundaries.
  PipelineState<kNumStages> pipe;
  uint32_t m_block_idx, n_block_idx;
  if (threadIdx.x >= kNumMathThreads) {
    if constexpr (kCtasPerSm == 1) cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x != kNumMathThreads) return;
    auto scheduler = SchedulerType(problem_input);
    while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
      uint32_t a_idx, b_idx, scale_row, scale_k;
      if constexpr (kSwapAB) {
        a_idx = scheduler.get_global_m_idx(kShapeCols, BLOCK_M, m_block_idx, n_block_idx);
        b_idx = scheduler.get_global_n_idx(n_block_idx);
        scale_row =
            kGrouped ? scheduler.get_global_scales_b_idx(n_block_idx) : n_block_idx * BLOCK_N;
        scale_k = kGrouped ? 0 : scheduler.get_global_scales_b_idx(0);
      } else {
        a_idx = scheduler.get_global_m_idx(m_block_idx);
        b_idx = scheduler.get_global_n_idx(kShapeCols, BLOCK_N, n_block_idx, m_block_idx);
        scale_row =
            kGrouped ? scheduler.get_global_scales_a_idx(m_block_idx) : m_block_idx * BLOCK_M;
        scale_k = kGrouped ? 0 : scheduler.get_global_scales_a_idx(0);
      }
      bool evict_first_weight = false;
      if constexpr (kGrouped) {
        evict_first_weight = scheduler.curr_group_num_blocks == 1;
      }
      TmaStep<kSwapAB, BLOCK_M, BLOCK_N, BLOCK_K, kNumStages, kNumTMAMulticast> tma_step{
          full_barriers_base, empty_barriers_base,   smem_a, smem_b, smem_scales, tensor_map_a,
          tensor_map_b,       tensor_map_act_scales, a_idx,  b_idx,  scale_row,   scale_k,
          evict_first_weight};
      for_each_k_stage<kNumStages, kNumKBlocks, false>(pipe, tma_step);
    }
    if constexpr (kNumTMAMulticast > 1) {
      // Drain from the next free slot, including untouched slots in a partially filled ring.
#pragma unroll
      for (uint32_t i = 0; i < kNumStages; ++i) {
        empty_barriers_base[pipe.stage_idx].wait(pipe.stage_phase ^ 1);
        pipe.advance();
      }
    }
    return;
  }

  if constexpr (kCtasPerSm == 1) cutlass::arch::warpgroup_reg_alloc<232>();
  auto scheduler = SchedulerType(problem_input);
  uint32_t const warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  uint32_t const math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / kNumMathThreadsPerGroup, 0);
  uint32_t const lane_idx = get_lane_id();
  using WGMMA = typename FP8MMASelector<BLOCK_N>::type;
  uint64_t const desc_a_root = make_smem_desc(smem_a + math_wg_idx * WGMMA::M * BLOCK_K, 1).desc_;
  uint64_t const desc_b_root = make_smem_desc(smem_b, 1).desc_;
  constexpr bool kPingPong =
      (BLOCK_M == 128 && BLOCK_N >= 72 && kNumKBlocks >= 8 && kNumStages >= 2);
  static_assert(!kPingPong || kNumMathThreads == 256, "Ping-pong requires 2 math warpgroups");
  if constexpr (kPingPong) {
    // Prime barrier 1 from WG1 so WG0 enters the first K-block immediately while WG1 waits.
    if (math_wg_idx == 1) cutlass::arch::NamedBarrier::arrive(kNumMathThreads, 1u);
  }
  bool tma_store_in_flight = false;
  bool prev_cross_warp_read = false;
  while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
    uint32_t const col = (kSwapAB ? m_block_idx : n_block_idx) * kCols;
    uint32_t scale_base;
    if constexpr (kSwapAB) {
      scale_base =
          scheduler.get_global_scales_a_idx(ceil_div(kShapeCols, BLOCK_K), 0, 0, n_block_idx);
    } else {
      scale_base =
          scheduler.get_global_scales_b_idx(ceil_div(kShapeCols, BLOCK_K), 0, 0, m_block_idx);
    }
    auto const* local_scales =
        weight_scales + static_cast<uint64_t>(scale_base + col / BLOCK_K) * kNumKBlocks;
    uint32_t num_former_iters = kCols / 8;
    bool has_second_scale_b = false;
    if constexpr (!kSwapAB && BLOCK_K % BLOCK_N != 0) {
      num_former_iters = min(BLOCK_N, BLOCK_K - col % BLOCK_K) / 8;
      uint32_t const num_full_iters = min(kShapeCols - col, BLOCK_N) / 8;
      has_second_scale_b = num_former_iters < num_full_iters;
    }

    float final_accum[WGMMA::kNumAccum];
    TileMma<kSwapAB, BLOCK_M, BLOCK_N, BLOCK_K, kNumStages, kNumKBlocks, kNumTMAMulticast> mma{
        full_barriers_base, empty_barriers_base, smem_scales,        local_scales, desc_a_root,
        desc_b_root,        num_former_iters,    has_second_scale_b, warp_idx,     lane_idx};
    mma.compute(pipe, final_accum);

    uint32_t row, boundary = 0;
    if constexpr (kSwapAB) {
      row = scheduler.get_global_n_idx(n_block_idx);
      if constexpr (kGrouped) boundary = scheduler.n_boundary;
    } else {
      row = scheduler.get_global_m_idx(m_block_idx);
      if constexpr (kGrouped) boundary = scheduler.m_boundary;
    }
    bool const cross_boundary = kStrided || (kGrouped && row + kRows > boundary);
    uint32_t const valid_rows =
        (kGrouped && row < boundary) ? static_cast<uint32_t>(boundary - row) : 0u;
    bool const warp_local_store = kSwapAB && kGrouped && cross_boundary && valid_rows <= 8u;
    auto* smem_d_cur =
        smem_d + (kNumDBuffers == 2 ? (scheduler.current_iter & 1) * BLOCK_M * BLOCK_N : 0);

    // This flag is uniform across the math threads. Only the issuer can wait on the store.
    if constexpr (kNumDBuffers == 1) {
      if (tma_store_in_flight) {
        if (threadIdx.x == 0) cute::tma_store_wait<0>();
        cutlass::arch::NamedBarrier(kNumMathThreads).sync();
      }
    } else if (warp_local_store && (tma_store_in_flight || prev_cross_warp_read)) {
      if (threadIdx.x == 0 && tma_store_in_flight) cute::tma_store_wait<0>();
      cutlass::arch::NamedBarrier(kNumMathThreads).sync();
    }
    store_fragment<kSwapAB, BLOCK_M, BLOCK_N>(smem_d_cur, final_accum, warp_idx, lane_idx);
    if (warp_local_store) {
      // Each warp writes and reads only its own 16 BF16 columns in smem_d_cur,
      // avoiding cross-warpgroup NamedBarrier overhead on small partial tiles.
      __syncwarp();
      uint32_t const r = lane_idx >> 1;
      uint32_t const c = lane_idx & 1u;
      uint32_t const col_offset = warp_idx * 16u + c * 8u;
      if (r < valid_rows && col + col_offset < kShapeCols) {
        auto const* src = reinterpret_cast<int4 const*>(smem_d_cur + r * BLOCK_M + col_offset);
        auto* dst =
            reinterpret_cast<int4*>(gmem_d + uint64_t(row + r) * kShapeCols + col + col_offset);
        *dst = ld_shared(src);
      }
      if constexpr (kNumDBuffers == 1) __syncwarp();
      tma_store_in_flight = false;
      prev_cross_warp_read = false;
    } else {
      if (!cross_boundary) cute::tma_store_fence();
      if constexpr (kNumDBuffers == 2) {
        if (threadIdx.x == 0 && tma_store_in_flight) cute::tma_store_wait<0>();
      }
      // With two D buffers this also retires all readers of the previous tile before reuse.
      cutlass::arch::NamedBarrier(kNumMathThreads).sync();
      if (!cross_boundary) {
        if (threadIdx.x == 0) {
          cute::SM90_TMA_STORE_2D::copy(tensor_map_d, smem_d_cur, col, row);
          cute::tma_store_arrive();
        }
      } else {
        if constexpr (kStrided) {
          auto const local_row = (kSwapAB ? n_block_idx : m_block_idx) * kRows;
          auto* dst = gmem_d + scheduler.curr_group_idx * problem_input.stride_d +
                      local_row * problem_input.ld_d;
          if constexpr (kSwapAB)
            boundary = problem_input.shape_n;
          else
            boundary = problem_input.shape_m;
          write_result_to_gmem<kRows, kCols, kNumMathThreads / 32>(
              dst, smem_d_cur, local_row, boundary, col, kShapeCols, problem_input.ld_d);
        } else {
          write_result_to_gmem<kRows, kCols, kNumMathThreads / 32>(
              gmem_d + uint64_t(row) * kShapeCols, smem_d_cur, row, boundary, col, kShapeCols,
              kShapeCols);
        }
        // A single buffer cannot be overwritten until all warps finish reading it.
        if constexpr (kNumDBuffers == 1) cutlass::arch::NamedBarrier(kNumMathThreads).sync();
      }
      tma_store_in_flight = !cross_boundary;
      prev_cross_warp_read = cross_boundary && (kNumDBuffers == 2);
    }
  }
  if constexpr (kPingPong) {
    // Balance WG1's trailing arrival on barrier 1 so both ping-pong barriers exit cleanly at 0.
    if (math_wg_idx == 0) cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1u);
  }
  if (threadIdx.x == 0 && tma_store_in_flight) cute::tma_store_wait<0>();
}

}  // namespace detail

template <uint32_t SHAPE_N, uint32_t SHAPE_K, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kNumGroups, uint32_t kNumStages, uint32_t kNumTMAThreads,
          uint32_t kNumMathThreadsPerGroup, uint32_t kNumTMAMulticast, typename SchedulerType,
          typename InputType>
__global__ void __launch_bounds__(
    get_num_threads_per_sm<kNumTMAThreads, kNumMathThreadsPerGroup>(BLOCK_M), 1)
    fp8_gemm_kernel(__nv_bfloat16* gmem_d, float* scales_b, InputType problem_input,
                    __grid_constant__ const CUtensorMap tensor_map_a,
                    __grid_constant__ const CUtensorMap tensor_map_b,
                    __grid_constant__ const CUtensorMap tensor_map_scales_a,
                    __grid_constant__ const CUtensorMap tensor_map_d) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ == 900))
  detail::fp8_gemm_impl<false, SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N, BLOCK_K, kNumStages,
                        kNumTMAThreads, kNumMathThreadsPerGroup, kNumTMAMulticast, SchedulerType>(
      gmem_d, scales_b, problem_input, &tensor_map_a, &tensor_map_b, &tensor_map_scales_a,
      &tensor_map_d);
#else
  if (blockIdx.x == 0 and threadIdx.x == 0)
    DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}

template <uint32_t SHAPE_M, uint32_t SHAPE_K, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kNumGroups, uint32_t kNumStages, uint32_t kNumTMAThreads,
          uint32_t kNumMathThreadsPerGroup, uint32_t kNumTMAMulticast, typename SchedulerType,
          typename InputType>
__global__ void __launch_bounds__(
    get_num_threads_per_sm<kNumTMAThreads, kNumMathThreadsPerGroup>(BLOCK_M),
    get_ctas_per_sm_for_layout(true, BLOCK_M, BLOCK_N, BLOCK_K, kNumStages, kNumGroups, SHAPE_K,
                               kNumTMAMulticast))
    fp8_gemm_kernel_swapAB(
        __nv_bfloat16* gmem_d, float* scales_a, InputType problem_input,
        const __grid_constant__ CUtensorMap tensor_map_a,  // weight (previously act)
        const __grid_constant__ CUtensorMap tensor_map_b,  // act (previously weight)
        const __grid_constant__ CUtensorMap
            tensor_map_scales_b,  // act scales (previously tensor_map_scales_a)
        const __grid_constant__ CUtensorMap tensor_map_d) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
  constexpr int kCtasPerSm = get_ctas_per_sm_for_layout(true, BLOCK_M, BLOCK_N, BLOCK_K, kNumStages,
                                                        kNumGroups, SHAPE_K, kNumTMAMulticast);
  detail::fp8_gemm_impl<true, SHAPE_M, SHAPE_K, BLOCK_M, BLOCK_N, BLOCK_K, kNumStages,
                        kNumTMAThreads, kNumMathThreadsPerGroup, kNumTMAMulticast, SchedulerType,
                        InputType, kCtasPerSm>(gmem_d, scales_a, problem_input, &tensor_map_a,
                                               &tensor_map_b, &tensor_map_scales_b, &tensor_map_d);
#else
  if (blockIdx.x == 0 and threadIdx.x == 0)
    DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}

}  // namespace deep_gemm
