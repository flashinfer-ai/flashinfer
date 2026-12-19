#pragma once

#include <cooperative_groups.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda/atomic>
#include <cuda/ptx>
#include <cuda/std/limits>
#include <type_traits>

#include "clc_scheduler.cuh"
#include "fused_moe_activation.cuh"
#include "fused_moe_helpers.cuh"
#include "x_tile_cursor.cuh"

using bf16 = __nv_bfloat16;
namespace cg = cooperative_groups;
namespace moe_sm100_gmem_persistent {

template <int BLOCK_M, int PIPELINE_STAGES, int CLUSTER_SIZE, bool USE_RED_STORE,
          moe_activation::Kind ACTIVATION, int MMA_CTA_GROUP = BLOCK_M == 256 ? 2 : 1,
          int ROUTED_BLOCK_M = BLOCK_M, bool WEIGHT_EVICTION = false, int EPILOGUE_WARPS = 4>
struct constants {
  static_assert(EPILOGUE_WARPS == 4 || EPILOGUE_WARPS == 8);
  static constexpr bool EVICT_WEIGHTS = WEIGHT_EVICTION;
  static constexpr int BM = BLOCK_M;
  static constexpr int MMA_M = std::max(BM, 64);
  static_assert(BM != 8 || (MMA_CTA_GROUP == 1 && EPILOGUE_WARPS == 4));
  // Group2 splits token rows and weight columns across adjacent CTAs.
  static constexpr int CTA_GROUP = MMA_CTA_GROUP;
  static constexpr int ROUTING_BM = ROUTED_BLOCK_M;
  static constexpr bool SPLIT_N_TMEM = CTA_GROUP == 2 && BM == 128;
  static constexpr int LOCAL_M = BM / CTA_GROUP;
  static constexpr bool RED_STORE = USE_RED_STORE;
  static constexpr int STAGES = PIPELINE_STAGES;
  static constexpr int BK = 64;
  // Each MMA group computes an N tile; matching M halves multicast X.
  static constexpr int WN = 4;
  static constexpr int CLUSTERS = CLUSTER_SIZE;
  static_assert(CLUSTERS % CTA_GROUP == 0);
  static constexpr int N_GROUPS = CLUSTERS / CTA_GROUP;
  static_assert(CLUSTERS == 1 || CLUSTERS == 2 || CLUSTERS == 4 || CLUSTERS == 8);
  // With two or six producers, two leading warps put the epilogue on a warpgroup boundary.
  static constexpr int MMA_THREADS = 64;
  static constexpr int PRODUCER_WARPS = BM == 8 ? 2 : 6;
  static constexpr int PRODUCER_THREADS = PRODUCER_WARPS * 32;
  static constexpr int EPILOGUE_THREADS = EPILOGUE_WARPS * 32;
  // The last leading warp schedules CLC after TMEM allocation.
  static constexpr int SCHEDULER_WARP = MMA_THREADS / 32 - 1;
  static constexpr int BLOCK_THREADS = MMA_THREADS + PRODUCER_THREADS + EPILOGUE_THREADS;
  static_assert((MMA_THREADS + PRODUCER_THREADS) % 128 == 0);
  static constexpr int EPILOGUE_WARPGROUPS = EPILOGUE_THREADS / 128;

  using Activation = moe_activation::Traits<ACTIVATION>;
  using ActivationParams = typename Activation::Params;
  static constexpr bool IS_GATED = Activation::GATED;
  // Ratio of up to down projection, gated has double the size of up projeciton
  // relative to down projection because it merges up projection and gate
  static constexpr int UD_RATIO = IS_GATED ? 2 : 1;
  static_assert(EPILOGUE_THREADS == 128 || EPILOGUE_THREADS == 256 || EPILOGUE_THREADS == 512);
  static_assert(BLOCK_THREADS <= 1024);

  static constexpr int MMA_N_UP = 256;
  static constexpr int TMEM_COLS = 512;
  static constexpr int EP_BUFFERS = TMEM_COLS / MMA_N_UP;
  // Blackwell's opt-in dynamic shared memory limit per block.
  static constexpr size_t SM100_MAX_SMEM = 232448;
  static constexpr uint32_t S_BITS_UP = 3;
  static constexpr uint32_t S_MODE_UP = 4 - S_BITS_UP;
  static constexpr uint32_t S_BITS_DOWN = 3;
  static constexpr uint32_t S_MODE_DOWN = 4 - S_BITS_DOWN;
  static constexpr int WS = BK * MMA_N_UP / CTA_GROUP;
  static constexpr int XS = BK * LOCAL_M;
  static constexpr int MMA_N_DOWN = MMA_N_UP;
  static constexpr int BN2 = MMA_N_DOWN;
  // Multicast rounds DOWN up to a full group; K is only guaranteed 128-aligned.
  static constexpr bool CHECK_TAIL = BN2 * N_GROUPS > 128;
  // Shift consecutive rows by four banks for conflict-free 16-byte lane stores.
  // Keep each row 16-byte aligned for the bulk reduction source.
  static constexpr int OUTPUT_STRIDE = BN2 / EPILOGUE_WARPGROUPS + 8;
  // Repeat the compact activation tile across the physical M64 operand.
  static constexpr int X_SDBO = BM == 8 ? 0 : 64;
  static constexpr int BK2 = BK;
  static constexpr int X_BLOCK_SIZE = BM <= 64 ? 8 : 16;
  static_assert(LOCAL_M % X_BLOCK_SIZE == 0);
  static constexpr int TMA_TILES_DOWN = BK2 / 64;
  static constexpr int TILE_COLS_UP = MMA_N_UP / CTA_GROUP;
  static constexpr int TILE_INNER_DN = BK2 / TMA_TILES_DOWN;
  // Dense M128/group2 stores each N half in a different pair of TMEM warp partitions.
  static constexpr int EP_ROWS_PER_WARP = SPLIT_N_TMEM ? 32 : MMA_M / CTA_GROUP / 4;
  static constexpr int EP_COLS_PER_WARP = SPLIT_N_TMEM ? MMA_N_UP / 2 : MMA_N_UP;
  static constexpr int EP_COLS_PER_WARPGROUP = EP_COLS_PER_WARP / EPILOGUE_WARPGROUPS;
  static constexpr int TPT = EP_ROWS_PER_WARP / 16;
  static constexpr uint32_t idesc_up = build_idesc<MMA_M, MMA_N_UP, CTA_GROUP>();
  static constexpr uint32_t idesc_down = build_idesc<MMA_M, MMA_N_DOWN, CTA_GROUP>();
  static constexpr int GATHERS_PER_CTA = (LOCAL_M + 4 * N_GROUPS - 1) / (4 * N_GROUPS);
  static constexpr int GATHERS_PER_WARP = (GATHERS_PER_CTA + PRODUCER_WARPS - 1) / PRODUCER_WARPS;
  static constexpr int WEIGHT_WARP_GATHERS =
      BM == 8 ? GATHERS_PER_WARP
              : std::max(0, GATHERS_PER_CTA - (PRODUCER_WARPS - 1) * GATHERS_PER_WARP);

  static constexpr uint32_t TMA_RANK_X = 2;
  static constexpr uint32_t TMA_RANK_S = 2;
  static constexpr int SCRATCH_ROWS_PER_SM = std::min(ROUTING_BM, 128);
  static_assert(LOCAL_M <= SCRATCH_ROWS_PER_SM);
  // Every multicast peer must execute the same number of pipeline iterations.
  // Slower M128 fallback workers must not reserve a second pending tile.
  static constexpr int CLC_STAGES = SPLIT_N_TMEM ? 1 : 2;
  // Each CTA's epilogue, scheduler, and producers, plus one MMA leader per group.
  static constexpr int CLC_READERS =
      CLUSTERS * (EPILOGUE_THREADS + 1 + PRODUCER_THREADS) + N_GROUPS;
  // TODO what's safe here?

  struct smem_up {
    alignas(1024) bf16 w[STAGES * WS];
    alignas(1024) bf16 x[STAGES * XS];
  };

  struct smem_down_tma {
    alignas(1024) bf16 w[STAGES * WS];
    alignas(1024) bf16 x[STAGES * XS];
    // Each epilogue warp stages 16 rows for bulk output reduction.
    alignas(128) bf16 output[EPILOGUE_THREADS / 2 * OUTPUT_STRIDE];
  };

  using smem_down = std::conditional_t<RED_STORE, smem_up, smem_down_tma>;

  struct smem_persistent {
    alignas(8) uint64_t bar[2 * STAGES + 2 * EP_BUFFERS];
    clc_smem<CLC_STAGES> clc;
    uint32_t tmem_addr;
    alignas(8) uint64_t e_to_p_bar[2];
  };

  // Barrier metadata fits in a single aligned shared-memory prefix.
  static_assert(sizeof(smem_persistent) <= 1024);
  static constexpr size_t smem_persistent_bytes = sizeof(smem_persistent);
  static constexpr size_t smem_up_bytes = sizeof(smem_up);

  static constexpr size_t smem_down_bytes = sizeof(smem_down);

  // Round persistent storage up to the overlay's 1024-byte alignment.
  static constexpr size_t OVERLAY_OFF = (smem_persistent_bytes + 1023) & ~size_t(1023);
  static constexpr size_t sMemSize = OVERLAY_OFF + std::max(smem_up_bytes, smem_down_bytes);

  static constexpr int MAX_STAGES = [] {
    // Each pipeline stage adds two barriers to the persistent storage.
    constexpr size_t metadata = smem_persistent_bytes - 2 * STAGES * sizeof(uint64_t);
    constexpr size_t stage_bytes = (WS + XS) * sizeof(bf16);
    constexpr size_t output_bytes = smem_down_bytes - smem_up_bytes;
    for (int stages = 1;; ++stages) {
      const size_t overlay = (metadata + 2 * stages * sizeof(uint64_t) + 1023) & ~size_t(1023);
      if (overlay + stages * stage_bytes + output_bytes > SM100_MAX_SMEM) return stages - 1;
    }
  }();
};

template <typename C, bool REUSE_X, typename F = C>
__device__ __forceinline__ void fused_moe_bf16_wgmma_up_down_acc_body(
    const CUtensorMap& tensor_map_x, const CUtensorMap& tensor_map_w,
    const CUtensorMap& tensor_map_w2, const CUtensorMap& tensor_map_s,
    const CUtensorMap& tensor_map_s_partial, bf16* __restrict__ scratchpad, bf16* __restrict__ out,
    const int* __restrict__ sorted_token_ids, const int* __restrict__ expert_ids,
    const int* __restrict__ num_tokens_post_padded, ColonelsRoutingWeights topk_weights,
    const int top_k, int M, int N, int K, float scaling_factor,
    typename C::ActivationParams activation_params) {
  // Keep Blackwell instructions out of other architectures in a shared fatbin.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000
  // Let a PDL-aware shared expert start its prologue before the final reductions finish.
  cudaTriggerProgrammaticLaunchCompletion();
  const int N2 = K;
  const int K2 = N / C::UD_RATIO;
  const int n_stages_up = K / C::BK;
  const int local_down_tiles = flashinfer::ceil_div(N2, C::BN2 * C::N_GROUPS);
  const int n_stages_down = local_down_tiles * C::N_GROUPS;
  const int k_stages_down = K2 / C::BK2;
  const int SCRATCH_COLS = K2;
  // Multicast peers execute the same number of pipeline iterations.
  const int UP_TILES =
      ((N + C::MMA_N_UP * C::N_GROUPS - 1) / (C::MMA_N_UP * C::N_GROUPS)) * C::N_GROUPS;
  const int LOCAL_UP_TILES = UP_TILES / C::N_GROUPS;

  int cta_rank = 0;
  if constexpr (C::CLUSTERS > 1) {
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));
  }
  const int group_rank = cta_rank % C::CTA_GROUP;
  const int n_group = cta_rank / C::CTA_GROUP;
  // Padding equalizes MMA iterations across groups. Only live tiles feed DOWN.
  const int last_scratch_tile = ((N - 1) / C::MMA_N_UP - n_group) / C::N_GROUPS;
  const uint16_t group_mask = uint16_t(((1u << C::CTA_GROUP) - 1) << (n_group * C::CTA_GROUP));
  const uint16_t x_mask = C::CTA_GROUP == 2
                              ? uint16_t((0x5555u << group_rank) & ((1u << C::CLUSTERS) - 1))
                              : uint16_t((1u << C::CLUSTERS) - 1);

  const int lane_id = threadIdx.x % 32;
  const bool is_scheduler = threadIdx.x / 32 == C::SCHEDULER_WARP;
  const bool is_epilogue =
      threadIdx.x < C::MMA_THREADS + C::PRODUCER_THREADS + C::EPILOGUE_THREADS &&
      threadIdx.x >= C::MMA_THREADS + C::PRODUCER_THREADS;
  const bool is_producer =
      threadIdx.x >= C::MMA_THREADS && threadIdx.x < C::MMA_THREADS + C::PRODUCER_THREADS;
  const bool is_mma = threadIdx.x < C::MMA_THREADS && !is_scheduler;
  const int warp_id = threadIdx.x / 32;

  extern __shared__ __align__(1024) uint8_t sh[];

  auto& smem_p = *reinterpret_cast<typename C::smem_persistent*>(sh);
  uint64_t* bar = smem_p.bar;
  // EPILOGUE BUFFERS
  uint64_t* e_to_c_bar = bar + 2 * C::STAGES;
  uint64_t* c_to_e_bar = e_to_c_bar + C::EP_BUFFERS;
  uint64_t* e_to_p_bar = smem_p.e_to_p_bar;

  typename C::smem_up& s = *reinterpret_cast<typename C::smem_up*>(sh + C::OVERLAY_OFF);
  typename C::smem_down& s_d = *reinterpret_cast<typename C::smem_down*>(sh + C::OVERLAY_OFF);

  if (threadIdx.x == 0) {
    for (int i = 0; i < C::STAGES; i++) {
      init_barrier(&bar[i], 1, 0);
      init_barrier(&bar[i + C::STAGES], C::N_GROUPS, 0);
    }
    for (int i = 0; i < C::EP_BUFFERS; i++) {
      init_barrier(e_to_c_bar + i, C::CTA_GROUP * C::EPILOGUE_THREADS, 0);
      init_barrier(c_to_e_bar + i, 1, 0);
    }
    init_barrier(e_to_p_bar, C::EPILOGUE_THREADS, 0);
    init_barrier(e_to_p_bar + 1, C::EPILOGUE_THREADS, 0);
    clc_cursor<C::CLC_STAGES, C::CLUSTERS, C::CLC_READERS>::init(smem_p.clc, cta_rank);
  } else if (warp_id == 1) {
    tmem_alloc<C::CTA_GROUP>(__cvta_generic_to_shared(&smem_p.tmem_addr), C::TMEM_COLS);
  }

  if constexpr (C::CLUSTERS > 1) {
    cg::this_cluster().sync();
  } else {
    __syncthreads();
  }
  // Each CTA loads and multicasts the scratch tiles it publishes.
  uint32_t scratch_sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(scratch_sm));
  const uint32_t scratch_row_base = scratch_sm * C::SCRATCH_ROWS_PER_SM;
  uint32_t tmem_addr = smem_p.tmem_addr;

  const int total_tokens = wait_for_routing(num_tokens_post_padded);
  const int total_blocks = flashinfer::ceil_div(total_tokens, C::BM);
  const uint32_t block_start = blockIdx.x / C::CLUSTERS;
  if (block_start >= total_blocks) {
    // Padding CTAs have also allocated TMEM by the time routing completes.
    if (warp_id == 1) tmem_dealloc<C::CTA_GROUP>(tmem_addr, C::TMEM_COLS);
    return;
  }
  int smem_stage = 0;
  int p = 0;
  x_tile_cursor<C::STAGES> x_cursor;
  int epilogue_stage = 0;
  int e_p = 0;
  int scratch_phase = 0;
  clc_cursor<C::CLC_STAGES, C::CLUSTERS, C::CLC_READERS> clc;

  uint32_t local_block = block_start;
  bool is_valid = local_block < total_blocks;

  if (is_mma && threadIdx.x == 0) {
    for (int i = 0; i < C::STAGES; i++) arrive(&bar[C::STAGES + i], C::N_GROUPS);
  } else if (is_epilogue) {
    // Seed both empty slots before the first MMA acquisition.
    for (int i = 0; i < C::EP_BUFFERS; i++) {
      arrive_mma_leader<C::CTA_GROUP>(e_to_c_bar + i, cta_rank);
    }
  } else if (is_scheduler) {
    if (lane_id == 0) {
      clc.run_scheduler(smem_p.clc, total_blocks, cta_rank);
    }
    is_valid = false;
  }

  if (is_producer) {
    const int producer_tid = threadIdx.x - C::MMA_THREADS;
    const int producer_wid = producer_tid / 32;
    const int producer_lane = producer_tid % 32;
    // Warp 0 also loads weights, so larger tiles give it fewer gathers.
    int gather_local = C::GATHERS_PER_CTA;
    if (producer_wid == 0) {
      if (producer_lane < C::WEIGHT_WARP_GATHERS) gather_local = producer_lane;
    } else if (producer_lane < C::GATHERS_PER_WARP) {
      gather_local =
          C::WEIGHT_WARP_GATHERS + (producer_wid - 1) * C::GATHERS_PER_WARP + producer_lane;
    }
    const int gather_idx = n_group * C::GATHERS_PER_CTA + gather_local;
    const bool has_gather =
        gather_local < C::GATHERS_PER_CTA && (C::BM != 8 || gather_idx < C::LOCAL_M / 4);
    int4 tokens;
    if (has_gather) {
      tokens = reinterpret_cast<const int4*>(sorted_token_ids + local_block * C::BM +
                                             group_rank * C::LOCAL_M)[gather_idx];
    }
    while (is_valid) {
      // The host grid is an upper bound; cancelled padding CTAs have no token tile.
      const int current_block = local_block;
      // Sorted routes precede padding. A padded ninth row lets a BM64 tile
      // use two gather4 loads without changing the routing or MMA layout.
      const bool compact = C::BM == 64 && sorted_token_ids[current_block * C::BM + 8] >= M * top_k;
      const bool gather = has_gather && (!compact || gather_idx < 2);
      const int x_elems = compact ? 8 * C::BK : C::XS;
      // Fallback M128 halves share the expert entry of one routed M256 tile.
      const int exp_idx = expert_ids[current_block * C::BM / C::ROUTING_BM];

      if (has_gather) {
        tokens.x /= top_k;
        tokens.y /= top_k;
        tokens.z /= top_k;
        tokens.w /= top_k;
      }
      for (int n_off = n_group * C::MMA_N_UP; n_off < UP_TILES * C::MMA_N_UP;
           n_off += C::N_GROUPS * C::MMA_N_UP) {
        const bool reuse_x = REUSE_X && n_stages_up >= C::STAGES && n_off != n_group * C::MMA_N_UP;
        if (reuse_x) x_cursor.reverse();
        for (int load_stage = 0; load_stage < n_stages_up; load_stage++) {
          if (smem_stage == C::STAGES) {
            p ^= 1;
            smem_stage = 0;
          }
          const int off = (x_cursor.reversed ? n_stages_up - 1 - load_stage : load_stage) * C::BK;
          const bool load_x = !reuse_x || load_stage >= C::STAGES;

          // Idle warps can miss a phase when the pipeline advances without them.
          if (producer_wid == 0 || (load_x && gather))
            wait<C::CLUSTERS>(bar + C::STAGES + smem_stage, p);

          if (producer_wid == 0 && elect_sync()) {
            if (group_rank == 0)
              expect_bytes(bar + smem_stage,
                           C::CTA_GROUP * (C::WS + (load_x ? x_elems : 0)) * sizeof(bf16));
            load_async_4d<C::CTA_GROUP, C::EVICT_WEIGHTS>(
                s.w + smem_stage * C::WS, &tensor_map_w, bar + smem_stage, 0,
                n_off + group_rank * C::TILE_COLS_UP, off / 64, exp_idx);
          }

          if (load_x && gather) {
            int idx = gather_idx;
            bf16* dst = s.x + x_cursor.stage * C::XS + idx * 4 * C::BK;
            load_async_2d_gather4<C::CLUSTERS, C::CTA_GROUP>(dst, &tensor_map_x, bar + smem_stage,
                                                             off, tokens, x_mask);
          }

          smem_stage++;
          x_cursor.advance();
          if (reuse_x && load_stage + 1 == C::STAGES)
            asm volatile("bar.sync 1, %0;" ::"n"(C::PRODUCER_THREADS) : "memory");
        }
      }

      // Valid routes precede padding. Count occupied scratch chunks across the
      // entire M tile so every CTA agrees on the group-2 transaction bytes.
      const bool has_x_block =
          producer_tid < C::BM / C::X_BLOCK_SIZE &&
          sorted_token_ids[current_block * C::BM + producer_tid * C::X_BLOCK_SIZE] < M * top_k;
      int x_blocks;
      asm volatile(
          "{ .reg .pred occupied;\n"
          "  setp.ne.u32 occupied, %1, 0;\n"
          "  bar.red.popc.u32 %0, 1, %2, occupied;\n"
          "}"
          : "=r"(x_blocks)
          : "r"(int(has_x_block)), "n"(C::PRODUCER_THREADS)
          : "memory");
      const int local_x_blocks =
          min(C::LOCAL_M / C::X_BLOCK_SIZE,
              max(0, x_blocks - group_rank * (C::LOCAL_M / C::X_BLOCK_SIZE)));

      // Preserve X-buffer order at projection boundaries; the first DOWN sweep
      // loads fresh scratch tiles in forward K order as SwiGLU publishes them.
      constexpr int stages_per_tile = C::MMA_N_UP / (C::UD_RATIO * C::BK2);
      const int first_scratch_stage = n_group * stages_per_tile;
      const int last_scratch_stage = (last_scratch_tile * C::N_GROUPS + n_group) * stages_per_tile;
      const auto first_down_x = x_cursor;
      for (int col = n_group; col < n_stages_down; col += C::N_GROUPS) {
        // Give the faster preferred clusters a head start on the last few tiles.
        const bool request_next =
            C::BM > F::BM ? col == n_group : col + C::N_GROUPS >= n_stages_down;
        if (request_next && producer_wid == 0 && lane_id == 0) clc.request(smem_p.clc, cta_rank);
        const bool reuse_x = REUSE_X && col != n_group;
        if (reuse_x) x_cursor.reuse(k_stages_down, first_down_x.stage);
        for (int load_stage = 0; load_stage < k_stages_down; load_stage++) {
          if (smem_stage == C::STAGES) {
            p ^= 1;
            smem_stage = 0;
          }
          if (producer_wid == 0 && elect_sync()) {
            const bool reversed_down = x_cursor.reversed != first_down_x.reversed;
            const int k_off =
                (reversed_down ? k_stages_down - 1 - load_stage : load_stage) * C::BK2;
            const bool load_x = !reuse_x || load_stage >= C::STAGES;
            const int scratch_tile = k_off / (C::MMA_N_UP / C::UD_RATIO);
            // All BK2 chunks belong to the CTA that published this activation tile.
            const bool is_x_loader = load_x && n_group == scratch_tile % C::N_GROUPS;

            wait<C::CLUSTERS>(bar + C::STAGES + smem_stage, p);

            const int w_row_down = k_off;
            const int w_col_down = col * C::BN2 + group_rank * (C::BN2 / C::CTA_GROUP);

            if (group_rank == 0)
              expect_bytes(bar + smem_stage, (C::CTA_GROUP * C::WS +
                                              (load_x ? x_blocks * C::X_BLOCK_SIZE * C::BK2 : 0)) *
                                                 sizeof(bf16));
            load_async_4d<C::CTA_GROUP, C::EVICT_WEIGHTS>(
                s_d.w + smem_stage * C::WS, &tensor_map_w2, bar + smem_stage, 0, w_col_down,
                w_row_down / C::TILE_INNER_DN, exp_idx);
            // The publishing CTA loads X and multicasts it to every peer.
            if (is_x_loader) {
              // The first sweep is forward. Acquire each publication at its first
              // load.
              if (col == n_group &&
                  (load_stage == first_scratch_stage || load_stage == last_scratch_stage)) {
                wait<C::CLUSTERS>(e_to_p_bar + (load_stage == last_scratch_stage), scratch_phase);
              }
              if (local_x_blocks == C::LOCAL_M / C::X_BLOCK_SIZE) {
                load_async<C::CLUSTERS, C::CTA_GROUP>(s_d.x + x_cursor.stage * C::XS, &tensor_map_s,
                                                      bar + smem_stage, scratch_row_base, k_off,
                                                      x_mask);
              } else {
                for (int block = 0; block < local_x_blocks; ++block) {
                  const int row = block * C::X_BLOCK_SIZE;
                  load_async<C::CLUSTERS, C::CTA_GROUP>(
                      s_d.x + x_cursor.stage * C::XS + row * C::BK2, &tensor_map_s_partial,
                      bar + smem_stage, scratch_row_base + row, k_off, x_mask);
                }
              }
            }
          }
          smem_stage++;
          x_cursor.advance();
        }
      }

      is_valid = clc.next(smem_p.clc, total_blocks, local_block);

      if (is_valid && has_gather) {
        tokens = reinterpret_cast<const int4*>(sorted_token_ids + local_block * C::BM +
                                               group_rank * C::LOCAL_M)[gather_idx];
      }
      // Each SwiGLU-ready barrier completes once per processed token block.
      scratch_phase ^= 1;
      // Inactive DOWN producers rejoin before the next job's UP loads.
      if (is_valid) asm volatile("bar.sync 1, %0;" ::"n"(C::PRODUCER_THREADS) : "memory");
    }
  }
  // MMA
  else if (is_mma) {
    // Only group leaders issue MMA and consume CLC responses.
    if (group_rank == 0 && warp_id == 0 && elect_sync()) {
      // UP and DOWN overlay the same operands. Stage offsets are in 16-byte descriptor units.
      static_assert(C::S_MODE_UP == C::S_MODE_DOWN);
      const uint64_t w_desc_base = make_smem_descriptor<64, 1, C::S_MODE_UP>(s.w);
      const uint64_t x_desc_base = make_smem_descriptor<C::X_SDBO, 1, C::S_MODE_UP>(s.x);
      while (is_valid) {
        const int current_block = local_block;

        for (int n_off = n_group * C::MMA_N_UP; n_off < UP_TILES * C::MMA_N_UP;
             n_off += C::N_GROUPS * C::MMA_N_UP) {
          if (REUSE_X && n_stages_up >= C::STAGES && n_off != n_group * C::MMA_N_UP)
            x_cursor.reverse();
          if (epilogue_stage == C::EP_BUFFERS) {
            e_p ^= 1;
            epilogue_stage = 0;
          }

          wait<C::CLUSTERS>(e_to_c_bar + epilogue_stage, e_p);

          for (int compute_stage = 0; compute_stage < n_stages_up; compute_stage += 1) {
            if (smem_stage == C::STAGES) {
              p ^= 1;
              smem_stage = 0;
            }

            wait<C::CLUSTERS>(bar + smem_stage, p);

            uint64_t desc_w = w_desc_base + smem_stage * (C::WS * sizeof(bf16) / 16);
            uint64_t desc_x = x_desc_base + x_cursor.stage * (C::XS * sizeof(bf16) / 16);
            for (int k = 0; k < C::BK; k += 16) {
              tcgen05_mma_f16<C::CTA_GROUP>(tmem_addr + epilogue_stage * C::MMA_N_UP, desc_x,
                                            desc_w, C::idesc_up, int(compute_stage != 0 || k != 0));
              desc_x += (32 >> 4);
              desc_w += (32 >> 4);
            }
            tcgen05_commit<C::CTA_GROUP, C::CLUSTERS>(
                __cvta_generic_to_shared(bar + C::STAGES + smem_stage));

            smem_stage++;
            x_cursor.advance();
          }
          // Separate completion barriers let SwiGLU trail UP by either tile.
          tcgen05_commit<C::CTA_GROUP>(__cvta_generic_to_shared(c_to_e_bar + epilogue_stage),
                                       group_mask);
          epilogue_stage++;
        }

        const int first_down_x_stage = x_cursor.stage;
        for (int compute_stage = n_group; compute_stage < n_stages_down;
             compute_stage += C::N_GROUPS) {
          if (REUSE_X && compute_stage != n_group)
            x_cursor.reuse(k_stages_down, first_down_x_stage);

          if (epilogue_stage == C::EP_BUFFERS) {
            e_p ^= 1;
            epilogue_stage = 0;
          }
          wait<C::CLUSTERS>(e_to_c_bar + epilogue_stage, e_p);

          for (int k_stage = 0; k_stage < k_stages_down; k_stage++) {
            if (smem_stage == C::STAGES) {
              p ^= 1;
              smem_stage = 0;
            }

            wait<C::CLUSTERS>(bar + smem_stage, p);

            uint64_t desc_w = w_desc_base + smem_stage * (C::WS * sizeof(bf16) / 16);
            uint64_t desc_x = x_desc_base + x_cursor.stage * (C::XS * sizeof(bf16) / 16);
            for (int k = 0; k < C::BK; k += 16) {
              tcgen05_mma_f16<C::CTA_GROUP>(tmem_addr + epilogue_stage * C::MMA_N_UP, desc_x,
                                            desc_w, C::idesc_down, int(k_stage != 0 || k != 0));
              desc_x += (32 >> 4);
              desc_w += (32 >> 4);
            }
            tcgen05_commit<C::CTA_GROUP, C::CLUSTERS>(
                __cvta_generic_to_shared(bar + C::STAGES + smem_stage));

            smem_stage++;
            x_cursor.advance();
          }
          tcgen05_commit<C::CTA_GROUP>(__cvta_generic_to_shared(c_to_e_bar + epilogue_stage),
                                       group_mask);
          epilogue_stage++;
        }
        // Each SwiGLU-ready barrier completes once per processed token block.
        scratch_phase ^= 1;

        is_valid = clc.next(smem_p.clc, total_blocks, local_block);
      }
    }
  } else if (is_epilogue) {
    while (is_valid) {
      // The host grid is an upper bound; cancelled padding CTAs have no token tile.
      const int* local_token_ids = sorted_token_ids + local_block * C::BM + group_rank * C::LOCAL_M;

      int epilogue_tid = threadIdx.x - C::PRODUCER_THREADS - C::MMA_THREADS;

      const int epilogue_wid = (epilogue_tid / 32) % 4;
      const int epilogue_wgid = epilogue_tid / 128;
      // Only warp zero of each warpgroup owns live rows on compact tiles.
      // All warps still participate in the pipeline barriers.
      const bool skip_rows = C::BM == 64 && epilogue_wid != 0 && local_token_ids[8] >= M * top_k;
      const int epilogue_row_base =
          (C::SPLIT_N_TMEM ? epilogue_wid % 2 : epilogue_wid) * C::EP_ROWS_PER_WARP;
      const int epilogue_col_base = C::SPLIT_N_TMEM ? (epilogue_wid / 2) * C::EP_COLS_PER_WARP : 0;
      const int down_col_base = epilogue_wgid * C::EP_COLS_PER_WARPGROUP;
      const int output_warp = epilogue_tid / 32;

      float token_scale[C::TPT];
      int token_dst[C::TPT];
      for (int t = 0; t < C::TPT; t++) {
        const int token_idx = epilogue_row_base + t * 16 + lane_id % 16;
        const int routed_token =
            C::BM == 8 && token_idx >= C::LOCAL_M ? M * top_k : local_token_ids[token_idx];
        const int token = routed_token / top_k;
        token_dst[t] = token;
        token_scale[t] = token < M ? topk_weights[routed_token] * scaling_factor : 0.0f;
      }

      for (int tile = 0; tile < LOCAL_UP_TILES; ++tile) {
        const int n_off = (tile * C::N_GROUPS + n_group) * C::MMA_N_UP;
        if (epilogue_stage == C::EP_BUFFERS) {
          e_p ^= 1;
          epilogue_stage = 0;
        }

        wait<C::CLUSTERS>(c_to_e_bar + epilogue_stage, e_p);

        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        uint32_t acc_tmem = tmem_addr + epilogue_stage * C::MMA_N_UP;
        constexpr int up_cols_per_load = C::IS_GATED ? 32 : 16;
        float acc[up_cols_per_load / 2];
        for (int row_off_tmem = 0; row_off_tmem < C::EP_ROWS_PER_WARP; row_off_tmem += 16) {
          // Warp groups share the TMEM rows and consume disjoint columns.
          if (skip_rows) break;
          const int token = token_dst[row_off_tmem / 16];
          for (int tn = epilogue_wgid * up_cols_per_load; tn < C::EP_COLS_PER_WARP;
               tn += C::EPILOGUE_WARPGROUPS * up_cols_per_load) {
            const int row = epilogue_wid * 32 + row_off_tmem;
            const int col = tn;
            const uint32_t addr = acc_tmem + (row << 16) + col;
            // Paired half-warps fill one 32-byte BF16 sector per row.
            // Gated loads also read eight up values after the eight gate values.
            tcgen05_ld_16x32bx2(addr, acc);
            asm volatile("tcgen05.wait::ld.sync.aligned;");

            const int scratch_row = epilogue_row_base + row_off_tmem + lane_id % 16;
            const int scratch_col =
                (n_off + epilogue_col_base + tn) / C::UD_RATIO + (lane_id / 16) * 8;
            if (token < M && (UP_TILES * C::MMA_N_UP == N || scratch_col < SCRATCH_COLS)) {
              bf16* dst = scratchpad + size_t(scratch_row_base) * SCRATCH_COLS +
                          scratch_row * SCRATCH_COLS + scratch_col;
              nv_bfloat162 activated[4];
              if constexpr (C::IS_GATED) {
                for (int i = 0; i < 4; i++) {
                  activated[i] =
                      make_bfloat162(moe_activation::apply<typename C::Activation>(
                                         acc[2 * i], acc[2 * i + 8], activation_params),
                                     moe_activation::apply<typename C::Activation>(
                                         acc[2 * i + 1], acc[2 * i + 9], activation_params));
                }
              } else {
                for (int i = 0; i < 4; i++) {
                  activated[i] = make_bfloat162(
                      moe_activation::apply<typename C::Activation>(acc[2 * i], activation_params),
                      moe_activation::apply<typename C::Activation>(acc[2 * i + 1],
                                                                    activation_params));
                }
              }
              __stcg(reinterpret_cast<float4*>(dst), *reinterpret_cast<float4*>(activated));
            }
          }
        }
        // Publish the prefix together, then the final live tile independently.
        if (tile == last_scratch_tile - 1 || tile == last_scratch_tile) {
          cuda::ptx::fence_proxy_async(cuda::ptx::space_global);
          arrive(e_to_p_bar + (tile == last_scratch_tile));
        }
        arrive_mma_leader<C::CTA_GROUP>(e_to_c_bar + epilogue_stage, cta_rank);
        epilogue_stage++;
      }

      for (int compute_stage = n_group; compute_stage < n_stages_down;
           compute_stage += C::N_GROUPS) {
        if (epilogue_stage == C::EP_BUFFERS) {
          e_p ^= 1;
          epilogue_stage = 0;
        }

        wait<C::CLUSTERS>(c_to_e_bar + epilogue_stage, e_p);

        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        constexpr int values_per_read = C::RED_STORE ? 8 : 16;
        constexpr int cols_per_read = 2 * values_per_read;
        static_assert(C::EP_COLS_PER_WARPGROUP % cols_per_read == 0);
        float acc[values_per_read];
        nv_bfloat162 tile_res[values_per_read / 2];
        for (int row_off = 0; row_off < C::EP_ROWS_PER_WARP; row_off += 16) {
          if (skip_rows) {
            arrive_mma_leader<C::CTA_GROUP>(e_to_c_bar + epilogue_stage, cta_rank);
            break;
          }
          const int token = token_dst[row_off / 16];
          const int tile_col = compute_stage * C::BN2 + epilogue_col_base;
          if constexpr (!C::RED_STORE) {
            // Both half-warps write these rows; all prior readers must finish.
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            __syncwarp();
          }
          // Each warp group owns a contiguous range and private staging rows.
          for (int tn = down_col_base; tn < down_col_base + C::EP_COLS_PER_WARPGROUP;
               tn += cols_per_read) {
            const int row = epilogue_wid * 32 + row_off;
            const uint32_t addr = tmem_addr + epilogue_stage * C::MMA_N_UP + (row << 16) + tn;
            // Paired half-warps read adjacent 16B or 32B chunks per row.
            tcgen05_ld_16x32bx2<values_per_read, values_per_read>(addr, acc);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            const int store_col = tile_col + tn + (lane_id / 16) * values_per_read;
            if (!C::RED_STORE || (token < M && (!C::CHECK_TAIL || store_col < N2))) {
              const float scale = token_scale[row_off / 16];
              for (int i = 0; i < values_per_read / 2; i++) {
                tile_res[i] = __float22bfloat162_rn({acc[2 * i] * scale, acc[2 * i + 1] * scale});
              }
              if constexpr (C::RED_STORE) {
                float4 values = *reinterpret_cast<float4*>(tile_res);
                red_add_bf16x8(out + size_t(token) * N2 + store_col, values);
              } else {
                const int output_row = output_warp * 16 + lane_id % 16;
                const int output_col = tn - down_col_base + (lane_id / 16) * values_per_read;
                bf16* dst = s_d.output + output_row * C::OUTPUT_STRIDE + output_col;
                for (int chunk = 0; chunk < values_per_read / 8; ++chunk) {
                  reinterpret_cast<float4*>(dst)[chunk] =
                      reinterpret_cast<const float4*>(tile_res)[chunk];
                }
              }
            }
          }
          if (row_off + 16 >= C::EP_ROWS_PER_WARP) {
            // Accumulators have been read, so TMEM can be reused.
            arrive_mma_leader<C::CTA_GROUP>(e_to_c_bar + epilogue_stage, cta_rank);
          }
          if constexpr (!C::RED_STORE) {
            __syncwarp();
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            const int out_col = tile_col + down_col_base;
            if (lane_id < 16 && token < M && (!C::CHECK_TAIL || out_col < N2)) {
              const int output_row = output_warp * 16 + lane_id;
              const int bulk_cols = C::CHECK_TAIL ? min(C::EP_COLS_PER_WARPGROUP, N2 - out_col)
                                                  : C::EP_COLS_PER_WARPGROUP;
              asm volatile(
                  "cp.reduce.async.bulk.global.shared::cta.bulk_group."
                  "add.noftz.bf16 [%0], [%1], %2;" ::"l"(out + size_t(token) * N2 + out_col),
                  "r"(static_cast<uint32_t>(
                      __cvta_generic_to_shared(s_d.output + output_row * C::OUTPUT_STRIDE))),
                  "r"(uint32_t(bulk_cols * sizeof(bf16)))
                  : "memory");
            }
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          }
        }
        epilogue_stage++;
      }

      // Each SwiGLU-ready barrier completes once per processed token block.
      scratch_phase ^= 1;

      is_valid = clc.next(smem_p.clc, total_blocks, local_block);
    }
  }
  if (is_epilogue && !C::RED_STORE) {
    // Keep the shared output buffer alive until the final bulk stores have read it.
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }

  // Keep TMEM allocated until every epilogue warp has consumed the final tile.
  if constexpr (C::CLUSTERS > 1)
    cg::this_cluster().sync();
  else
    __syncthreads();
  if (warp_id == 1) {
    tmem_dealloc<C::CTA_GROUP>(tmem_addr, C::TMEM_COLS);
  }

#else
  assert(false && "This fused MoE kernel requires SM100 or newer");
#endif
}

template <typename C, bool REUSE_X>
__global__ __cluster_dims__(C::CLUSTERS, 1, 1)
    __launch_bounds__(C::BLOCK_THREADS, 1) void fused_moe_bf16_wgmma_up_down_acc_kernel(
        const __grid_constant__ CUtensorMap tensor_map_x,
        const __grid_constant__ CUtensorMap tensor_map_w,
        const __grid_constant__ CUtensorMap tensor_map_w2,
        const __grid_constant__ CUtensorMap tensor_map_s,
        const __grid_constant__ CUtensorMap tensor_map_s_partial, bf16* __restrict__ scratchpad,
        bf16* __restrict__ out, const int* __restrict__ sorted_token_ids,
        const int* __restrict__ expert_ids, const int* __restrict__ num_tokens_post_padded,
        ColonelsRoutingWeights topk_weights, const int top_k, int M, int N, int K,
        float scaling_factor, typename C::ActivationParams activation_params) {
  fused_moe_bf16_wgmma_up_down_acc_body<C, REUSE_X>(
      tensor_map_x, tensor_map_w, tensor_map_w2, tensor_map_s, tensor_map_s_partial, scratchpad,
      out, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, top_k, M, N, K,
      scaling_factor, activation_params);
}

template <typename C, typename F, bool REUSE_X>
__global__
__launch_bounds__(C::BLOCK_THREADS, 1) void fused_moe_bf16_wgmma_up_down_acc_adaptive_kernel(
    const __grid_constant__ CUtensorMap tensor_map_x,
    const __grid_constant__ CUtensorMap tensor_map_w,
    const __grid_constant__ CUtensorMap tensor_map_w2,
    const __grid_constant__ CUtensorMap tensor_map_s,
    const __grid_constant__ CUtensorMap tensor_map_s_partial, bf16* __restrict__ scratchpad,
    bf16* __restrict__ out, const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids, const int* __restrict__ num_tokens_post_padded,
    ColonelsRoutingWeights topk_weights, const int top_k, int M, int N, int K, float scaling_factor,
    typename C::ActivationParams activation_params,
    const __grid_constant__ CUtensorMap tensor_map_s_fallback) {
#if __CUDA_ARCH__ >= 1000
  // Both branches must use the same tcgen05 CTA group throughout the kernel.
  static_assert(C::CTA_GROUP == 2 && F::CTA_GROUP == 2);
  static_assert(C::BLOCK_THREADS == F::BLOCK_THREADS);
  uint32_t cluster_size;
  asm volatile("mov.u32 %0, %%cluster_nctaid.x;" : "=r"(cluster_size));
  if (cluster_size == C::CLUSTERS) {
    fused_moe_bf16_wgmma_up_down_acc_body<C, REUSE_X, F>(
        tensor_map_x, tensor_map_w, tensor_map_w2, tensor_map_s, tensor_map_s_partial, scratchpad,
        out, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, top_k, M, N, K,
        scaling_factor, activation_params);
  } else {
    assert(cluster_size == F::CLUSTERS);
    fused_moe_bf16_wgmma_up_down_acc_body<F, REUSE_X>(
        tensor_map_x, tensor_map_w, tensor_map_w2, tensor_map_s_fallback, tensor_map_s_partial,
        scratchpad, out, sorted_token_ids, expert_ids, num_tokens_post_padded, topk_weights, top_k,
        M, N, K, scaling_factor, activation_params);
  }
#endif
}

template <typename C, typename F, bool PREFERRED_CLUSTERS>
auto dispatch_kernel() {
  if constexpr (PREFERRED_CLUSTERS) {
    return fused_moe_bf16_wgmma_up_down_acc_adaptive_kernel<C, F, true>;
  } else {
    return fused_moe_bf16_wgmma_up_down_acc_kernel<C, true>;
  }
}

template <int BM, int STAGES, int CLUSTERS, bool RED_STORE, moe_activation::Kind ACTIVATION,
          bool PREFERRED_CLUSTERS, bool WEIGHT_EVICTION, int EPILOGUE_WARPS>
bool launch_fused_moe_kernel_up_down_acc_impl(
    const bf16* x, bf16* w, bf16* w2, bf16* out, bf16* scratchpad, int num_sm_ids,
    const int* sorted_token_ids, const int* expert_ids, const int* num_tokens_post_padded,
    ColonelsRoutingWeights topk_weights, const int top_k, int M, int N, int K, int num_experts,
    int sorted_num, int block_m, float scaling_factor,
    typename moe_activation::Traits<ACTIVATION>::Params activation_params, bool enable_pdl,
    cudaStream_t stream) {
  using C = constants<BM, STAGES, CLUSTERS, RED_STORE, ACTIVATION, BM == 256 ? 2 : 1, BM,
                      WEIGHT_EVICTION, EPILOGUE_WARPS>;
  using F =
      constants<PREFERRED_CLUSTERS ? 128 : BM, STAGES, PREFERRED_CLUSTERS ? CLUSTERS / 2 : CLUSTERS,
                RED_STORE, ACTIVATION, PREFERRED_CLUSTERS ? 2 : C::CTA_GROUP,
                PREFERRED_CLUSTERS ? 256 : BM, WEIGHT_EVICTION, EPILOGUE_WARPS>;
  static_assert(!PREFERRED_CLUSTERS || (BM == 256 && CLUSTERS >= 4));
  if (N <= 0) return false;
  const int N2 = K;
  const int K2 = N / C::UD_RATIO;
  constexpr size_t launch_smem = std::max(C::sMemSize, F::sMemSize);

  dim3 dimBlock(C::BLOCK_THREADS, 1, 1);
  int device;
  gpuErrchk(cudaGetDevice(&device));
  // CLC steals pending CTAs from the full work grid.
  const int block_count = sorted_num / block_m;
  if (block_count <= 0) return false;
  dim3 dimGrid(block_count * C::CLUSTERS, 1, 1);
  if constexpr (launch_smem <= C::SM100_MAX_SMEM) {
    int max_smem_real;
    gpuErrchk(
        cudaDeviceGetAttribute(&max_smem_real, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (launch_smem > max_smem_real) return false;

    auto kernel = dispatch_kernel<C, F, PREFERRED_CLUSTERS>();
    cudaFuncAttributes attributes{};
    const auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) {
      cudaGetLastError();
      return false;
    }

    gpuErrchk(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, launch_smem));

    CUtensorMap tensor_map_w{};
    if (!encode_bf16_weight_map(&tensor_map_w, w, num_experts, N, K, C::TILE_COLS_UP, C::BK))
      return false;

    CUtensorMap tensor_map_x{};
    {
      uint64_t size[C::TMA_RANK_X] = {static_cast<uint64_t>(K), static_cast<uint64_t>(M)};
      uint64_t stride[C::TMA_RANK_X - 1] = {static_cast<uint64_t>(K) * sizeof(bf16)};
      // For tile::gather4 the bounding box along dim1 must be 1
      // (the 4 row coords provided to the instruction already define
      // the 4 rows to gather). Using anything other than 1 makes the
      // TMA load an illegal instruction. See PTX ISA 5.5.3.4.1.
      uint32_t box_size[C::TMA_RANK_X] = {C::BK, 1};
      uint32_t elem_stride[C::TMA_RANK_X] = {1, 1};
      auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled();
      CUresult res = cuTensorMapEncodeTiled(
          &tensor_map_x, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, C::TMA_RANK_X,
          const_cast<bf16*>(x), size, stride, box_size, elem_stride,
          CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
          CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      if (res != CUDA_SUCCESS) return false;
    }

    // Create TMA descriptor for w2 (down projection)
    if constexpr (C::BN2 / 64 < C::WN / 4) {
      return false;
    }
    CUtensorMap tensor_map_w2{};
    if (!encode_bf16_weight_map(&tensor_map_w2, w2, num_experts, N2, K2, C::BN2 / C::CTA_GROUP,
                                C::BK2))
      return false;

    static_assert(C::TMEM_COLS == 512);
    static_assert(C::SCRATCH_ROWS_PER_SM == F::SCRATCH_ROWS_PER_SM);
    const size_t scratch_rows = size_t(num_sm_ids) * C::SCRATCH_ROWS_PER_SM;
    CUtensorMap tensor_map_s{}, tensor_map_s_fallback{}, tensor_map_s_partial{};
    CUtensorMap* scratch_maps[] = {&tensor_map_s_partial, &tensor_map_s, &tensor_map_s_fallback};
    const uint32_t scratch_box_rows[] = {C::X_BLOCK_SIZE, C::LOCAL_M, F::LOCAL_M};
    static_assert(C::X_BLOCK_SIZE == F::X_BLOCK_SIZE);
    for (int map = 0; map < (PREFERRED_CLUSTERS ? 3 : 2); ++map) {
      uint64_t size[C::TMA_RANK_S] = {static_cast<uint64_t>(K2), scratch_rows};
      uint64_t stride[C::TMA_RANK_S - 1] = {K2 * sizeof(bf16)};
      uint32_t box_size[C::TMA_RANK_S] = {C::BK2, scratch_box_rows[map]};
      uint32_t elem_stride[C::TMA_RANK_S] = {1, 1};
      auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled();
      CUresult res = cuTensorMapEncodeTiled(
          scratch_maps[map], CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, C::TMA_RANK_S,
          scratchpad, size, stride, box_size, elem_stride,
          CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
          CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      if (res != CUDA_SUCCESS) return false;
    }

    cudaLaunchAttribute attrs[3]{colonels_pdl_attribute(enable_pdl)};
    cudaLaunchConfig_t config{dimGrid, dimBlock, launch_smem, stream, attrs, 1};
    if constexpr (!PREFERRED_CLUSTERS) {
      gpuErrchk(cudaLaunchKernelEx(
          &config, kernel, tensor_map_x, tensor_map_w, tensor_map_w2, tensor_map_s,
          tensor_map_s_partial, scratchpad, out, sorted_token_ids, expert_ids,
          num_tokens_post_padded, topk_weights, top_k, M, N, K, scaling_factor, activation_params));
    } else {
      // CUDA fills space left by preferred clusters with half-sized M128 clusters.
      attrs[1].id = cudaLaunchAttributeClusterDimension;
      attrs[1].val.clusterDim = {F::CLUSTERS, 1, 1};
      attrs[2].id = cudaLaunchAttributePreferredClusterDimension;
      attrs[2].val.preferredClusterDim = {C::CLUSTERS, 1, 1};
      config.numAttrs = 3;
      gpuErrchk(cudaLaunchKernelEx(&config, kernel, tensor_map_x, tensor_map_w, tensor_map_w2,
                                   tensor_map_s, tensor_map_s_partial, scratchpad, out,
                                   sorted_token_ids, expert_ids, num_tokens_post_padded,
                                   topk_weights, top_k, M, N, K, scaling_factor, activation_params,
                                   tensor_map_s_fallback));
    }
    return true;
  }
  return false;
}

template <int BM, int STAGES, int CLUSTERS, bool RED_STORE, moe_activation::Kind ACTIVATION,
          bool WEIGHT_EVICTION = false, int EPILOGUE_WARPS = 4>
bool launch_fused_moe_kernel_up_down_acc(
    const bf16* x, bf16* w, bf16* w2, bf16* out, bf16* scratchpad, int num_sm_ids,
    const int* sorted_token_ids, const int* expert_ids, const int* num_tokens_post_padded,
    ColonelsRoutingWeights topk_weights, const int top_k, int M, int N, int K, int num_experts,
    int sorted_num, int block_m, float scaling_factor,
    typename moe_activation::Traits<ACTIVATION>::Params activation_params, bool enable_pdl,
    cudaStream_t stream, bool cluster_fallback = false) {
  if (cluster_fallback) {
    if constexpr (BM == 256 && CLUSTERS >= 4) {
      return launch_fused_moe_kernel_up_down_acc_impl<BM, STAGES, CLUSTERS, RED_STORE, ACTIVATION,
                                                      true, WEIGHT_EVICTION, EPILOGUE_WARPS>(
          x, w, w2, out, scratchpad, num_sm_ids, sorted_token_ids, expert_ids,
          num_tokens_post_padded, topk_weights, top_k, M, N, K, num_experts, sorted_num, block_m,
          scaling_factor, activation_params, enable_pdl, stream);
    } else {
      return false;
    }
  }
  return launch_fused_moe_kernel_up_down_acc_impl<BM, STAGES, CLUSTERS, RED_STORE, ACTIVATION,
                                                  false, WEIGHT_EVICTION, EPILOGUE_WARPS>(
      x, w, w2, out, scratchpad, num_sm_ids, sorted_token_ids, expert_ids, num_tokens_post_padded,
      topk_weights, top_k, M, N, K, num_experts, sorted_num, block_m, scaling_factor,
      activation_params, enable_pdl, stream);
}

template <int BM, int CLUSTERS, bool RED_STORE, moe_activation::Kind ACTIVATION,
          bool WEIGHT_EVICTION = false, int EPILOGUE_WARPS = 4>
bool dispatch_stages(int stages, const bf16* x, bf16* w, bf16* w2, bf16* out, bf16* scratchpad,
                     int num_sm_ids, const int* sorted_token_ids, const int* expert_ids,
                     const int* num_tokens_post_padded, ColonelsRoutingWeights topk_weights,
                     const int top_k, int M, int N, int K, int num_experts, int sorted_num,
                     int block_m, float scaling_factor,
                     typename moe_activation::Traits<ACTIVATION>::Params activation_params,
                     bool enable_pdl, cudaStream_t stream, bool cluster_fallback = false) {
  using C = constants<BM, 1, CLUSTERS, RED_STORE, ACTIVATION, BM == 256 ? 2 : 1, BM,
                      WEIGHT_EVICTION, EPILOGUE_WARPS>;
  constexpr int MAX_STAGES = C::MAX_STAGES;
  if constexpr (MAX_STAGES > 0) {
    if (stages == MAX_STAGES)
      return launch_fused_moe_kernel_up_down_acc<BM, MAX_STAGES, CLUSTERS, RED_STORE, ACTIVATION,
                                                 WEIGHT_EVICTION, EPILOGUE_WARPS>(
          x, w, w2, out, scratchpad, num_sm_ids, sorted_token_ids, expert_ids,
          num_tokens_post_padded, topk_weights, top_k, M, N, K, num_experts, sorted_num, block_m,
          scaling_factor, activation_params, enable_pdl, stream, cluster_fallback);
  }
  if constexpr (MAX_STAGES > 1) {
    if (stages == MAX_STAGES - 1)
      return launch_fused_moe_kernel_up_down_acc<BM, MAX_STAGES - 1, CLUSTERS, RED_STORE,
                                                 ACTIVATION, WEIGHT_EVICTION, EPILOGUE_WARPS>(
          x, w, w2, out, scratchpad, num_sm_ids, sorted_token_ids, expert_ids,
          num_tokens_post_padded, topk_weights, top_k, M, N, K, num_experts, sorted_num, block_m,
          scaling_factor, activation_params, enable_pdl, stream, cluster_fallback);
  }
  return false;
}
}  // namespace moe_sm100_gmem_persistent
