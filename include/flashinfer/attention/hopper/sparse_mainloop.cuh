/*
 * Copyright (c) 2024 by FlashInfer team.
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
#ifndef FLASHINFER_ATTENTION_HOPPER_SPARSE_MAINLOOP_CUH_
#define FLASHINFER_ATTENTION_HOPPER_SPARSE_MAINLOOP_CUH_

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <cstdint>

#include "../../fastdiv.cuh"
#include "../../math.cuh"
#include "cute/arch/copy_sm80.hpp"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/pipeline/pipeline.hpp"
#include "mainloop_load_q.cuh"
#include "named_barrier.cuh"
#include "utils.cuh"

namespace flashinfer {

using namespace cute;

template <typename AdditionalParams, typename Ktraits, bool CAUSAL, bool MULTIITEMSCORING = false,
          bool PACK_GQA = false>
struct SparseCollectiveMainloop {
  using DTypeQ = typename Ktraits::DTypeQ;
  using DTypeKV = typename Ktraits::DTypeKV;
  using IdType = typename Ktraits::IdType;
  using TileShape_QKD = typename Ktraits::TileShape_QKD;
  using TileShape_PDV = typename Ktraits::TileShape_PDV;
  static constexpr int CTA_Q = get<0>(TileShape_QKD{});
  static constexpr int CTA_KV = get<1>(TileShape_QKD{});

  static constexpr int NUM_STAGES = Ktraits::NUM_STAGES;
  static constexpr int HEAD_DIM_QK = Ktraits::HEAD_DIM_QK;
  static constexpr int HEAD_DIM_VO = Ktraits::HEAD_DIM_VO;
  static_assert(HEAD_DIM_QK == HEAD_DIM_VO);
  static constexpr int NUM_COPY_THREADS = cutlass::NumThreadsPerWarpGroup;

  using QLoader = QueryLoader<Ktraits, PACK_GQA>;
  static constexpr auto AlignmentKV = 128 / cutlass::sizeof_bits<DTypeKV>::value;
  using AlignmentTypeKV = cute::uint_byte_t<static_cast<int>(sizeof(DTypeKV)) * AlignmentKV>;
  // NOTE(Zihao): use SM80_CP_ASYNC for sparse loading of KV-cache
  using GmemCopyAtomKV = cute::Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<AlignmentTypeKV>, DTypeKV>;
  using GmemTiledCopyK =
      decltype(cutlass::gemm::collective::detail::make_simt_gmem_tiled_copy<
               GmemCopyAtomKV, NUM_COPY_THREADS, AlignmentKV,
               cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>,
               decltype(cute::get<1>(TileShape_QKD{})), decltype(cute::get<2>(TileShape_QKD{}))>());
  using GmemTiledCopyV =
      decltype(cutlass::gemm::collective::detail::make_simt_gmem_tiled_copy<
               GmemCopyAtomKV, NUM_COPY_THREADS, AlignmentKV,
               cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>,
               decltype(cute::get<2>(TileShape_PDV{})), decltype(cute::get<1>(TileShape_PDV{}))>());

  using SmemLayoutK = typename Ktraits::SmemLayoutK;
  using SmemLayoutV = typename Ktraits::SmemLayoutV;
  using SmemLayoutVt = typename Ktraits::SmemLayoutVt;

  using ShapeT = cute::Shape<int32_t, int32_t, int32_t>;
  using StrideT = cute::Shape<int64_t, _1, int64_t>;  // (N, D, H)
  using LayoutT = cute::Layout<ShapeT, StrideT>;

  using ShapeLseT = cute::Shape<int32_t, int32_t>;
  using StrideLseT = cute::Shape<_1, int64_t>;
  using LayoutLseT = cute::Layout<ShapeLseT, StrideLseT>;

  static constexpr bool USE_TMA_LOAD_KV = false;
  static constexpr bool CAN_UNIFORM_PAGED_16 =
      (sizeof(DTypeKV) == 2) && !MULTIITEMSCORING && (CTA_KV % 16 == 0) &&
      (HEAD_DIM_QK == 64 || HEAD_DIM_QK == 128 || HEAD_DIM_QK == 256);
  static constexpr int NUM_MMA_THREADS = size(typename Ktraits::TiledMmaQK{});

  template <typename TiledCopy, int CTA_KV_T, int HEAD_DIM_T, int ALIGN_T>
  CUTE_HOST_DEVICE static constexpr bool verify_uniform_paged16_copy_layout() {
    constexpr int threads_per_row = HEAD_DIM_T / ALIGN_T;
    constexpr int kv_stride = NUM_COPY_THREADS / threads_per_row;
    constexpr int num_iters = CTA_KV_T / kv_stride;
    auto id_layout =
        cute::make_layout(cute::make_shape(cute::Int<CTA_KV_T>{}, cute::Int<HEAD_DIM_T>{}),
                          cute::make_stride(cute::Int<HEAD_DIM_T>{}, cute::_1{}));
    auto tv = TiledCopy::tidfrg_D(id_layout);
    if (cute::size<0>(tv) != NUM_COPY_THREADS || cute::size<1>(tv) != ALIGN_T ||
        cute::size<2, 0>(tv) != num_iters || cute::size<2, 1>(tv) != 1) {
      return false;
    }
    for (int tid = 0; tid < NUM_COPY_THREADS; ++tid) {
      int const row0 = tid / threads_per_row;
      int const col0 = (tid % threads_per_row) * ALIGN_T;
      for (int iter = 0; iter < num_iters; ++iter) {
        int const base = (row0 + iter * kv_stride) * HEAD_DIM_T + col0;
        if (int(tv(tid, 0, cute::make_coord(iter, cute::_0{}))) != base ||
            int(tv(tid, ALIGN_T - 1, cute::make_coord(iter, cute::_0{}))) != base + (ALIGN_T - 1)) {
          return false;
        }
      }
    }
    for (int v = 0; v < ALIGN_T; ++v) {
      if (int(tv(0, v, cute::make_coord(0, cute::_0{}))) != v) {
        return false;
      }
    }
    return true;
  }
  // Verify NUM_PRODUCER_THREADS matches NUM_COPY_THREADS for sparse loading
  static_assert(Ktraits::NUM_PRODUCER_THREADS == NUM_COPY_THREADS,
                "NUM_PRODUCER_THREADS must equal NUM_COPY_THREADS for sparse/paged KV loading");
  using MainloopPipeline = typename Ktraits::MainloopPipeline;
  using PipelineParams = typename MainloopPipeline::Params;
  using PipelineState = typename MainloopPipeline::PipelineState;

  static constexpr bool UseSchedulerBarrier = CTA_Q > 64 && (cutlass::sizeof_bits_v<DTypeQ> == 8
                                                                 ? HEAD_DIM_VO >= 128
                                                                 : HEAD_DIM_VO <= 128);
  using WarpScheduler = WarpScheduler<Ktraits, UseSchedulerBarrier>;

  // Host side kernel arguments
  struct Arguments {
    DTypeQ const* Q_ptr;
    LayoutT layout_Q;
    DTypeKV const* K_ptr;
    LayoutT layout_K;
    DTypeKV const* V_ptr;
    LayoutT layout_V;
    IdType const* kv_indices;
    int window_left;
    int64_t k_page_stride;  // Stride between pages for K (paged_k.stride(0))
    int64_t v_page_stride;  // Stride between pages for V (paged_v.stride(0))
    uint32_t page_size;     // Size of each page
    AdditionalParams additional_params;
    int group_size = 1;
  };

  // Device side kernel params
  struct Params {
    LayoutT layout_Q;
    LayoutT layout_K;
    LayoutT layout_V;
    typename QLoader::Descriptor tma_load_Q;
    DTypeKV* K_ptr;
    DTypeKV* V_ptr;
    IdType* kv_indices;
    int window_left;
    int64_t k_page_stride;   // Stride between pages for K
    int64_t v_page_stride;   // Stride between pages for V
    uint_fastdiv page_size;  // Size of each page (as fastdiv for efficient divmod)
    AdditionalParams additional_params;
    DTypeQ const* Q_ptr;
    int group_size;
    cutlass::FastDivmod group_size_fastdiv;
  };

  static Params to_underlying_arguments(Arguments const& args) {
    return {args.layout_Q,
            args.layout_K,
            args.layout_V,
            QLoader::make_descriptor(args),
            const_cast<DTypeKV*>(args.K_ptr),
            const_cast<DTypeKV*>(args.V_ptr),
            const_cast<IdType*>(args.kv_indices),
            args.window_left,
            args.k_page_stride,            // Use stride from arguments
            args.v_page_stride,            // Use stride from arguments
            uint_fastdiv(args.page_size),  // Convert page_size to fastdiv
            args.additional_params,
            args.Q_ptr,
            args.group_size,
            cutlass::FastDivmod(args.group_size)};
  }

  CUTLASS_DEVICE
  static void prefetch_tma_descriptors(Params const& mainloop_params) {
    if constexpr (!PACK_GQA) {
      cute::prefetch_tma_descriptor(mainloop_params.tma_load_Q.get_tma_descriptor());
    }
  }

  CUTLASS_DEVICE
  int get_num_kv_tiles(Params const& mainloop_params, int q_tile_idx, const int qo_len,
                       const int kv_len) {
    int num_kv_tiles = cute::ceil_div(kv_len, int(CTA_KV));
    if constexpr (CAUSAL || MULTIITEMSCORING) {
      const int kv_end = get_q_pos_max_p1<CTA_Q, PACK_GQA>(q_tile_idx, mainloop_params.group_size) +
                         kv_len - qo_len;
      num_kv_tiles = std::min(num_kv_tiles, kv_end <= 0 ? 0 : cute::ceil_div(kv_end, int(CTA_KV)));
    }
    return num_kv_tiles;
  }

  template <bool LEFT_SLIDING_WINDOW, typename BlockCoord, typename Scheduler,
            typename SharedStorage>
  CUTLASS_DEVICE void load(Params const& mainloop_params, MainloopPipeline pipeline_k,
                           MainloopPipeline pipeline_v, PipelineState& smem_pipe_write_k,
                           PipelineState& smem_pipe_write_v, SharedStorage& shared_storage,
                           Scheduler& scheduler, typename Scheduler::Params const& scheduler_params,
                           typename Scheduler::WorkTileInfo& work_tile_info,
                           BlockCoord const& block_coord, int work_idx,
                           const int num_kv_tiles_outside_items_window = 0,
                           const int num_kv_tiles_prefix = 0, int kv_tile_start = 0,
                           int kv_tile_end = -1) {
    int thread_idx = threadIdx.x;
    Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutK{});
    Tensor sV = make_tensor(make_smem_ptr(shared_storage.smem_v.data()), SmemLayoutV{});

    auto [q_tile_idx, qo_head_idx, kv_head_idx, qo_indptr, kv_indptr, qo_len, kv_len, batch_idx] =
        block_coord;

    int num_kv_tiles = kv_tile_end >= 0
                           ? kv_tile_end
                           : get_num_kv_tiles(mainloop_params, q_tile_idx, qo_len, kv_len);
    int kv_tile_idx = num_kv_tiles - 1;
    int begin_kv_tile_idx = kv_tile_start;
    if constexpr (LEFT_SLIDING_WINDOW) {
      begin_kv_tile_idx = max(
          get_swa_begin_kv_tile_idx<CTA_Q, CTA_KV, PACK_GQA>(
              mainloop_params.window_left, q_tile_idx, qo_len, kv_len, mainloop_params.group_size),
          kv_tile_start);
    }

    constexpr int HEAD_DIM_QK = get<2>(TileShape_QKD{});
    constexpr int HEAD_DIM_VO = get<1>(TileShape_PDV{});
    constexpr int CTA_KV = get<1>(TileShape_QKD{});

    // Store base pointers and indices for manual page table lookup
    DTypeKV* K_ptr_base = mainloop_params.K_ptr + kv_head_idx * stride<2>(mainloop_params.layout_K);
    DTypeKV* V_ptr_base = mainloop_params.V_ptr + kv_head_idx * stride<2>(mainloop_params.layout_V);
    IdType const* kv_indices_ptr = mainloop_params.kv_indices + kv_indptr;
    // Host-side dispatch enforces k_page_stride == v_page_stride and k_stride_n == v_stride_n.
    int64_t k_page_stride = mainloop_params.k_page_stride;
    int64_t k_stride_n =
        stride<0>(mainloop_params.layout_K);  // Stride within page (between tokens)

    GmemTiledCopyK gmem_tiled_copy_k;
    GmemTiledCopyV gmem_tiled_copy_v;
    auto gmem_thr_copy_k = gmem_tiled_copy_k.get_slice(thread_idx);
    auto gmem_thr_copy_v = gmem_tiled_copy_v.get_slice(thread_idx);

    Tensor tKsK = gmem_thr_copy_k.partition_D(sK);  // (CPY, CPY_KV, CPY_D, PIPE)
    Tensor tVsV = gmem_thr_copy_v.partition_D(sV);  // (CPY, CPY_KV, CPY_D, PIPE)

    // Group organization based on partition strategy
    constexpr int THREADS_PER_GROUP = HEAD_DIM_QK / AlignmentKV;  // e.g., 128/8 = 16
    constexpr int NUM_GROUPS = NUM_COPY_THREADS / THREADS_PER_GROUP;
    constexpr int KV_STRIDE = NUM_GROUPS;                // e.g., 128/16 = 8
    constexpr int NUM_KV_PER_ITER = CTA_KV / KV_STRIDE;  // e.g., 128/8 = 16
    constexpr int NUM_ITERS_PER_GROUP = NUM_KV_PER_ITER;
    static_assert(NUM_ITERS_PER_GROUP <= THREADS_PER_GROUP && THREADS_PER_GROUP <= 32 &&
                  32 % THREADS_PER_GROUP == 0);

    int group_id = thread_idx / THREADS_PER_GROUP;
    int thread_in_group = thread_idx % THREADS_PER_GROUP;

    // Fast path for 16-bit paged KV when page_size is a multiple of 16:
    // every 16-row chunk lies within a single page, so only the first NUM_CHUNKS lanes
    // of each warp prefetch one chunk offset per tile before producer_acquire (2 regs/thread)
    // and broadcast it via constant-lane __shfl_sync across all WAVES_PER_CHUNK rows.
    if constexpr (CAN_UNIFORM_PAGED_16) {
      uint32_t const page_size_val = static_cast<uint32_t>(mainloop_params.page_size);
      if (page_size_val >= 16u && (page_size_val & 15u) == 0u) {
        constexpr int CHUNK_ROWS = 16;
        constexpr int WAVES_PER_CHUNK = CHUNK_ROWS / KV_STRIDE;
        constexpr int NUM_CHUNKS = CTA_KV / CHUNK_ROWS;
        static_assert(CHUNK_ROWS % KV_STRIDE == 0);
        static_assert(NUM_CHUNKS <= 32);
        static_assert(
            verify_uniform_paged16_copy_layout<GmemTiledCopyK, CTA_KV, HEAD_DIM_QK, AlignmentKV>());
        static_assert(
            verify_uniform_paged16_copy_layout<GmemTiledCopyV, CTA_KV, HEAD_DIM_VO, AlignmentKV>());

        using Vec = AlignmentTypeKV;
        int64_t const kv_len_val = kv_len;
        int const lane_id = thread_idx & 31;
        int const row_in_wave = group_id;
        int const d_idx = thread_in_group * AlignmentKV;
        DTypeKV const* K_thr_base = K_ptr_base + row_in_wave * k_stride_n + d_idx;
        DTypeKV const* V_thr_base = V_ptr_base + row_in_wave * k_stride_n + d_idx;
        int64_t const k_wave_stride = static_cast<int64_t>(KV_STRIDE) * k_stride_n;

        int64_t cur_chunk_off = 0;
        int64_t next_chunk_off = 0;
        bool const is_ps16 = (page_size_val == 16u);

        auto prefetch_chunk_offset = [&](int tile_idx, bool use_predicate) -> int64_t {
          if (lane_id < NUM_CHUNKS) {
            int64_t const chunk_kv = static_cast<int64_t>(tile_idx) * CTA_KV + lane_id * CHUNK_ROWS;
            if (!use_predicate || chunk_kv < kv_len_val) {
              if (is_ps16) {
                IdType const page_idx =
                    __ldg(kv_indices_ptr + static_cast<int64_t>(tile_idx) * NUM_CHUNKS + lane_id);
                return static_cast<int64_t>(page_idx) * k_page_stride;
              } else {
                uint32_t page_iter, row_in_page;
                mainloop_params.page_size.divmod(static_cast<uint32_t>(chunk_kv), page_iter,
                                                 row_in_page);
                IdType const page_idx = __ldg(kv_indices_ptr + page_iter);
                return static_cast<int64_t>(page_idx) * k_page_stride +
                       static_cast<int64_t>(row_in_page) * k_stride_n;
              }
            }
          }
          return 0;
        };

        auto issue_full_tile = [&](auto&& tXsX, DTypeKV const* thr_base, int stage_idx,
                                   int64_t chunk_off) {
          auto dst = recast<Vec>(flatten(tXsX(_, _, _, stage_idx)));
#pragma unroll
          for (int c = 0; c < NUM_CHUNKS; ++c) {
            int64_t const off = __shfl_sync(0xffffffffu, chunk_off, c);
            DTypeKV const* wave_ptr = thr_base + off;
#pragma unroll
            for (int w = 0; w < WAVES_PER_CHUNK; ++w) {
              cute::SM80_CP_ASYNC_CACHEGLOBAL<Vec>::copy(*reinterpret_cast<Vec const*>(wave_ptr),
                                                         dst(c * WAVES_PER_CHUNK + w));
              if constexpr (WAVES_PER_CHUNK > 1) {
                if (w + 1 < WAVES_PER_CHUNK) {
                  wave_ptr += k_wave_stride;
                }
              }
            }
          }
        };

        auto issue_pred_tile = [&](auto&& tXsX, DTypeKV const* thr_base, DTypeKV const* safe_base,
                                   int tile_idx, int stage_idx, int64_t chunk_off) {
          auto dst = recast<Vec>(flatten(tXsX(_, _, _, stage_idx)));
          int64_t const tile_kv_base = static_cast<int64_t>(tile_idx) * CTA_KV;
#pragma unroll
          for (int c = 0; c < NUM_CHUNKS; ++c) {
            int64_t const off = __shfl_sync(0xffffffffu, chunk_off, c);
            int64_t const chunk_kv = tile_kv_base + c * CHUNK_ROWS;
            if (chunk_kv < kv_len_val) {
              DTypeKV const* wave_ptr = thr_base + off;
#pragma unroll
              for (int w = 0; w < WAVES_PER_CHUNK; ++w) {
                bool const valid = (chunk_kv + w * KV_STRIDE + row_in_wave) < kv_len_val;
                cutlass::arch::cp_async_zfill<sizeof(Vec), cutlass::arch::CacheOperation::Global>(
                    &dst(c * WAVES_PER_CHUNK + w), reinterpret_cast<Vec const*>(wave_ptr), valid);
                if constexpr (WAVES_PER_CHUNK > 1) {
                  if (w + 1 < WAVES_PER_CHUNK) {
                    wave_ptr += k_wave_stride;
                  }
                }
              }
            } else {
              Vec const* safe_ptr = reinterpret_cast<Vec const*>(safe_base);
#pragma unroll
              for (int w = 0; w < WAVES_PER_CHUNK; ++w) {
                cutlass::arch::cp_async_zfill<sizeof(Vec), cutlass::arch::CacheOperation::Global>(
                    &dst(c * WAVES_PER_CHUNK + w), safe_ptr, false);
              }
            }
          }
        };

        // Load highest-index K tile (the only tile that can have OOB tail rows).
        cur_chunk_off = prefetch_chunk_offset(kv_tile_idx, true);
        pipeline_k.producer_acquire(smem_pipe_write_k);
        issue_pred_tile(tKsK, K_thr_base, K_ptr_base, kv_tile_idx, smem_pipe_write_k.index(),
                        cur_chunk_off);
        pipeline_k.producer_commit(smem_pipe_write_k, cutlass::arch::cpasync_barrier_arrive);
        ++smem_pipe_write_k;

        // All producer threads sync on kQueryEmpty barrier before loading Q.
        cutlass::arch::NamedBarrier::sync(NUM_MMA_THREADS + Ktraits::NUM_PRODUCER_THREADS,
                                          static_cast<int>(NamedBarriers::kQueryEmpty));
        QLoader::load(mainloop_params, shared_storage, block_coord);
        shared_storage.barrier_O.wait((work_idx + 1) % 2);

        if (kv_tile_idx == begin_kv_tile_idx) {
          scheduler.prefetch_next_work(scheduler_params, work_tile_info);
          pipeline_v.producer_acquire(smem_pipe_write_v);
          issue_pred_tile(tVsV, V_thr_base, V_ptr_base, kv_tile_idx, smem_pipe_write_v.index(),
                          cur_chunk_off);
          pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
          ++smem_pipe_write_v;
        } else {
          // Prefetch and load second-highest K tile (guaranteed fully in-bounds).
          next_chunk_off = prefetch_chunk_offset(kv_tile_idx - 1, false);
          pipeline_k.producer_acquire(smem_pipe_write_k);
          issue_full_tile(tKsK, K_thr_base, smem_pipe_write_k.index(), next_chunk_off);
          pipeline_k.producer_commit(smem_pipe_write_k, cutlass::arch::cpasync_barrier_arrive);
          ++smem_pipe_write_k;

          // Load highest-index V tile (predicated, reusing cur_chunk_off).
          pipeline_v.producer_acquire(smem_pipe_write_v);
          issue_pred_tile(tVsV, V_thr_base, V_ptr_base, kv_tile_idx, smem_pipe_write_v.index(),
                          cur_chunk_off);
          pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
          ++smem_pipe_write_v;
          --kv_tile_idx;
          cur_chunk_off = next_chunk_off;

          // Steady-state loop: prefetch K[t-1] before acquire, then issue K[t-1] and V[t].
          CUTLASS_PRAGMA_NO_UNROLL
          for (; kv_tile_idx > begin_kv_tile_idx; --kv_tile_idx) {
            next_chunk_off = prefetch_chunk_offset(kv_tile_idx - 1, false);
            pipeline_k.producer_acquire(smem_pipe_write_k);
            issue_full_tile(tKsK, K_thr_base, smem_pipe_write_k.index(), next_chunk_off);
            pipeline_k.producer_commit(smem_pipe_write_k, cutlass::arch::cpasync_barrier_arrive);
            ++smem_pipe_write_k;

            pipeline_v.producer_acquire(smem_pipe_write_v);
            issue_full_tile(tVsV, V_thr_base, smem_pipe_write_v.index(), cur_chunk_off);
            pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
            ++smem_pipe_write_v;
            cur_chunk_off = next_chunk_off;
          }

          scheduler.prefetch_next_work(scheduler_params, work_tile_info);

          // Lowest-index V tile (guaranteed in-bounds, reusing cur_chunk_off).
          pipeline_v.producer_acquire(smem_pipe_write_v);
          issue_full_tile(tVsV, V_thr_base, smem_pipe_write_v.index(), cur_chunk_off);
          pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
          ++smem_pipe_write_v;
        }

        scheduler.broadcast_next_work(work_tile_info);
        return;
      }
    }

    // General fallback path for arbitrary page sizes (e.g., page_size = 1, 8, 15),
    // FP8 KV caches, and MULTIITEMSCORING.
    Tensor gK =
        make_tensor(make_gmem_ptr(static_cast<DTypeKV*>(nullptr)), make_shape(CTA_KV, HEAD_DIM_QK),
                    make_stride(HEAD_DIM_QK, _1{}));  // Column-major: (KV, D)
    Tensor gK_tiled =
        local_tile(gK, select<1, 2>(TileShape_QKD{}), make_coord(_, _0{}));  // (KV, D_K, kv)
    Tensor gV =
        make_tensor(make_gmem_ptr(static_cast<DTypeKV*>(nullptr)), make_shape(CTA_KV, HEAD_DIM_VO),
                    make_stride(HEAD_DIM_VO, _1{}));  // Column-major: (KV, D)
    Tensor gV_tiled =
        local_tile(gV, select<2, 1>(TileShape_PDV{}), make_coord(_, _0{}));  // (KV, D_V, kv)
    Tensor cK = cute::make_identity_tensor(gK_tiled.shape());
    Tensor cV = cute::make_identity_tensor(gV_tiled.shape());
    Tensor tKcK = gmem_thr_copy_k.partition_D(cK);  // (CPY, CPY_KV, CPY_D, kv)
    Tensor tVcV = gmem_thr_copy_v.partition_D(cV);  // (CPY, CPY_KV, CPY_D, kv)
    static_assert(decltype(size<1>(tKcK))::value == NUM_KV_PER_ITER);
    static_assert(decltype(size<1>(tVcV))::value == NUM_KV_PER_ITER);

    auto kv_tile_idx_decrement = [&](int kv_tile_idx) {
      int result = kv_tile_idx - 1;
      if constexpr (MULTIITEMSCORING) {
        if ((kv_tile_idx == num_kv_tiles_outside_items_window) &
            (kv_tile_idx >= num_kv_tiles_prefix) & (num_kv_tiles_prefix > 0)) {
          result = num_kv_tiles_prefix - 1;
        }
      }
      return result;
    };
    int64_t cur_kv_off = 0;   // Current tile: page_idx * page_stride + entry_idx * stride_n
    int64_t next_kv_off = 0;  // Next tile offset

    // Prefetch: compute page_idx * page_stride + entry_idx * stride_n
    // NOTE: Assumes K and V have same strides (asserted on host side)
    auto prefetch_kv_offset = [&](int kv_tile_idx, bool use_predicate) -> int64_t {
      int kv_base_idx = kv_tile_idx * CTA_KV;

      int kv_idx_read = kv_base_idx + group_id + thread_in_group * KV_STRIDE;
      bool valid_read =
          thread_in_group < NUM_ITERS_PER_GROUP && (!use_predicate || kv_idx_read < kv_len);

      if (valid_read) {
        // Use divmod to find page and offset within page
        uint32_t page_iter, entry_idx;
        mainloop_params.page_size.divmod(kv_idx_read, page_iter, entry_idx);
        IdType page_idx = __ldg(kv_indices_ptr + page_iter);
        // Pre-compute: page_idx * page_stride + entry_idx * stride_n
        return page_idx * k_page_stride + entry_idx * k_stride_n;
      }
      return 0;
    };

    // Unified helper lambda to load K or V with pre-computed offsets
    auto load_kv_with_gather = [&](auto&& tXsX, auto&& tXcX, DTypeKV* base_ptr, int kv_tile_idx,
                                   int stage_idx, bool use_predicate, int64_t kv_off) {
      using Vec = AlignmentTypeKV;
      constexpr int VecSize = sizeof(Vec) / sizeof(DTypeKV);

      int kv_base_idx = kv_tile_idx * CTA_KV;

      auto dst = recast<Vec>(flatten(tXsX(_, _, _, stage_idx)));
      auto c = flatten(tXcX(_, _, _, kv_tile_idx));

      constexpr unsigned FULL_MASK = 0xffffffff;

      // Load using FA3-style shuffle with pre-computed offsets
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(dst); ++i) {
        auto coord = c(VecSize * i);
        int kv_offset = get<0>(coord);
        int d_idx = get<1>(coord);
        int kv_idx = kv_base_idx + kv_offset;
        bool guard = !use_predicate || kv_idx < kv_len;

        // Shuffle the pre-computed offset (page_idx * page_stride + entry_idx * stride_n)
        int src_thread = group_id * THREADS_PER_GROUP + kv_offset / KV_STRIDE;
        int64_t base_offset = __shfl_sync(FULL_MASK, kv_off, src_thread);

        // Final address: base_ptr + base_offset + d_idx
        // where base_offset = page_idx * page_stride + entry_idx * stride_n
        Vec const* src_ptr = reinterpret_cast<Vec const*>(base_ptr + base_offset + d_idx);
        cutlass::arch::cp_async_zfill<sizeof(Vec), cutlass::arch::CacheOperation::Global>(
            &dst(i), src_ptr, guard);
      }
    };

    // load last k-tile
    {
      cur_kv_off = prefetch_kv_offset(kv_tile_idx, true);
      pipeline_k.producer_acquire(smem_pipe_write_k);
      load_kv_with_gather(tKsK, tKcK, K_ptr_base, kv_tile_idx, smem_pipe_write_k.index(), true,
                          cur_kv_off);
      pipeline_k.producer_commit(smem_pipe_write_k, cutlass::arch::cpasync_barrier_arrive);
      ++smem_pipe_write_k;
    }

    // All producer threads sync on kQueryEmpty barrier before loading Q
    cutlass::arch::NamedBarrier::sync(NUM_MMA_THREADS + Ktraits::NUM_PRODUCER_THREADS,
                                      static_cast<int>(NamedBarriers::kQueryEmpty));

    QLoader::load(mainloop_params, shared_storage, block_coord);

    shared_storage.barrier_O.wait((work_idx + 1) % 2);

    if (kv_tile_idx == begin_kv_tile_idx) {
      pipeline_v.producer_acquire(smem_pipe_write_v);
      load_kv_with_gather(tVsV, tVcV, V_ptr_base, kv_tile_idx, smem_pipe_write_v.index(), true,
                          cur_kv_off);
      pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
      ++smem_pipe_write_v;
    } else {
      // load second last k-tile and last v-tile
      int kv_tile_k = kv_tile_idx_decrement(kv_tile_idx);
      next_kv_off = prefetch_kv_offset(kv_tile_k, false);
      pipeline_k.producer_acquire(smem_pipe_write_k);
      load_kv_with_gather(tKsK, tKcK, K_ptr_base, kv_tile_k, smem_pipe_write_k.index(), false,
                          next_kv_off);
      pipeline_k.producer_commit(smem_pipe_write_k, cutlass::arch::cpasync_barrier_arrive);
      ++smem_pipe_write_k;

      // Load V for kv_tile_idx using cur_kv_off
      pipeline_v.producer_acquire(smem_pipe_write_v);
      load_kv_with_gather(tVsV, tVcV, V_ptr_base, kv_tile_idx, smem_pipe_write_v.index(), true,
                          cur_kv_off);
      pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
      kv_tile_idx = kv_tile_idx_decrement(kv_tile_idx);
      ++smem_pipe_write_v;
      cur_kv_off = next_kv_off;

      // load remaining k/v tiles
      CUTLASS_PRAGMA_NO_UNROLL
      for (; kv_tile_idx > begin_kv_tile_idx; kv_tile_idx = kv_tile_idx_decrement(kv_tile_idx)) {
        int kv_tile_k = kv_tile_idx_decrement(kv_tile_idx);
        next_kv_off = prefetch_kv_offset(kv_tile_k, false);
        pipeline_k.producer_acquire(smem_pipe_write_k);
        load_kv_with_gather(tKsK, tKcK, K_ptr_base, kv_tile_k, smem_pipe_write_k.index(), false,
                            next_kv_off);
        pipeline_k.producer_commit(smem_pipe_write_k, cutlass::arch::cpasync_barrier_arrive);
        ++smem_pipe_write_k;

        pipeline_v.producer_acquire(smem_pipe_write_v);
        load_kv_with_gather(tVsV, tVcV, V_ptr_base, kv_tile_idx, smem_pipe_write_v.index(), false,
                            cur_kv_off);
        pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
        ++smem_pipe_write_v;
        cur_kv_off = next_kv_off;
      }
      scheduler.prefetch_next_work(scheduler_params, work_tile_info);

      // Load the lowest-index V tile (may be non-zero under sliding window).
      {
        const int min_v_tile_idx = kv_tile_idx;
        pipeline_v.producer_acquire(smem_pipe_write_v);
        load_kv_with_gather(tVsV, tVcV, V_ptr_base, min_v_tile_idx, smem_pipe_write_v.index(),
                            false, cur_kv_off);
        pipeline_v.producer_commit(smem_pipe_write_v, cutlass::arch::cpasync_barrier_arrive);
        ++smem_pipe_write_v;
      }
    }

    scheduler.broadcast_next_work(work_tile_info);
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline_k, MainloopPipeline pipeline_v,
                                PipelineState& smem_pipe_write_k,
                                PipelineState& smem_pipe_write_v) {
    pipeline_k.producer_tail(smem_pipe_write_k);
    pipeline_v.producer_tail(smem_pipe_write_v);
  }
};

}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_HOPPER_SPARSE_MAINLOOP_CUH_
