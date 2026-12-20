/*
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri
 * Dao. Licensed under the BSD 3-Clause.
 *
 * Modified by the FlashInfer team.
 */
#ifndef FLASHINFER_ATTENTION_HOPPER_MAINLOOP_MMA_CUH_
#define FLASHINFER_ATTENTION_HOPPER_MAINLOOP_MMA_CUH_

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <type_traits>
#include <utility>

#include "variants.cuh"

namespace flashinfer {

// Support older custom variants without LogitsMask.
template <typename Variant, typename Params, typename = void>
struct HasLogitsMask : std::false_type {};

template <typename Variant, typename Params>
struct HasLogitsMask<Variant, Params,
                     std::void_t<decltype(std::declval<Variant&>().LogitsMask(
                         std::declval<Params const&>(), 0u, 0u, 0u, 0u, 0u))>> : std::true_type {};

template <typename Ktraits, bool LEFT_SLIDING_WINDOW, bool CAUSAL, bool MULTIITEMSCORING,
          bool PACK_GQA, typename WarpScheduler, typename AttentionVariant, typename Params,
          typename MainloopPipeline, typename PipelineState, typename SharedStorage,
          typename FrgTensorO, typename AttentionUpdater>
CUTLASS_DEVICE void mma_f16(const Params& mainloop_params, AttentionVariant& variant,
                            MainloopPipeline pipeline_k, MainloopPipeline pipeline_v,
                            PipelineState& smem_pipe_read_k, PipelineState& smem_pipe_read_v,
                            FrgTensorO& tOrO, AttentionUpdater& attention_updater, int kv_tile_end,
                            int swa_begin_kv_tile_idx, int swa_end_kv_tile_idx, int thread_idx,
                            int work_idx, int q_tile_idx, SharedStorage& shared_storage,
                            const int32_t qo_len, const int32_t kv_len, const int32_t qo_head_idx,
                            const int32_t kv_head_idx, int batch_idx, const uint32_t prefix_len,
                            uint16_t* token_pos_in_items,
                            const int num_kv_tiles_outside_items_window = 0,
                            const int num_kv_tiles_prefix = 0, const int kv_tile_start = 0) {
  using DTypeQ = typename Ktraits::DTypeQ;
  using DTypeKV = typename Ktraits::DTypeKV;
  using IdType = typename Ktraits::IdType;
  using TileShape_QKD = typename Ktraits::TileShape_QKD;
  static constexpr int NUM_MMA_THREADS = Ktraits::NUM_MMA_THREADS;
  using SmemLayoutQ = typename Ktraits::SmemLayoutQ;
  using SmemLayoutK = typename Ktraits::SmemLayoutK;
  using SmemLayoutV = typename Ktraits::SmemLayoutV;
  using SmemLayoutVt = typename Ktraits::SmemLayoutVt;
  static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");

  static constexpr int CTA_Q = get<0>(TileShape_QKD{});
  static constexpr int CTA_KV = get<1>(TileShape_QKD{});

  Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutQ{});
  Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutK{});
  Tensor sVt = make_tensor(make_smem_ptr(shared_storage.smem_v.data()), SmemLayoutVt{});

  typename Ktraits::TiledMmaQK tiled_mma_qk;
  typename Ktraits::TiledMmaPV tiled_mma_pv;
  auto threadMmaQK = tiled_mma_qk.get_thread_slice(thread_idx);
  auto threadMmaPV = tiled_mma_pv.get_thread_slice(thread_idx);

  Tensor tSrQ = threadMmaQK.partition_fragment_A(sQ);
  Tensor tSrK = threadMmaQK.partition_fragment_B(sK);
  Tensor tOrV = threadMmaPV.partition_fragment_B(sVt);

  auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
    auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
    pipeline.consumer_wait(smem_pipe_read, barrier_token);
  };

  tiled_mma_pv.accumulate_ = GMMA::ScaleOut::Zero;
  int kv_tile_idx = kv_tile_end - 1;
  const int begin_kv_tile_idx =
      LEFT_SLIDING_WINDOW ? max(swa_begin_kv_tile_idx, kv_tile_start) : kv_tile_start;
  const int unmasked_floor =
      LEFT_SLIDING_WINDOW ? max(swa_end_kv_tile_idx + 1, kv_tile_start) : kv_tile_start;

  cutlass::ConsumerToken barrier_token =
      static_cast<cutlass::BarrierStatus>(shared_storage.barrier_Q.try_wait(work_idx % 2));
  if (barrier_token == cutlass::BarrierStatus::WaitAgain) {
    shared_storage.barrier_Q.wait(work_idx % 2);
  }

  Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_QKD{}));
  consumer_wait(pipeline_k, smem_pipe_read_k);

  WarpScheduler::barrier_sync();
  gemm</*init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read_k.index()),
                                      tSrS);
  WarpScheduler::barrier_arrive();

  if constexpr (!PACK_GQA) {
    if (work_idx != 0) {
      int lane_predicate = cute::elect_one_sync();
      if (cutlass::canonical_warp_idx_sync() == Ktraits::NUM_WARPS - 1 && lane_predicate) {
#pragma unroll
        for (uint32_t cta_id = 0; cta_id < 1; ++cta_id) {
          shared_storage.barrier_O.arrive(cta_id, lane_predicate);
        }
      }
    }
  }
  warpgroup_wait<0>();
  pipeline_k.consumer_release(smem_pipe_read_k);
  ++smem_pipe_read_k;

  // Decode each thread's two Q rows once from the ((2, 2, V), 1, MMA_N) layout.
  Tensor cS = cute::make_identity_tensor(select<0, 1>(TileShape_QKD{}));
  Tensor tScS = threadMmaQK.partition_C(cS);
  static_assert(decltype(size<0, 0>(tScS))::value == 2);
  static_assert(decltype(size<0, 1>(tScS))::value == 2);
  static_assert(decltype(size<1>(tScS))::value == 1);
  Tensor tScS_row = tScS(make_coord(_0{}, _, _0{}), _, _0{});
  int row_qo_idx[2], row_qo_head[2], row_col_r[2], row_col_l[2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int m = q_tile_idx * CTA_Q + get<0>(tScS_row(mi));
    int g = 0;
    if constexpr (PACK_GQA) {
      mainloop_params.group_size_fastdiv(row_qo_idx[mi], g, m);
    } else {
      row_qo_idx[mi] = m;
    }
    row_qo_head[mi] = qo_head_idx + g;
    row_col_r[mi] = row_qo_idx[mi] + kv_len - qo_len + 1;
    row_col_l[mi] = row_qo_idx[mi] + kv_len - qo_len - mainloop_params.window_left;
  }
  auto transform = [&](decltype(tSrS)& scores, int i, int mi, int kv_idx) {
    if constexpr (!SupportsPackGQA<AttentionVariant>::value) {
      // Guard padded coordinates before user transforms/masks.
      if (row_qo_idx[mi] >= qo_len || kv_idx >= kv_len) {
        scores(i) = AttentionUpdater::fill_value;
        return;
      }
    }
    scores(i) = variant.LogitsTransform(mainloop_params, scores(i), batch_idx, row_qo_idx[mi],
                                        kv_idx, row_qo_head[mi], kv_head_idx);
    if constexpr (HasLogitsMask<AttentionVariant, Params>::value) {
      if (!variant.LogitsMask(mainloop_params, batch_idx, row_qo_idx[mi], kv_idx, row_qo_head[mi],
                              kv_head_idx)) {
        scores(i) = AttentionUpdater::fill_value;
      }
    }
  };
  auto mask_multi_item_scoring = [&](decltype(tSrS)& tSrS, int i, int mi, int kv_idx) {
    const uint32_t idx_in_original_seq = row_col_r[mi] - 1;
    const bool out_of_boundary = kv_idx >= std::min(kv_len, row_col_r[mi]);
    const bool is_prefix = idx_in_original_seq < prefix_len;
    uint16_t token_pos_in_items_regs = 0;
    // Only access idx_in_original_seq >= prefix_len && idx_in_original_seq < kv_len to avoid
    // out-of-bounds memory access
    if (idx_in_original_seq >= prefix_len & idx_in_original_seq < kv_len) {
      token_pos_in_items_regs = __ldca(token_pos_in_items + idx_in_original_seq - prefix_len);
    }
    if (out_of_boundary || is_prefix) {
      tSrS(i) = out_of_boundary ? (AttentionUpdater::fill_value) : tSrS(i);
    } else {
      tSrS(i) = (kv_idx < prefix_len | (idx_in_original_seq < kv_idx + token_pos_in_items_regs))
                    ? tSrS(i)
                    : (AttentionUpdater::fill_value);
    }
  };
  auto mask_multi_item_scoring_assume_in_bound = [&](decltype(tSrS)& tSrS, int i, int qo_idx,
                                                     int kv_idx) {
    const uint32_t idx_in_original_seq = qo_idx + kv_len - qo_len;
    const bool is_prefix = idx_in_original_seq < prefix_len;
    if (is_prefix) {
      tSrS(i) = AttentionUpdater::fill_value;
    } else {
      uint16_t token_pos_in_items_regs = 0;
      // Only access idx_in_original_seq >= prefix_len && idx_in_original_seq < kv_len to avoid
      // out-of-bounds memory access
      if (idx_in_original_seq >= prefix_len & idx_in_original_seq < kv_len) {
        token_pos_in_items_regs = __ldca(token_pos_in_items + idx_in_original_seq - prefix_len);
      }

      tSrS(i) = (kv_idx < prefix_len | (idx_in_original_seq < kv_idx + token_pos_in_items_regs))
                    ? tSrS(i)
                    : (AttentionUpdater::fill_value);
    }
  };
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
  const int kv_diag_min =
      get_q_pos_min<CTA_Q, PACK_GQA>(q_tile_idx, mainloop_params.group_size) + kv_len - qo_len;
  const bool skip_causal_mask =
      CAUSAL && !MULTIITEMSCORING &&
      (kv_tile_idx * CTA_KV + CTA_KV <= std::min(kv_len, kv_diag_min + 1));
  {
#pragma unroll
    for (int i = 0; i < size(tSrS); ++i) {
      const int mi = (i / 2) % 2;
      int kv_idx = get<1>(tScS(i)) + kv_tile_idx * CTA_KV;
      transform(tSrS, i, mi, kv_idx);
      if constexpr (MULTIITEMSCORING) {
        mask_multi_item_scoring(tSrS, i, mi, kv_idx);
      } else if constexpr (!CAUSAL) {  // Just masking based on col
        if (kv_idx >= kv_len) {
          tSrS(i) = AttentionUpdater::fill_value;
        }
      } else {
        if (!skip_causal_mask && kv_idx >= std::min(kv_len, row_col_r[mi])) {
          tSrS(i) = AttentionUpdater::fill_value;
        }
      }
      if constexpr (LEFT_SLIDING_WINDOW) {
        if (kv_idx < row_col_l[mi]) {
          tSrS(i) = AttentionUpdater::fill_value;
        }
      }
    }
  }

  attention_updater.template update</*init=*/true>(tSrS);
  auto convert_s_to_p_array = [](auto const& acc_s) {
    constexpr int numel = decltype(size(acc_s))::value;
    cutlass::NumericArrayConverter<DTypeKV, float, numel,
                                   cutlass::FloatRoundStyle::round_to_nearest>
        convert_op;
    return convert_op(*reinterpret_cast<const cutlass::Array<float, numel>*>(acc_s.data()));
  };
  auto p_buf = convert_s_to_p_array(tSrS);
  Tensor tOrP = make_tensor(make_rmem_ptr<DTypeKV>(&p_buf),
                            convert_layout_acc_Aregs<typename Ktraits::TiledMmaPV>(tSrS.layout()));

  constexpr int n_masking_steps = MULTIITEMSCORING ? (cute::ceil_div(CTA_Q, CTA_KV) + 1)
                                                   : (CAUSAL ? cute::ceil_div(CTA_Q, CTA_KV) : 0);
  // masking loops
  // For multi item scoring, we use this loop only to mask along the diagonal.
  // Interior KV splits strictly below the causal diagonal skip the masking loop entirely.
  if (!skip_causal_mask) {
#pragma unroll
    for (int masking_step = 0; masking_step < n_masking_steps && kv_tile_idx > begin_kv_tile_idx;
         ++masking_step, kv_tile_idx = kv_tile_idx_decrement(kv_tile_idx)) {
      Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_QKD{}));
      consumer_wait(pipeline_k, smem_pipe_read_k);
      WarpScheduler::barrier_sync();
      gemm</*init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ,
                                          tSrK(_, _, _, smem_pipe_read_k.index()), tSrS);
      if (masking_step > 0) {
        attention_updater.rescale_o(tOrO);
      }
      consumer_wait(pipeline_v, smem_pipe_read_v);
      gemm</*init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP,
                                           tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
      WarpScheduler::barrier_arrive();
      warpgroup_wait<1>();
      pipeline_k.consumer_release(smem_pipe_read_k);  // release K
#pragma unroll
      for (int i = 0; i < size(tSrS); ++i) {
        const int mi = (i / 2) % 2;
        int kv_idx = get<1>(tScS(i)) + kv_tile_idx_decrement(kv_tile_idx) * CTA_KV;
        transform(tSrS, i, mi, kv_idx);
        if constexpr (MULTIITEMSCORING) {
          mask_multi_item_scoring(tSrS, i, mi, kv_idx);
        } else {
          if (kv_idx >= row_col_r[mi]) {
            tSrS(i) = AttentionUpdater::fill_value;
          }
        }
        if constexpr (LEFT_SLIDING_WINDOW) {
          if (kv_idx < row_col_l[mi]) {
            tSrS(i) = AttentionUpdater::fill_value;
          }
        }
      }
      attention_updater.template update</*init=*/false>(tSrS);
      warpgroup_wait<0>();
      warpgroup_fence_operand(tOrP);
      pipeline_v.consumer_release(smem_pipe_read_v);  // release V
      ++smem_pipe_read_k;
      ++smem_pipe_read_v;
      p_buf = convert_s_to_p_array(tSrS);
    }
  }

  auto process_unmasked_scores = [&](auto& scores, int cur_kv_tile_idx, int next_kv_tile_idx) {
#pragma unroll
    for (int i = 0; i < size(scores); ++i) {
      const int mi = (i / 2) % 2;
      int kv_idx = get<1>(tScS(i)) + next_kv_tile_idx * CTA_KV;
      transform(scores, i, mi, kv_idx);
    }
    if constexpr (MULTIITEMSCORING) {
      if (cur_kv_tile_idx >= num_kv_tiles_prefix - 1) {
#pragma unroll
        for (int i = 0; i < size(scores); ++i) {
          const int mi = (i / 2) % 2;
          int kv_idx = get<1>(tScS(i)) + next_kv_tile_idx * CTA_KV;
          mask_multi_item_scoring_assume_in_bound(scores, i, row_qo_idx[mi], kv_idx);
        }
      }
    }
    attention_updater.template update</*init=*/false>(scores);
  };

  if constexpr (CTA_Q == 64) {
    // With one consumer warpgroup, double-buffer P to overlap softmax with PV.
    if (kv_tile_idx > unmasked_floor) {
      int next_kv_tile_idx = kv_tile_idx_decrement(kv_tile_idx);
      consumer_wait(pipeline_k, smem_pipe_read_k);
      gemm</*init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ,
                                          tSrK(_, _, _, smem_pipe_read_k.index()), tSrS);
      if (kv_tile_idx < kv_tile_end - 1) {
        attention_updater.rescale_o(tOrO);
      }
      consumer_wait(pipeline_v, smem_pipe_read_v);
      gemm</*init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP,
                                           tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
      warpgroup_wait<1>();
      warpgroup_fence_operand(tSrS);
      pipeline_k.consumer_release(smem_pipe_read_k);  // release K
      ++smem_pipe_read_k;
      process_unmasked_scores(tSrS, kv_tile_idx, next_kv_tile_idx);
      auto p_next_buf = convert_s_to_p_array(tSrS);
      kv_tile_idx = next_kv_tile_idx;

#pragma unroll 1
      for (; kv_tile_idx > unmasked_floor;) {
        next_kv_tile_idx = kv_tile_idx_decrement(kv_tile_idx);
        consumer_wait(pipeline_k, smem_pipe_read_k);
        gemm</*init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ,
                                            tSrK(_, _, _, smem_pipe_read_k.index()), tSrS);
        warpgroup_wait<1>();
        warpgroup_fence_operand(tOrO);
        warpgroup_fence_operand(tOrP);
        pipeline_v.consumer_release(smem_pipe_read_v);  // release V
        ++smem_pipe_read_v;
        p_buf = p_next_buf;
        attention_updater.rescale_o(tOrO);
        consumer_wait(pipeline_v, smem_pipe_read_v);
        gemm</*init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP,
                                             tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
        warpgroup_wait<1>();
        warpgroup_fence_operand(tSrS);
        pipeline_k.consumer_release(smem_pipe_read_k);  // release K
        ++smem_pipe_read_k;
        process_unmasked_scores(tSrS, kv_tile_idx, next_kv_tile_idx);
        p_next_buf = convert_s_to_p_array(tSrS);
        kv_tile_idx = next_kv_tile_idx;
      }

      warpgroup_wait<0>();
      warpgroup_fence_operand(tOrO);
      warpgroup_fence_operand(tOrP);
      pipeline_v.consumer_release(smem_pipe_read_v);  // release V
      ++smem_pipe_read_v;
      p_buf = p_next_buf;
    }
  } else {
#pragma unroll 1
    for (; kv_tile_idx > unmasked_floor; kv_tile_idx = kv_tile_idx_decrement(kv_tile_idx)) {
      Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_QKD{}));
      consumer_wait(pipeline_k, smem_pipe_read_k);
      WarpScheduler::barrier_sync();
      gemm</*init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ,
                                          tSrK(_, _, _, smem_pipe_read_k.index()), tSrS);
      attention_updater.rescale_o(tOrO);
      consumer_wait(pipeline_v, smem_pipe_read_v);
      gemm</*init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP,
                                           tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
      WarpScheduler::barrier_arrive();
      warpgroup_wait<1>();
      pipeline_k.consumer_release(smem_pipe_read_k);  // release K
      process_unmasked_scores(tSrS, kv_tile_idx, kv_tile_idx_decrement(kv_tile_idx));
      warpgroup_wait<0>();
      warpgroup_fence_operand(tOrP);
      pipeline_v.consumer_release(smem_pipe_read_v);  // release V
      ++smem_pipe_read_k;
      ++smem_pipe_read_v;
      p_buf = convert_s_to_p_array(tSrS);
    }
  }

  if constexpr (LEFT_SLIDING_WINDOW) {
#pragma unroll 1
    for (; kv_tile_idx > begin_kv_tile_idx; --kv_tile_idx) {
      Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_QKD{}));
      consumer_wait(pipeline_k, smem_pipe_read_k);
      WarpScheduler::barrier_sync();
      gemm</*init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ,
                                          tSrK(_, _, _, smem_pipe_read_k.index()), tSrS);
      attention_updater.rescale_o(tOrO);
      consumer_wait(pipeline_v, smem_pipe_read_v);
      gemm</*init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP,
                                           tOrV(_, _, _, smem_pipe_read_v.index()), tOrO);
      WarpScheduler::barrier_arrive();
      warpgroup_wait<1>();
      pipeline_k.consumer_release(smem_pipe_read_k);  // release K
#pragma unroll
      for (int i = 0; i < size(tSrS); ++i) {
        const int mi = (i / 2) % 2;
        int kv_idx = get<1>(tScS(i)) + (kv_tile_idx - 1) * CTA_KV;
        transform(tSrS, i, mi, kv_idx);
        if (kv_idx < row_col_l[mi]) {
          tSrS(i) = AttentionUpdater::fill_value;
        }
      }
      attention_updater.template update</*init=*/false>(tSrS);
      warpgroup_wait<0>();
      warpgroup_fence_operand(tOrP);
      pipeline_v.consumer_release(smem_pipe_read_v);  // release V
      ++smem_pipe_read_k;
      ++smem_pipe_read_v;
      p_buf = convert_s_to_p_array(tSrS);
    }
  }

  // Tell warp 0 that smem_q is ready
  cutlass::arch::NamedBarrier::arrive(NUM_MMA_THREADS + Ktraits::NUM_PRODUCER_THREADS,
                                      /*id=*/static_cast<int>(NamedBarriers::kQueryEmpty));
  attention_updater.rescale_o(tOrO);
  consumer_wait(pipeline_v, smem_pipe_read_v);
  gemm</*init=*/false, /*wg_wait=*/-1>(tiled_mma_pv, tOrP, tOrV(_, _, _, smem_pipe_read_v.index()),
                                       tOrO);
  attention_updater.finalize(tSrS, get_variant_scale_pv(variant));
  warpgroup_wait<0>();
  pipeline_v.consumer_release(smem_pipe_read_v);  // release V, otherwise producers will hang
  ++smem_pipe_read_v;

  attention_updater.rescale_o(tOrO);
  return;
}

}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_HOPPER_MAINLOOP_MMA_CUH_
