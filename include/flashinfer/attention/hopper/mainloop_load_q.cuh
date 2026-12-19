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
#ifndef FLASHINFER_ATTENTION_HOPPER_MAINLOOP_LOAD_Q_CUH_
#define FLASHINFER_ATTENTION_HOPPER_MAINLOOP_LOAD_Q_CUH_

#include <type_traits>

#include "cutlass/arch/barrier.h"
#include "cutlass/arch/memory_sm80.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "utils.cuh"

namespace flashinfer {

// Ragged and paged producers share Q's layout, but have different numbers of active warps.
template <typename Ktraits, bool PACK_GQA>
struct QueryLoader {
  using DTypeQ = typename Ktraits::DTypeQ;
  using SmemLayoutQ = typename Ktraits::SmemLayoutQ;
  using TileShapeQ = Shape<Int<Ktraits::CTA_Q>, Int<Ktraits::HEAD_DIM_QK>>;
  using StrideT = Stride<int64_t, _1, int64_t>;
  using TMA_Q =
      decltype(make_tma_copy(SM90_TMA_LOAD{},
                             make_tensor(make_gmem_ptr(static_cast<DTypeQ const*>(nullptr)),
                                         repeat_like(StrideT{}, int32_t(0)), StrideT{}),
                             SmemLayoutQ{}, TileShapeQ{}, _1{}));
  using Descriptor = std::conditional_t<PACK_GQA, int, TMA_Q>;

  template <typename Arguments>
  static Descriptor make_descriptor(Arguments const& args) {
    if constexpr (!PACK_GQA) {
      Tensor mQ = make_tensor(make_gmem_ptr(args.Q_ptr), args.layout_Q);
      return make_tma_copy(SM90_TMA_LOAD{}, mQ, SmemLayoutQ{}, TileShapeQ{}, _1{});
    } else {
      return 0;
    }
  }

  template <typename Params, typename SharedStorage, typename BlockCoord>
  static CUTLASS_DEVICE void load(Params const& params, SharedStorage& shared_storage,
                                  BlockCoord const& block_coord) {
    auto [q_tile_idx, qo_head_idx, kv_head_idx, qo_indptr, kv_indptr, qo_len, kv_len, batch_idx] =
        block_coord;
    Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutQ{});
    if constexpr (PACK_GQA) {
      constexpr int AlignmentQ = 128 / cutlass::sizeof_bits_v<DTypeQ>;
      using VecQ = cute::uint_byte_t<sizeof(DTypeQ) * AlignmentQ>;
      using CopyAtomQ = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<VecQ>, DTypeQ>;
      using GmemTiledCopyQ_Simt =
          decltype(cutlass::gemm::collective::detail::make_simt_gmem_tiled_copy<
                   CopyAtomQ, Ktraits::NUM_PRODUCER_THREADS, AlignmentQ,
                   cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>,
                   Int<Ktraits::CTA_Q>, Int<Ktraits::HEAD_DIM_QK>>());

      // Partition the swizzled destination exactly as for the paged K/V copies. Only the
      // logical coordinates are linear. WGMMA reads this same SmemLayoutQ.
      auto thr_copy = GmemTiledCopyQ_Simt{}.get_slice(threadIdx.x);
      Tensor tQsQ = thr_copy.partition_D(sQ);
      Tensor tQcQ = thr_copy.partition_D(make_identity_tensor(TileShapeQ{}));
      auto dst = recast<VecQ>(flatten(tQsQ));
      auto coords = flatten(tQcQ);
      const auto stride_n = stride<0>(params.layout_Q);
      const auto stride_h = stride<2>(params.layout_Q);
      const DTypeQ* base = params.Q_ptr + qo_indptr * stride_n + qo_head_idx * stride_h;
      const int q_base_m = q_tile_idx * Ktraits::CTA_Q;
#pragma unroll 4
      for (int i = 0; i < size(dst); ++i) {
        auto coord = coords(i * AlignmentQ);
        const int m = q_base_m + get<0>(coord);
        const bool valid = m < qo_len * params.group_size;
        int q_pos, g;
        params.group_size_fastdiv(q_pos, g, m);
        const auto offset = q_pos * stride_n + g * stride_h + get<1>(coord);
        auto src = reinterpret_cast<VecQ const*>(base + (valid ? offset : 0));
        cutlass::arch::cp_async_zfill<sizeof(VecQ), cutlass::arch::CacheOperation::Global>(
            &dst(i), src, valid);
      }
      // As in PipelineAsync::producer_commit, cpasync_barrier_arrive adds a pending
      // arrival for the copies. Each producer must also release its initial arrival.
      cutlass::arch::cpasync_barrier_arrive(
          reinterpret_cast<uint64_t const*>(&shared_storage.barrier_Q));
      shared_storage.barrier_Q.arrive();
    } else if (cutlass::canonical_warp_idx_sync() == 0 && cute::elect_one_sync()) {
      Tensor mQ = params.tma_load_Q.get_tma_tensor(params.layout_Q.shape());
      Tensor gQ =
          get_local_tile_tensor(mQ, TileShapeQ{}, qo_head_idx, qo_indptr, qo_len)(_, _, q_tile_idx);
      Tensor sQ_x = make_tensor(sQ.data(), make_layout(sQ.layout(), Layout<_1>{}));
      Tensor gQ_x = make_tensor(gQ.data(), make_layout(gQ.layout(), Layout<_1>{}));
      auto [tQgQ, tQsQ] = tma_partition(params.tma_load_Q, _0{}, Layout<_1>{},
                                        group_modes<0, 2>(sQ_x), group_modes<0, 2>(gQ_x));
      shared_storage.barrier_Q.arrive_and_expect_tx(size(SmemLayoutQ{}) * sizeof(DTypeQ));
      copy(params.tma_load_Q.with(
               reinterpret_cast<cutlass::arch::ClusterTransactionBarrier::ValueType&>(
                   shared_storage.barrier_Q),
               /*mcast_mask=*/0),
           tQgQ, tQsQ);
    }
  }
};

}  // namespace flashinfer

#endif  // FLASHINFER_ATTENTION_HOPPER_MAINLOOP_LOAD_Q_CUH_
