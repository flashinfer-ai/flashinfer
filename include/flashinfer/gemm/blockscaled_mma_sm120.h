/***************************************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

// FlashInfer modifications are covered by the following Apache-2.0 notice.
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

#pragma once

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"

namespace flashinfer::gemm::detail {

// The block-scaled MXFP8 and NVFP4 collectives share the same register
// pipeline. Every consumer must fence its shared loads before the mainloop
// barrier lets a representative thread release the stage to the TMA producer.
template <class Mainloop, class FrgTensorC, class BlockCoord>
CUTLASS_DEVICE void blockscaled_mma_sm120(Mainloop& mainloop,
                                          typename Mainloop::MainloopPipeline pipeline,
                                          typename Mainloop::PipelineState smem_pipe_read,
                                          FrgTensorC& accum, int k_tile_count, int thread_idx,
                                          typename Mainloop::TensorStorage& shared_tensors,
                                          BlockCoord const& blk_coord) {
  using TiledMma = typename Mainloop::TiledMma;
  using TileShape = typename Mainloop::TileShape;
  using TileShapeSFB = typename Mainloop::TileShapeSFB;
  using DispatchPolicy = typename Mainloop::DispatchPolicy;
  using SmemLayoutA = typename Mainloop::SmemLayoutA;
  using SmemLayoutB = typename Mainloop::SmemLayoutB;
  using SmemLayoutSFA = typename Mainloop::SmemLayoutSFA;
  using SmemLayoutSFB = typename Mainloop::SmemLayoutSFB;
  using SmemCopyAtomA = typename Mainloop::SmemCopyAtomA;
  using SmemCopyAtomB = typename Mainloop::SmemCopyAtomB;
  using SmemCopyAtomSFA = typename Mainloop::SmemCopyAtomSFA;
  using SmemCopyAtomSFB = typename Mainloop::SmemCopyAtomSFB;
  using namespace cute;

  static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");

  clear(accum);

  Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.begin()), SmemLayoutA{});
  Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.begin()), SmemLayoutB{});
  Tensor sSFA = [&]() {
    if constexpr (size<0>(TileShape{}) >= 128) {
      return make_tensor(make_smem_ptr(shared_tensors.smem_SFA.begin()), SmemLayoutSFA{});
    } else {
      Tensor temp = make_tensor(make_smem_ptr(shared_tensors.smem_SFA.begin()), SmemLayoutSFA{});
      auto m = get<0>(blk_coord);
      return temp(
          make_coord(_, m % (size<0>(typename Mainloop::TileShapeSFA{}) / size<0>(TileShape{}))), _,
          _);
    }
  }();
  Tensor sSFB = [&]() {
    if constexpr (size<1>(TileShape{}) >= 128) {
      return make_tensor(make_smem_ptr(shared_tensors.smem_SFB.begin()), SmemLayoutSFB{});
    } else {
      Tensor temp = make_tensor(make_smem_ptr(shared_tensors.smem_SFB.begin()), SmemLayoutSFB{});
      auto n = get<1>(blk_coord);
      return temp(make_coord(_, n % (size<1>(TileShapeSFB{}) / size<1>(TileShape{}))), _, _);
    }
  }();

  TiledMma tiled_mma;
  auto thread_mma = tiled_mma.get_thread_slice(thread_idx);

  Tensor tCrA = thread_mma.partition_fragment_A(sA(_, _, Int<0>{}));
  Tensor tCrB = thread_mma.partition_fragment_B(sB(_, _, Int<0>{}));

  Tensor tCrSFA = mainloop.partition_fragment_SFA(sSFA(_, _, Int<0>{}), thread_mma);
  Tensor tCrSFB = mainloop.partition_fragment_SFB(sSFB(_, _, Int<0>{}), thread_mma);

  auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
  auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(thread_idx);
  Tensor tCsA = smem_thr_copy_A.partition_S(as_position_independent_swizzle_tensor(sA));
  Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);

  auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
  auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(thread_idx);
  Tensor tCsB = smem_thr_copy_B.partition_S(as_position_independent_swizzle_tensor(sB));
  Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);

  auto tile_shape_mnk = tile_shape(tiled_mma);
  auto smem_tiled_copy_SFA =
      make_tiled_copy_impl(SmemCopyAtomSFA{}, mainloop.get_layoutSFA_TV(tiled_mma),
                           make_shape(size<0>(tile_shape_mnk), size<2>(tile_shape_mnk)));
  auto smem_thr_copy_SFA = smem_tiled_copy_SFA.get_thread_slice(thread_idx);
  Tensor tCsSFA = smem_thr_copy_SFA.partition_S(as_position_independent_swizzle_tensor(sSFA));
  Tensor tCrSFA_copy_view = smem_thr_copy_SFA.retile_D(tCrSFA);

  auto smem_tiled_copy_SFB =
      make_tiled_copy_impl(SmemCopyAtomSFB{}, mainloop.get_layoutSFB_TV(tiled_mma),
                           make_shape(size<1>(tile_shape_mnk), size<2>(tile_shape_mnk)));
  auto smem_thr_copy_SFB = smem_tiled_copy_SFB.get_thread_slice(thread_idx);
  Tensor tCsSFB = smem_thr_copy_SFB.partition_S(as_position_independent_swizzle_tensor(sSFB));
  Tensor tCrSFB_copy_view = smem_thr_copy_SFB.retile_D(tCrSFB);

  CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
  CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));
  CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
  CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));
  CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCsB));
  CUTE_STATIC_ASSERT_V(size<3>(tCsA) == size<3>(tCsB));
  CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));
  CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));

  CUTE_STATIC_ASSERT_V(size<1>(tCsSFA) == size<1>(tCrSFA_copy_view));
  CUTE_STATIC_ASSERT_V(size<2>(tCsSFA) == size<2>(tCrSFA_copy_view));
  CUTE_STATIC_ASSERT_V(size<1>(tCrSFA) == size<1>(accum));
  CUTE_STATIC_ASSERT_V(size<1>(tCrSFB) == size<2>(accum));
  CUTE_STATIC_ASSERT_V(size<2>(tCsSFA) == size<2>(tCsSFB));
  CUTE_STATIC_ASSERT_V(size<3>(tCsSFA) == size<3>(tCsSFB));
  CUTE_STATIC_ASSERT_V(size<2>(sA) == size<2>(sSFA));
  CUTE_STATIC_ASSERT_V(size<2>(sB) == size<2>(sSFA));

  //
  // PIPELINED MAIN LOOP
  //

  auto K_BLOCK_MAX = size<2>(tCrA);

  int read_stage = smem_pipe_read.index();
  auto tCsA_stage = tCsA(_, _, _, read_stage);
  auto tCsB_stage = tCsB(_, _, _, read_stage);
  auto tCsSFA_stage = tCsSFA(_, _, _, read_stage);
  auto tCsSFB_stage = tCsSFB(_, _, _, read_stage);

  auto copy_kblock = [&](auto k_block) {
    copy(smem_tiled_copy_A, tCsA_stage(_, _, k_block), tCrA_copy_view(_, _, k_block));
    copy(smem_tiled_copy_B, tCsB_stage(_, _, k_block), tCrB_copy_view(_, _, k_block));

    using MMAOp = typename TiledMma::MMA_Op;
    fp4_shift_A(MMAOp{}, tCrA_copy_view(_, _, k_block));
    fp4_shift_B(MMAOp{}, tCrB_copy_view(_, _, k_block));

    copy(tCsSFA_stage(_, _, k_block), tCrSFA_copy_view(_, _, k_block));
    copy(tCsSFB_stage(_, _, k_block), tCrSFB_copy_view(_, _, k_block));
  };

  auto gemm_kblock = [&](auto k_block) {
    cute::gemm(tiled_mma, make_zip_tensor(tCrA(_, _, k_block), tCrSFA(_, _, k_block)),
               make_zip_tensor(tCrB(_, _, k_block), tCrSFB(_, _, k_block)), accum);
  };

  pipeline.consumer_wait(smem_pipe_read);

  copy_kblock(_0{});
  CUTLASS_PRAGMA_NO_UNROLL
  for (; k_tile_count > 1; --k_tile_count) {
    for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
      auto k_block_next = ((k_block + 1) == K_BLOCK_MAX) ? 0 : (k_block + 1);

      if (k_block == K_BLOCK_MAX - 1) {
        cutlass::arch::fence_view_async_shared();
        cutlass::arch::NamedBarrier::sync(
            thr_size(tiled_mma), cutlass::arch::ReservedNamedBarriers::Sm120MainloopBarrier);
        pipeline.consumer_release(smem_pipe_read);
        ++smem_pipe_read;
        read_stage = smem_pipe_read.index();
        tCsA_stage = tCsA(_, _, _, read_stage);
        tCsB_stage = tCsB(_, _, _, read_stage);
        tCsSFA_stage = tCsSFA(_, _, _, read_stage);
        tCsSFB_stage = tCsSFB(_, _, _, read_stage);
        pipeline.consumer_wait(smem_pipe_read);
      }

      copy_kblock(k_block_next);
      gemm_kblock(k_block);
    });
  }  // k_tile_count

  for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) {
    auto k_block_next = ((k_block + 1) == K_BLOCK_MAX) ? 0 : (k_block + 1);

    if (k_block == K_BLOCK_MAX - 1) {
      cutlass::arch::fence_view_async_shared();
      cutlass::arch::NamedBarrier::sync(thr_size(tiled_mma),
                                        cutlass::arch::ReservedNamedBarriers::Sm120MainloopBarrier);
      pipeline.consumer_release(smem_pipe_read);
      ++smem_pipe_read;
    }

    if (k_block_next > 0) {
      copy_kblock(k_block_next);
    }
    gemm_kblock(k_block);
  });
}

}  // namespace flashinfer::gemm::detail
