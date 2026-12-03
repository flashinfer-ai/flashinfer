# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GIN-only adaptation of the provider's ordered BF16 node-partial reduction.

The native internode reducer assumes every slot is valid. FI accepts -1 routes
and reuses staging/landing buffers, so dropped slots must be skipped before
reading either plane or updating the set of already-reduced remote nodes.
Keep the existing vectorized reduction and accumulation order for valid slots.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32

from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.helpers.dsl_helpers import (
    mark_alignment,
)
from flashinfer.moe_ep.kernels.cutedsl_megamoe.sources.helpers.topk_reduce import (
    TopkReduce,
)


class GinTopkReduce(TopkReduce):
    """Preserve masked-route semantics without changing the default reducer."""

    @cute.kernel
    def _reduce_bf16_internode(
        self,
        combine_output: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        remote_partials: cute.Tensor,
        message_index: cute.Tensor,
        topk_indices: cute.Tensor,
        local_rank: Int32,
    ):
        threads = self._threads
        hidden_per_thread = self.hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        experts_per_rank, ranks_per_node, remote_slots = self.internode
        needs_guard = self.require_predicate
        out_dtype = reduced_output.element_type

        worker_idx = (
            cute.arch.block_idx()[0] * Int32(threads) + cute.arch.thread_idx()[0]
        )
        token_idx = worker_idx // hidden_tiles
        hidden_tile_idx = worker_idx % hidden_tiles
        my_node = local_rank // Int32(ranks_per_node)

        if (not needs_guard) or token_idx < reduced_output.shape[0]:
            terms = cute.zipped_divide(
                combine_output[token_idx, None, None], (num_topk, hidden_per_thread)
            )[(None, None), (0, hidden_tile_idx)]
            dst = cute.zipped_divide(
                reduced_output[token_idx, None], (hidden_per_thread,)
            )[(None,), (hidden_tile_idx,)]
            load_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            acc = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)
            for i in cutlass.range_constexpr(hidden_per_thread):
                acc[i] = Float32(0.0)
            seen_nodes = Int32(0)
            for k in cutlass.range_constexpr(0, num_topk, 1):
                expert = Int32(topk_indices[token_idx, Int32(k)])
                if expert >= Int32(0) and expert < Int32(self.num_experts):
                    node = (expert // Int32(experts_per_rank)) // Int32(ranks_per_node)
                    term = cute.make_rmem_tensor((hidden_per_thread,), cutlass.BFloat16)
                    score = Float32(1.0)
                    contributes = cutlass.Boolean(True)
                    if node == my_node:
                        cute.copy(
                            load_atom,
                            mark_alignment(
                                terms[k, None],
                                hidden_per_thread * cutlass.BFloat16.width // 8,
                            ),
                            term,
                        )
                        if cutlass.const_expr(topk_score is not None):
                            score = Float32(topk_score[token_idx, Int32(k)])
                    else:
                        slot = node
                        if node > my_node:
                            slot = node - Int32(1)
                        node_bit = Int32(1) << slot
                        if (seen_nodes & node_bit) != Int32(0):
                            contributes = cutlass.Boolean(False)
                        seen_nodes = seen_nodes | node_bit
                        message = message_index[slot, token_idx]
                        partial_row = cute.zipped_divide(
                            remote_partials[slot, message, None], (hidden_per_thread,)
                        )[(None,), (hidden_tile_idx,)]
                        cute.copy(
                            load_atom,
                            mark_alignment(
                                partial_row,
                                hidden_per_thread * cutlass.BFloat16.width // 8,
                            ),
                            term,
                        )
                    if contributes:
                        score_pair = (score, score)
                        for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                            value_pair = (Float32(term[i]), Float32(term[i + 1]))
                            acc[i], acc[i + 1] = cute.arch.fma_packed_f32x2(
                                value_pair, score_pair, (acc[i], acc[i + 1])
                            )

            out = cute.make_rmem_tensor((hidden_per_thread,), out_dtype)
            out.store(acc.load().to(out_dtype))
            cute.copy(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), out_dtype, num_bits_per_copy=128
                ),
                out,
                mark_alignment(dst, hidden_per_thread * out_dtype.width // 8),
            )
