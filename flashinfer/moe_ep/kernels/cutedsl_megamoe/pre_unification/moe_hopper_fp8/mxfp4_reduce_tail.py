# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Top-k reduce tail of the fused Hopper MXFP4 MegaMoE as a launch of its own.

An MXFP4 kernel built with ``split_reduce_tail=True`` leaves the standalone
:class:`TopkReduce` out of its launcher; the host launches it through
:class:`Sm90Mxfp4ReduceTail` as a second kernel on the same stream, where it
can take an addend:

    out = bf16(f32(bf16(sum of the live top-k terms in fp32)) + f32(addend))

Both roundings are kept, so the result has the bits of a separate BF16 add.
"""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64

from ..common.host_utils import get_cutedsl_target_arch
from ..moe_nvfp4_swapab.topk_reduce import TopkReduce


class TopkReduceWithAddend(TopkReduce):
    """``TopkReduce`` for a BF16 combine plane plus one BF16 addend row per token."""

    @cute.jit
    def launch_with_addend(
        self,
        combine_output: cute.Tensor,        # (token, topk, hidden) BF16
        reduced_output: cute.Tensor,        # (token, hidden) BF16
        topk_score: Optional[cute.Tensor],  # (token, topk)
        addend: cute.Tensor,                # (token, hidden) BF16
        topk_idx: cute.Tensor,              # (token, topk), -1 masks a route
        stream: cuda.CUstream,
    ):
        # Grid and views as TopkReduce.__call__: one worker per
        # (token, hidden tile), sized from the output rows.
        if cutlass.const_expr(
            self.sum_order == "four_chain" and topk_score is not None
        ):
            raise ValueError(
                "sum_order='four_chain' requires unweighted SM90 static reduction"
            )
        threads = self._threads
        total_workers = reduced_output.shape[0] * self.hidden_tiles
        grid = [(total_workers + threads - 1) // threads, 1, 1]
        block = [threads, 1, 1]

        combine_output = cute.make_tensor(
            combine_output.iterator,
            cute.make_layout((combine_output.shape[0], self.num_topk, self.hidden), stride=combine_output.stride))
        reduced_output = cute.make_tensor(
            reduced_output.iterator,
            cute.make_layout((reduced_output.shape[0], self.hidden), stride=reduced_output.stride))
        addend = cute.make_tensor(
            addend.iterator,
            cute.make_layout((addend.shape[0], self.hidden), stride=addend.stride))
        topk_idx = cute.make_tensor(
            topk_idx.iterator,
            cute.make_layout((topk_idx.shape[0], self.num_topk), stride=topk_idx.stride))
        if cutlass.const_expr(topk_score is not None):
            topk_score = cute.make_tensor(
                topk_score.iterator,
                cute.make_layout((topk_score.shape[0], self.num_topk), stride=topk_score.stride))

        self._reduce_bf16_addend(
            combine_output, topk_score, reduced_output, addend, topk_idx,
        ).launch(
            grid=grid, block=block, stream=stream,
        )

    @cute.kernel
    def _reduce_bf16_addend(
        self,
        combine_output: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        addend: cute.Tensor,
        topk_idx: cute.Tensor,
    ):
        threads = self._threads
        hidden_per_thread = self.hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        needs_guard = self.require_predicate
        prefetch = self.prefetch
        out_dtype = reduced_output.element_type
        four_chain = self.sum_order == "four_chain"

        worker_idx = cute.arch.block_idx()[0] * Int32(threads) + cute.arch.thread_idx()[0]
        token_idx = worker_idx // hidden_tiles
        hidden_tile_idx = worker_idx % hidden_tiles

        if (not needs_guard) or token_idx < reduced_output.shape[0]:
            # (token, topk, hidden) -> (topk, hidden_per_thread)
            terms = cute.zipped_divide(
                combine_output[token_idx, None, None], (num_topk, hidden_per_thread),
            )[(None, None), (0, hidden_tile_idx)]
            # (token, hidden) -> (hidden_per_thread)
            dst = cute.zipped_divide(
                reduced_output[token_idx, None], (hidden_per_thread,),
            )[(None,), (hidden_tile_idx,)]
            src = cute.zipped_divide(
                addend[token_idx, None], (hidden_per_thread,),
            )[(None,), (hidden_tile_idx,)]

            load_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128,
            )
            acc = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)

            score_dtype = (
                topk_score.dtype
                if cutlass.const_expr(topk_score is not None)
                else cutlass.Float32
            )
            score_reg = cute.make_rmem_tensor((num_topk,), score_dtype)
            if cutlass.const_expr(topk_score is not None):
                if cutlass.const_expr(prefetch):
                    cute.autovec_copy(topk_score[token_idx, None], score_reg)
            else:
                for k in cutlass.range_constexpr(num_topk):
                    score_reg[k] = score_dtype(1)

            # The topk_idx-masked accumulate of TopkReduce._reduce_bf16_sm90,
            # in the same sum order: masked slots hold stale bytes, so the
            # accumulator starts at zero and their load + accumulate is
            # skipped.
            for i in cutlass.range_constexpr(hidden_per_thread):
                acc[i] = Float32(0.0)

            if cutlass.const_expr(four_chain):
                # Four independent FMA chains (term k feeds chain k % 4).
                partial = cute.make_rmem_tensor((hidden_per_thread, 4), cutlass.Float32)
                partial.fill(0.0)
                for k in cutlass.range_constexpr(0, num_topk, 1):
                    slot_is_live = topk_idx[token_idx, Int32(k)] >= Int64(0)
                    if slot_is_live:
                        term = cute.make_rmem_tensor(
                            (hidden_per_thread,), cutlass.BFloat16,
                        )
                        cute.copy(load_atom, terms[k, None], term)
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            partial[i, k % 4] = self._fma(
                                Float32(term[i]), Float32(1.0), partial[i, k % 4]
                            )
                for i in cutlass.range_constexpr(hidden_per_thread):
                    value = self._fma(partial[i, 1], Float32(1.0), partial[i, 0])
                    value = self._fma(partial[i, 2], Float32(1.0), value)
                    acc[i] = self._fma(partial[i, 3], Float32(1.0), value)
            for k in cutlass.range_constexpr(0, 0 if four_chain else num_topk, 1):
                slot_is_live = topk_idx[token_idx, Int32(k)] >= Int64(0)
                if slot_is_live:
                    term = cute.make_rmem_tensor(
                        (hidden_per_thread,), cutlass.BFloat16,
                    )
                    cute.copy(load_atom, terms[k, None], term)
                    if cutlass.const_expr(
                        topk_score is not None and not prefetch
                    ):
                        score_reg[k] = topk_score[token_idx, Int32(k)]
                    score = Float32(score_reg[k])
                    if cutlass.const_expr(self.use_scalar_math):
                        for i in cutlass.range_constexpr(hidden_per_thread):
                            acc[i] = self._fma(
                                Float32(term[i]), score, acc[i],
                            )
                    else:
                        for i in cutlass.range_constexpr(
                            0, hidden_per_thread, 2
                        ):
                            acc[i], acc[i + 1] = self._fma(
                                (Float32(term[i]), Float32(term[i + 1])),
                                score,
                                (acc[i], acc[i + 1]),
                            )

            # The value TopkReduce stores: the fp32 sum rounded to BF16.
            out = cute.make_rmem_tensor((hidden_per_thread,), out_dtype)
            out.store(acc.load().to(out_dtype))

            # One BF16 add of the addend on top of that rounded value: widen
            # both (exact), add in fp32, round to BF16 again.
            extra = cute.make_rmem_tensor((hidden_per_thread,), cutlass.BFloat16)
            cute.copy(
                load_atom,
                self._mark_alignment(src, hidden_per_thread * cutlass.BFloat16.width // 8),
                extra,
            )
            total = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)
            for i in cutlass.range_constexpr(hidden_per_thread):
                total[i] = Float32(out[i]) + Float32(extra[i])
            out.store(total.load().to(out_dtype))

            cute.copy(
                cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), out_dtype, num_bits_per_copy=128),
                out, self._mark_alignment(dst, hidden_per_thread * out_dtype.width // 8),
            )


class Sm90Mxfp4ReduceTail:
    """Launcher of the reduce tail a split MXFP4 megakernel leaves out, with
    the megakernel launcher's own arguments and an optional addend."""

    def __init__(self, kernel) -> None:
        self.kernel = kernel

    @cute.jit
    def __call__(
        self,
        topk_idx: cute.Tensor,              # (T, num_topk) Int64
        topk_weights: cute.Tensor,          # (T, num_topk) Float32
        output_activation: cute.Tensor,     # (rows, hidden) BF16
        output_addend: Optional[cute.Tensor],  # (rows, hidden) BF16 or None
        shared_workspace: cute.Pointer,     # uint8 gmem base of shared_ws_bytes
        stream,
    ) -> None:
        kernel = self.kernel
        # The statements Sm90MegaMoEFp8Kernel.__call__ runs for this tail.
        combine_target = kernel._view_shared(
            shared_workspace, "unreduced_expert_output",
        )
        score = (
            topk_weights if cutlass.const_expr(not kernel.apply_topk_in_fc1)
            else None
        )
        sum_order = (
            "four_chain" if kernel.apply_topk_in_fc1 and kernel.num_topk <= 32
            else "sequential"
        )
        if cutlass.const_expr(output_addend is None):
            TopkReduce(
                kernel.hidden,
                kernel.num_topk,
                kernel.combine_format,
                sm_arch=get_cutedsl_target_arch(),
                sum_order=sum_order,
            )(
                combine_target,
                None,
                output_activation,
                score,
                stream,
                topk_idx=topk_idx,
            )
        else:
            TopkReduceWithAddend(
                kernel.hidden,
                kernel.num_topk,
                kernel.combine_format,
                sm_arch=get_cutedsl_target_arch(),
                sum_order=sum_order,
            ).launch_with_addend(
                combine_target,
                output_activation,
                score,
                output_addend,
                topk_idx,
                stream,
            )
