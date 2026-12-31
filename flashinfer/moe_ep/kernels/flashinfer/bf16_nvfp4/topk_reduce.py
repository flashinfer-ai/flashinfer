# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ordered BF16/FP32 top-k reduction inside the SM100 W4A16 MegaMoE kernel."""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op

from flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize import (
    _fma_bf16_pair,
    _mul_bf16_pair,
    _to_bf16_pair,
)


@dsl_user_op
def _unpack_bf16_pair(word, loc=None, ip=None):
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [cutlass.Uint32(word).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 lo, hi; "
            "shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000; "
            "mov.b64 $0, {lo, hi}; }",
            "=l,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add_bf16_pair(word, accum, loc=None, ip=None):
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                cutlass.Uint32(word).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(accum).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 lo, hi; .reg .b64 pair; "
            "shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000; "
            "mov.b64 pair, {lo, hi}; "
            "add.rn.f32x2 $0, $2, pair; }",
            "=l,r,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class Bf16TopkReduce:
    """Reduce eight hidden elements in FP32, optionally applying routing scores."""

    def __init__(
        self, hidden: int, num_topk: int, *, batch_invariant=False, num_experts=None
    ) -> None:
        self.batch_invariant = batch_invariant
        self.num_experts = num_experts
        self.hidden = int(hidden)
        self.num_topk = int(num_topk)
        self.hidden_per_thread = 8
        self.hidden_tiles = self.hidden // self.hidden_per_thread
        self.prefetch = self.num_topk <= 16

    @cute.jit
    def _mark_alignment(self, tensor: cute.Tensor, align_bytes: int) -> cute.Tensor:
        p = tensor.iterator
        return cute.make_tensor(
            cute.make_ptr(p.dtype, p.toint(), p.memspace, assumed_align=align_bytes),
            tensor.layout,
        )

    @cute.jit
    def _prepare_bf16_worker(
        self,
        topk_score: Optional[cute.Tensor],
        score_reg: Optional[cute.Tensor],
        worker_idx: Int32,
    ):
        token_idx = worker_idx // self.hidden_tiles
        hidden_tile_idx = worker_idx % self.hidden_tiles
        if cutlass.const_expr(topk_score is not None and self.prefetch):
            cute.autovec_copy(topk_score[token_idx, None], score_reg)
        return token_idx, hidden_tile_idx

    @cute.jit
    def _reduce_bf16_worker(
        self,
        combine_output: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        reduced_output: cute.Tensor,
        token_idx: Int32,
        hidden_tile_idx: Int32,
        score_reg: Optional[cute.Tensor],
        topk_indices: Optional[cute.Tensor] = None,
    ):
        hidden_per_thread = self.hidden_per_thread
        num_topk: cutlass.Constexpr[int] = self.num_topk
        prefetch = self.prefetch
        out_dtype = reduced_output.element_type

        # The caller bounds each worker by rows * hidden_tiles before reduction.
        # (token, topk, hidden) -> (topk, hidden_per_thread)
        terms = cute.zipped_divide(
            combine_output[Int64(token_idx), None, None],
            (num_topk, hidden_per_thread),
        )[(None, None), (0, hidden_tile_idx)]
        # (token, hidden) -> (hidden_per_thread)
        dst = cute.zipped_divide(
            reduced_output[Int64(token_idx), None],
            (hidden_per_thread,),
        )[(None,), (hidden_tile_idx,)]

        if cutlass.const_expr(
            not self.batch_invariant
            and topk_indices is None
            and out_dtype == cutlass.BFloat16
        ):
            copy_u32 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Uint32,
                num_bits_per_copy=128,
            )
            acc_pairs = cute.make_rmem_tensor((4,), cutlass.Uint64)
            term_words = cute.make_rmem_tensor((4,), cutlass.Uint32)
            for k in cutlass.range_constexpr(0, num_topk, 1):
                src_ptr = cute.make_ptr(
                    cutlass.Uint32,
                    terms[k, None].iterator.toint(),
                    terms.iterator.memspace,
                    assumed_align=16,
                )
                cute.copy(
                    copy_u32,
                    cute.make_tensor(src_ptr, cute.make_layout((4,))),
                    term_words,
                )
                if cutlass.const_expr(topk_score is None):
                    for p in cutlass.range_constexpr(4):
                        if cutlass.const_expr(k == 0):
                            acc_pairs[p] = _unpack_bf16_pair(term_words[p])
                        else:
                            acc_pairs[p] = _add_bf16_pair(term_words[p], acc_pairs[p])
                else:
                    if cutlass.const_expr(not prefetch):
                        score_reg[k] = topk_score[token_idx, Int32(k)]
                    score = Float32(score_reg[k])
                    for p in cutlass.range_constexpr(4):
                        if cutlass.const_expr(k == 0):
                            acc_pairs[p] = _mul_bf16_pair(term_words[p], score)
                        else:
                            acc_pairs[p] = _fma_bf16_pair(
                                term_words[p], score, acc_pairs[p]
                            )
            out_words = cute.make_rmem_tensor((4,), cutlass.Uint32)
            for p in cutlass.range_constexpr(4):
                out_words[p] = _to_bf16_pair(acc_pairs[p])
            dst_ptr = cute.make_ptr(
                cutlass.Uint32,
                dst.iterator.toint(),
                dst.iterator.memspace,
                assumed_align=16,
            )
            cute.copy(
                copy_u32,
                out_words,
                cute.make_tensor(dst_ptr, cute.make_layout((4,))),
            )
            return

        load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )
        acc = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)
        if cutlass.const_expr(self.batch_invariant):
            acc.fill(0)

        for k in cutlass.range_constexpr(0, num_topk, 1):
            term = cute.make_rmem_tensor(
                (hidden_per_thread,),
                cutlass.BFloat16,
            )
            valid = True
            if cutlass.const_expr(topk_indices is not None):
                expert = topk_indices[token_idx, Int32(k)]
                valid = (expert >= 0) & (expert < self.num_experts)
                term.fill(0)
            if valid:
                cute.copy(load_atom, terms[k, None], term)
            if cutlass.const_expr(topk_score is not None):
                if cutlass.const_expr(not prefetch):
                    score_reg[k] = topk_score[token_idx, Int32(k)]
                score = Float32(score_reg[k])
                if not valid:
                    score = Float32(0.0)

            for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                value_pair = (Float32(term[i]), Float32(term[i + 1]))
                if cutlass.const_expr(self.batch_invariant):
                    from flashinfer.moe_ep.batch_invariant.device import PackedF32

                    previous = (acc[i], acc[i + 1])
                    if cutlass.const_expr(topk_score is None):
                        acc[i], acc[i + 1] = PackedF32.add(previous, value_pair)
                    else:
                        acc[i], acc[i + 1] = PackedF32.fma(
                            value_pair, (score, score), previous
                        )
                elif cutlass.const_expr(topk_score is None):
                    if cutlass.const_expr(k == 0):
                        acc[i], acc[i + 1] = value_pair
                    else:
                        acc[i], acc[i + 1] = cute.arch.add_packed_f32x2(
                            (acc[i], acc[i + 1]), value_pair
                        )
                else:
                    if cutlass.const_expr(k != 0):
                        acc[i], acc[i + 1] = cute.arch.fma_packed_f32x2(
                            value_pair,
                            (score, score),
                            (acc[i], acc[i + 1]),
                        )
                    else:
                        acc[i], acc[i + 1] = cute.arch.mul_packed_f32x2(
                            value_pair,
                            (score, score),
                        )

        out = cute.make_rmem_tensor((hidden_per_thread,), out_dtype)
        out.store(acc.load().to(out_dtype))
        cute.copy(
            cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), out_dtype, num_bits_per_copy=128
            ),
            out,
            self._mark_alignment(dst, hidden_per_thread * out_dtype.width // 8),
        )
