# Copyright (c) 2026 FlashInfer contributors.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic finalize for BF16 expert outputs in expanded or permuted order."""

from functools import partial
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from flashinfer.cute_dsl.utils import (
    make_ptr,
    torch_to_cutlass_dtype,
)
from flashinfer.jit.cute_dsl_core import _compile_in_process
from flashinfer.utils import get_device_sm_count


_kernel_cache: dict[tuple, Any] = {}

# CUDA hardware limit on gridDim.y (gridDim.x is 2^31 - 1, gridDim.y is 65535).
_MAX_GRID_Y = 65535


@dsl_user_op
def _mul_bf16_pair(word, scale, loc=None, ip=None):
    # A separate first multiply preserves signed zero, as in MegaMoE combine.
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                cutlass.Uint32(word).ir_value(loc=loc, ip=ip),
                cutlass.Float32(scale).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 lo, hi; .reg .b64 pair, scales; "
            "shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000; "
            "mov.b64 pair, {lo, hi}; mov.b64 scales, {$2, $2}; "
            "mul.rn.f32x2 $0, pair, scales; }",
            "=l,r,f",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fma_bf16_pair(word, scale, accum, loc=None, ip=None):
    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                cutlass.Uint32(word).ir_value(loc=loc, ip=ip),
                cutlass.Float32(scale).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(accum).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 lo, hi; .reg .b64 pair, scales; "
            "shl.b32 lo, $1, 16; and.b32 hi, $1, 0xffff0000; "
            "mov.b64 pair, {lo, hi}; mov.b64 scales, {$2, $2}; "
            "fma.rn.f32x2 $0, pair, scales, $3; }",
            "=l,r,f,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _to_bf16_pair(accum, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Uint64(accum).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 lo, hi; mov.b64 {lo, hi}, $1; cvt.rn.bf16x2.f32 $0, hi, lo; }",
            "=r,l",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ballot_nonneg(val, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ge.s32 p, $1, 0; "
            "vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(mask, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Uint32(mask).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
            "=r,r",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_vec_u32(addr, words: int, evict: bool = False, loc=None, ip=None):
    # Evict-first on 256-bit dead-scratch reads avoids polluting L1/L2 so output
    # write-combining and routing metadata stay resident in L2.
    # Mark has_side_effects=True so LLVM cannot hoist expert-row loads above
    # griddepcontrol.wait when PDL is enabled.
    regs = ", ".join(f"${i}" for i in range(words))
    cache = ".L1::no_allocate.L2::evict_first" if evict else ""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * words),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        f"ld.global{cache}.v{words}.u32 {{{regs}}}, [${words}];",
        ",".join(["=r"] * words) + ",l",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip))
        for i in range(words)
    )


@dsl_user_op
def _st_global_vec_u32(addr, vals, loc=None, ip=None):
    words = len(vals)
    regs = ", ".join(f"${i + 1}" for i in range(words))
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in vals],
        f"st.global.v{words}.u32 [$0], {{{regs}}};",
        "l," + ",".join(["r"] * words),
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _MoeFinalizeKernel:
    def __init__(
        self,
        hidden_size: int,
        top_k: int,
        threads: int,
        enable_pdl: bool,
        input_is_expanded: bool,
        vectors_per_thread: int = 1,
        slot_batch: int = 1,
        vector_bits: int = 128,
        compact_slots: bool = False,
        use_2d_grid: bool = True,
    ):
        if vector_bits not in (64, 128, 256):
            raise ValueError(f"Unsupported finalize vector_bits: {vector_bits}")
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.threads = threads
        self.vectors_per_thread = vectors_per_thread
        self.slot_batch = slot_batch
        self.vector_bits = vector_bits
        self.words_per_vector = vector_bits // 32
        self.elems_per_vector = vector_bits // 16
        if hidden_size % self.elems_per_vector != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"{self.elems_per_vector} for {vector_bits}-bit finalize"
            )
        tile_width = threads * self.elems_per_vector * vectors_per_thread
        self.hidden_tiles = (hidden_size + tile_width - 1) // tile_width
        self.check_column_bounds = (hidden_size % tile_width) != 0
        self.enable_pdl = enable_pdl
        self.input_is_expanded = input_is_expanded
        # Use coalesced warp metadata + shuffle/ballot for sparse EP compaction,
        # non-PDL prefill (lower register pressure and L1 traffic), or whenever
        # preloading scalar rows/weights would exceed the 96-reg budget. For
        # dense PDL decode that fits the budget, scalar broadcast loads complete
        # before griddepcontrol.wait so batched expert loads issue with zero
        # post-wait shuffle latency.
        scalar_reg_est = 2 * top_k + self.words_per_vector * vectors_per_thread * (
            slot_batch + 2
        )
        self.compact_slots = compact_slots and top_k <= 32
        self.use_warp_meta = top_k <= 32 and (
            self.compact_slots or not enable_pdl or scalar_reg_est > 96
        )
        self.use_2d_grid = use_2d_grid and self.hidden_tiles > 1

    @cute.jit
    def _load_vec(self, addr: cutlass.Int64):
        return _ld_global_vec_u32(addr, self.words_per_vector, self.vector_bits == 256)

    @cute.jit
    def _store_vec(self, addr: cutlass.Int64, out_vals):
        if cutlass.const_expr(self.vector_bits == 64):
            _st_global_vec_u32(addr, (out_vals[0], out_vals[1]))
        elif cutlass.const_expr(self.vector_bits == 128):
            _st_global_vec_u32(
                addr, (out_vals[0], out_vals[1], out_vals[2], out_vals[3])
            )
        else:
            _st_global_vec_u32(
                addr,
                (
                    out_vals[0],
                    out_vals[1],
                    out_vals[2],
                    out_vals[3],
                    out_vals[4],
                    out_vals[5],
                    out_vals[6],
                    out_vals[7],
                ),
            )

    @cute.jit
    def _load_row_vectors(
        self,
        in_base_addr: cutlass.Int64,
        row: cutlass.Int64,
        column: cutlass.Int32,
        dst,
        batch_idx: cutlass.Constexpr[int],
    ):
        elems_per_vec: cutlass.Constexpr[int] = self.elems_per_vector
        words_per_vec: cutlass.Constexpr[int] = self.words_per_vector
        for vector in cutlass.range_constexpr(self.vectors_per_thread):
            vector_column = column + vector * self.threads * elems_per_vec
            if (
                cutlass.const_expr(not self.check_column_bounds)
                or vector_column < self.hidden_size
            ):
                addr = in_base_addr + (
                    row * self.hidden_size + vector_column
                ) * cutlass.Int64(2)
                vals = self._load_vec(addr)
                for e in cutlass.range_constexpr(words_per_vec):
                    if cutlass.const_expr(batch_idx < 0):
                        dst[e, vector] = vals[e]
                    else:
                        dst[e, vector, batch_idx] = vals[e]

    @cute.jit
    def _accum_row_vectors(
        self,
        src,
        weight: cutlass.Float32,
        accum,
        column: cutlass.Int32,
        first_mode: cutlass.Constexpr[int],
        dyn_slot: cutlass.Int32,
        batch_idx: cutlass.Constexpr[int],
    ):
        elems_per_vec: cutlass.Constexpr[int] = self.elems_per_vector
        words_per_vec: cutlass.Constexpr[int] = self.words_per_vector
        for vector in cutlass.range_constexpr(self.vectors_per_thread):
            vector_column = column + vector * self.threads * elems_per_vec
            if (
                cutlass.const_expr(not self.check_column_bounds)
                or vector_column < self.hidden_size
            ):
                for e in cutlass.range_constexpr(words_per_vec):
                    if cutlass.const_expr(batch_idx < 0):
                        val = src[e, vector]
                    else:
                        val = src[e, vector, batch_idx]
                    if cutlass.const_expr(first_mode == 1):
                        accum[e, vector] = _mul_bf16_pair(val, weight)
                    elif cutlass.const_expr(first_mode == 0):
                        accum[e, vector] = _fma_bf16_pair(val, weight, accum[e, vector])
                    elif dyn_slot == cutlass.Int32(0):
                        accum[e, vector] = _mul_bf16_pair(val, weight)
                    else:
                        accum[e, vector] = _fma_bf16_pair(val, weight, accum[e, vector])

    @cute.jit
    def _reduce_token(
        self,
        in_base_addr: cutlass.Int64,
        out_base_addr: cutlass.Int64,
        mapping,
        scales,
        token_idx: cutlass.Int32,
        column: cutlass.Int32,
        tidx: cutlass.Int32,
        do_pdl_wait: cutlass.Constexpr[bool],
    ):
        elems_per_vec: cutlass.Constexpr[int] = self.elems_per_vector
        words_per_vec: cutlass.Constexpr[int] = self.words_per_vector
        route_base = cutlass.Int64(token_idx) * self.top_k
        zero_i32 = cutlass.Int32(0)

        accum = cute.make_rmem_tensor(
            (words_per_vec, self.vectors_per_thread), cutlass.Uint64
        )
        accum.fill(0)

        if cutlass.const_expr(self.use_warp_meta):
            # Coalesced warp load of routing metadata issued before PDL wait so
            # metadata loads overlap with FC2 tail.
            lane = tidx & cutlass.Int32(31)
            my_row = cutlass.Int32(-1)
            my_weight = cutlass.Float32(0.0)
            if lane < cutlass.Int32(self.top_k):
                my_row = mapping[(token_idx, lane)]
                my_weight = cutlass.Float32(scales[(token_idx, lane)])

            if cutlass.const_expr(do_pdl_wait):
                cute.arch.griddepcontrol_wait()

            # Match MegaMoE's first-slot multiply and subsequent ordered FP32 FMA.
            # Mask before loading: nonlocal routes have no initialized expert row.
            if cutlass.const_expr(self.compact_slots and self.slot_batch > 1):
                # Sparse EP with batching: compact active slots via ballot+ctz
                # so scattered local routes overlap in flight in ascending order.
                batch_vals = cute.make_rmem_tensor(
                    (words_per_vec, self.vectors_per_thread, self.slot_batch),
                    cutlass.Uint32,
                )
                b_slots = cute.make_rmem_tensor((self.slot_batch,), cutlass.Int32)
                b_weights = cute.make_rmem_tensor((self.slot_batch,), cutlass.Float32)
                mask = _ballot_nonneg(my_row)
                while mask != cutlass.Uint32(0):
                    for b in cutlass.range_constexpr(self.slot_batch):
                        if mask != cutlass.Uint32(0):
                            slot = _ctz_u32(mask)
                            mask = mask & (mask - cutlass.Uint32(1))
                            b_slots[b] = slot
                            r_val = cute.arch.shuffle_sync(my_row, slot)
                            b_weights[b] = cute.arch.shuffle_sync(my_weight, slot)
                            row = (
                                route_base + cutlass.Int64(slot)
                                if cutlass.const_expr(self.input_is_expanded)
                                else cutlass.Int64(r_val)
                            )
                            self._load_row_vectors(
                                in_base_addr, row, column, batch_vals, b
                            )
                        else:
                            b_slots[b] = cutlass.Int32(-1)
                    for b in cutlass.range_constexpr(self.slot_batch):
                        s = b_slots[b]
                        if s >= zero_i32:
                            self._accum_row_vectors(
                                batch_vals,
                                b_weights[b],
                                accum,
                                column,
                                -1 if b == 0 else 0,
                                s,
                                b,
                            )
            elif cutlass.const_expr(not self.compact_slots and self.slot_batch > 1):
                # Dense routing with coalesced warp metadata: pre-shuffle each
                # batch's row indices unconditionally so ptxas issues all
                # batch_len loads back-to-back, and track validity in one
                # ballot bitmask so b_rows dies before the FMA loop.
                valid_mask = _ballot_nonneg(my_row)
                for slot_base in cutlass.range_constexpr(
                    0, self.top_k, self.slot_batch
                ):
                    batch_len: cutlass.Constexpr[int] = min(
                        self.slot_batch, self.top_k - slot_base
                    )
                    batch_vals = cute.make_rmem_tensor(
                        (words_per_vec, self.vectors_per_thread, batch_len),
                        cutlass.Uint32,
                    )
                    b_rows = cute.make_rmem_tensor((batch_len,), cutlass.Int32)
                    for b in cutlass.range_constexpr(batch_len):
                        b_rows[b] = cute.arch.shuffle_sync(my_row, slot_base + b)
                    for b in cutlass.range_constexpr(batch_len):
                        slot: cutlass.Constexpr[int] = slot_base + b
                        if b_rows[b] >= zero_i32:
                            row = (
                                route_base + slot
                                if cutlass.const_expr(self.input_is_expanded)
                                else cutlass.Int64(b_rows[b])
                            )
                            self._load_row_vectors(
                                in_base_addr, row, column, batch_vals, b
                            )
                    for b in cutlass.range_constexpr(batch_len):
                        slot: cutlass.Constexpr[int] = slot_base + b
                        w = cute.arch.shuffle_sync(my_weight, slot)
                        if (valid_mask & cutlass.Uint32(1 << slot)) != cutlass.Uint32(
                            0
                        ):
                            self._accum_row_vectors(
                                batch_vals,
                                w,
                                accum,
                                column,
                                1 if slot == 0 else 0,
                                zero_i32,
                                b,
                            )
            else:
                # Single-slot path (sparse ballot early-exit or dense): issue all
                # vectors_per_thread loads before FMA to maximize MLP.
                active_mask = (
                    _ballot_nonneg(my_row)
                    if cutlass.const_expr(self.compact_slots)
                    else cutlass.Uint32(1)
                )
                if cutlass.const_expr(
                    not self.compact_slots
                ) or active_mask != cutlass.Uint32(0):
                    vec_vals = cute.make_rmem_tensor(
                        (words_per_vec, self.vectors_per_thread), cutlass.Uint32
                    )
                    for slot in cutlass.range_constexpr(self.top_k):
                        if cutlass.const_expr(self.compact_slots):
                            if (
                                active_mask & cutlass.Uint32(1 << slot)
                            ) != cutlass.Uint32(0):
                                r_val = cute.arch.shuffle_sync(my_row, slot)
                                w = cute.arch.shuffle_sync(my_weight, slot)
                                row = (
                                    route_base + slot
                                    if cutlass.const_expr(self.input_is_expanded)
                                    else cutlass.Int64(r_val)
                                )
                                self._load_row_vectors(
                                    in_base_addr, row, column, vec_vals, -1
                                )
                                self._accum_row_vectors(
                                    vec_vals,
                                    w,
                                    accum,
                                    column,
                                    1 if slot == 0 else 0,
                                    zero_i32,
                                    -1,
                                )
                        else:
                            r_val = cute.arch.shuffle_sync(my_row, slot)
                            w = cute.arch.shuffle_sync(my_weight, slot)
                            if r_val >= zero_i32:
                                row = (
                                    route_base + slot
                                    if cutlass.const_expr(self.input_is_expanded)
                                    else cutlass.Int64(r_val)
                                )
                                self._load_row_vectors(
                                    in_base_addr, row, column, vec_vals, -1
                                )
                                self._accum_row_vectors(
                                    vec_vals,
                                    w,
                                    accum,
                                    column,
                                    1 if slot == 0 else 0,
                                    zero_i32,
                                    -1,
                                )
        else:
            # Scalar metadata preload (dense PDL decode within register budget
            # and top_k > 32 fallback): all routing reads issue before PDL wait.
            rows = cute.make_rmem_tensor((self.top_k,), cutlass.Int32)
            weights = cute.make_rmem_tensor((self.top_k,), cutlass.Float32)
            for slot in cutlass.range_constexpr(self.top_k):
                rows[slot] = mapping[(token_idx, slot)]
                weights[slot] = cutlass.Float32(scales[(token_idx, slot)])

            if cutlass.const_expr(do_pdl_wait):
                cute.arch.griddepcontrol_wait()

            if cutlass.const_expr(self.slot_batch > 1):
                for slot_base in cutlass.range_constexpr(
                    0, self.top_k, self.slot_batch
                ):
                    batch_len: cutlass.Constexpr[int] = min(
                        self.slot_batch, self.top_k - slot_base
                    )
                    batch_vals = cute.make_rmem_tensor(
                        (words_per_vec, self.vectors_per_thread, batch_len),
                        cutlass.Uint32,
                    )
                    for b in cutlass.range_constexpr(batch_len):
                        slot: cutlass.Constexpr[int] = slot_base + b
                        if rows[slot] >= zero_i32:
                            row = (
                                route_base + slot
                                if cutlass.const_expr(self.input_is_expanded)
                                else cutlass.Int64(rows[slot])
                            )
                            self._load_row_vectors(
                                in_base_addr, row, column, batch_vals, b
                            )
                    for b in cutlass.range_constexpr(batch_len):
                        slot: cutlass.Constexpr[int] = slot_base + b
                        if rows[slot] >= zero_i32:
                            self._accum_row_vectors(
                                batch_vals,
                                weights[slot],
                                accum,
                                column,
                                1 if slot == 0 else 0,
                                zero_i32,
                                b,
                            )
            else:
                vec_vals = cute.make_rmem_tensor(
                    (words_per_vec, self.vectors_per_thread), cutlass.Uint32
                )
                for slot in cutlass.range_constexpr(self.top_k):
                    if rows[slot] >= zero_i32:
                        row = (
                            route_base + slot
                            if cutlass.const_expr(self.input_is_expanded)
                            else cutlass.Int64(rows[slot])
                        )
                        self._load_row_vectors(in_base_addr, row, column, vec_vals, -1)
                        self._accum_row_vectors(
                            vec_vals,
                            weights[slot],
                            accum,
                            column,
                            1 if slot == 0 else 0,
                            zero_i32,
                            -1,
                        )

        out_values = cute.make_rmem_tensor((words_per_vec,), cutlass.Uint32)
        for vector in cutlass.range_constexpr(self.vectors_per_thread):
            vector_column = column + vector * self.threads * elems_per_vec
            if (
                cutlass.const_expr(not self.check_column_bounds)
                or vector_column < self.hidden_size
            ):
                for e in cutlass.range_constexpr(words_per_vec):
                    out_values[e] = _to_bf16_pair(accum[e, vector])
                addr = out_base_addr + (
                    cutlass.Int64(token_idx) * self.hidden_size + vector_column
                ) * cutlass.Int64(2)
                self._store_vec(addr, out_values)

    @cute.jit
    def __call__(
        self,
        input_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        mapping_ptr: cute.Pointer,
        scales_ptr: cute.Pointer,
        num_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        metadata_layout = cute.make_layout(
            (num_tokens, self.top_k), stride=(self.top_k, 1)
        )
        mapping = cute.make_tensor(mapping_ptr, metadata_layout)
        scales = cute.make_tensor(scales_ptr, metadata_layout)
        if cutlass.const_expr(self.hidden_tiles == 1):
            grid = [num_tokens, 1, 1]
        elif cutlass.const_expr(self.use_2d_grid):
            # 2D grid [hidden_tiles, num_tokens, 1] eliminates per-CTA div/mod
            # while keeping same-token CTAs contiguous in L2.
            grid = [self.hidden_tiles, num_tokens, 1]
        else:
            grid = [num_tokens * self.hidden_tiles, 1, 1]
        self.kernel(input_ptr, output_ptr, mapping, scales).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(self, input_ptr, output_ptr, mapping, scales):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        elems_per_vec: cutlass.Constexpr[int] = self.elems_per_vector
        in_base_addr = input_ptr.toint()
        out_base_addr = output_ptr.toint()

        if cutlass.const_expr(self.hidden_tiles == 1):
            token_idx = bidx
            column = tidx * elems_per_vec
        elif cutlass.const_expr(self.use_2d_grid):
            token_idx = bidy
            column = (
                bidx * self.threads * self.vectors_per_thread + tidx
            ) * elems_per_vec
        else:
            token_idx = bidx // self.hidden_tiles
            column = (
                bidx % self.hidden_tiles * self.threads * self.vectors_per_thread + tidx
            ) * elems_per_vec

        self._reduce_token(
            in_base_addr,
            out_base_addr,
            mapping,
            scales,
            token_idx,
            column,
            tidx,
            self.enable_pdl,
        )
        # Terminal MoE kernel: keep use_pdl + griddepcontrol_wait() to overlap
        # metadata prefetch with FC2, and omit a trailing
        # griddepcontrol_launch_dependents() right before ret (zero overlap,
        # while triggering a ptxas SM10x pass that breaks batched LDG hoisting).


def _select_finalize_config(
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    sm_count: int,
    expected_active_slots: int | None = None,
    align_32: bool = False,
) -> tuple[int, int, int, int, bool]:
    """Choose (threads, vectors_per_thread, slot_batch, vector_bits, compact_slots)."""
    is_sparse = (
        expected_active_slots is not None
        and 6 <= top_k <= 32
        and expected_active_slots * 2 < top_k
    )
    can_256 = align_32 and hidden_size % 16 == 0

    # Tiny decode (<= 32 tokens): use 64-bit (128-element/CTA) tiles when
    # 128-bit single-warp CTAs would under-fill the GPU's SMs.
    if num_tokens <= 32:
        tiles_128_w1 = (hidden_size + 255) // 256
        sm_target = sm_count * 2 if top_k >= 16 else sm_count
        slot_batch = (
            min(top_k, 4 if (is_sparse and top_k <= 8) else 8) if top_k <= 32 else 1
        )
        # Ballot+ctz compaction packs scattered active slots and early-exits
        # all-masked tokens when slot_batch < top_k.
        compact = is_sparse and slot_batch < top_k
        if num_tokens * tiles_128_w1 < sm_target:
            return 32, 1, slot_batch, 64, compact
        tiles_128_w2 = (hidden_size + 511) // 512
        threads = (
            64 if num_tokens > 16 and num_tokens * tiles_128_w2 >= sm_count else 32
        )
        return threads, 1, slot_batch, 128, compact

    # Small-mid decode (33..128 tokens): 128-bit tiles with batched loads.
    if num_tokens <= 128:
        threads = (
            128
            if (
                num_tokens >= 128
                and hidden_size % 1024 == 0
                and num_tokens * (hidden_size // 1024) >= sm_count * 4
            )
            else 64
        )
        slot_batch = (
            min(top_k, 4 if (is_sparse and top_k <= 8) else 8) if top_k <= 32 else 1
        )
        compact = is_sparse and slot_batch < top_k
        return threads, 1, slot_batch, 128, compact

    # Mid transition (129..1024 tokens): switch early to 256-bit LDG/STG with
    # L2::evict_first once the 1024-element grid saturates the GPU (~10+ CTAs/SM
    # or >= 512 tokens); below that (e.g. T=256, H=4096) keep 8-slot 128-bit
    # batches to preserve DRAM latency hiding on high-top-k models.
    if num_tokens <= 1024:
        if (
            can_256
            and hidden_size % 1024 == 0
            and (
                num_tokens >= 512 or num_tokens * (hidden_size // 1024) >= sm_count * 10
            )
        ):
            slot_batch = min(top_k, 4) if top_k <= 32 else 1
            return 64, 1, slot_batch, 256, is_sparse and slot_batch < top_k
        slot_batch = (
            min(
                top_k,
                8
                if (num_tokens <= 256 or (num_tokens <= 512 and not is_sparse))
                else 4,
            )
            if top_k <= 32
            else 1
        )
        threads = 128 if hidden_size % 1024 == 0 else 64
        return threads, 1, slot_batch, 128, is_sparse and slot_batch < top_k

    # Prefill (> 1024 tokens):
    # Dense local routing (TP / small EP): 256-bit batched loads/stores with
    # evict-first on dead scratch rows.
    if (
        not is_sparse
        and expected_active_slots is not None
        and expected_active_slots >= 4
        and top_k <= 32
    ):
        if can_256 and hidden_size % 1024 == 0:
            return 64, 1, min(top_k, 4), 256, False
        reg_budget = 128
        for threads in (128, 64):
            unit = threads * 8
            if hidden_size % unit != 0:
                continue
            full_v = hidden_size // unit
            for slot_batch in (min(top_k, 4), 2):
                if slot_batch < 2:
                    continue
                if 1 <= full_v <= 8 and (8 + 4 * slot_batch) * full_v <= reg_budget:
                    return threads, full_v, slot_batch, 128, False
        for threads in (128, 64):
            unit = threads * 8
            if hidden_size % unit != 0:
                continue
            for slot_batch in (min(top_k, 4), 2):
                if slot_batch < 2:
                    continue
                max_v = reg_budget // (8 + 4 * slot_batch)
                for v in range(min(max_v, 4), 0, -1):
                    if hidden_size % (unit * v) == 0:
                        return threads, v, slot_batch, 128, False

    # Sparse EP with >= 2 expected active slots at moderate prefill (1025..4096):
    # ballot-compacted 256-bit 4-slot batches overlap scattered active rows.
    if (
        is_sparse
        and expected_active_slots is not None
        and expected_active_slots >= 2
        and num_tokens <= 4096
        and can_256
        and hidden_size % 1024 == 0
    ):
        threads = 128 if hidden_size % 2048 == 0 else 64
        return threads, 1, min(top_k, 4), 256, True

    # Very sparse EP (exp_active <= 1), huge prefill (> 4096), or unknown
    # density: minimize CTA count and per-CTA metadata overhead with wide
    # 256-bit exact 1-CTA/token tiles within the register budget (24 regs/vec:
    # 16 accum + 8 load buffer), falling back to 2-CTA tiles for wider H.
    if can_256:
        for threads in (64, 128):
            unit = threads * 16
            if hidden_size % unit == 0:
                v = hidden_size // unit
                if 1 <= v <= 2:
                    return threads, v, 1, 256, is_sparse
        for threads in (128, 64):
            unit = threads * 16
            if hidden_size % unit == 0:
                v = hidden_size // unit
                if v >= 1 and 24 * v <= 128:
                    return threads, v, 1, 256, is_sparse
        if hidden_size >= 4096:
            return 128, 2, 1, 256, is_sparse
        if hidden_size >= 2048:
            return 64, 2, 1, 256, is_sparse
        return 64, 1, 1, 256, is_sparse

    # Non-32B-aligned fallback: 128-bit wide tiles.
    for threads in (128, 64):
        unit = threads * 8
        if hidden_size % unit == 0:
            v = hidden_size // unit
            if 2 <= v <= 6:
                return threads, v, 1, 128, is_sparse
    return 128, 4, 1, 128, is_sparse


def moe_unpermute(
    permuted_input: torch.Tensor,
    output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    topk_scales: torch.Tensor,
    num_tokens: int,
    top_k: int,
    enable_pdl: bool = False,
    input_is_expanded: bool = False,
    expected_active_slots: int | None = None,
    _main_stream: torch.cuda.Stream | None = None,
    _cur_dev: int | None = None,
) -> None:
    """Reduce BF16 expert rows in ascending top-k order using FP32 FMA.

    Routing metadata must be ready before FC2 signals this dependent grid.
    Blockscaled FC2 may read routing before its dependency wait, using the
    prior grid's publication; it republishes routing before signaling combine.
    W4A16 FC1 waits for sort before publishing routing and signaling FC2.
    Metadata reads precede this kernel's PDL wait; all expert-output reads follow it.
    Negative mapping entries skip their row entirely. An all-masked token
    writes exactly positive zero. Like MegaMoE's deterministic combine, slot
    zero uses an FP32 multiply and later slots use FP32 FMA, with round-to-nearest
    and subnormal preservation. This rounding contract applies to both W4A4
    and W4A16 callers.

    With ``input_is_expanded=True``, input rows are ``token * top_k + slot``;
    otherwise each nonnegative mapping value is the permuted input row.
    Input/output must be separate contiguous BF16 tensors, with a hidden
    dimension divisible by eight and 16-byte-aligned storage. Routing scales
    may be FP32, BF16, or FP16. Permuted row indices must be in bounds, as
    guaranteed by ``moe_sort``; no device values are read on the host.
    Token count is a runtime parameter of the cached kernel.
    """
    if num_tokens < 0 or top_k <= 0:
        raise ValueError("num_tokens must be nonnegative and top_k positive")
    if permuted_input.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise TypeError("MoE finalize requires BF16 input and output")
    if expanded_idx_to_permuted_idx.dtype != torch.int32:
        raise TypeError("route mapping must have dtype int32")
    if topk_scales.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError("routing scales must be FP32, BF16, or FP16")
    tensors = (permuted_input, output, expanded_idx_to_permuted_idx, topk_scales)
    if any(t.ndim != 2 or not t.is_contiguous() for t in tensors):
        raise ValueError("MoE finalize requires contiguous matrices")
    if not output.is_cuda or any(t.device != output.device for t in tensors):
        raise ValueError("all MoE finalize tensors must share one CUDA device")
    hidden_size = output.shape[1]
    if hidden_size <= 0 or hidden_size % 8:
        raise ValueError("hidden_size must be positive and divisible by eight")
    if permuted_input.shape[1] != hidden_size or (
        input_is_expanded and permuted_input.shape[0] < num_tokens * top_k
    ):
        raise ValueError("input hidden size or expanded row count does not match")
    if output.shape[0] < num_tokens or any(
        t.shape[0] < num_tokens or t.shape[1] != top_k
        for t in (expanded_idx_to_permuted_idx, topk_scales)
    ):
        raise ValueError("output and routing metadata must cover num_tokens")
    in_ptr = permuted_input.data_ptr()
    out_ptr = output.data_ptr()
    if (in_ptr | out_ptr) % 16:
        raise ValueError("input and output must be 16-byte aligned")
    if num_tokens == 0:
        return

    align_32 = (in_ptr | out_ptr) % 32 == 0
    sm_count = get_device_sm_count(output.device)
    threads, vectors_per_thread, slot_batch, vector_bits, compact_slots = (
        _select_finalize_config(
            num_tokens,
            hidden_size,
            top_k,
            sm_count,
            expected_active_slots,
            align_32=align_32,
        )
    )
    # On multi-wave grids exceeding ~1 resident wave (~6 CTAs/SM at 64-96
    # regs/thread), launching finalize as a PDL secondary grid incurs
    # griddepcontrol_wait serialization and disables coalesced warp metadata
    # prefetch, outweighing the ~0.5-1us launch overlap.
    tile_width = threads * (vector_bits // 16) * vectors_per_thread
    hidden_tiles = (hidden_size + tile_width - 1) // tile_width
    use_2d_grid = hidden_tiles > 1 and num_tokens <= _MAX_GRID_Y
    effective_pdl = (
        enable_pdl
        and num_tokens <= _MAX_GRID_Y
        and num_tokens * hidden_tiles <= sm_count * 6
    )
    ptr_align = vector_bits // 8
    dev_idx = output.device.index
    cache_key = (
        dev_idx,
        hidden_size,
        top_k,
        topk_scales.dtype,
        threads,
        vectors_per_thread,
        slot_batch,
        vector_bits,
        effective_pdl,
        input_is_expanded,
        compact_slots,
        use_2d_grid,
    )
    mapping_ptr = expanded_idx_to_permuted_idx.data_ptr()
    scales_ptr = topk_scales.data_ptr()
    prev_dev = torch.cuda.current_device() if _cur_dev is None else _cur_dev
    switch_dev = dev_idx is not None and dev_idx != prev_dev
    if switch_dev:
        torch.cuda.set_device(dev_idx)
    try:
        stream = (
            torch.cuda.current_stream(output.device).cuda_stream
            if _main_stream is None
            else _main_stream.cuda_stream
        )
        compiled = _kernel_cache.get(cache_key)
        if compiled is None:
            pointers = (
                make_ptr(
                    cutlass.BFloat16,
                    in_ptr,
                    cutlass.AddressSpace.gmem,
                    assumed_align=ptr_align,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    out_ptr,
                    cutlass.AddressSpace.gmem,
                    assumed_align=ptr_align,
                ),
                make_ptr(
                    cutlass.Int32,
                    mapping_ptr,
                    cutlass.AddressSpace.gmem,
                ),
                make_ptr(
                    torch_to_cutlass_dtype(topk_scales.dtype),
                    scales_ptr,
                    cutlass.AddressSpace.gmem,
                ),
            )
            kernel = _MoeFinalizeKernel(
                hidden_size,
                top_k,
                threads,
                effective_pdl,
                input_is_expanded,
                vectors_per_thread,
                slot_batch,
                vector_bits,
                compact_slots,
                use_2d_grid,
            )
            compile_fn = partial(
                cute.compile,
                kernel,
                *pointers,
                num_tokens,
                cuda.CUstream(stream),
                options="--enable-tvm-ffi",
            )
            compiled = _compile_in_process(compile_fn)
            _kernel_cache[cache_key] = compiled
        compiled(in_ptr, out_ptr, mapping_ptr, scales_ptr, num_tokens, stream)
    finally:
        if switch_dev:
            torch.cuda.set_device(prev_dev)
