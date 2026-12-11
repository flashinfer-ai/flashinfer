# Copyright (c) 2026 FlashInfer contributors.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic finalize for BF16 expert outputs in expanded or permuted order."""

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from flashinfer.cute_dsl.utils import (
    current_cuda_stream,
    make_ptr,
    torch_to_cutlass_dtype,
)


_kernel_cache: dict[tuple, Any] = {}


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
def _f32_pair(accum, loc=None, ip=None):
    f32 = T.f32()
    pair = llvm.inline_asm(
        llvm.StructType.get_literal([f32, f32]),
        [cutlass.Uint64(accum).ir_value(loc=loc, ip=ip)],
        "mov.b64 {$0, $1}, $2;",
        "=f,=f,l",
        has_side_effects=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32, pair, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32, pair, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32_pair_to_bf16(low, high, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(low).ir_value(loc=loc, ip=ip),
                cutlass.Float32(high).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# TRT-LLM-gen's FC2 weight rows are shuffled in 32-row blocks (epilogue tile 128):
# hidden column h of each block is stored at column 8 * (h % 4) + h // 4.
_TRTLLM_GEN_COLUMN_SOURCE = tuple(8 * (h % 4) + h // 4 for h in range(32))


def _bf16_vector(pointer, vector_bits: int = 128):
    # Every row and per-thread offset is aligned to 8 (128b) or 16 (256b) BF16 elements.
    words = vector_bits // 32
    align = vector_bits // 8
    return cute.make_tensor(
        cute.make_ptr(
            cutlass.Uint32,
            pointer.toint(),
            pointer.memspace,
            assumed_align=align,
        ),
        cute.make_layout((words,)),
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
        trtllm_gen_columns: bool = False,
    ):
        if vector_bits not in (128, 256):
            raise ValueError(f"Unsupported finalize vector_bits: {vector_bits}")
        if trtllm_gen_columns and (
            vector_bits * vectors_per_thread != 512 or hidden_size % 32
        ):
            raise ValueError(
                "TRT-LLM-gen column order needs 32 contiguous BF16 columns per thread"
            )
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
        # The TRT-LLM-gen order permutes within 32-column blocks: one block per thread.
        self.trtllm_gen_columns = trtllm_gen_columns
        self.thread_columns = self.elems_per_vector * (
            vectors_per_thread if trtllm_gen_columns else 1
        )
        self.vector_stride = self.elems_per_vector * (
            1 if trtllm_gen_columns else threads
        )
        self.enable_pdl = enable_pdl
        self.input_is_expanded = input_is_expanded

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
        self.kernel(input_ptr, output_ptr, mapping, scales).launch(
            grid=[num_tokens * self.hidden_tiles, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(self, input_ptr, output_ptr, mapping, scales):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        elems_per_vec: cutlass.Constexpr[int] = self.elems_per_vector
        words_per_vec: cutlass.Constexpr[int] = self.words_per_vector
        if cutlass.const_expr(self.hidden_tiles == 1):
            token_idx = bidx
            column = tidx * self.thread_columns
        elif cutlass.const_expr(self.trtllm_gen_columns):
            token_idx = bidx // self.hidden_tiles
            column = (
                bidx % self.hidden_tiles * self.threads + tidx
            ) * self.thread_columns
        else:
            token_idx = bidx // self.hidden_tiles
            column = (
                bidx % self.hidden_tiles * self.threads * self.vectors_per_thread + tidx
            ) * elems_per_vec
        route_base = cutlass.Int64(token_idx) * self.top_k

        rows = cute.make_rmem_tensor((self.top_k,), cutlass.Int32)
        weights = cute.make_rmem_tensor((self.top_k,), cutlass.Float32)
        accum = cute.make_rmem_tensor(
            (words_per_vec, self.vectors_per_thread), cutlass.Uint64
        )
        accum.fill(0)
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Uint32,
            num_bits_per_copy=self.vector_bits,
        )

        # The caller guarantees routing is ready before FC2 signals us.
        # Only expert outputs depend on the still-running FC2 grid.
        for slot in cutlass.range_constexpr(self.top_k):
            rows[slot] = mapping[(token_idx, slot)]
            weights[slot] = cutlass.Float32(scales[(token_idx, slot)])

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        # Match MegaMoE's first-slot multiply and subsequent ordered FP32 FMA.
        # Mask before loading: nonlocal routes have no initialized expert row.
        if cutlass.const_expr(self.slot_batch > 1):
            # Issue loads in slot batches so independent expert-row reads
            # overlap in flight while preserving exact ascending FP32 order.
            for slot_base in cutlass.range_constexpr(0, self.top_k, self.slot_batch):
                batch_len: cutlass.Constexpr[int] = min(
                    self.slot_batch, self.top_k - slot_base
                )
                batch_vals = cute.make_rmem_tensor(
                    (words_per_vec, self.vectors_per_thread, batch_len), cutlass.Uint32
                )
                for b in cutlass.range_constexpr(batch_len):
                    slot: cutlass.Constexpr[int] = slot_base + b
                    if rows[slot] >= 0:
                        if cutlass.const_expr(self.input_is_expanded):
                            row = route_base + slot
                        else:
                            row = cutlass.Int64(rows[slot])
                        for vector in cutlass.range_constexpr(self.vectors_per_thread):
                            vector_column = column + vector * self.vector_stride
                            if (
                                cutlass.const_expr(not self.check_column_bounds)
                                or vector_column < self.hidden_size
                            ):
                                offset = row * self.hidden_size + vector_column
                                cute.copy(
                                    copy_atom,
                                    _bf16_vector(input_ptr + offset, self.vector_bits),
                                    batch_vals[(None, vector, b)],
                                )
                for b in cutlass.range_constexpr(batch_len):
                    slot: cutlass.Constexpr[int] = slot_base + b
                    if rows[slot] >= 0:
                        w = weights[slot]
                        for vector in cutlass.range_constexpr(self.vectors_per_thread):
                            vector_column = column + vector * self.vector_stride
                            if (
                                cutlass.const_expr(not self.check_column_bounds)
                                or vector_column < self.hidden_size
                            ):
                                for element in cutlass.range_constexpr(words_per_vec):
                                    if cutlass.const_expr(slot == 0):
                                        accum[element, vector] = _mul_bf16_pair(
                                            batch_vals[element, vector, b], w
                                        )
                                    else:
                                        accum[element, vector] = _fma_bf16_pair(
                                            batch_vals[element, vector, b],
                                            w,
                                            accum[element, vector],
                                        )
        else:
            values = cute.make_rmem_tensor((words_per_vec,), cutlass.Uint32)
            for slot in cutlass.range_constexpr(self.top_k):
                if cutlass.const_expr(self.input_is_expanded):
                    row = route_base + slot
                else:
                    row = cutlass.Int64(rows[slot])
                if rows[slot] >= 0:
                    w = weights[slot]
                    for vector in cutlass.range_constexpr(self.vectors_per_thread):
                        vector_column = column + vector * self.vector_stride
                        if (
                            cutlass.const_expr(not self.check_column_bounds)
                            or vector_column < self.hidden_size
                        ):
                            offset = row * self.hidden_size + vector_column
                            cute.copy(
                                copy_atom,
                                _bf16_vector(input_ptr + offset, self.vector_bits),
                                values,
                            )
                            for element in cutlass.range_constexpr(words_per_vec):
                                if cutlass.const_expr(slot == 0):
                                    accum[element, vector] = _mul_bf16_pair(
                                        values[element], w
                                    )
                                else:
                                    accum[element, vector] = _fma_bf16_pair(
                                        values[element], w, accum[element, vector]
                                    )

        out_values = cute.make_rmem_tensor((words_per_vec,), cutlass.Uint32)
        if cutlass.const_expr(self.trtllm_gen_columns):
            stored = cute.make_rmem_tensor((32,), cutlass.Float32)
            for vector in cutlass.range_constexpr(self.vectors_per_thread):
                for element in cutlass.range_constexpr(words_per_vec):
                    s = vector * elems_per_vec + 2 * element
                    stored[s], stored[s + 1] = _f32_pair(accum[element, vector])
        for vector in cutlass.range_constexpr(self.vectors_per_thread):
            vector_column = column + vector * self.vector_stride
            if (
                cutlass.const_expr(not self.check_column_bounds)
                or vector_column < self.hidden_size
            ):
                for element in cutlass.range_constexpr(words_per_vec):
                    if cutlass.const_expr(self.trtllm_gen_columns):
                        h = vector * elems_per_vec + 2 * element
                        out_values[element] = _f32_pair_to_bf16(
                            stored[_TRTLLM_GEN_COLUMN_SOURCE[h]],
                            stored[_TRTLLM_GEN_COLUMN_SOURCE[h + 1]],
                        )
                    else:
                        out_values[element] = _to_bf16_pair(accum[element, vector])
                offset = cutlass.Int64(token_idx) * self.hidden_size + vector_column
                cute.copy(
                    copy_atom,
                    out_values,
                    _bf16_vector(output_ptr + offset, self.vector_bits),
                )

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


def _select_finalize_config(
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    expected_active_slots: int | None = None,
    align_32: bool = False,
) -> tuple[int, int, int, int]:
    """Choose (threads, vectors_per_thread, slot_batch, vector_bits)."""
    # Decode (<= 512 tokens): spread across SMs with exact 256/512-element CTAs
    # and issue up to 8 top-k expert-row loads in flight per batch to hide DRAM
    # latency on high-top-k models.
    if num_tokens <= 512:
        if num_tokens <= 16:
            threads = 32
        elif num_tokens < 128:
            threads = 64
        else:
            # Widen the CTA tile at 128..512 tokens to halve grid size (and
            # reduce PDL metadata contention with FC2 while PDL is active at
            # < 512 tokens).
            threads = 128 if hidden_size % 1024 == 0 else 64
        slot_batch = min(top_k, 8) if top_k <= 32 else 1
        return threads, 1, slot_batch, 128

    if num_tokens <= 1024:
        threads = 64 if hidden_size % 512 == 0 else 128
        slot_batch = min(top_k, 4) if top_k <= 32 else 1
        return threads, 1, slot_batch, 128

    # Prefill (> 1024 tokens): prefer 256-bit (16 BF16/vec) loads/stores when
    # storage is 32-byte aligned and the hidden dimension tiles cleanly, then
    # fall back to 128-bit tiles derived from the per-thread register budget.
    if expected_active_slots is not None and expected_active_slots >= 4 and top_k <= 32:
        if align_32 and hidden_size % 1024 == 0:
            return 64, 1, min(top_k, 4), 256
        # Dense local routing (TP / small EP): batch independent expert-row
        # loads to hide HBM latency. Prefer a single CTA per token first,
        # then exact multi-CTA tiles.
        reg_budget = 128
        for threads in (128, 64):
            unit = threads * 8
            if hidden_size % unit != 0:
                continue
            full_v = hidden_size // unit
            for slot_batch in (min(top_k, 4), 2):
                if slot_batch < 2:
                    continue
                if (
                    1 <= full_v <= 8
                    and 2 * top_k + (8 + 4 * slot_batch) * full_v <= reg_budget
                ):
                    return threads, full_v, slot_batch, 128
        for threads in (128, 64):
            unit = threads * 8
            if hidden_size % unit != 0:
                continue
            for slot_batch in (min(top_k, 4), 2):
                if slot_batch < 2:
                    continue
                max_v = (reg_budget - 2 * top_k) // (8 + 4 * slot_batch)
                for v in range(min(max_v, 4), 0, -1):
                    if hidden_size % (unit * v) == 0:
                        return threads, v, slot_batch, 128

    # Sparse EP or unknown density: prefer a single 256-bit CTA per token when
    # hidden_size divides cleanly within the register budget (halving redundant
    # routing-metadata reads per CTA and doubling HBM transaction width).
    if align_32:
        for threads in (64, 128):
            unit = threads * 16
            if hidden_size % unit == 0:
                v = hidden_size // unit
                if 1 <= v <= 2 and 2 * top_k + 16 * v <= 80:
                    return threads, v, 1, 256

    # Otherwise keep register pressure under the spill threshold with 128-bit
    # vectors while covering hidden_size in one CTA when an exact tile fits.
    max_v_sparse = max(1, (80 - 2 * top_k) // 12)
    for threads in (128, 64):
        unit = threads * 8
        if hidden_size % unit == 0:
            v = hidden_size // unit
            if 2 <= v <= min(max_v_sparse, 6):
                return threads, v, 1, 128
    return 128, 4, 1, 128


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
    trtllm_gen_columns: bool = False,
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

    With ``trtllm_gen_columns=True`` the input columns are in TRT-LLM-gen's
    shuffled FC2 weight-row order (32-column blocks); the output is written in
    hidden order. The arithmetic is unchanged.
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
    if any(t.data_ptr() % 16 for t in (permuted_input, output)):
        raise ValueError("input and output must be 16-byte aligned")
    if num_tokens == 0:
        return

    align_32 = permuted_input.data_ptr() % 32 == 0 and output.data_ptr() % 32 == 0
    if trtllm_gen_columns:
        if hidden_size % 32:
            raise ValueError("TRT-LLM-gen column order needs hidden_size % 32 == 0")
        threads = min(128, hidden_size // 32)
        vector_bits, vectors_per_thread = (256, 2) if align_32 else (128, 4)
        slot_batch = min(top_k, 2) if top_k <= 32 else 1
    else:
        threads, vectors_per_thread, slot_batch, vector_bits = _select_finalize_config(
            num_tokens, hidden_size, top_k, expected_active_slots, align_32=align_32
        )
    # On large multi-wave grids (>= 512 tokens), launching tens of thousands
    # of finalize CTAs as a PDL secondary grid incurs heavy griddepcontrol_wait
    # serialization that far outweighs the ~1-2us metadata prefetch overlap.
    effective_pdl = enable_pdl and num_tokens < 512
    ptr_align = vector_bits // 8
    cache_key = (
        output.device.index,
        hidden_size,
        top_k,
        topk_scales.dtype,
        threads,
        vectors_per_thread,
        slot_batch,
        vector_bits,
        effective_pdl,
        input_is_expanded,
        trtllm_gen_columns,
    )
    with torch.cuda.device(output.device):
        stream = current_cuda_stream()
        pointers = (
            make_ptr(
                cutlass.BFloat16,
                permuted_input.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=ptr_align,
            ),
            make_ptr(
                cutlass.BFloat16,
                output.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=ptr_align,
            ),
            make_ptr(
                cutlass.Int32,
                expanded_idx_to_permuted_idx.data_ptr(),
                cute.AddressSpace.gmem,
            ),
            make_ptr(
                torch_to_cutlass_dtype(topk_scales.dtype),
                topk_scales.data_ptr(),
                cute.AddressSpace.gmem,
            ),
        )
        compiled = _kernel_cache.get(cache_key)
        if compiled is None:
            kernel = _MoeFinalizeKernel(
                hidden_size,
                top_k,
                threads,
                effective_pdl,
                input_is_expanded,
                vectors_per_thread,
                slot_batch,
                vector_bits,
                trtllm_gen_columns,
            )
            compiled = cute.compile(kernel, *pointers, num_tokens, stream)
            _kernel_cache[cache_key] = compiled
        compiled(*pointers, num_tokens, stream)
