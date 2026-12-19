# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""BF16 top-k reduction used by the SM120 MegaMoE form-A path."""

from __future__ import annotations

from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import torch

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.torch as cutlass_torch
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Float32, Int32

from .moe_utils import _nanosleep

BF16_VECTOR_THREADS = 512
BF16_HIDDEN_PER_THREAD = 8
PERSISTENT_THREADS = 256
READY_GATE_THREADS = 256


@cute.kernel
def wait_all_topk_ready_kernel(
    ready_flags: cute.Tensor,
    total_flags: cutlass.Constexpr[int],
    topk_idx: Optional[cute.Tensor] = None,
    num_topk: cutlass.Constexpr[int] = 1,
):
    """Wait for every peer-published slot with one bounded-resource CTA.

    With ``topk_idx``, slots whose expert id is negative are treated as ready:
    no K2 tile ever publishes their flag.
    """

    tid = cute.arch.thread_idx()[0]
    flag_idx = tid
    while flag_idx < Int32(total_flags):
        ready = cute.arch.load(
            ready_flags.iterator + flag_idx,
            Int32,
            sem="acquire",
            scope="sys",
        )
        if cutlass.const_expr(topk_idx is not None):
            if topk_idx[
                flag_idx // Int32(num_topk), flag_idx % Int32(num_topk)
            ] < 0:
                ready = Int32(1)
        while ready == Int32(0):
            _nanosleep(64)
            ready = cute.arch.load(
                ready_flags.iterator + flag_idx,
                Int32,
                sem="acquire",
                scope="sys",
            )
        flag_idx = flag_idx + Int32(READY_GATE_THREADS)


@cute.kernel
def topk_reduce_bf16_vec_kernel(
    combine_output: cute.Tensor,
    topk_score: Optional[cute.Tensor],
    reduced_output: cute.Tensor,
    num_topk: cutlass.Constexpr[int],
    hidden: cutlass.Constexpr[int],
    store_dtype: cutlass.Constexpr[str],
    topk_idx: Optional[cute.Tensor] = None,
):
    """BF16 reduce with one thread handling one 8-hidden vector.

    With ``topk_idx``, slots whose expert id is negative are skipped: K2 never
    writes their ``combine_output`` rows, so those rows may hold a previous
    call's values (or any bit pattern) and must not be read.
    """

    hidden_vec_block_idx, token_idx, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    block_dim = cute.arch.block_dim()[0]
    vec_idx = hidden_vec_block_idx * block_dim + tid
    base_h = vec_idx * Int32(BF16_HIDDEN_PER_THREAD)

    if base_h < Int32(hidden):
        acc = cute.make_rmem_tensor((BF16_HIDDEN_PER_THREAD,), cutlass.Float32)
        for i in cutlass.range_constexpr(0, BF16_HIDDEN_PER_THREAD, 1):
            acc[i] = Float32(0.0)

        copy_atom_bf16_vec = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.BFloat16,
            num_bits_per_copy=128,
        )

        for k in cutlass.range_constexpr(0, num_topk, 1):
            slot_valid = Int32(1)
            if cutlass.const_expr(topk_idx is not None):
                if topk_idx[token_idx, Int32(k)] < 0:
                    slot_valid = Int32(0)
            if slot_valid != Int32(0):
                score_value = Float32(1.0)
                if cutlass.const_expr(topk_score is not None):
                    score_value = Float32(topk_score[token_idx, Int32(k)])
                score_pair = (score_value, score_value)

                in_regs = cute.make_rmem_tensor(
                    (BF16_HIDDEN_PER_THREAD,),
                    cutlass.BFloat16,
                )
                in_row = combine_output[token_idx, Int32(k), None]
                in_tile = cute.local_tile(
                    in_row,
                    (BF16_HIDDEN_PER_THREAD,),
                    (base_h // Int32(BF16_HIDDEN_PER_THREAD),),
                )
                in_aligned_iter = cute.make_ptr(
                    in_tile.element_type,
                    in_tile.iterator.toint(),
                    AddressSpace.gmem,
                    assumed_align=16,
                )
                in_tile = cute.make_tensor(in_aligned_iter, in_tile.layout)
                cute.copy(
                    copy_atom_bf16_vec,
                    cute.coalesce(in_tile),
                    cute.coalesce(in_regs),
                )

                for pair_i in cutlass.range_constexpr(
                    0,
                    BF16_HIDDEN_PER_THREAD // 2,
                    1,
                ):
                    val_pair = (
                        Float32(in_regs[2 * pair_i]),
                        Float32(in_regs[2 * pair_i + 1]),
                    )
                    old_acc_pair = (acc[2 * pair_i], acc[2 * pair_i + 1])
                    if cutlass.const_expr(topk_score is not None):
                        acc_pair = cute.arch.fma_packed_f32x2(
                            val_pair,
                            score_pair,
                            old_acc_pair,
                        )
                    else:
                        acc_pair = cute.arch.add_packed_f32x2(
                            old_acc_pair,
                            val_pair,
                        )
                    acc[2 * pair_i] = acc_pair[0]
                    acc[2 * pair_i + 1] = acc_pair[1]

        out_row = reduced_output[token_idx, None]
        out_tile = cute.local_tile(
            out_row,
            (BF16_HIDDEN_PER_THREAD,),
            (base_h // Int32(BF16_HIDDEN_PER_THREAD),),
        )
        if cutlass.const_expr(store_dtype == "bf16"):
            out_regs = cute.make_rmem_tensor(
                (BF16_HIDDEN_PER_THREAD,),
                cutlass.BFloat16,
            )
            out_regs.store(acc.load().to(cutlass.BFloat16))
            out_aligned_iter = cute.make_ptr(
                out_tile.element_type,
                out_tile.iterator.toint(),
                AddressSpace.gmem,
                assumed_align=16,
            )
            out_tile = cute.make_tensor(out_aligned_iter, out_tile.layout)
            cute.copy(
                copy_atom_bf16_vec,
                cute.coalesce(out_regs),
                cute.coalesce(out_tile),
            )
        else:
            for i in cutlass.range_constexpr(0, BF16_HIDDEN_PER_THREAD, 1):
                out_tile[i] = acc[i]


@cute.kernel
def topk_reduce_bf16_persistent_kernel(
    combine_output: cute.Tensor,
    topk_score: Optional[cute.Tensor],
    reduced_output: cute.Tensor,
    ready_flags: cute.Tensor,
    work_counter: cute.Tensor,
    num_topk: cutlass.Constexpr[int],
    tokens: cutlass.Constexpr[int],
    hidden: cutlass.Constexpr[int],
    blocks: cutlass.Constexpr[int],
    topk_idx: Optional[cute.Tensor] = None,
):
    """Reduce ready source tokens without blocking on token-ID order.

    CTA ``b`` owns tokens ``b, b + blocks, ...`` and sweeps them round-robin
    until each has been reduced exactly once.  Ready flags stay set for the
    rest of the call, so a per-CTA done mask is what stops a later sweep from
    reducing an already-finished token again (and counting it twice).

    With ``topk_idx``, negative (unrouted) slots are neither waited on nor
    read: K2 never publishes their flag or writes their combine row.
    """

    smem = utils.SmemAllocator()
    task_slot = smem.allocate_array(Int32, 1)
    cursor_slot = smem.allocate_array(Int32, 1)
    remaining_slot = smem.allocate_array(Int32, 1)
    done_words = _persistent_done_words(tokens, blocks)
    done_mask = smem.allocate_array(Int32, done_words)
    tid = cute.arch.thread_idx()[0]
    block_idx = cute.arch.block_idx()[0]
    word_idx = tid
    while word_idx < Int32(done_words):
        done_mask[word_idx] = Int32(0)
        word_idx = word_idx + Int32(PERSISTENT_THREADS)
    if tid == Int32(0):
        task_slot[0] = Int32(-1)
        cursor_slot[0] = block_idx
        remaining_slot[0] = Int32(0)
        if block_idx < Int32(tokens):
            remaining_slot[0] = (
                Int32(tokens) - Int32(1) - block_idx
            ) // Int32(blocks) + Int32(1)
    cute.arch.barrier(
        barrier_id=0,
        number_of_threads=PERSISTENT_THREADS,
    )

    copy_atom_bf16_vec = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )

    while remaining_slot[0] > Int32(0):
        if tid == Int32(0):
            token_idx = cursor_slot[0]
            flag_base = token_idx * Int32(num_topk)
            local_idx = (token_idx - block_idx) // Int32(blocks)
            done_word_idx = local_idx // Int32(32)
            done_bit = local_idx % Int32(32)
            done_word = done_mask[done_word_idx]
            all_ready = Int32(0)
            # A token reduced on an earlier sweep keeps its flags set.
            already_done = (done_word >> done_bit) & Int32(1)
            if already_done == Int32(0):
                if cutlass.const_expr(topk_idx is None):
                    first_flag = cute.arch.load(
                        ready_flags.iterator + flag_base,
                        Int32,
                        sem="acquire",
                        scope="sys",
                    )
                    if first_flag != Int32(0):
                        all_ready = Int32(1)
                        for k in cutlass.range_constexpr(1, num_topk, 1):
                            if cute.arch.load(
                                ready_flags.iterator + flag_base + Int32(k),
                                Int32,
                                sem="acquire",
                                scope="sys",
                            ) == Int32(0):
                                all_ready = Int32(0)
                else:
                    all_ready = Int32(1)
                    for k in cutlass.range_constexpr(0, num_topk, 1):
                        if topk_idx[token_idx, Int32(k)] >= 0:
                            if cute.arch.load(
                                ready_flags.iterator + flag_base + Int32(k),
                                Int32,
                                sem="acquire",
                                scope="sys",
                            ) == Int32(0):
                                all_ready = Int32(0)
            task_slot[0] = Int32(-1)
            if all_ready != Int32(0):
                task_slot[0] = token_idx
                done_mask[done_word_idx] = done_word | (
                    Int32(1) << done_bit
                )

            next_token = token_idx + Int32(blocks)
            if next_token >= Int32(tokens):
                next_token = block_idx
            cursor_slot[0] = next_token
        cute.arch.barrier(
            barrier_id=0,
            number_of_threads=PERSISTENT_THREADS,
        )
        token_idx = task_slot[0]

        if token_idx >= Int32(0):
            base_h = tid * Int32(BF16_HIDDEN_PER_THREAD)
            while base_h < Int32(hidden):
                acc = cute.make_rmem_tensor(
                    (BF16_HIDDEN_PER_THREAD,), cutlass.Float32
                )
                for i in cutlass.range_constexpr(
                    0, BF16_HIDDEN_PER_THREAD, 1
                ):
                    acc[i] = Float32(0.0)

                for k in cutlass.range_constexpr(0, num_topk, 1):
                    slot_valid = Int32(1)
                    if cutlass.const_expr(topk_idx is not None):
                        if topk_idx[token_idx, Int32(k)] < 0:
                            slot_valid = Int32(0)
                    if slot_valid != Int32(0):
                        score_value = Float32(1.0)
                        if cutlass.const_expr(topk_score is not None):
                            score_value = Float32(
                                topk_score[token_idx, Int32(k)]
                            )
                        score_pair = (score_value, score_value)

                        in_regs = cute.make_rmem_tensor(
                            (BF16_HIDDEN_PER_THREAD,),
                            cutlass.BFloat16,
                        )
                        in_row = combine_output[token_idx, Int32(k), None]
                        in_tile = cute.local_tile(
                            in_row,
                            (BF16_HIDDEN_PER_THREAD,),
                            (
                                base_h
                                // Int32(BF16_HIDDEN_PER_THREAD),
                            ),
                        )
                        in_aligned_iter = cute.make_ptr(
                            in_tile.element_type,
                            in_tile.iterator.toint(),
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        in_tile = cute.make_tensor(
                            in_aligned_iter, in_tile.layout
                        )
                        cute.copy(
                            copy_atom_bf16_vec,
                            cute.coalesce(in_tile),
                            cute.coalesce(in_regs),
                        )

                        for pair_i in cutlass.range_constexpr(
                            0, BF16_HIDDEN_PER_THREAD // 2, 1
                        ):
                            val_pair = (
                                Float32(in_regs[2 * pair_i]),
                                Float32(in_regs[2 * pair_i + 1]),
                            )
                            old_acc_pair = (
                                acc[2 * pair_i],
                                acc[2 * pair_i + 1],
                            )
                            if cutlass.const_expr(topk_score is not None):
                                acc_pair = cute.arch.fma_packed_f32x2(
                                    val_pair,
                                    score_pair,
                                    old_acc_pair,
                                )
                            else:
                                acc_pair = cute.arch.add_packed_f32x2(
                                    old_acc_pair,
                                    val_pair,
                                )
                            acc[2 * pair_i] = acc_pair[0]
                            acc[2 * pair_i + 1] = acc_pair[1]

                out_regs = cute.make_rmem_tensor(
                    (BF16_HIDDEN_PER_THREAD,),
                    cutlass.BFloat16,
                )
                out_regs.store(acc.load().to(cutlass.BFloat16))
                out_row = reduced_output[token_idx, None]
                out_tile = cute.local_tile(
                    out_row,
                    (BF16_HIDDEN_PER_THREAD,),
                    (
                        base_h // Int32(BF16_HIDDEN_PER_THREAD),
                    ),
                )
                out_aligned_iter = cute.make_ptr(
                    out_tile.element_type,
                    out_tile.iterator.toint(),
                    AddressSpace.gmem,
                    assumed_align=16,
                )
                out_tile = cute.make_tensor(
                    out_aligned_iter, out_tile.layout
                )
                cute.copy(
                    copy_atom_bf16_vec,
                    cute.coalesce(out_regs),
                    cute.coalesce(out_tile),
                )
                base_h = base_h + Int32(
                    PERSISTENT_THREADS * BF16_HIDDEN_PER_THREAD
                )
        cute.arch.barrier(
            barrier_id=0,
            number_of_threads=PERSISTENT_THREADS,
        )
        if tid == Int32(0):
            if token_idx >= Int32(0):
                remaining_slot[0] = remaining_slot[0] - Int32(1)
        cute.arch.barrier(
            barrier_id=0,
            number_of_threads=PERSISTENT_THREADS,
        )


def _persistent_done_words(tokens: int, blocks: int) -> int:
    """Int32 words of the per-CTA done bitmask (one bit per owned token)."""

    tokens_per_block = (tokens + blocks - 1) // blocks
    return max(1, (tokens_per_block + 31) // 32)


def _validate_tensors(
    combine_output: torch.Tensor,
    reduced_output: torch.Tensor,
    topk_score: Optional[torch.Tensor] = None,
    topk_idx: Optional[torch.Tensor] = None,
) -> Tuple[int, int, int]:
    if combine_output.dim() != 3:
        raise ValueError(
            f"combine_output must have shape (T, K, H), got "
            f"{tuple(combine_output.shape)}."
        )
    if reduced_output.dim() != 2:
        raise ValueError(
            f"reduced_output must have shape (T, H), got "
            f"{tuple(reduced_output.shape)}."
        )
    if combine_output.dtype != torch.bfloat16:
        raise TypeError(f"combine_output must be BF16, got {combine_output.dtype}.")
    if reduced_output.dtype != torch.bfloat16:
        raise TypeError(f"reduced_output must be BF16, got {reduced_output.dtype}.")
    if not combine_output.is_cuda or not reduced_output.is_cuda:
        raise ValueError("combine_output and reduced_output must be CUDA tensors.")
    if combine_output.device != reduced_output.device:
        raise ValueError("combine_output and reduced_output must share a device.")

    tokens, num_topk, hidden = map(int, combine_output.shape)
    if tokens <= 0 or num_topk <= 0 or hidden <= 0:
        raise ValueError(f"combine_output dimensions must be positive: {combine_output.shape}.")
    if tuple(reduced_output.shape) != (tokens, hidden):
        raise ValueError(
            f"reduced_output shape must be {(tokens, hidden)}, got "
            f"{tuple(reduced_output.shape)}."
        )
    if hidden % BF16_HIDDEN_PER_THREAD != 0:
        raise ValueError(
            f"hidden ({hidden}) must be divisible by {BF16_HIDDEN_PER_THREAD}."
        )
    if combine_output.stride(-1) != 1 or reduced_output.stride(-1) != 1:
        raise ValueError("top-k reduction requires contiguous hidden dimensions.")
    if combine_output.stride(-2) % BF16_HIDDEN_PER_THREAD != 0:
        raise ValueError("combine_output top-k rows must preserve 16-byte alignment.")
    if reduced_output.stride(0) % BF16_HIDDEN_PER_THREAD != 0:
        raise ValueError("reduced_output rows must preserve 16-byte alignment.")

    if topk_score is not None:
        if topk_score.shape != (tokens, num_topk):
            raise ValueError(
                f"topk_score shape must be {(tokens, num_topk)}, got "
                f"{tuple(topk_score.shape)}."
            )
        if topk_score.dtype != torch.float32 or not topk_score.is_cuda:
            raise TypeError("topk_score must be a CUDA FP32 tensor.")
        if topk_score.device != combine_output.device:
            raise ValueError("topk_score must share combine_output's device.")
    if topk_idx is not None:
        if tuple(topk_idx.shape) != (tokens, num_topk):
            raise ValueError(
                f"topk_idx shape must be {(tokens, num_topk)}, got "
                f"{tuple(topk_idx.shape)}."
            )
        if topk_idx.dtype not in (torch.int32, torch.int64) or not topk_idx.is_cuda:
            raise TypeError("topk_idx must be a CUDA int32/int64 tensor.")
        if topk_idx.device != combine_output.device:
            raise ValueError("topk_idx must share combine_output's device.")
    return tokens, num_topk, hidden


def _infer_assumed_align(tensor: torch.Tensor, max_align: int = 16) -> int:
    ptr = int(tensor.data_ptr())
    for align in (16, 8, 4, 2, 1):
        if align <= max_align and ptr % align == 0:
            return align
    return 1


def _to_cute_tensor(tensor: torch.Tensor) -> cute.Tensor:
    cute_tensor = cutlass_torch.from_dlpack(
        tensor, assumed_align=_infer_assumed_align(tensor)
    )
    leading_dim = cutlass_torch.get_leading_dim(tensor)
    return cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)


def topk_idx_to_cute(topk_idx: Optional[torch.Tensor]) -> Optional[cute.Tensor]:
    """Wrap top-k ids with element-size alignment.

    The kernels only issue scalar loads of ``topk_idx``, so element alignment
    is sufficient and also holds for any row-chunk view of the tensor (the
    chunked TP K3 launches reuse one compiled kernel across chunks).
    """

    if topk_idx is None:
        return None
    cute_tensor = cutlass_torch.from_dlpack(
        topk_idx, assumed_align=topk_idx.element_size()
    )
    leading_dim = cutlass_torch.get_leading_dim(topk_idx)
    return cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)


def compile_topk_reduce(
    combine_output: torch.Tensor,
    reduced_output: torch.Tensor,
    topk_score: Optional[torch.Tensor] = None,
    *,
    topk_idx: Optional[torch.Tensor] = None,
    threads: int = BF16_VECTOR_THREADS,
    stream: Optional[cuda.CUstream] = None,
    enable_iket: bool = False,
):
    """Compile the shape-specialized BF16 top-k reduction launcher.

    Pass ``topk_idx`` whenever a valid token can have a negative (unrouted)
    slot; such slots are then excluded instead of reading stale rows. The
    returned plan is ``(compiled, combine, reduced, score, stream)``, plus the
    ``topk_idx`` CuTe tensor as a sixth element when ``topk_idx`` is given
    (runtime keyword ``topk_idx_cute``).
    """
    tokens, num_topk, hidden = _validate_tensors(
        combine_output, reduced_output, topk_score, topk_idx
    )
    if threads <= 0:
        raise ValueError(f"threads must be positive, got {threads}.")
    if stream is None:
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    combine_cute = _to_cute_tensor(combine_output)
    reduced_cute = _to_cute_tensor(reduced_output)
    topk_score_cute = _to_cute_tensor(topk_score) if topk_score is not None else None
    topk_idx_cute = topk_idx_to_cute(topk_idx)
    hidden_blocks = (
        hidden + threads * BF16_HIDDEN_PER_THREAD - 1
    ) // (threads * BF16_HIDDEN_PER_THREAD)
    launch_grid = [hidden_blocks, tokens, 1]

    @cute.jit
    def _launcher(
        combine_cute: cute.Tensor,
        reduced_cute: cute.Tensor,
        topk_score_cute: Optional[cute.Tensor],
        stream: cuda.CUstream,
        topk_idx_cute: Optional[cute.Tensor] = None,
    ):
        topk_reduce_bf16_vec_kernel(
            combine_cute,
            topk_score_cute,
            reduced_cute,
            num_topk=num_topk,
            hidden=hidden,
            store_dtype="bf16",
            topk_idx=topk_idx_cute,
        ).launch(
            grid=launch_grid,
            block=[threads, 1, 1],
            stream=stream,
        )

    compile_kwargs = {}
    if enable_iket:
        compile_kwargs["options"] = "iket"
    compiled = cute.compile(
        _launcher,
        combine_cute,
        reduced_cute,
        topk_score_cute,
        stream,
        topk_idx_cute,
        **compile_kwargs,
    )
    plan = (compiled, combine_cute, reduced_cute, topk_score_cute, stream)
    return plan + (topk_idx_cute,) if topk_idx is not None else plan


def compile_gated_topk_reduce(
    combine_output: torch.Tensor,
    reduced_output: torch.Tensor,
    ready_flags: torch.Tensor,
    topk_score: Optional[torch.Tensor] = None,
    *,
    topk_idx: Optional[torch.Tensor] = None,
    threads: int = BF16_VECTOR_THREADS,
    stream: Optional[cuda.CUstream] = None,
):
    """Compile a single-CTA readiness gate followed by regular parallel K3.

    With ``topk_idx``, negative slots are neither waited on nor reduced, and
    the plan gains the ``topk_idx`` CuTe tensor as a seventh element (runtime
    keyword ``topk_idx_cute``).
    """

    tokens, num_topk, hidden = _validate_tensors(
        combine_output, reduced_output, topk_score, topk_idx
    )
    if (
        ready_flags.dtype != torch.int32
        or not ready_flags.is_cuda
        or tuple(ready_flags.shape) != (tokens, num_topk)
    ):
        raise TypeError(
            "ready_flags must be a CUDA int32 tensor with shape "
            f"{(tokens, num_topk)}."
        )
    if ready_flags.device != combine_output.device:
        raise ValueError(
            "ready_flags and combine_output must share a device."
        )
    if threads <= 0:
        raise ValueError(f"threads must be positive, got {threads}.")
    if stream is None:
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    combine_cute = _to_cute_tensor(combine_output)
    reduced_cute = _to_cute_tensor(reduced_output)
    ready_flags_cute = _to_cute_tensor(ready_flags)
    topk_score_cute = (
        _to_cute_tensor(topk_score) if topk_score is not None else None
    )
    topk_idx_cute = topk_idx_to_cute(topk_idx)
    hidden_blocks = (
        hidden + threads * BF16_HIDDEN_PER_THREAD - 1
    ) // (threads * BF16_HIDDEN_PER_THREAD)

    @cute.jit
    def _launcher(
        combine_cute: cute.Tensor,
        reduced_cute: cute.Tensor,
        ready_flags_cute: cute.Tensor,
        topk_score_cute: Optional[cute.Tensor],
        stream: cuda.CUstream,
        topk_idx_cute: Optional[cute.Tensor] = None,
    ):
        wait_all_topk_ready_kernel(
            ready_flags_cute,
            total_flags=tokens * num_topk,
            topk_idx=topk_idx_cute,
            num_topk=num_topk,
        ).launch(
            grid=[1, 1, 1],
            block=[READY_GATE_THREADS, 1, 1],
            stream=stream,
        )
        topk_reduce_bf16_vec_kernel(
            combine_cute,
            topk_score_cute,
            reduced_cute,
            num_topk=num_topk,
            hidden=hidden,
            store_dtype="bf16",
            topk_idx=topk_idx_cute,
        ).launch(
            grid=[hidden_blocks, tokens, 1],
            block=[threads, 1, 1],
            stream=stream,
        )

    compiled = cute.compile(
        _launcher,
        combine_cute,
        reduced_cute,
        ready_flags_cute,
        topk_score_cute,
        stream,
        topk_idx_cute,
    )
    plan = (
        compiled,
        combine_cute,
        reduced_cute,
        ready_flags_cute,
        topk_score_cute,
        stream,
    )
    return plan + (topk_idx_cute,) if topk_idx is not None else plan


def compile_persistent_topk_reduce(
    combine_output: torch.Tensor,
    reduced_output: torch.Tensor,
    ready_flags: torch.Tensor,
    work_counter: torch.Tensor,
    topk_score: Optional[torch.Tensor] = None,
    *,
    blocks: int,
    topk_idx: Optional[torch.Tensor] = None,
    threads: int = PERSISTENT_THREADS,
    stream: Optional[cuda.CUstream] = None,
):
    """Compile the ready-driven persistent top-k reducer.

    With ``topk_idx``, negative slots are neither waited on nor reduced, and
    the plan gains the ``topk_idx`` CuTe tensor as an eighth element (runtime
    keyword ``topk_idx_cute``).
    """

    tokens, num_topk, hidden = _validate_tensors(
        combine_output, reduced_output, topk_score, topk_idx
    )
    if (
        work_counter.dtype != torch.int32
        or not work_counter.is_cuda
        or work_counter.numel() != 1
    ):
        raise TypeError(
            "work_counter must be a one-element CUDA int32 tensor."
        )
    if work_counter.device != combine_output.device:
        raise ValueError(
            "work_counter and combine_output must share a device."
        )
    if (
        ready_flags.dtype != torch.int32
        or not ready_flags.is_cuda
        or tuple(ready_flags.shape) != (tokens, num_topk)
    ):
        raise TypeError(
            "ready_flags must be a CUDA int32 tensor with shape "
            f"{(tokens, num_topk)}."
        )
    if ready_flags.device != combine_output.device:
        raise ValueError(
            "ready_flags and combine_output must share a device."
        )
    if threads <= 0 or threads % 32 != 0:
        raise ValueError(
            f"threads must be a positive multiple of 32, got {threads}."
        )
    if blocks <= 0:
        raise ValueError(f"blocks must be positive, got {blocks}.")
    if stream is None:
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    combine_cute = _to_cute_tensor(combine_output)
    reduced_cute = _to_cute_tensor(reduced_output)
    ready_flags_cute = _to_cute_tensor(ready_flags)
    work_counter_cute = _to_cute_tensor(work_counter)
    topk_score_cute = (
        _to_cute_tensor(topk_score) if topk_score is not None else None
    )
    topk_idx_cute = topk_idx_to_cute(topk_idx)

    @cute.jit
    def _launcher(
        combine_cute: cute.Tensor,
        reduced_cute: cute.Tensor,
        ready_flags_cute: cute.Tensor,
        work_counter_cute: cute.Tensor,
        topk_score_cute: Optional[cute.Tensor],
        stream: cuda.CUstream,
        topk_idx_cute: Optional[cute.Tensor] = None,
    ):
        topk_reduce_bf16_persistent_kernel(
            combine_cute,
            topk_score_cute,
            reduced_cute,
            ready_flags_cute,
            work_counter_cute,
            num_topk=num_topk,
            tokens=tokens,
            hidden=hidden,
            blocks=blocks,
            topk_idx=topk_idx_cute,
        ).launch(
            grid=[blocks, 1, 1],
            block=[threads, 1, 1],
            stream=stream,
        )

    compiled = cute.compile(
        _launcher,
        combine_cute,
        reduced_cute,
        ready_flags_cute,
        work_counter_cute,
        topk_score_cute,
        stream,
        topk_idx_cute,
    )
    plan = (
        compiled,
        combine_cute,
        reduced_cute,
        ready_flags_cute,
        work_counter_cute,
        topk_score_cute,
        stream,
    )
    return plan + (topk_idx_cute,) if topk_idx is not None else plan


def launch_compiled_topk_reduce(
    compiled,
    combine_cute: cute.Tensor,
    reduced_cute: cute.Tensor,
    topk_score_cute: Optional[cute.Tensor],
    stream: cuda.CUstream,
    topk_idx_cute: Optional[cute.Tensor] = None,
    *,
    synchronize: bool = False,
) -> None:
    runtime_kwargs = dict(
        combine_cute=combine_cute,
        reduced_cute=reduced_cute,
        topk_score_cute=topk_score_cute,
        stream=stream,
    )
    if topk_idx_cute is not None:
        runtime_kwargs["topk_idx_cute"] = topk_idx_cute
    compiled(**runtime_kwargs)
    if synchronize:
        torch.cuda.synchronize()


def run_topk_reduce(
    combine_output: torch.Tensor,
    reduced_output: torch.Tensor,
    topk_score: Optional[torch.Tensor] = None,
    *,
    topk_idx: Optional[torch.Tensor] = None,
    threads: int = BF16_VECTOR_THREADS,
    stream: Optional[cuda.CUstream] = None,
    synchronize: bool = False,
) -> None:
    plan = compile_topk_reduce(
        combine_output,
        reduced_output,
        topk_score,
        topk_idx=topk_idx,
        threads=threads,
        stream=stream,
    )
    launch_compiled_topk_reduce(*plan, synchronize=synchronize)


__all__ = [
    "compile_persistent_topk_reduce",
    "compile_topk_reduce",
    "launch_compiled_topk_reduce",
    "run_topk_reduce",
    "topk_idx_to_cute",
    "topk_reduce_bf16_persistent_kernel",
    "topk_reduce_bf16_vec_kernel",
]
