# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Production K3 reduction for the opt-in owner-local BF16 combine path.

K2 writes one BF16 partial per source token and expert-owner rank. The
partial of owner ``r`` lives in ``combine_output[token, s]`` where ``s`` is the
first (lowest) top-k slot of the token routed to ``r``; distinct owners of one
token have disjoint slot sets, so the slot is unique per (token, owner) and any
EP size fits the ``[tokens, topk, hidden]`` buffer (at most ``min(topk, EP)``
partials per token). A graph-ordered one-CTA finalizer supplies the cross-rank
visibility boundary, then this vector K3 widens selected owner partials to
FP32, sums them in ascending owner order, and returns BF16. This intentionally
adds one BF16 rounding point relative to the ordinary top-k-slot reduction.

``scattered_owner_mask``: owners whose partials are delivered by a
stream-ordered copy before K3 (p2p_split cross-NUMA owners, written by the
xnuma scatter) instead of a peer store plus ready flag; K3 does not wait on
their flags. ``local_partial_owner_mask``: owners that returned their route
rows unreduced (``combine_output[token, slot]``, p2p_split forwarder-side owner
combine for the same-NUMA owners); K3 forms their partial itself, FP32 sum
in ascending slot order rounded to BF16 (the owner's contract), so the result
is bit-identical to the owner-side reduction.
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda
import torch

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Float32, Int32

from .moe_utils import spin_wait


REDUCE_THREADS = 512
REDUCE_HIDDEN_PER_THREAD = 8
_UNUSED_READY_FLAGS: list = []


def _to_cute_tensor(
    tensor: torch.Tensor, *, assumed_align: int = 16
) -> cute.Tensor:
    result = cutlass_torch.from_dlpack(tensor, assumed_align=assumed_align)
    return result.mark_layout_dynamic(
        leading_dim=cutlass_torch.get_leading_dim(tensor)
    )


@cute.kernel
def rank_partial_reduce_bf16_kernel(
    combine_output: cute.Tensor,
    ready_flags: cute.Tensor,
    reduced_output: cute.Tensor,
    topk_idx: cute.Tensor,
    world_size: cutlass.Constexpr[int],
    num_topk: cutlass.Constexpr[int],
    num_experts_per_rank: cutlass.Constexpr[int],
    tokens: cutlass.Constexpr[int],
    hidden: cutlass.Constexpr[int],
    hidden_blocks: cutlass.Constexpr[int],
    scattered_owner_mask: cutlass.Constexpr[int],
    local_partial_owner_mask: cutlass.Constexpr[int],
):
    linear_block_idx, _, _ = cute.arch.block_idx()
    hidden_block = linear_block_idx % Int32(hidden_blocks)
    token_idx = linear_block_idx // Int32(hidden_blocks)
    tid = cute.arch.thread_idx()[0]
    block_dim = cute.arch.block_dim()[0]

    # owner_slot[r]: first top-k slot routed to owner r (-1: no route), i.e.
    # where owner r stored this token's partial.
    owner_slot = cute.make_rmem_tensor((world_size,), Int32)
    slot_owner = cute.make_rmem_tensor((num_topk,), Int32)
    for rank in cutlass.range_constexpr(world_size):
        owner_slot[rank] = Int32(-1)
    for rslot in cutlass.range_constexpr(num_topk):
        slot = num_topk - 1 - rslot
        slot_owner[slot] = Int32(-1)
        expert = Int32(topk_idx[token_idx, Int32(slot)])
        if expert >= Int32(0):
            owner = expert // Int32(num_experts_per_rank)
            slot_owner[slot] = owner
            for rank in cutlass.range_constexpr(world_size):
                if owner == Int32(rank):
                    owner_slot[rank] = Int32(slot)

    expected_epoch = ready_flags[Int32(tokens), Int32(0)]
    if tid == Int32(0):
        for rank in cutlass.range_constexpr(world_size):
            if cutlass.const_expr(
                not ((scattered_owner_mask | local_partial_owner_mask) >> rank) & 1
            ):
                if owner_slot[rank] >= Int32(0):
                    spin_wait(
                        ready_flags.iterator
                        + token_idx * Int32(world_size)
                        + Int32(rank),
                        lambda value: value == expected_epoch,
                        fail_sleep_cycles=200,
                    )
    cute.arch.sync_threads()

    hidden_base = (
        hidden_block * block_dim * Int32(REDUCE_HIDDEN_PER_THREAD) + tid
    )
    if hidden_base < Int32(hidden):
        for elem in cutlass.range_constexpr(REDUCE_HIDDEN_PER_THREAD):
            hidden_idx = hidden_base + Int32(elem) * block_dim
            if hidden_idx < Int32(hidden):
                value = Float32(0.0)
                for rank in cutlass.range_constexpr(world_size):
                    if owner_slot[rank] >= Int32(0):
                        if cutlass.const_expr((local_partial_owner_mask >> rank) & 1):
                            partial = Float32(0.0)
                            for slot in cutlass.range_constexpr(num_topk):
                                if slot_owner[slot] == Int32(rank):
                                    partial += Float32(
                                        combine_output[
                                            token_idx, Int32(slot), hidden_idx
                                        ]
                                    )
                            value += Float32(partial.to(cutlass.BFloat16))
                        else:
                            value += Float32(
                                combine_output[
                                    token_idx, owner_slot[rank], hidden_idx
                                ]
                            )
                reduced_output[token_idx, hidden_idx] = value.to(
                    cutlass.BFloat16
                )


VEC = 8  # BF16 values per 128-bit access (vectorized p2p_split variant)


@cute.jit
def _load_vec(row, base_h, regs):
    """regs[0:8] = row[base_h:base_h + 8] (one 128-bit load; 16-B aligned)."""
    tile = cute.local_tile(row, (VEC,), (base_h // Int32(VEC),))
    tile = cute.make_tensor(
        cute.make_ptr(tile.element_type, tile.iterator.toint(), AddressSpace.gmem, assumed_align=16),
        tile.layout,
    )
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
    cute.copy(atom, cute.coalesce(tile), cute.coalesce(regs))


@cute.kernel
def rank_partial_reduce_bf16_vec_kernel(
    combine_output: cute.Tensor,
    ready_flags: cute.Tensor,
    reduced_output: cute.Tensor,
    topk_idx: cute.Tensor,
    world_size: cutlass.Constexpr[int],
    num_topk: cutlass.Constexpr[int],
    num_experts_per_rank: cutlass.Constexpr[int],
    tokens: cutlass.Constexpr[int],
    hidden: cutlass.Constexpr[int],
    scattered_owner_mask: cutlass.Constexpr[int],
    local_partial_owner_mask: cutlass.Constexpr[int],
):
    """``rank_partial_reduce_bf16_kernel`` with one thread per 8 contiguous
    hidden values (128-bit loads / store, one CTA per token). Every element
    sees the same FP32 additions in the same order (owners ascending; a
    locally formed owner partial sums its slots ascending and rounds to BF16
    first), so the output bits are identical."""
    token_idx, _, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]

    owner_slot = cute.make_rmem_tensor((world_size,), Int32)
    slot_owner = cute.make_rmem_tensor((num_topk,), Int32)
    for rank in cutlass.range_constexpr(world_size):
        owner_slot[rank] = Int32(-1)
    for rslot in cutlass.range_constexpr(num_topk):
        slot = num_topk - 1 - rslot
        slot_owner[slot] = Int32(-1)
        expert = Int32(topk_idx[token_idx, Int32(slot)])
        if expert >= Int32(0):
            owner = expert // Int32(num_experts_per_rank)
            slot_owner[slot] = owner
            for rank in cutlass.range_constexpr(world_size):
                if owner == Int32(rank):
                    owner_slot[rank] = Int32(slot)

    if cutlass.const_expr((scattered_owner_mask | local_partial_owner_mask) != (1 << world_size) - 1):
        expected_epoch = ready_flags[Int32(tokens), Int32(0)]
        if tid == Int32(0):
            for rank in cutlass.range_constexpr(world_size):
                if cutlass.const_expr(
                    not ((scattered_owner_mask | local_partial_owner_mask) >> rank) & 1
                ):
                    if owner_slot[rank] >= Int32(0):
                        spin_wait(
                            ready_flags.iterator
                            + token_idx * Int32(world_size)
                            + Int32(rank),
                            lambda value: value == expected_epoch,
                            fail_sleep_cycles=200,
                        )
        cute.arch.sync_threads()

    base_h = tid * Int32(VEC)
    if base_h < Int32(hidden):
        acc = cute.make_rmem_tensor((VEC,), Float32)
        acc.fill(Float32(0.0))
        regs = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)
        part = cute.make_rmem_tensor((VEC,), Float32)
        for rank in cutlass.range_constexpr(world_size):
            if owner_slot[rank] >= Int32(0):
                if cutlass.const_expr((local_partial_owner_mask >> rank) & 1):
                    part.fill(Float32(0.0))
                    for slot in cutlass.range_constexpr(num_topk):
                        if slot_owner[slot] == Int32(rank):
                            _load_vec(combine_output[token_idx, Int32(slot), None], base_h, regs)
                            for i in cutlass.range_constexpr(VEC):
                                part[i] = part[i] + Float32(regs[i])
                    for i in cutlass.range_constexpr(VEC):
                        acc[i] = acc[i] + Float32(part[i].to(cutlass.BFloat16))
                else:
                    _load_vec(combine_output[token_idx, owner_slot[rank], None], base_h, regs)
                    for i in cutlass.range_constexpr(VEC):
                        acc[i] = acc[i] + Float32(regs[i])
        out = cute.make_rmem_tensor((VEC,), cutlass.BFloat16)
        out.store(acc.load().to(cutlass.BFloat16))
        tile = cute.local_tile(reduced_output[token_idx, None], (VEC,), (base_h // Int32(VEC),))
        tile = cute.make_tensor(
            cute.make_ptr(tile.element_type, tile.iterator.toint(), AddressSpace.gmem, assumed_align=16),
            tile.layout,
        )
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
        cute.copy(atom, cute.coalesce(out), cute.coalesce(tile))


def compile_rank_local_combine(
    combine_output: torch.Tensor,
    ready_flags: torch.Tensor,
    reduced_output: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    world_size: int,
    num_experts_per_rank: int,
    stream: cuda.CUstream,
    scattered_owner_mask: int = 0,
    local_partial_owner_mask: int = 0,
) -> tuple[Any, dict[str, Any]]:
    """Compile the owner-partial K3 reduction for one fixed problem shape.

    ``scattered_owner_mask``: owner ranks whose partials a stream-ordered
    copy (the p2p_split scatter) wrote before K3; their flags are not waited.
    """

    if combine_output.dtype != torch.bfloat16 or combine_output.ndim != 3:
        raise TypeError("rank-local combine_output must be a 3-D BF16 tensor")
    if ready_flags is None:
        # Every owner is scattered or formed locally: no flag is waited on.
        if (scattered_owner_mask | local_partial_owner_mask) != (1 << world_size) - 1:
            raise ValueError("rank-local K3 without ready flags must not wait on any owner")
        ready_flags = torch.zeros(
            (reduced_output.shape[0] + 1, world_size), dtype=torch.int32,
            device=reduced_output.device,
        )
        _UNUSED_READY_FLAGS.append(ready_flags)  # outlives the compiled K3
    if ready_flags.dtype != torch.int32 or ready_flags.ndim != 2:
        raise TypeError("rank-local ready_flags must be a 2-D Int32 tensor")
    if reduced_output.dtype != torch.bfloat16 or reduced_output.ndim != 2:
        raise TypeError("rank-local reduced_output must be a 2-D BF16 tensor")

    tokens, hidden = map(int, reduced_output.shape)
    num_topk = int(combine_output.shape[1])
    if tuple(combine_output.shape) != (tokens, num_topk, hidden):
        raise ValueError("rank-local combine_output shape does not match output")
    if tuple(ready_flags.shape) != (tokens + 1, world_size):
        raise ValueError("rank-local ready_flags shape does not match EP geometry")
    if tuple(topk_ids.shape) != (tokens, num_topk):
        raise ValueError("rank-local topk_ids shape does not match EP geometry")
    if not 0 < world_size <= 32 or num_topk <= 0 or num_experts_per_rank <= 0:
        raise ValueError("invalid rank-local owner geometry")
    if not 0 <= scattered_owner_mask < (1 << world_size):
        raise ValueError("invalid rank-local scattered owner mask")
    if not 0 <= local_partial_owner_mask < (1 << world_size) or (
        scattered_owner_mask & local_partial_owner_mask
    ):
        raise ValueError("invalid rank-local local-partial owner mask")

    combine_cute = _to_cute_tensor(combine_output)
    ready_cute = _to_cute_tensor(ready_flags, assumed_align=4)
    reduced_cute = _to_cute_tensor(reduced_output)
    topk_cute = _to_cute_tensor(topk_ids)
    hidden_blocks = (
        hidden + REDUCE_THREADS * REDUCE_HIDDEN_PER_THREAD - 1
    ) // (REDUCE_THREADS * REDUCE_HIDDEN_PER_THREAD)

    # p2p_split owner masks: the vectorized variant (128-bit accesses, one CTA
    # per token); the EP4 rank-local path keeps the strided scalar kernel.
    vectorized = bool(scattered_owner_mask or local_partial_owner_mask) and (
        hidden % VEC == 0 and hidden // VEC <= 1024
        and combine_output.stride(1) % VEC == 0 and reduced_output.stride(0) % VEC == 0
        and int(combine_output.data_ptr()) % 16 == 0 and int(reduced_output.data_ptr()) % 16 == 0
    )
    vec_threads = (hidden // VEC + 31) // 32 * 32

    @cute.jit
    def _launcher(
        combine_cute: cute.Tensor,
        ready_cute: cute.Tensor,
        reduced_cute: cute.Tensor,
        topk_cute: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(vectorized):
            rank_partial_reduce_bf16_vec_kernel(
                combine_cute,
                ready_cute,
                reduced_cute,
                topk_cute,
                world_size=world_size,
                num_topk=num_topk,
                num_experts_per_rank=num_experts_per_rank,
                tokens=tokens,
                hidden=hidden,
                scattered_owner_mask=int(scattered_owner_mask),
                local_partial_owner_mask=int(local_partial_owner_mask),
            ).launch(
                grid=[tokens, 1, 1],
                block=[vec_threads, 1, 1],
                stream=stream,
            )
        else:
            rank_partial_reduce_bf16_kernel(
                combine_cute,
                ready_cute,
                reduced_cute,
                topk_cute,
                world_size=world_size,
                num_topk=num_topk,
                num_experts_per_rank=num_experts_per_rank,
                tokens=tokens,
                hidden=hidden,
                hidden_blocks=hidden_blocks,
                scattered_owner_mask=int(scattered_owner_mask),
                local_partial_owner_mask=int(local_partial_owner_mask),
            ).launch(
                grid=[tokens * hidden_blocks, 1, 1],
                block=[REDUCE_THREADS, 1, 1],
                stream=stream,
            )

    compiled = cute.compile(
        _launcher,
        combine_cute,
        ready_cute,
        reduced_cute,
        topk_cute,
        stream,
    )
    runtime = dict(
        combine_cute=combine_cute,
        ready_cute=ready_cute,
        reduced_cute=reduced_cute,
        topk_cute=topk_cute,
        stream=stream,
    )
    return compiled, runtime


__all__ = ["compile_rank_local_combine", "rank_partial_reduce_bf16_kernel",
           "rank_partial_reduce_bf16_vec_kernel"]
