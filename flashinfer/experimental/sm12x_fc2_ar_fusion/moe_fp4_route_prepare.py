# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""FC2 IPC initialization fused into existing metadata JIT bodies."""

import torch
import triton
import triton.language as tl
from flashinfer.utils import ceil_div
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton import (
    DECODE_BLOCK_N,
    PREFILL_FUSED_PREFIX_MAX_EXPERTS,
    NVFP4_SF_M_ALIGN,
    Nvfp4DecodeRouteMetaWorkspace,
    _overlaps,
    _validate_worklist,
    _validate_route_meta_workspace,
    make_nvfp4_route_meta_workspace,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_route_meta import (
    count_expert_kernel as _count_expert_kernel,
    count_routes_kernel as _count_routes_kernel,
    prefix_cursor_kernel as _prefix_cursor_kernel,
    route_assign_decode_kernel as _route_assign_decode_kernel,
    route_assign_kernel as _route_assign_kernel,
    worklist_kernel as _worklist_kernel,
)

FC2_AR_PREP_BLOCK = 2048


def _fc2_ar_workspace(prepare_fc2_ar, workspace):
    if type(prepare_fc2_ar) is not bool:
        raise TypeError("prepare_fc2_ar must be bool")
    if not prepare_fc2_ar:
        if workspace is not None:
            raise ValueError("fc2_ar_workspace requires prepare_fc2_ar=True")
        return None
    from .moe_fp4_fc2_ar_fusion import Nvfp4Fc2ArFusionWorkspace

    if not isinstance(workspace, Nvfp4Fc2ArFusionWorkspace):
        raise TypeError("prepare_fc2_ar requires Nvfp4Fc2ArFusionWorkspace")
    return workspace


def _fc2_ar_args(workspace, num_tokens):
    return (
        workspace.routed,
        workspace.completed,
        workspace.ready,
        workspace.epoch,
        num_tokens * workspace.hidden_size,
        workspace.ready.numel(),
        FC2_AR_PREP_BLOCK,
    )


def _launch_worklist(
    offsets, worklist, workcount, bm, num_experts, prep_args=(), *, prep_grid=0
):
    route_grid = 1
    kernel, launch_grid = _worklist_kernel, route_grid
    if prep_args:
        kernel, launch_grid = _worklist_fc2_ar_kernel, max(route_grid, prep_grid)
    kernel[(launch_grid,)](
        *prep_args,
        offsets,
        worklist,
        workcount,
        num_experts,
        worklist.shape[1],
        bm,
        triton.next_power_of_2(num_experts),
    )


def build_nvfp4_worklist(
    offsets,
    worklist,
    workcount,
    bm,
    *,
    total_rows,
    prepare_fc2_ar=False,
    fc2_ar_workspace=None,
    num_tokens=None,
):
    """Build tile metadata, optionally preparing one same-stream FC2 AR invocation."""
    fc2_ar = _fc2_ar_workspace(prepare_fc2_ar, fc2_ar_workspace)
    if (
        offsets.device.type != "cuda"
        or offsets.dtype is not torch.int32
        or offsets.ndim != 1
        or offsets.numel() < 2
        or not offsets.is_contiguous()
        or offsets.data_ptr() % 4
    ):
        raise ValueError(
            "offsets must be a contiguous aligned CUDA int32 expert prefix"
        )
    num_experts = offsets.numel() - 1
    _validate_worklist(worklist, workcount, offsets.device, total_rows, num_experts, bm)
    if any(_overlaps(offsets, value) for value in (worklist, workcount)):
        raise ValueError("worklist outputs must not alias offsets")
    with torch.cuda.device(offsets.device):
        prep_args, prep_grid = (), 0
        if fc2_ar is not None:
            if bm not in (8, 16):
                raise ValueError("FC2 AR worklist requires tile_m=8 or 16")
            fc2_ar._check_route_preparation(
                num_tokens, offsets.device, (offsets, worklist, workcount)
            )
            prep_args = _fc2_ar_args(fc2_ar, num_tokens)
            prep_grid = ceil_div(num_tokens * fc2_ar.hidden_size, FC2_AR_PREP_BLOCK)
        _launch_worklist(
            offsets,
            worklist,
            workcount,
            bm,
            num_experts,
            prep_args,
            prep_grid=prep_grid,
        )
        if fc2_ar is not None:
            fc2_ar._mark_prepared(num_tokens, bm)
    stream = torch.cuda.current_stream(offsets.device)
    for tensor in (offsets, worklist, workcount):
        tensor.record_stream(stream)


@triton.jit
def _prepare_fc2_ar(
    routed,
    completed,
    ready,
    epoch,
    numel: tl.constexpr,
    flags: tl.constexpr,
    block: tl.constexpr,
):
    pid = tl.program_id(0)
    index = pid.to(tl.int64) * block + tl.arange(0, block)
    tl.store(routed + index, 0, mask=index < numel)
    tl.store(completed + index, 0, mask=index < flags)
    if pid == 0:
        previous = tl.atomic_add(epoch, 1, sem="relaxed")
        for begin in range(0, flags, block):
            flag = begin + tl.arange(0, block)
            tl.store(ready + flag, previous, mask=flag < flags)


@triton.jit
def _worklist_fc2_ar_kernel(
    routed,
    completed,
    ready,
    epoch,
    numel: tl.constexpr,
    flags: tl.constexpr,
    block: tl.constexpr,
    offsets,
    worklist,
    workcount,
    num_experts: tl.constexpr,
    capacity: tl.constexpr,
    bm: tl.constexpr,
    block_e: tl.constexpr,
):
    if tl.program_id(0) == 0:
        _worklist_kernel(
            offsets, worklist, workcount, num_experts, capacity, bm, block_e
        )
    _prepare_fc2_ar(routed, completed, ready, epoch, numel, flags, block)


@triton.jit
def _route_assign_fc2_ar_kernel(
    routed,
    completed,
    ready,
    epoch,
    numel: tl.constexpr,
    flags: tl.constexpr,
    block: tl.constexpr,
    topk_ids,
    topk_weights,
    offsets,
    expert_cursor,
    token_map,
    token_weights,
    dst_rows,
    scale_dst_rows,
    total_pairs: tl.constexpr,
    top_k: tl.constexpr,
    scale_align: tl.constexpr,
    block_n: tl.constexpr,
    has_padding: tl.constexpr,
    num_experts: tl.constexpr,
):
    if tl.program_id(0) * block_n < total_pairs:
        _route_assign_kernel(
            topk_ids,
            topk_weights,
            offsets,
            expert_cursor,
            token_map,
            token_weights,
            dst_rows,
            scale_dst_rows,
            total_pairs,
            top_k,
            scale_align,
            block_n,
            has_padding,
            num_experts,
        )
    _prepare_fc2_ar(routed, completed, ready, epoch, numel, flags, block)


@triton.jit
def _route_assign_decode_fc2_ar_kernel(
    routed,
    completed,
    ready,
    epoch,
    numel: tl.constexpr,
    flags: tl.constexpr,
    block: tl.constexpr,
    route_programs: tl.constexpr,
    topk_ids,
    topk_weights,
    offsets,
    token_map,
    token_weights,
    dst_rows,
    scale_dst_rows,
    scale_out,
    total_pairs: tl.constexpr,
    top_k: tl.constexpr,
    num_experts: tl.constexpr,
    scale_align: tl.constexpr,
    block_n: tl.constexpr,
    total_scale: tl.constexpr,
    padded_rows: tl.constexpr,
    s_som: tl.constexpr,
    s_sok: tl.constexpr,
    has_padding: tl.constexpr,
    worklist=None,
    workcount=None,
    worklist_bm: tl.constexpr = 0,
    worklist_capacity: tl.constexpr = 0,
    block_e: tl.constexpr = 0,
):
    if tl.program_id(0) < route_programs:
        _route_assign_decode_kernel(
            topk_ids,
            topk_weights,
            offsets,
            token_map,
            token_weights,
            dst_rows,
            scale_dst_rows,
            scale_out,
            total_pairs,
            top_k,
            num_experts,
            scale_align,
            block_n,
            total_scale,
            padded_rows,
            s_som,
            s_sok,
            has_padding,
            worklist,
            workcount,
            worklist_bm,
            worklist_capacity,
            block_e,
        )
    _prepare_fc2_ar(routed, completed, ready, epoch, numel, flags, block)


def _route_meta(
    topk_ids,
    topk_weights,
    num_experts,
    workspace,
    scale_out=None,
    worklist_bm=None,
    fc2_ar=None,
):
    top_k, total_pairs = topk_ids.shape[1], topk_ids.numel()
    prep_args = () if fc2_ar is None else _fc2_ar_args(fc2_ar, int(topk_ids.shape[0]))
    prep_grid = (
        0
        if fc2_ar is None
        else ceil_div(int(topk_ids.shape[0]) * fc2_ar.hidden_size, FC2_AR_PREP_BLOCK)
    )
    # Prepare in the final worklist launch so each invocation advances the epoch once.
    defer_prepare = (
        worklist_bm is not None and num_experts > PREFILL_FUSED_PREFIX_MAX_EXPERTS
    )
    worklist_args = {}
    if worklist_bm is not None and num_experts <= PREFILL_FUSED_PREFIX_MAX_EXPERTS:
        worklist_args = dict(
            worklist=workspace.worklist,
            workcount=workspace.workcount,
            worklist_bm=worklist_bm,
            worklist_capacity=workspace.worklist.shape[1],
        )
    if total_pairs <= DECODE_BLOCK_N:
        total_scale = 0 if scale_out is None else scale_out.numel()
        route_grid = max(
            num_experts, total_pairs, ceil_div(total_scale, DECODE_BLOCK_N)
        )
        kernel, launch_grid, extra = _route_assign_decode_kernel, route_grid, ()
        if prep_args and not defer_prepare:
            kernel, extra = _route_assign_decode_fc2_ar_kernel, (*prep_args, route_grid)
            launch_grid = max(route_grid, prep_grid)
        kernel[(launch_grid,)](
            *extra,
            topk_ids,
            topk_weights,
            workspace.offsets,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            workspace.token_weights if scale_out is None else scale_out,
            total_pairs,
            top_k,
            num_experts,
            NVFP4_SF_M_ALIGN,
            DECODE_BLOCK_N,
            total_scale,
            1 if scale_out is None else scale_out.shape[0],
            1 if scale_out is None else scale_out.stride(0),
            1 if scale_out is None else scale_out.stride(1),
            True,
            **worklist_args,
            **(
                {"block_e": triton.next_power_of_2(num_experts)}
                if worklist_args
                else {}
            ),
        )
    else:
        block_n = 256
        if num_experts <= PREFILL_FUSED_PREFIX_MAX_EXPERTS:
            workspace.counts.zero_()
            _count_routes_kernel[(ceil_div(total_pairs, block_n),)](
                topk_ids,
                workspace.counts,
                total_pairs,
                block_n,
                True,
                num_experts=num_experts,
                num_warps=4,
            )
            _prefix_cursor_kernel[(1,)](
                workspace.counts,
                workspace.offsets,
                workspace.expert_cursor,
                num_experts,
                triton.next_power_of_2(num_experts),
                **worklist_args,
                num_warps=8,
            )
        else:
            workspace.offsets[:1].zero_()
            _count_expert_kernel[(num_experts,)](
                topk_ids, workspace.counts, total_pairs, block_n
            )
            workspace.offsets[1:] = workspace.counts.cumsum(0)
            workspace.expert_cursor.copy_(workspace.offsets[:-1])
        route_grid = ceil_div(total_pairs, block_n)
        kernel, launch_grid, extra = _route_assign_kernel, route_grid, ()
        if prep_args and not defer_prepare:
            kernel, extra = _route_assign_fc2_ar_kernel, prep_args
            launch_grid = max(route_grid, prep_grid)
        kernel[(launch_grid,)](
            *extra,
            topk_ids,
            topk_weights,
            workspace.offsets,
            workspace.expert_cursor,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            total_pairs,
            top_k,
            NVFP4_SF_M_ALIGN,
            block_n,
            True,
            num_experts=num_experts,
        )
    if worklist_bm is not None and num_experts > PREFILL_FUSED_PREFIX_MAX_EXPERTS:
        _launch_worklist(
            workspace.offsets,
            workspace.worklist,
            workspace.workcount,
            worklist_bm,
            num_experts,
            prep_args,
            prep_grid=prep_grid,
        )


def nvfp4_route_meta_triton(
    topk_ids,
    topk_weights,
    num_experts,
    workspace=None,
    *,
    tile_m=None,
    prepare_fc2_ar=False,
    fc2_ar_workspace=None,
):
    """Route tokens and optionally prepare FC2 AR on this invocation's stream and capture."""
    fc2_ar = _fc2_ar_workspace(prepare_fc2_ar, fc2_ar_workspace)
    if (
        topk_ids.dtype is not torch.int32
        or topk_weights.dtype is not torch.float32
        or topk_ids.ndim != 2
        or topk_ids.shape != topk_weights.shape
    ):
        raise TypeError("routing requires matching 2D int32 ids and float32 weights")
    if (
        not topk_ids.is_cuda
        or topk_weights.device != topk_ids.device
        or topk_ids.numel() == 0
        or num_experts <= 0
    ):
        raise ValueError(
            "routing requires nonempty CUDA inputs on one device and positive experts"
        )
    topk_ids, topk_weights = topk_ids.contiguous(), topk_weights.contiguous()
    if workspace is None:
        workspace = make_nvfp4_route_meta_workspace(
            topk_ids, num_experts, tile_m=tile_m
        )
    if tile_m is not None:
        if not isinstance(workspace, Nvfp4DecodeRouteMetaWorkspace):
            raise TypeError("tile_m requires Nvfp4DecodeRouteMetaWorkspace")
        _validate_worklist(
            workspace.worklist,
            workspace.workcount,
            topk_ids.device,
            topk_ids.numel(),
            num_experts,
            tile_m,
        )
    _validate_route_meta_workspace(workspace, topk_ids, topk_weights, num_experts)
    with torch.cuda.device(topk_ids.device):
        if fc2_ar is not None:
            if tile_m is not None and tile_m not in (8, 16):
                raise ValueError("FC2 AR worklist requires tile_m=8 or 16")
            tensors = (topk_ids, topk_weights, *vars(workspace).values())
            fc2_ar._check_route_preparation(
                int(topk_ids.shape[0]), topk_ids.device, tensors
            )
        _route_meta(
            topk_ids,
            topk_weights,
            num_experts,
            workspace,
            worklist_bm=tile_m,
            fc2_ar=fc2_ar,
        )
        if fc2_ar is not None:
            fc2_ar._mark_prepared(
                int(topk_ids.shape[0]), 8 if tile_m is None else tile_m
            )
    stream = torch.cuda.current_stream(topk_ids.device)
    for tensor in vars(workspace).values():
        tensor.record_stream(stream)
    return workspace.offsets, workspace.token_map, workspace.token_weights
