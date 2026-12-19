# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Triton routing, precise Q0, and FC2 collective preparation."""

import torch
import triton
import triton.language as tl

from ....utils import ceil_div
from ....fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_q0_route_triton as core
from ....fused_moe.cute_dsl.blackwell_sm12x.moe_fp4_q0_route_triton import (
    _route_assign_kernel,
    _route_assign_decode_kernel,
    _worklist_kernel,
    _count_routes_kernel,
    _prefix_cursor_kernel,
    _count_expert_kernel,
    DECODE_BLOCK_N,
    NVFP4_SF_M_ALIGN,
    PREFILL_FUSED_PREFIX_MAX_EXPERTS,
)

FC2_PREP_BLOCK = 2048


@triton.jit
def _quantize_q0_route_kernel(
    x,
    global_scale,
    dst_rows,
    scale_dst_rows,
    q_out,
    scale_out_fp8,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    direct_block_k: tl.constexpr,
    gran_k: tl.constexpr,
    padded_sf_cols: tl.constexpr,
    s_xm: tl.constexpr,
    s_xk: tl.constexpr,
    s_qom: tl.constexpr,
    s_qok: tl.constexpr,
    use_gdc: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    token_idx = tl.program_id(0)
    row_base = token_idx.to(tl.int64) * s_xm
    direct_block = tl.program_id(1)
    sf_id = tl.arange(0, direct_block_k // gran_k)
    sf_lane = sf_id[:, None]
    value_lane = tl.arange(0, gran_k)[None, :]
    cols = direct_block * direct_block_k + sf_lane * gran_k + value_lane
    values = tl.load(x + row_base + cols * s_xk, mask=cols < hidden_size, other=0.0).to(
        tl.float32
    )
    scale = tl.load(global_scale).to(tl.float32)
    sf = tl.minimum(tl.max(tl.abs(values), axis=1) * (scale / 6.0), 448.0).to(
        tl.float8e4nv
    )
    sf_f32 = sf.to(tl.float32)
    encode = tl.where(sf_f32 == 0.0, 0.0, tl.div_rn(scale, sf_f32))
    pair_lane = tl.arange(0, gran_k // 2)[None, :]
    pair_col = direct_block * direct_block_k + sf_lane * gran_k + pair_lane * 2
    pair_valid = pair_col < hidden_size
    low = tl.load(x + row_base + pair_col * s_xk, mask=pair_valid, other=0.0).to(
        tl.float32
    )
    high = tl.load(x + row_base + (pair_col + 1) * s_xk, mask=pair_valid, other=0.0).to(
        tl.float32
    )
    even = low * encode[:, None]
    odd = high * encode[:, None]
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 r; cvt.rn.satfinite.e2m1x2.f32 r, $1, $2; mov.b32 $0, {r, r, r, r}; }",
        constraints="=r,f,f",
        args=[odd, even],
        dtype=tl.uint8,
        is_pure=True,
        pack=1,
    )
    sf_col = direct_block * (direct_block_k // gran_k) + sf_id
    sf_valid = sf_col < hidden_size // gran_k
    if use_gdc:
        tl.extra.cuda.gdc_launch_dependents()
    for slot_idx in tl.static_range(0, top_k):
        pair_idx = token_idx * top_k + slot_idx
        routed_row = tl.load(dst_rows + pair_idx)
        scale_row = tl.load(scale_dst_rows + pair_idx)
        route_valid = routed_row != -1
        tl.store(
            q_out + routed_row * s_qom + (pair_col >> 1) * s_qok,
            packed,
            mask=pair_valid & route_valid,
        )
        sf_index = (
            (sf_col & 3)
            + (sf_col >> 2) * 512
            + (scale_row & 31) * 16
            + ((scale_row & 127) >> 5) * 4
            + (scale_row >> 7) * 128 * padded_sf_cols
        )
        tl.store(scale_out_fp8 + sf_index, sf, mask=sf_valid & route_valid)


def quantize_q0_route(
    x, ids, weights, experts, global_scale, q0_workspace, *, enable_pdl
):
    core._validate(x, ids, weights, experts, global_scale)
    core._validate_route_meta_workspace(q0_workspace, ids, weights, experts)
    if any(
        core._overlaps(value, source)
        for value in vars(q0_workspace).values()
        for source in (x, global_scale)
    ):
        raise ValueError("Q0 workspace must not alias an input")
    q0_workspace.scale_out.zero_()
    core._route_meta(ids, weights, experts, q0_workspace, q0_workspace.scale_out)
    hidden = x.shape[1]
    _quantize_q0_route_kernel[(x.shape[0], ceil_div(hidden, core.DIRECT_BLOCK_K))](
        x,
        global_scale,
        q0_workspace.dst_rows,
        q0_workspace.scale_dst_rows,
        q0_workspace.q_out,
        q0_workspace.scale_out.view(torch.float8_e4m3fn),
        hidden,
        ids.shape[1],
        core.DIRECT_BLOCK_K,
        core.GRAN_K,
        q0_workspace.scale_out.shape[1],
        x.stride(0),
        x.stride(1),
        q0_workspace.q_out.stride(0),
        q0_workspace.q_out.stride(1),
        use_gdc=enable_pdl,
        launch_pdl=False,
        num_warps=4,
    )
    stream = torch.cuda.current_stream(x.device)
    for tensor in vars(q0_workspace).values():
        tensor.record_stream(stream)


def _prepare_args(fc2_workspace, tokens):
    return (
        fc2_workspace.routed,
        fc2_workspace.completed,
        fc2_workspace.ready,
        fc2_workspace.epoch,
        tokens * fc2_workspace.hidden_size,
        fc2_workspace.ready.numel(),
        FC2_PREP_BLOCK,
    )


@triton.jit
def _prepare_fc2_state(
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
        tl.store(epoch + 3, tl.load(epoch + 2) + 1)


@triton.jit
def _worklist_fc2_kernel(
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
    _prepare_fc2_state(routed, completed, ready, epoch, numel, flags, block)


@triton.jit
def _route_assign_fc2_kernel(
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
    _prepare_fc2_state(routed, completed, ready, epoch, numel, flags, block)


@triton.jit
def _route_assign_decode_fc2_kernel(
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
    _prepare_fc2_state(routed, completed, ready, epoch, numel, flags, block)


def _route_meta_with_prepare(
    topk_ids, topk_weights, num_experts, workspace, fc2_workspace, fc2_bm
):
    top_k, total_pairs = topk_ids.shape[1], topk_ids.numel()
    prep_args = _prepare_args(fc2_workspace, int(topk_ids.shape[0]))
    prep_grid = ceil_div(
        int(topk_ids.shape[0]) * fc2_workspace.hidden_size, FC2_PREP_BLOCK
    )
    # Prepare in the final worklist launch so each invocation advances the epoch once.
    defer_prepare = num_experts > PREFILL_FUSED_PREFIX_MAX_EXPERTS
    worklist_args = {}
    if not defer_prepare:
        worklist_args = dict(
            worklist=workspace.worklist,
            workcount=workspace.workcount,
            worklist_bm=fc2_bm,
            worklist_capacity=workspace.worklist.shape[1],
        )
    if total_pairs <= DECODE_BLOCK_N:
        route_grid = max(num_experts, total_pairs)
        kernel, launch_grid, extra = _route_assign_decode_kernel, route_grid, ()
        if not defer_prepare:
            kernel, extra = _route_assign_decode_fc2_kernel, (*prep_args, route_grid)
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
            workspace.token_weights,
            total_pairs,
            top_k,
            num_experts,
            NVFP4_SF_M_ALIGN,
            DECODE_BLOCK_N,
            0,
            1,
            1,
            1,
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
        if not defer_prepare:
            kernel, extra = _route_assign_fc2_kernel, prep_args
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
    if defer_prepare:
        _worklist_fc2_kernel[(max(1, prep_grid),)](
            *prep_args,
            workspace.offsets,
            workspace.worklist,
            workspace.workcount,
            num_experts,
            workspace.worklist.shape[1],
            fc2_bm,
            triton.next_power_of_2(num_experts),
        )


def prepare_worklist(
    offsets, worklist, workcount, fc2_bm, *, total_rows, fc2_workspace, num_tokens
):
    if fc2_bm not in (8, 16):
        raise ValueError("FC2 BM must be 8 or 16")
    core._validate_worklist(
        worklist, workcount, offsets.device, total_rows, offsets.numel() - 1, fc2_bm
    )
    fc2_workspace.check_preparation_inputs(num_tokens, (offsets, worklist, workcount))
    if any(core._overlaps(offsets, t) for t in (worklist, workcount)):
        raise ValueError("offsets and FC2 worklist buffers must not overlap")
    args = _prepare_args(fc2_workspace, num_tokens)
    grid = max(1, ceil_div(num_tokens * fc2_workspace.hidden_size, FC2_PREP_BLOCK))
    _worklist_fc2_kernel[(grid,)](
        *args,
        offsets,
        worklist,
        workcount,
        offsets.numel() - 1,
        worklist.shape[1],
        fc2_bm,
        triton.next_power_of_2(offsets.numel() - 1),
    )
    fc2_workspace.mark_prepared(num_tokens, fc2_bm, offsets, worklist, workcount)
    stream = torch.cuda.current_stream(offsets.device)
    for t in (offsets, worklist, workcount):
        t.record_stream(stream)


def route_meta_prepare(ids, weights, experts, metadata, fc2_workspace, fc2_bm):
    if fc2_bm not in (8, 16):
        raise ValueError("FC2 BM must be 8 or 16")
    core._validate_route_meta_workspace(metadata, ids, weights, experts)
    core._validate_worklist(
        metadata.worklist, metadata.workcount, ids.device, ids.numel(), experts, fc2_bm
    )
    fc2_workspace.check_preparation_inputs(
        ids.shape[0], (ids, weights, *vars(metadata).values())
    )
    _route_meta_with_prepare(ids, weights, experts, metadata, fc2_workspace, fc2_bm)
    fc2_workspace.mark_prepared(
        ids.shape[0], fc2_bm, metadata.offsets, metadata.worklist, metadata.workcount
    )
    stream = torch.cuda.current_stream(ids.device)
    for t in vars(metadata).values():
        t.record_stream(stream)
