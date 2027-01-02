# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Triton routing, precise Q0, and FC2 collective preparation."""

import torch
import triton
import triton.language as tl

from ....utils import ceil_div
from ....fused_moe.cute_dsl.blackwell_sm12x import moe_fp4_q0_route_triton as core
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_route_meta import (
    write_worklist,
)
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
def _quantize_q0_route_fc2_kernel(
    x,
    global_scale,
    dst_rows,
    scale_dst_rows,
    q_out,
    scale_out_fp8,
    routed,
    completed,
    ready,
    epoch,
    offsets,
    fc1_worklist,
    fc1_workcount,
    fc2_worklist,
    fc2_workcount,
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
    num_tokens: tl.constexpr,
    num_k_blocks: tl.constexpr,
    numel: tl.constexpr,
    flags: tl.constexpr,
    prep_block: tl.constexpr,
    num_experts: tl.constexpr,
    block_e: tl.constexpr,
    do_prepare: tl.constexpr,
    fc1_bm: tl.constexpr,
    fc1_cap: tl.constexpr,
    fc2_bm: tl.constexpr,
    fc2_cap: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < num_tokens * num_k_blocks:
        token_idx = pid // num_k_blocks
        direct_block = pid - token_idx * num_k_blocks
        row_base = token_idx.to(tl.int64) * s_xm
        sf_id = tl.arange(0, direct_block_k // gran_k)
        sf_lane = sf_id[:, None]
        value_lane = tl.arange(0, gran_k)[None, :]
        cols = direct_block * direct_block_k + sf_lane * gran_k + value_lane
        values = tl.load(
            x + row_base + cols * s_xk, mask=cols < hidden_size, other=0.0
        ).to(tl.float32)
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
        high = tl.load(
            x + row_base + (pair_col + 1) * s_xk, mask=pair_valid, other=0.0
        ).to(tl.float32)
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

    if do_prepare:
        _prepare_fc2_state(routed, completed, ready, epoch, numel, flags, prep_block)
        if pid == 0:
            _worklist_kernel(
                offsets,
                fc2_worklist,
                fc2_workcount,
                num_experts,
                fc2_cap,
                fc2_bm,
                block_e,
            )
        if fc1_bm > 0:
            if pid == 1:
                _worklist_kernel(
                    offsets,
                    fc1_worklist,
                    fc1_workcount,
                    num_experts,
                    fc1_cap,
                    fc1_bm,
                    block_e,
                )
    if use_gdc:
        tl.extra.cuda.gdc_launch_dependents()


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
    fc2_worklist=None,
    fc2_workcount=None,
    fc2_bm: tl.constexpr = 0,
    fc2_cap: tl.constexpr = 0,
    block_e: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    if pid * block_n < total_pairs:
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
    if fc2_bm > 0:
        if pid == 0:
            _worklist_kernel(
                offsets,
                fc2_worklist,
                fc2_workcount,
                num_experts,
                fc2_cap,
                fc2_bm,
                block_e,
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
    fc2_worklist=None,
    fc2_workcount=None,
    fc2_bm: tl.constexpr = 0,
    fc2_cap: tl.constexpr = 0,
    block_e: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    if pid < route_programs:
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
        if fc2_bm > 0:
            if pid == 0:
                offs = tl.arange(0, block_n)
                pair_valid = offs < total_pairs
                experts = tl.load(topk_ids + offs, mask=pair_valid, other=num_experts)
                route_valid = pair_valid & (experts >= 0) & (experts < num_experts)
                count = tl.histogram(experts, block_e, mask=route_valid)
                inclusive = tl.cumsum(count, axis=0)
                write_worklist(
                    count,
                    inclusive - count,
                    fc2_worklist,
                    fc2_workcount,
                    num_experts,
                    block_e,
                    fc2_bm,
                    fc2_cap,
                )
    _prepare_fc2_state(routed, completed, ready, epoch, numel, flags, block)


def _route_meta_with_prepare(
    topk_ids,
    topk_weights,
    num_experts,
    workspace,
    fc2_workspace,
    fc2_bm,
    *,
    fc1_bm,
    fc2_work,
):
    top_k, total_pairs = topk_ids.shape[1], topk_ids.numel()
    prep_args = _prepare_args(fc2_workspace, int(topk_ids.shape[0]))
    prep_grid = ceil_div(
        int(topk_ids.shape[0]) * fc2_workspace.hidden_size, FC2_PREP_BLOCK
    )
    fc2_wl, fc2_wc = fc2_work
    fc1_need_wl = fc1_bm == 8
    same_wl = (
        fc1_need_wl
        and (fc1_bm == fc2_bm)
        and (fc2_wl is workspace.worklist)
        and (fc2_wc is workspace.workcount)
    )
    block_e = triton.next_power_of_2(num_experts)
    # Prepare in the final worklist launch so each invocation advances the epoch once.
    defer_prepare = num_experts > PREFILL_FUSED_PREFIX_MAX_EXPERTS
    first_wl = workspace.worklist if fc1_need_wl else fc2_wl
    first_wc = workspace.workcount if fc1_need_wl else fc2_wc
    first_bm = fc1_bm if fc1_need_wl else fc2_bm
    need_second = fc1_need_wl and not same_wl

    if total_pairs <= DECODE_BLOCK_N:
        route_grid = max(num_experts, total_pairs)
        if not defer_prepare:
            launch_grid = max(route_grid, prep_grid)
            _route_assign_decode_fc2_kernel[(launch_grid,)](
                *prep_args,
                route_grid,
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
                first_wl,
                first_wc,
                first_bm,
                first_wl.shape[1],
                fc2_wl,
                fc2_wc,
                fc2_bm if need_second else 0,
                fc2_wl.shape[1],
                block_e,
            )
        else:
            _route_assign_decode_kernel[(route_grid,)](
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
            )
    else:
        block_n = 256
        if not defer_prepare:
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
                block_e,
                worklist=first_wl,
                workcount=first_wc,
                worklist_bm=first_bm,
                worklist_capacity=first_wl.shape[1],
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
        if not defer_prepare:
            launch_grid = max(route_grid, prep_grid)
            _route_assign_fc2_kernel[(launch_grid,)](
                *prep_args,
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
                num_experts,
                fc2_wl,
                fc2_wc,
                fc2_bm if need_second else 0,
                fc2_wl.shape[1],
                block_e,
            )
        else:
            _route_assign_kernel[(route_grid,)](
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
        if need_second:
            core.build_nvfp4_worklist(
                workspace.offsets,
                workspace.worklist,
                workspace.workcount,
                fc1_bm,
                total_rows=total_pairs,
            )
        _worklist_fc2_kernel[(max(1, prep_grid),)](
            *prep_args,
            workspace.offsets,
            fc2_wl,
            fc2_wc,
            num_experts,
            fc2_wl.shape[1],
            fc2_bm,
            block_e,
        )


def route_meta_prepare(
    ids,
    weights,
    experts,
    metadata,
    fc2_workspace,
    fc2_bm,
    *,
    fc1_bm=None,
    fc2_work=None,
):
    if fc2_bm not in (8, 16):
        raise ValueError("FC2 BM must be 8 or 16")
    core._validate_route_meta_workspace(metadata, ids, weights, experts)
    if fc2_work is None:
        fc2_work = (metadata.worklist, metadata.workcount)
        if fc1_bm is None:
            fc1_bm = fc2_bm
    fc2_wl, fc2_wc = fc2_work
    core._validate_worklist(fc2_wl, fc2_wc, ids.device, ids.numel(), experts, fc2_bm)
    if fc1_bm == 8:
        core._validate_worklist(
            metadata.worklist, metadata.workcount, ids.device, ids.numel(), experts, 8
        )
    shared_wl = (
        fc2_wl is getattr(metadata, "worklist", None)
        and fc2_wc is getattr(metadata, "workcount", None)
        and (fc1_bm != 8 or fc2_bm == 8)
    )
    extra = () if shared_wl else (fc2_wl, fc2_wc)
    fc2_workspace.check_preparation_inputs(
        ids.shape[0], (ids, weights, *vars(metadata).values(), *extra)
    )
    if extra and any(
        core._overlaps(v, t) for v in vars(metadata).values() for t in extra
    ):
        raise ValueError("FC2 worklist buffers must not alias route metadata")
    _route_meta_with_prepare(
        ids,
        weights,
        experts,
        metadata,
        fc2_workspace,
        fc2_bm,
        fc1_bm=fc1_bm,
        fc2_work=fc2_work,
    )
    fc2_workspace.mark_prepared(ids.shape[0], fc2_bm, metadata.offsets, fc2_wl, fc2_wc)
    stream = torch.cuda.current_stream(ids.device)
    for t in (*vars(metadata).values(), *extra):
        t.record_stream(stream)


def quantize_q0_route_prepare(
    x,
    ids,
    weights,
    experts,
    global_scale,
    q0_workspace,
    fc2_workspace,
    fc2_bm,
    fc2_work,
    *,
    fc1_bm=None,
    fc1_work=(None, None),
    enable_pdl,
):
    if fc2_bm not in (8, 16):
        raise ValueError("FC2 BM must be 8 or 16")
    core._validate(x, ids, weights, experts, global_scale)
    core._validate_route_meta_workspace(q0_workspace, ids, weights, experts)
    fc2_wl, fc2_wc = fc2_work
    core._validate_worklist(fc2_wl, fc2_wc, ids.device, ids.numel(), experts, fc2_bm)
    fc1_need_wl = fc1_bm == 8
    if fc1_need_wl:
        fc1_wl, fc1_wc = fc1_work
        if fc1_wl is None or fc1_wc is None:
            raise ValueError("FC1 BM=8 requires explicit fc1_work buffers")
        core._validate_worklist(fc1_wl, fc1_wc, ids.device, ids.numel(), experts, 8)
    else:
        fc1_wl, fc1_wc = fc2_wl, fc2_wc
    extra = (fc2_wl, fc2_wc) + ((fc1_wl, fc1_wc) if fc1_need_wl else ())
    if any(
        core._overlaps(value, source)
        for value in vars(q0_workspace).values()
        for source in (x, global_scale, *extra)
    ):
        raise ValueError("Q0 workspace must not alias an input or worklist")
    if fc1_need_wl and any(
        core._overlaps(a, b) for a in (fc1_wl, fc1_wc) for b in (fc2_wl, fc2_wc)
    ):
        raise ValueError("FC1 and FC2 worklist buffers must not overlap")
    fc2_workspace.check_preparation_inputs(
        x.shape[0],
        (x, ids, weights, global_scale, *vars(q0_workspace).values(), *extra),
    )

    q0_workspace.scale_out.zero_()
    core._route_meta(ids, weights, experts, q0_workspace, q0_workspace.scale_out)
    hidden = x.shape[1]
    tokens = int(x.shape[0])
    num_k_blocks = ceil_div(hidden, core.DIRECT_BLOCK_K)
    q0_grid = tokens * num_k_blocks
    prep_args = _prepare_args(fc2_workspace, tokens)
    prep_grid = ceil_div(tokens * fc2_workspace.hidden_size, FC2_PREP_BLOCK)
    block_e = triton.next_power_of_2(experts)
    defer_prepare = experts > PREFILL_FUSED_PREFIX_MAX_EXPERTS
    launch_grid = q0_grid if defer_prepare else max(q0_grid, prep_grid, 2)
    _quantize_q0_route_fc2_kernel[(launch_grid,)](
        x,
        global_scale,
        q0_workspace.dst_rows,
        q0_workspace.scale_dst_rows,
        q0_workspace.q_out,
        q0_workspace.scale_out.view(torch.float8_e4m3fn),
        *prep_args[:4],
        q0_workspace.offsets,
        fc1_wl,
        fc1_wc,
        fc2_wl,
        fc2_wc,
        hidden,
        ids.shape[1],
        core.DIRECT_BLOCK_K,
        core.GRAN_K,
        q0_workspace.scale_out.shape[1],
        x.stride(0),
        x.stride(1),
        q0_workspace.q_out.stride(0),
        q0_workspace.q_out.stride(1),
        enable_pdl,
        tokens,
        num_k_blocks,
        prep_args[4],
        prep_args[5],
        prep_args[6],
        experts,
        block_e,
        not defer_prepare,
        fc1_bm if fc1_need_wl else 0,
        fc1_wl.shape[1],
        fc2_bm,
        fc2_wl.shape[1],
        num_warps=4,
    )
    if defer_prepare:
        if fc1_need_wl:
            core.build_nvfp4_worklist(
                q0_workspace.offsets, fc1_wl, fc1_wc, 8, total_rows=ids.numel()
            )
        _worklist_fc2_kernel[(max(1, prep_grid),)](
            *prep_args,
            q0_workspace.offsets,
            fc2_wl,
            fc2_wc,
            experts,
            fc2_wl.shape[1],
            fc2_bm,
            block_e,
        )
    fc2_workspace.mark_prepared(tokens, fc2_bm, q0_workspace.offsets, fc2_wl, fc2_wc)
    stream = torch.cuda.current_stream(x.device)
    for tensor in (*vars(q0_workspace).values(), *extra):
        tensor.record_stream(stream)
