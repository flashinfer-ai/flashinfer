# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Backend-specific entry points for explicit SM120 FC2 AR fusion calls."""

import torch

from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
    moe_fp4_q0_route_triton as core_route,
)
from . import moe_fp4_fc2_ar_fusion as op
from . import moe_fp4_route_prepare as prepare


def _workspace(workspace):
    return prepare._fc2_ar_workspace(True, workspace)


def _tactic(tactic):
    if (
        not isinstance(tactic, (tuple, list))
        or len(tactic) != 2
        or any(type(value) is not int for value in tactic)
        or tactic[0] not in (8, 16)
        or tactic[1] not in op.RELEASE_COLUMNS
    ):
        raise ValueError(
            "tactic must be (BM8 or BM16, release columns 512, 1024 or 2048)"
        )
    return (tactic[0], 128, 128), tactic[1]


def create_workspace(group, max_num_tokens, hidden_size, *, device=None):
    return op.Nvfp4Fc2ArFusionWorkspace(
        group, max_num_tokens, hidden_size, device=device
    )


def select_tactic(
    workspace,
    *,
    total_rows,
    intermediate_size,
    num_experts,
    num_tokens,
    enable_pdl=False,
):
    workspace = _workspace(workspace)
    selected = op.select_tactic(
        total_rows=total_rows,
        n=workspace.hidden_size,
        k=intermediate_size,
        num_experts=num_experts,
        num_tokens=num_tokens,
        num_sms=workspace.num_sms,
        workspace=workspace,
        enable_pdl=enable_pdl,
    )
    return selected[0], selected[3]


def prepare_worklist(
    m_indptr,
    total_rows,
    num_tokens,
    workspace,
    *,
    tile_m=8,
    worklist=None,
    workcount=None,
):
    workspace = _workspace(workspace)
    if not isinstance(m_indptr, torch.Tensor):
        raise TypeError("m_indptr must be a tensor")
    if (
        m_indptr.device != workspace.device
        or m_indptr.dtype != torch.int32
        or m_indptr.ndim != 1
    ):
        raise ValueError("m_indptr must be CUDA int32 on the workspace device")
    if type(total_rows) is not int or total_rows <= 0:
        raise ValueError("total_rows must be a positive integer")
    if type(tile_m) is not int or tile_m not in (8, 16):
        raise ValueError("tile_m must be 8 or 16")
    if (worklist is None) != (workcount is None):
        raise ValueError("worklist and workcount must be provided together")
    with torch.cuda.device(workspace.device):
        if worklist is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "allocate worklist buffers before CUDA Graph capture"
                )
            worklist, workcount = core_route.make_nvfp4_worklist_workspace(
                total_rows, m_indptr.numel() - 1, tile_m, workspace.device
            )
        prepare.build_nvfp4_worklist(
            m_indptr,
            worklist,
            workcount,
            tile_m,
            total_rows=total_rows,
            prepare_fc2_ar=True,
            fc2_ar_workspace=workspace,
            num_tokens=num_tokens,
        )
    return worklist, workcount


def route_metadata(
    topk_ids, topk_weights, num_experts, workspace, *, tile_m=8, route_workspace=None
):
    workspace = _workspace(workspace)
    if type(tile_m) is not int or tile_m not in (8, 16):
        raise ValueError("tile_m must be 8 or 16")
    with torch.cuda.device(workspace.device):
        if route_workspace is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("allocate route metadata before CUDA Graph capture")
            route_workspace = core_route.make_nvfp4_route_meta_workspace(
                topk_ids, num_experts, tile_m=tile_m
            )
        prepare.nvfp4_route_meta_triton(
            topk_ids,
            topk_weights,
            num_experts,
            route_workspace,
            tile_m=tile_m,
            prepare_fc2_ar=True,
            fc2_ar_workspace=workspace,
        )
    return route_workspace


def run(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    src_token,
    pair_scales,
    weight_global_scale,
    input_global_scale,
    num_tokens,
    shared_out,
    workspace,
    *,
    worklist,
    workcount,
    tactic=None,
    enable_pdl=False,
    out=None,
):
    kwargs = {}
    if tactic is not None:
        kwargs["tile"], kwargs["release_columns"] = _tactic(tactic)
    return op.cute_dsl_sm12x_fc2_ar_fusion_nvfp4(
        a_q,
        a_scale,
        b_q,
        b_scale,
        m_indptr,
        src_token,
        pair_scales,
        weight_global_scale,
        input_global_scale,
        num_tokens,
        shared_out,
        workspace,
        worklist=worklist,
        workcount=workcount,
        enable_pdl=enable_pdl,
        out=out,
        **kwargs,
    )


def tune(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    src_token,
    pair_scales,
    weight_global_scale,
    input_global_scale,
    num_tokens,
    shared_out,
    workspace,
    *,
    enable_pdl=False,
    warmup=5,
    repeat=20,
    force=False,
    tune_group=None,
):
    selected = op.tune_tactic(
        a_q,
        a_scale,
        b_q,
        b_scale,
        m_indptr,
        src_token,
        pair_scales,
        weight_global_scale,
        input_global_scale,
        num_tokens,
        shared_out,
        workspace,
        enable_pdl=enable_pdl,
        warmup=warmup,
        repeat=repeat,
        force=force,
        tune_group=tune_group,
    )
    return selected[0], selected[3]
