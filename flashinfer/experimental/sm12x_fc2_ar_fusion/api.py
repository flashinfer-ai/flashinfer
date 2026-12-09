# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Explicit SM12x experimental FC2/finalize/shared-add/TP all-reduce operations."""

from typing import Any, Optional, Tuple

import torch

from ...api_logging import flashinfer_experimental_api

_FEATURE = "SM120 NVFP4 FC2 finalize, shared add and TP2/TP4 PCIe all-reduce"


@flashinfer_experimental_api(feature=_FEATURE)
def create_fc2_ar_fusion_workspace(
    group: Any, max_num_tokens: int, hidden_size: int, *, device: Any = None
) -> Any:
    """Collectively create fixed-capacity SM120 TP2/TP4 IPC state outside capture."""
    from .dispatch import create_workspace

    return create_workspace(group, max_num_tokens, hidden_size, device=device)


@flashinfer_experimental_api(feature=_FEATURE)
def prepare_fc2_ar_fusion(
    m_indptr: torch.Tensor,
    total_rows: int,
    num_tokens: int,
    workspace: Any,
    *,
    tile_m: int = 8,
    worklist: Optional[torch.Tensor] = None,
    workcount: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the selected-BM worklist and initialize FC2 AR state on this stream."""
    from .dispatch import prepare_worklist

    return prepare_worklist(
        m_indptr,
        total_rows,
        num_tokens,
        workspace,
        tile_m=tile_m,
        worklist=worklist,
        workcount=workcount,
    )


@flashinfer_experimental_api(feature=_FEATURE)
def route_fc2_ar_fusion(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    workspace: Any,
    *,
    tile_m: int = 8,
    route_workspace: Any = None,
) -> Any:
    """Build routing metadata and initialize FC2 AR in the final metadata launch."""
    from .dispatch import route_metadata

    return route_metadata(
        topk_ids,
        topk_weights,
        num_experts,
        workspace,
        tile_m=tile_m,
        route_workspace=route_workspace,
    )


@flashinfer_experimental_api(feature=_FEATURE)
def select_fc2_ar_fusion_tactic(
    workspace: Any,
    *,
    total_rows: int,
    intermediate_size: int,
    num_experts: int,
    num_tokens: int,
    enable_pdl: bool = False,
) -> Tuple[int, int]:
    """Return (BM, release_columns) from tuned cache or shape fallback."""
    from .dispatch import select_tactic

    return select_tactic(
        workspace,
        total_rows=total_rows,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        num_tokens=num_tokens,
        enable_pdl=enable_pdl,
    )


@flashinfer_experimental_api(feature=_FEATURE)
def fc2_ar_fusion(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_q: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    src_token: torch.Tensor,
    pair_scales: torch.Tensor,
    weight_global_scale: torch.Tensor,
    input_global_scale: torch.Tensor,
    num_tokens: int,
    shared_out: torch.Tensor,
    workspace: Any,
    *,
    worklist: torch.Tensor,
    workcount: torch.Tensor,
    tactic: Optional[Tuple[int, int]] = None,
    enable_pdl: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute NVFP4 FC2, routed finalize, shared add and TP2/TP4 all-reduce."""
    from .dispatch import run

    return run(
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
        tactic=tactic,
        enable_pdl=enable_pdl,
        out=out,
    )


@flashinfer_experimental_api(feature=_FEATURE)
def tune_fc2_ar_fusion(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_q: torch.Tensor,
    b_scale: torch.Tensor,
    m_indptr: torch.Tensor,
    src_token: torch.Tensor,
    pair_scales: torch.Tensor,
    weight_global_scale: torch.Tensor,
    input_global_scale: torch.Tensor,
    num_tokens: int,
    shared_out: torch.Tensor,
    workspace: Any,
    *,
    enable_pdl: bool = False,
    warmup: int = 5,
    repeat: int = 20,
    force: bool = False,
    tune_group: Any = None,
) -> Tuple[int, int]:
    """Collectively tune six real-input tactics outside capture and cache the rank-MAX winner."""
    from .dispatch import tune

    return tune(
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
