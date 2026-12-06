"""Stage bf16 activations + routing into SM107 GLU mega symmetric buffers."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ......tensors import EplbRouting


def _data_dtype(kind: str) -> torch.dtype:
    if kind == "mxfp4":
        return getattr(torch, "float4_e2m1fn_x2", torch.uint8)
    if kind in ("mxfp8_e4m3", "mxfp4_mxfp8"):
        return torch.float8_e4m3fn
    if kind == "mxfp8_e5m2":
        return torch.float8_e5m2
    raise ValueError(f"unsupported MX activation kind {kind!r}")


def try_stage_mxfp4_with_shared(tensors, workspace) -> bool:
    """Use the fused staging layout when both experts consume the same BF16 input."""
    x = tensors.hidden_states
    if (
        workspace.config.shared_expert is None
        or tensors.shared_hidden_states is not None
        or tensors.shared_scales is not None
        or os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") == "0"
        or os.environ.get("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "0") != "0"
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.shape[1] % 128 != 0
        or workspace.x_sf.shape[1] != x.shape[1] // 32
        or not 1 <= tensors.topk_ids.shape[1] <= 128
        or not tensors.topk_ids.is_contiguous()
        or not tensors.topk_weights.is_contiguous()
    ):
        return False
    try:
        from .shared_staging_triton import stage_routed_and_shared
    except ImportError:
        return False
    stage_routed_and_shared(tensors, workspace)
    return True


def stage_mega_moe_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    *,
    kind: str = "mxfp8_e4m3",
    batch_invariant: bool = False,
    num_experts: int | None = None,
    workspace=None,
    eplb_routing: EplbRouting | None = None,
) -> int:
    """bf16 ``hidden_states`` -> MXFP4 or MXFP8 with per-32 E8M0 scales.

    Returns the staged token count. Unsupported layouts use Torch staging.
    """
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        Mxfp8BlockSize,
        ceil_div,
        quantize_mxfp4_block32,
        quantize_mxfp8_block32,
    )

    enable_fused_stage = os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") != "0"
    enable_route_checks = (
        os.environ.get("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "0") != "0"
    )
    if eplb_routing is not None and (
        batch_invariant
        or not enable_fused_stage
        or enable_route_checks
        or topk_idx_out.dtype != torch.int32
    ):
        raise ValueError("Logical EPLB routes require trusted fused route staging")

    num_tokens, hidden = hidden_states.shape
    capacity = x_fp8.shape[0]
    if num_tokens == 0:
        # Clear old routes even when this batch has no live tokens.
        topk_idx_out.fill_(-1)
        return 0
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("topk_weights and topk_ids must have the same shape.")

    if batch_invariant:
        from ...sm100.mxfp8_mxfp8_bf16_cutedsl.staging import (
            require_batch_invariant_stage_layout,
        )

        if kind not in ("mxfp4", "mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2"):
            raise ValueError("unsupported batch_invariant MX quantization kind")
        require_batch_invariant_stage_layout(hidden_states, topk_ids, topk_weights)

    fused_stage = (
        (batch_invariant or enable_fused_stage)
        and hidden_states.is_cuda
        and hidden_states.is_contiguous()
        and hidden_states.data_ptr() % 16 == 0
        and hidden % 128 == 0
        and x_sf.shape[1] >= hidden // 32
        and topk_ids.shape[1] <= 128
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and topk_ids.data_ptr() % 16 == 0
        and topk_weights.data_ptr() % 16 == 0
        and topk_weights.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    check_routes = num_experts is not None and enable_route_checks
    fused_check = (
        check_routes
        and fused_stage
        and topk_ids.shape[1] <= 32
        and os.environ.get("FLASHINFER_SM107_FUSED_ROUTE_CHECK", "1") != "0"
    )
    if check_routes and not fused_check:
        from ..validation import validate_routing_values

        validate_routing_values(
            topk_ids, topk_weights, num_experts, workspace=workspace
        )

    if fused_stage:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            fused_quant_stage,
            note_staged_tokens,
        )

        # Pooled workspaces may have been written by another staging path.
        note_staged_tokens(topk_idx_out, capacity)
        # GenPhase aligns scale rows to 16 bytes. Preserve that physical stride
        # while exposing only the logical scale columns to the fused stager.
        fused_quant_stage(
            hidden_states,
            topk_ids,
            topk_weights,
            x_fp8,
            x_sf[:, : hidden // Mxfp8BlockSize],
            topk_idx_out,
            topk_weights_out,
            quant_type="mxfp8_e4m3" if kind == "mxfp4_mxfp8" else kind,
            mxfp8_normal_scales=True,
            num_experts=num_experts if fused_check else None,
            fuse_tail_mask=os.environ.get("FLASHINFER_SM107_FUSED_TAIL_MASK", "1")
            != "0",
            zero_masked_scores=False,
            eplb_tables=eplb_routing._tensors() if eplb_routing is not None else None,
            batch_invariant=batch_invariant,
            batch_invariant_quant_kind=(
                kind
                if batch_invariant and kind in ("mxfp8_e4m3", "mxfp8_e5m2")
                else None
            ),
        )
        return num_tokens

    if batch_invariant:
        raise ValueError("batch_invariant MX requires the fused staging layout")

    q, sf = (
        quantize_mxfp4_block32(hidden_states.to(torch.float32))
        if kind == "mxfp4"
        else quantize_mxfp8_block32(hidden_states.to(torch.float32), _data_dtype(kind))
    )

    hidden_sf_cols = ceil_div(hidden, Mxfp8BlockSize)
    if x_sf.shape[1] < hidden_sf_cols:
        raise ValueError(
            f"x_sf trailing dim ({x_sf.shape[1]}) is smaller than required "
            f"{hidden_sf_cols}."
        )

    x_fp8[:num_tokens].view(torch.uint8).copy_(q.view(torch.uint8))
    x_sf[:num_tokens].view(torch.uint8).zero_()
    x_sf[:num_tokens, :hidden_sf_cols].view(torch.uint8).copy_(sf.view(torch.uint8))
    if eplb_routing is None:
        topk_idx_out[:num_tokens].copy_(topk_ids.to(torch.int32))
        topk_weights_out[:num_tokens].copy_(topk_weights)
    else:
        from ..routing_staging import stage_routes

        stage_routes(
            topk_ids,
            topk_weights,
            topk_idx_out,
            topk_weights_out,
            workspace=workspace,
            eplb_routing=eplb_routing,
        )
    if num_tokens < capacity:
        topk_idx_out[num_tokens:capacity].fill_(-1)
    return num_tokens


def validate_sm107_forward_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    fleet_params,
    *,
    top_k: int,
    quantize_input: bool,
    kind: str = "mxfp8_e4m3",
    scales: torch.Tensor | None = None,
) -> None:
    """SM107 mega-path validation (bf16 staging or pre-staged mxfp8)."""
    from ..validation import validate_forward_metadata

    validate_forward_metadata(
        hidden_states,
        topk_ids,
        topk_weights,
        fleet_params,
        top_k=top_k,
        quantize_input=quantize_input,
        quant_kind=kind,
        scales=scales,
    )
