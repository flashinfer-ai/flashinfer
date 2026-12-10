"""Stage bf16 activations + routing into SM107 nvfp4 mega symmetric buffers."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ......tensors import EplbRouting


def stage_mega_moe_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_nvfp4: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    *,
    input_norm_const: float = 1.0,
    batch_invariant: bool = False,
    num_experts: int | None = None,
    workspace=None,
    eplb_routing: EplbRouting | None = None,
) -> int:
    """bf16 ``hidden_states`` -> packed NVFP4 activation + FP8-E4M3 block scales.

    The packed data times its block scales approximates
    ``input_norm_const * hidden_states``; fc1_alpha must compensate for this
    normalization and any weight normalization. Returns the staged token count.
    """
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
        Nvfp4BlockSize,
        ceil_div,
        quantize_nvfp4_block16,
    )
    from ..validation import validate_input_norm_const, validate_routing_values

    validate_input_norm_const(input_norm_const)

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
    capacity = x_nvfp4.shape[0]
    if num_tokens == 0:
        # Clear old routes even when this batch has no live tokens.
        topk_idx_out.fill_(-1)
        return 0
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("topk_weights and topk_ids must have the same shape.")

    if batch_invariant:
        from ...sm100.nvfp4_nvfp4_bf16_cutedsl.staging import (
            require_batch_invariant_stage_layout,
        )

        require_batch_invariant_stage_layout(hidden_states, topk_ids, topk_weights)

    fused_stage = (
        (batch_invariant or enable_fused_stage)
        and hidden_states.is_cuda
        and hidden_states.is_contiguous()
        and hidden_states.data_ptr() % 16 == 0
        and hidden % 64 == 0
        and (
            x_sf.shape[1] >= hidden // 16
            if batch_invariant
            else x_sf.shape[1] == hidden // 16
        )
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
        and topk_idx_out.dtype == torch.int32
        and os.environ.get("FLASHINFER_SM107_FUSED_ROUTE_CHECK", "1") != "0"
    )
    if check_routes and not fused_check:
        validate_routing_values(
            topk_ids, topk_weights, num_experts, workspace=workspace
        )

    if fused_stage:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            fused_quant_stage,
            note_staged_tokens,
        )

        # Other layers can stage prequantized inputs into this pooled workspace.
        # Their live counts do not update the shared stager's tail memo.
        note_staged_tokens(topk_idx_out, capacity)
        fused_quant_stage(
            hidden_states,
            topk_ids,
            topk_weights,
            x_nvfp4,
            # Native workspaces pad the physical SF row for communication.
            # The fused quantizer takes its logical columns and retains that stride.
            x_sf[:, : hidden // 16] if batch_invariant else x_sf,
            topk_idx_out,
            topk_weights_out,
            quant_type="nvfp4",
            norm_const=input_norm_const,
            scale_multiplier=input_norm_const / 6.0,
            num_experts=num_experts if fused_check else None,
            fuse_tail_mask=topk_idx_out.dtype == torch.int32
            and os.environ.get("FLASHINFER_SM107_FUSED_TAIL_MASK", "1") != "0",
            zero_masked_scores=False,
            batch_invariant=batch_invariant,
            eplb_tables=eplb_routing._tensors() if eplb_routing is not None else None,
        )
        return num_tokens

    if batch_invariant:
        raise ValueError("batch_invariant NVFP4 requires the fused staging layout")

    q, sf = quantize_nvfp4_block16(
        hidden_states.to(torch.float32), norm_const=input_norm_const
    )

    hidden_sf_cols = ceil_div(hidden, Nvfp4BlockSize)
    if x_sf.shape[1] < hidden_sf_cols:
        raise ValueError(
            f"x_sf trailing dim ({x_sf.shape[1]}) is smaller than required "
            f"{hidden_sf_cols}."
        )

    x_nvfp4[:num_tokens].view(torch.uint8).copy_(q.view(torch.uint8))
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


def validate_sm107_nvfp4_forward_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    fleet_params,
    *,
    top_k: int,
    quantize_input: bool,
    scales: torch.Tensor | None = None,
) -> None:
    """SM107 nvfp4 mega-path validation (bf16 staging or pre-staged NVFP4)."""
    from ..validation import validate_forward_metadata

    validate_forward_metadata(
        hidden_states,
        topk_ids,
        topk_weights,
        fleet_params,
        top_k=top_k,
        quantize_input=quantize_input,
        quant_kind="nvfp4",
        scales=scales,
    )
