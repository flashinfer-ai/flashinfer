"""Stage bf16 activations + routing into NVFP4 mega-MoE symmetric buffers."""

from __future__ import annotations

import os

import torch

from ......core.validation.common import MoEEpConfigError


def _use_fused_stage() -> bool:
    # Bisection escape hatch back to the multi-kernel torch staging path.
    return os.environ.get("FLASHINFER_MEGA_FUSED_STAGE", "1") != "0"


def require_batch_invariant_stage_layout(hidden_states, topk_ids, topk_weights):
    """The specified input quantizer has one fused, aligned staging path."""
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_states.data_ptr() % 16
        or hidden_states.shape[1] % 64
        or topk_ids.shape[1] > 128
        or any(
            not t.is_contiguous() or t.data_ptr() % 16 for t in (topk_ids, topk_weights)
        )
        or topk_weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError(
            "batch_invariant NVFP4 staging requires aligned contiguous CUDA BF16 activations, aligned contiguous routes, hidden divisible by 64 and top_k <= 128"
        )


def stage_mega_moe_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_nvfp4: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    *,
    norm_const: float = 1.0,
    batch_invariant: bool = False,
    eplb_tables: tuple[torch.Tensor, ...] | None = None,
) -> None:
    """bf16 ``hidden_states`` → NVFP4 activation + fp8 block scales.

    Default path is the fused single-launch ``DataPreprocess`` staging kernel
    (quant + routing repack in one launch); ``FLASHINFER_MEGA_FUSED_STAGE=0``
    falls back to the original torch-composed staging below.
    """
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        Nvfp4BlockSize,
        ceil_div,
        fused_quant_stage,
        fused_quant_stage_supported,
        note_staged_tokens,
        nvfp4_quantize_per_block_16,
        round_up,
    )

    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        # A zero-token step still owns the buffer: rows a previous batch left
        # routed must be re-masked (and the live-count memo set to 0) or they
        # would dispatch as stale live tokens.
        topk_idx_out.fill_(-1)
        note_staged_tokens(topk_idx_out, 0)
        return
    if hidden % 64 != 0:
        raise ValueError("hidden_size must be a multiple of 64.")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("topk_weights and topk_ids must have the same shape.")

    if batch_invariant:
        require_batch_invariant_stage_layout(hidden_states, topk_ids, topk_weights)
    if (batch_invariant or _use_fused_stage()) and fused_quant_stage_supported(
        hidden_states, quant_type="nvfp4"
    ):
        fused_quant_stage(
            hidden_states,
            topk_ids,
            topk_weights,
            x_nvfp4,
            x_sf,
            topk_idx_out,
            topk_weights_out,
            quant_type="nvfp4",
            norm_const=norm_const,
            batch_invariant=batch_invariant,
            eplb_tables=eplb_tables,
        )
        return

    if eplb_tables is not None:
        raise MoEEpConfigError("EPLB requires fused NVFP4 staging")
    activation_fp32 = hidden_states.to(torch.float32)
    q, sf = nvfp4_quantize_per_block_16(activation_fp32, norm_const)

    hidden_sf_cols = ceil_div(hidden, Nvfp4BlockSize)
    hidden_sf_cols_padded = round_up(hidden_sf_cols, 4)
    if x_sf.shape[1] < hidden_sf_cols_padded:
        raise ValueError(
            f"x_sf trailing dim ({x_sf.shape[1]}) is smaller than required "
            f"{hidden_sf_cols_padded}."
        )

    x_nvfp4[:num_tokens].copy_(q)
    x_sf[:num_tokens].zero_()
    x_sf[:num_tokens, :hidden_sf_cols].copy_(sf)
    topk_idx_out[:num_tokens].copy_(topk_ids)
    topk_weights_out[:num_tokens].copy_(topk_weights)

    capacity = x_nvfp4.shape[0]
    if num_tokens < capacity:
        topk_idx_out[num_tokens:capacity].fill_(-1)
    note_staged_tokens(topk_idx_out, num_tokens)


def validate_nvfp4_forward_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    fleet_params,
    *,
    top_k: int,
    quantize_input: bool,
    scales: torch.Tensor | None = None,
) -> None:
    """NVFP4 mega-path validation (bf16 staging or pre-staged NVFP4)."""
    from ......core.validation.common import validate_mega_forward_inputs

    if quantize_input:
        validate_mega_forward_inputs(
            hidden_states,
            topk_ids,
            topk_weights,
            fleet_params,
            top_k=top_k,
            quantize_input=True,
        )
        return

    num_tokens = hidden_states.shape[0]
    hidden = fleet_params.token_hidden_size
    if scales is None:
        raise MoEEpConfigError(
            "MoEEpTensors.scales is required when MegaConfig.quantize_input=False"
        )
    if num_tokens > fleet_params.max_tokens_per_rank:
        raise MoEEpConfigError(
            f"token count {num_tokens} exceeds "
            f"max_tokens_per_rank={fleet_params.max_tokens_per_rank}"
        )
    if hidden % 2 != 0:
        raise MoEEpConfigError(
            f"token_hidden_size ({hidden}) must be even for NVFP4 packing"
        )
    packed_hidden = hidden // 2
    if hidden_states.ndim != 2 or hidden_states.shape[1] != packed_hidden:
        raise MoEEpConfigError(
            f"pre-staged NVFP4 hidden_states must be 2D with shape "
            f"[num_tokens, {packed_hidden}], got {tuple(hidden_states.shape)}"
        )
    if topk_ids.shape != (num_tokens, top_k):
        raise MoEEpConfigError(
            f"topk_ids must have shape ({num_tokens}, {top_k}), "
            f"got {tuple(topk_ids.shape)}"
        )
    if topk_weights.shape != topk_ids.shape:
        raise MoEEpConfigError("topk_weights and topk_ids must have the same shape")

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
        Nvfp4BlockSize,
        ceil_div,
    )

    hidden_sf_cols = ceil_div(hidden, Nvfp4BlockSize)
    if scales.ndim != 2 or scales.shape[0] != num_tokens:
        raise MoEEpConfigError(
            f"scales must be 2D with leading dim {num_tokens}, got {tuple(scales.shape)}"
        )
    if scales.shape[1] < hidden_sf_cols:
        raise MoEEpConfigError(
            f"scales.shape[1] ({scales.shape[1]}) must be >= {hidden_sf_cols} "
            f"for hidden={hidden}"
        )


def validate_fc1_activation_per_token_scale(
    scale: torch.Tensor | None,
    *,
    num_tokens: int,
    enabled: bool,
) -> None:
    """Check ``MoEEpTensors.fc1_activation_per_token_scale`` against the config.

    The per-token scale is a compile-time kernel switch
    (``enable_fc1_activation_per_token_scale``), so the tensor must be present
    iff the switch is on; when present it is ``(num_tokens,)`` fp32 CUDA.
    """
    if not enabled:
        if scale is not None:
            raise MoEEpConfigError(
                "MoEEpTensors.fc1_activation_per_token_scale was provided but the "
                "kernel config has enable_fc1_activation_per_token_scale=False"
            )
        return
    if scale is None:
        raise MoEEpConfigError(
            "MoEEpTensors.fc1_activation_per_token_scale is required when "
            "enable_fc1_activation_per_token_scale=True"
        )
    if not scale.is_cuda:
        raise MoEEpConfigError("fc1_activation_per_token_scale must be a CUDA tensor")
    if scale.dtype != torch.float32:
        raise MoEEpConfigError(
            f"fc1_activation_per_token_scale must be float32, got {scale.dtype}"
        )
    if scale.shape != (num_tokens,):
        raise MoEEpConfigError(
            f"fc1_activation_per_token_scale must have shape ({num_tokens},), "
            f"got {tuple(scale.shape)}"
        )
