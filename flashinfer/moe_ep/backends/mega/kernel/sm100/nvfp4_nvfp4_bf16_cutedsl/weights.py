"""Mega-path NVFP4 weight preprocessing for CuTeDSL MegaMoE."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from ......weights import MoEWeightPack, PrequantizedMoEWeights

if TYPE_CHECKING:
    import torch

TransformedMegaWeights = Tuple[
    Tuple["torch.Tensor", "torch.Tensor"],
    Tuple["torch.Tensor", "torch.Tensor"],
]


def _resolve_gate_up_clamp(
    *,
    gate_up_clamp: float | None,
    activation_clamp: float | None,
) -> float:
    if gate_up_clamp is not None and activation_clamp is not None:
        if gate_up_clamp != activation_clamp:
            raise ValueError(
                "gate_up_clamp and activation_clamp disagree "
                f"({gate_up_clamp} vs {activation_clamp}); pass only one."
            )
    if gate_up_clamp is not None:
        return gate_up_clamp
    if activation_clamp is not None:
        return activation_clamp
    return 1.0


def _as_fp4_weight(weight: "torch.Tensor") -> "torch.Tensor":
    import torch

    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_dtype is None:
        raise RuntimeError("torch.float4_e2m1fn_x2 is required for NVFP4 MegaMOE")
    if weight.dtype == fp4_dtype:
        return weight
    return weight.view(fp4_dtype)


def _interleave_gate_up_16(
    tensor: "torch.Tensor", *, intermediate_size: int
) -> "torch.Tensor":
    if intermediate_size % 16 != 0:
        raise ValueError(
            "NVFP4 MegaMOE requires intermediate_size to be divisible by 16, "
            f"got {intermediate_size}."
        )
    if tensor.shape[1] != 2 * intermediate_size:
        raise ValueError(
            "expected concatenated FC1 tensor with shape "
            f"(local_experts, {2 * intermediate_size}, ...), got {tuple(tensor.shape)}"
        )

    gate = tensor[:, :intermediate_size, :].contiguous()
    up = tensor[:, intermediate_size:, :].contiguous()
    num_pairs = intermediate_size // 16
    out = tensor.new_empty(tensor.shape)
    out_view = out.view(tensor.shape[0], num_pairs, 2, 16, tensor.shape[2])
    gate_view = gate.view(tensor.shape[0], num_pairs, 16, tensor.shape[2])
    up_view = up.view(tensor.shape[0], num_pairs, 16, tensor.shape[2])
    out_view[:, :, 0].copy_(gate_view)
    out_view[:, :, 1].copy_(up_view)
    return out.contiguous()


def preprocess_standard_mega_weights(
    weights: "MoEWeightPack",
    *,
    intermediate_size: int,
    hidden_size: int,
    gate_up_clamp: float | None = None,
    activation_clamp: float | None = None,
) -> TransformedMegaWeights:
    """Prepare weights for SM100 NVFP4.

    FC1 is canonical [E, 2I, H] with gate rows followed by up rows; FC2 is
    [E, H, I]. Packed inputs use half the trailing extent and plain E4M3
    scales. Returned weights and swizzled scales have the kernel's typed views.
    """
    import torch

    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        preprocess_block_scaled_weights,
        preprocess_prequantized_block_scaled_weights,
    )

    _resolve_gate_up_clamp(
        gate_up_clamp=gate_up_clamp, activation_clamp=activation_clamp
    )
    if isinstance(weights, PrequantizedMoEWeights):

        def typed_scale(scale):
            return (
                scale.view(torch.float8_e4m3fn) if scale.dtype == torch.uint8 else scale
            )

        return preprocess_prequantized_block_scaled_weights(
            weights.w13,
            weights.w2,
            typed_scale(weights.w13_scale),
            typed_scale(weights.w2_scale),
            hidden_size=hidden_size,
            quant_kind="nvfp4",
            intermediate_size=intermediate_size,
        )
    if weights.w13.shape[1:] != (2 * intermediate_size, hidden_size):
        raise ValueError("w13 must have canonical shape [E, 2I, H].")
    return preprocess_block_scaled_weights(
        weights.w13,
        weights.w2,
        quant_kind="nvfp4",
        intermediate_size=intermediate_size,
    )


__all__ = [
    "MoEWeightPack",
    "TransformedMegaWeights",
    "preprocess_standard_mega_weights",
]
