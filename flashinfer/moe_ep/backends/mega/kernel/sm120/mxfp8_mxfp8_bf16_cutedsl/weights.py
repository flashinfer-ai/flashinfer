"""Weight preprocessing for the SM120 MXFP8 x MXFP8 split backend."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from ......weights import MoEWeightPack, PrequantizedMoEWeights

if TYPE_CHECKING:
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import TransformedWeights

TransformedMegaWeights = Tuple[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor],
]


def preprocess_mega_weights(
    weights: MoEWeightPack,
    *,
    hidden_size: int,
    intermediate_size: int,
    kind: str = "mxfp8_e4m3",
    gate_up_clamp: float | None = None,
    activation_clamp: float | None = None,
) -> "TransformedWeights":
    del gate_up_clamp, activation_clamp
    if kind != "mxfp8_e4m3":
        raise ValueError(
            f"SM120 W8A8 split kernel supports only kind='mxfp8_e4m3', got {kind!r}"
        )
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
        quantize_bf16_weights,
        transform_prequantized_weights,
    )

    if isinstance(weights, PrequantizedMoEWeights):
        return transform_prequantized_weights(
            weights.w13,
            weights.w2,
            weights.w13_scale,
            weights.w2_scale,
            hidden=hidden_size,
            intermediate=intermediate_size,
        )
    return quantize_bf16_weights(
        weights.w13,
        weights.w2,
        hidden=hidden_size,
        intermediate=intermediate_size,
    )


def validate_transformed_mega_weights(
    transformed_weights: "TransformedWeights",
    *,
    hidden_size: int,
    intermediate_size: int,
    local_experts: int,
) -> None:
    from flashinfer.moe_ep.shims.sm120.split_mxfp8_cutedsl import (
        FP8_DTYPE,
        SCALE_DTYPE,
    )

    try:
        (fc1, fc1_scale), (fc2, fc2_scale) = transformed_weights
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "transformed W8A8 weights must be ((fc1, sf1), (fc2, sf2))"
        ) from exc
    expected = (
        ("fc1", fc1, (local_experts, 2 * intermediate_size, hidden_size)),
        ("fc2", fc2, (local_experts, hidden_size, intermediate_size)),
    )
    for name, tensor, shape in expected:
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != FP8_DTYPE
            or not tensor.is_cuda
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous CUDA {FP8_DTYPE} with shape {shape}, got "
                f"{tensor.dtype} {tuple(tensor.shape)}"
            )
    for name, tensor in (("fc1_scale", fc1_scale), ("fc2_scale", fc2_scale)):
        if (
            tensor.ndim != 2
            or tensor.shape[0] != local_experts
            or tensor.dtype != SCALE_DTYPE
            or not tensor.is_cuda
        ):
            raise ValueError(
                f"{name} must be a CUDA E8M0 2-D tensor with leading extent "
                f"{local_experts}"
            )


__all__ = [
    "MoEWeightPack",
    "TransformedMegaWeights",
    "preprocess_mega_weights",
    "validate_transformed_mega_weights",
]
