"""Shared activation metadata for fused MoE paths."""

from __future__ import annotations

import math


SITU = "situ"
SITU_DEFAULT_BETA = 4.0
SITU_DEFAULT_LINEAR_BETA = 25.0
SWIGLUOAI_UNINTERLEAVE = "swigluoai_uninterleave"
SWIGLUOAI_DEFAULT_LIMIT = 7.0
SWIGLUOAI_DEFAULT_ALPHA = 1.702
SWIGLUOAI_DEFAULT_BETA = 1.0
# GeGLU with the tanh GELU approximation (HF "gelu_pytorch_tanh"):
# gelu(g) = g * sigmoid(GELU_TANH_SIGMOID_SCALE * (g + GELU_TANH_CUBIC * g**3)).
GELU_TANH = "gelu_tanh"
GELU_TANH_SIGMOID_SCALE = 2.0 * math.sqrt(2.0 / math.pi)
GELU_TANH_CUBIC = 0.044715

SUPPORTED_MOE_ACTIVATIONS = frozenset(
    {"silu", SITU, "relu2", SWIGLUOAI_UNINTERLEAVE, GELU_TANH}
)
GATED_MOE_ACTIVATIONS = frozenset({"silu", SITU, SWIGLUOAI_UNINTERLEAVE, GELU_TANH})
# Activations of the NVFP4 A4 kernels (micro, dynamic, staged phases) that also
# read NRV2 weights. GELU_TANH runs only in these A4 kernels.
NRV2_A4_ACTIVATIONS = frozenset({"relu2", "silu", GELU_TANH})


def normalize_moe_activation(activation: str) -> str:
    activation = str(activation)
    if activation not in SUPPORTED_MOE_ACTIVATIONS:
        raise ValueError(f"unsupported activation {activation!r}")
    return activation


def is_gated_moe_activation(activation: str) -> bool:
    return normalize_moe_activation(activation) in GATED_MOE_ACTIVATIONS


def moe_activation_w1_rows(activation: str, n: int) -> int:
    return (2 if is_gated_moe_activation(activation) else 1) * int(n)


def normalize_swiglu_limit_for_activation(
    activation: str,
    swiglu_limit: float | None,
) -> float | None:
    activation = normalize_moe_activation(activation)
    if swiglu_limit is None:
        return SWIGLUOAI_DEFAULT_LIMIT if activation == SWIGLUOAI_UNINTERLEAVE else None
    if activation == SITU:
        raise ValueError("swiglu_limit is not part of the situ activation contract")
    if activation not in GATED_MOE_ACTIVATIONS:
        raise ValueError("swiglu_limit requires a gated MoE activation")
    limit = float(swiglu_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(f"swiglu_limit must be positive and finite, got {limit}")
    return limit


def normalize_swiglu_alpha_for_activation(
    activation: str,
    swiglu_alpha: float | None,
) -> float:
    activation = normalize_moe_activation(activation)
    if activation != SWIGLUOAI_UNINTERLEAVE:
        if swiglu_alpha is not None and float(swiglu_alpha) != 1.0:
            raise ValueError(
                "swiglu_alpha is only configurable for swigluoai_uninterleave"
            )
        return 1.0
    alpha = SWIGLUOAI_DEFAULT_ALPHA if swiglu_alpha is None else float(swiglu_alpha)
    if not math.isfinite(alpha):
        raise ValueError(f"swiglu_alpha must be finite, got {alpha}")
    return alpha


def normalize_swiglu_beta_for_activation(
    activation: str,
    swiglu_beta: float | None,
) -> float:
    activation = normalize_moe_activation(activation)
    if activation != SWIGLUOAI_UNINTERLEAVE:
        if swiglu_beta is not None and float(swiglu_beta) != 0.0:
            raise ValueError(
                "swiglu_beta is only configurable for swigluoai_uninterleave"
            )
        return 0.0
    beta = SWIGLUOAI_DEFAULT_BETA if swiglu_beta is None else float(swiglu_beta)
    if not math.isfinite(beta):
        raise ValueError(f"swiglu_beta must be finite, got {beta}")
    return beta
