# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Adapt logical MegaMoE weights and activations to cuDNN's public MoE EP API."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch

from ....core.validation.common import MoEEpConfigError
from ....weights import MoEWeightPack, PrequantizedMoEWeights

if TYPE_CHECKING:
    import cudnn

    from ....tensors import MoEEpTensors


def _block_scaled(data, scale, fmt, shape):
    import cudnn

    if data.is_neg() or scale.is_neg():
        raise MoEEpConfigError("Packed data and scales cannot be negative views")
    if fmt in (cudnn.MoeFormat.NVFP4, cudnn.MoeFormat.MXFP4) and data.dtype == getattr(
        torch, "float4_e2m1fn_x2", None
    ):
        data = data.view(torch.uint8)
    if scale.dtype == torch.uint8:
        scale = scale.view(
            torch.float8_e4m3fn
            if fmt == cudnn.MoeFormat.NVFP4
            else torch.float8_e8m0fnu
        )
    try:
        return cudnn.BlockScaledTensor(
            data=data, scale=scale, format=fmt, logical_shape=shape, axis=1
        )
    except ValueError as exc:
        raise MoEEpConfigError(str(exc)) from exc


def _quantize_weights(weight, fmt):
    """Quantize canonical rows before cuDNN applies its own gate/up permutation."""
    from cudnn import MoeFormat

    # These Torch helpers also define MegaMoE's FP4 signed-zero convention.
    from ...._block_quantization import (
        quantize_mxfp4_block32,
        quantize_mxfp8_block32,
        quantize_nvfp4_block16,
    )

    if fmt in (MoeFormat.NVFP4, MoeFormat.MXFP4):
        dtype, packing = torch.uint8, 2
        if fmt == MoeFormat.NVFP4:
            quantize, block = quantize_nvfp4_block16, 16
        else:
            quantize, block = quantize_mxfp4_block32, 32
    elif fmt in (MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2):
        dtype = torch.float8_e4m3fn if fmt == MoeFormat.MXFP8 else torch.float8_e5m2
        quantize = partial(quantize_mxfp8_block32, data_dtype=dtype)
        block, packing = 32, 1
    else:
        raise MoEEpConfigError(f"Unsupported quantized weight format {fmt}")

    experts, rows, cols = weight.shape
    if cols % block:
        raise MoEEpConfigError(f"Weight width must be a multiple of {block}")
    data = weight.new_empty((experts, rows, cols // packing), dtype=torch.uint8)
    scale = weight.new_empty((experts, rows, cols // block), dtype=torch.uint8)
    # The FP4 encoder compares each element to eight magnitudes. Bound its
    # scratch space independently of the expert count and matrix height.
    for expert in range(experts):
        for start in range(0, rows, 128):
            chunk = slice(start, start + 128)
            q, sf = quantize(weight[expert, chunk])
            data[expert, chunk].copy_(q.view(torch.uint8))
            scale[expert, chunk].copy_(sf.view(torch.uint8))
    return data.view(dtype), scale


def _versioned(tensor):
    # cuDNN reuses a pack across calls and CUDA graphs only for versioned
    # sources. Take a single snapshot when the caller created inference tensors.
    return tensor.clone() if tensor.is_inference() else tensor.detach()


@torch.inference_mode(False)
@torch.no_grad()
def prepare_weights(
    weights: MoEWeightPack,
    weight_format: cudnn.MoeFormat,
    intermediate_size: int,
    hidden_size: int,
    *,
    activation_format: cudnn.MoeFormat | None = None,
    fc1_projections: int = 2,
) -> tuple[
    torch.Tensor | cudnn.BlockScaledTensor, torch.Tensor | cudnn.BlockScaledTensor
]:
    """Preserve FC1 row order and expose K as dimension 1 of both weights."""
    from cudnn import MoeFormat

    if weights.w13.ndim != 3 or weights.w13.shape[0] == 0:
        raise MoEEpConfigError("w13 must be a nonempty 3D expert tensor")
    experts = weights.w13.shape[0]
    packed = isinstance(weights, PrequantizedMoEWeights)
    # BlockScaledTensor has no place for extra operands from backend-specific
    # packs. Folding an FP32 multiplier into E4M3 can change the weights.
    if packed and type(weights) is not PrequantizedMoEWeights:
        raise MoEEpConfigError(
            f"cuDNN batch_invariant does not support {type(weights).__name__}. "
            "Pass PrequantizedMoEWeights with the full dequantization factor in "
            "each block scale and no separate global scales or shared experts."
        )
    if packed and weight_format == MoeFormat.BF16:
        raise MoEEpConfigError("BF16 weights do not accept block scales")
    if weights.w2.device != weights.w13.device:
        raise MoEEpConfigError("w13 and w2 must be on the same device")

    def convert(name, weight, scale, rows, cols):
        if not packed:
            expected = (experts, rows, cols)
            if weight.shape != expected:
                raise MoEEpConfigError(f"{name} must have shape {expected}")
            if weight_format == MoeFormat.BF16:
                if weight.dtype != torch.bfloat16:
                    raise MoEEpConfigError(f"{name} must be BF16")
                return _versioned(weight).transpose(1, 2)
            if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise MoEEpConfigError(f"{name} must be BF16, FP16 or FP32")
            if weight_format in (MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2) and (
                activation_format is None or activation_format == weight_format
            ):
                # Matching MXFP8 uses the same quantizer as a direct cuDNN call.
                return _versioned(weight).transpose(1, 2)
            weight, scale = _quantize_weights(weight, weight_format)
        if weight.ndim != 3 or scale is None or scale.ndim != 3:
            raise MoEEpConfigError(f"{name} and its block scales must be 3D")
        return _block_scaled(
            _versioned(weight).transpose(1, 2),
            _versioned(scale).transpose(1, 2),
            weight_format,
            (experts, cols, rows),
        )

    return (
        convert(
            "w13",
            weights.w13,
            weights.w13_scale,
            fc1_projections * intermediate_size,
            hidden_size,
        ),
        convert("w2", weights.w2, weights.w2_scale, hidden_size, intermediate_size),
    )


def prepare_activation(
    t: MoEEpTensors,
    activation_format: cudnn.MoeFormat,
    quantize_input: bool,
    hidden_size: int,
) -> torch.Tensor | cudnn.BlockScaledTensor:
    """Pass BF16 through for cuDNN staging, or expose logical token-major scales."""
    from cudnn import MoeFormat

    x = t.hidden_states
    if x.ndim != 2:
        raise MoEEpConfigError("hidden_states must be a 2D tensor")
    if activation_format == MoeFormat.BF16 or quantize_input:
        if x.dtype != torch.bfloat16 or x.shape[1] != hidden_size:
            raise MoEEpConfigError(
                f"hidden_states must be BF16 with width {hidden_size}"
            )
        if t.scales is not None:
            raise MoEEpConfigError("BF16 hidden_states do not accept activation scales")
        return x
    if t.scales is None or t.scales.ndim != 2:
        raise MoEEpConfigError("Prequantized hidden_states require 2D scales")
    block = 16 if activation_format == MoeFormat.NVFP4 else 32
    return _block_scaled(
        x,
        t.scales[:, : hidden_size // block],
        activation_format,
        (x.shape[0], hidden_size),
    )
