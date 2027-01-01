# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch block quantization shared by native and cuDNN MegaMoE weight preparation."""

from __future__ import annotations

from functools import cache
from typing import Tuple

import torch

Mxfp8BlockSize = 32
Nvfp4BlockSize = 16

_FP8_MAX = {
    torch.float8_e4m3fn: 448.0,
    torch.float8_e5m2: 57344.0,
}
_E2M1_MAX = 6.0
# All positive E2M1 code values (sign handled separately).
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@cache
def _get_e2m1_values(device: torch.device) -> torch.Tensor:
    # Eager preprocessing/warmup initializes this immutable table per device.
    # Reuse it during capture: constructing it from a Python tuple on every
    # call would perform an unsupported unpinned CPU-to-CUDA copy.
    return torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)


def _ceil_log2_exponent(x: torch.Tensor) -> torch.Tensor:
    """Return ``ceil(log2(x))``, clamped to FP32 normal exponents.

    Bit decomposition avoids transcendental rounding at power-of-two
    boundaries. Non-finite inputs and values below ``2**-126`` map to ``-126``.
    """
    finite = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    bits = finite.clamp_min(2.0**-126).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127
    has_mantissa = (bits & 0x7FFFFF) != 0
    return (exponent + has_mantissa.to(torch.int32)).clamp(-126, 127)


def _pow2_f32(exponent: torch.Tensor) -> torch.Tensor:
    """``2.0 ** exponent`` for int32 exponents in [-126, 127], via fp32 bits."""
    return ((exponent + 127) << 23).view(torch.float32)


def quantize_mxfp8_block32(
    tensor: torch.Tensor, data_dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MXFP8-quantize along the trailing dim with per-32 E8M0 block scales.

    Returns ``(data, scale)`` where ``data`` has ``tensor``'s shape in
    ``data_dtype`` and ``scale`` is E8M0 (viewed as ``float8_e8m0fnu``) with
    the trailing dim divided by 32. For finite FP32 values, rounding the scale
    up to a power of two keeps the largest magnitude within the data range.
    """
    if tensor.shape[-1] % Mxfp8BlockSize != 0:
        raise ValueError(
            f"trailing dim ({tensor.shape[-1]}) must be a multiple of {Mxfp8BlockSize}."
        )
    fp32 = tensor.to(torch.float32)
    blocked = fp32.reshape(*fp32.shape[:-1], -1, Mxfp8BlockSize)
    absmax = blocked.abs().amax(dim=-1)
    exponent = _ceil_log2_exponent(absmax * (1.0 / _FP8_MAX[data_dtype]))
    scale = _pow2_f32(exponent)
    data = (blocked / scale.unsqueeze(-1)).reshape(fp32.shape).to(data_dtype)
    e8m0 = (exponent + 127).clamp(1, 254)
    return data, e8m0.to(torch.uint8).view(torch.float8_e8m0fnu)


def quantize_mxfp4_block32(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack E2M1 weights with per-32 E8M0 scales rounded up to powers of two."""
    if tensor.shape[-1] % Mxfp8BlockSize:
        raise ValueError("MXFP4 trailing dim must be a multiple of 32.")
    fp32 = tensor.to(torch.float32)
    blocked = fp32.reshape(*fp32.shape[:-1], -1, Mxfp8BlockSize)
    exponent = _ceil_log2_exponent(blocked.abs().amax(dim=-1) * (1.0 / _E2M1_MAX))
    scale = _pow2_f32(exponent)
    data = pack_f32_to_fp4((blocked / scale.unsqueeze(-1)).reshape(fp32.shape))
    return data, (exponent + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def pack_f32_to_fp4(fp32: torch.Tensor) -> torch.Tensor:
    """Round fp32 to FP4 E2M1 (nearest, satfinite) and nibble-pack.

    Even trailing element -> low nibble, odd -> high (the layout
    ``cvt.rn.satfinite.e2m1x2.f32`` produces and :func:`unpack_fp4_to_f32`
    decodes). Distance-min against the 8-value magnitude table; exact
    midpoints resolve to the EVEN code, matching the instruction's
    round-to-nearest-even (e.g. 0.75 -> 1.0, 1.25 -> 1.0, 2.5 -> 2.0).
    NaNs and signed zeros map to positive zero.
    """
    if fp32.shape[-1] % 2 != 0:
        raise ValueError(f"FP4 pack needs an even trailing dim, got {fp32.shape[-1]}.")
    values = _get_e2m1_values(fp32.device)
    magnitude = torch.nan_to_num(fp32, nan=0.0).abs().clamp(max=_E2M1_MAX)
    distance = (magnitude.unsqueeze(-1) - values).abs()
    # Ties-to-even: among the (at most two, adjacent) codes at the minimum
    # distance, rank even codes first; non-minimal codes rank last.
    parity = torch.arange(len(_E2M1_VALUES), device=fp32.device) % 2
    tie_rank = torch.where(
        distance == distance.amin(dim=-1, keepdim=True),
        parity.to(distance.dtype).expand_as(distance),
        torch.full_like(distance, len(_E2M1_VALUES)),
    )
    code = tie_rank.argmin(dim=-1).to(torch.uint8)
    sign = (torch.signbit(fp32) & (code != 0)).to(torch.uint8) << 3
    nibble = code | sign
    pairs = nibble.reshape(*nibble.shape[:-1], -1, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    return packed if fp4_dtype is None else packed.view(fp4_dtype)


def unpack_fp4_to_f32(packed: torch.Tensor) -> torch.Tensor:
    """Nibble-packed E2M1 (uint8 / float4_e2m1fn_x2) -> fp32, trailing dim doubled."""
    raw = packed.view(torch.uint8)
    values = _get_e2m1_values(raw.device)
    low = raw & 0x0F
    high = raw >> 4
    nibbles = torch.stack((low, high), dim=-1).reshape(*raw.shape[:-1], -1)
    magnitude = values[(nibbles & 0x7).to(torch.int64)]
    return torch.where(nibbles & 0x8 != 0, -magnitude, magnitude)


def quantize_nvfp4_block16(
    tensor: torch.Tensor, norm_const: float | torch.Tensor = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """NVFP4-quantize along the trailing dim with per-16 FP8-E4M3 block scales.

    Returns ``(packed_data, scale)``: packed E2M1 with the trailing dim halved
    and an E4M3 scale plane with the trailing dim divided by 16. Mirrors the
    kernel epilogue's ``nvfp4_quant_impl`` / the harness ``quant_nvfp4``:
    ``scale = e4m3(absmax / 6 * norm_const)``, data scaled by
    ``norm_const / round_trip(scale)`` (zero where the scale is zero).
    """
    if tensor.shape[-1] % Nvfp4BlockSize != 0:
        raise ValueError(
            f"trailing dim ({tensor.shape[-1]}) must be a multiple of {Nvfp4BlockSize}."
        )
    fp32 = tensor.to(torch.float32)
    blocked = fp32.reshape(*fp32.shape[:-1], -1, Nvfp4BlockSize)
    absmax = blocked.abs().amax(dim=-1)
    scale_f32 = (absmax * (norm_const / _E2M1_MAX)).clamp(
        min=-_FP8_MAX[torch.float8_e4m3fn], max=_FP8_MAX[torch.float8_e4m3fn]
    )
    scale_fp8 = scale_f32.to(torch.float8_e4m3fn)
    scale_rt = scale_fp8.to(torch.float32)
    acc_scale = torch.where(
        scale_rt > 0, norm_const / scale_rt.clamp_min(2.0**-126), 0.0
    )
    scaled = (blocked * acc_scale.unsqueeze(-1)).reshape(fp32.shape)
    return pack_f32_to_fp4(scaled), scale_fp8
