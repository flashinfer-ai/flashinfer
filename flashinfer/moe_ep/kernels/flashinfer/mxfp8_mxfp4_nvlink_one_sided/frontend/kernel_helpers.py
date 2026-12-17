# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch quantization, weight layouts, and numerical reference for block-scaled MegaMoE.

The upstream quantization and layout helpers live in ``tester/``, outside
the vendored kernel export. These helpers supply the corresponding operations:

- MXFP4 weights and MXFP8 activations use per-32 E8M0 block scales
  rounded up to powers of two.
- NVFP4 uses per-16 E4M3 block scales from ``absmax / 6 * norm_const`` and
  scales data by ``norm_const / round_trip(scale)`` before FP4 encoding.
- Weight scales use the 32x4x4 atom swizzle, flattened per expert.

The reference uses Torch division and activation functions. The kernel uses
approximate device operations, and GEMM accumulation, intermediate
requantization, and expert-output reduction can also round differently.
Output checks use relative L2 tolerances; layout-only checks compare bytes.
"""

from __future__ import annotations

from functools import cache
from typing import Optional, Sequence, Tuple

import torch

from flashinfer.moe_ep._compat import deprecated_aliases

Mxfp8BlockSize = 32
Nvfp4BlockSize = 16
GateUpInterleave = 16  # fixed by the swap-AB gated-act epilogue (gate/up stripe)
SfAtomRows = 128  # to_blocked pads rows to 128 (32x4 atoms x 4-row group)
SfAtomCols = 4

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


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def round_up(a: int, b: int) -> int:
    return ceil_div(a, b) * b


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
    limit = _FP8_MAX[data_dtype]
    data = (
        (blocked / scale.unsqueeze(-1))
        .clamp(-limit, limit)
        .reshape(fp32.shape)
        .to(data_dtype)
    )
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


def e8m0_to_f32(scale: torch.Tensor) -> torch.Tensor:
    """Decode typed E8M0 scales or raw E8M0 bytes as FP32."""
    codes = scale.view(torch.uint8).to(torch.int32)
    bits = codes << 23
    # E8M0 code 0 encodes 2**-127; code 255 encodes NaN.
    bits = torch.where(codes == 0, 0x00400000, bits)
    bits = torch.where(codes == 255, 0x7FC00000, bits)
    return bits.view(torch.float32)


def scale_to_f32(scale: torch.Tensor) -> torch.Tensor:
    """Decode typed E4M3 or E8M0 scales; raw uint8 bytes mean E8M0."""
    if scale.dtype == torch.float8_e4m3fn:
        return scale.to(torch.float32)
    return e8m0_to_f32(scale)


def to_blocked(scale_2d: torch.Tensor) -> torch.Tensor:
    """Pad and apply the 32x4x4 SF atom swizzle to one raw 2D scale (-> flat)."""
    if scale_2d.dim() != 2:
        raise ValueError(f"expected 2D scale tensor, got {scale_2d.dim()}D.")
    rows, cols = scale_2d.shape
    if rows == 0 or cols == 0:
        return scale_2d.new_empty((0,))
    row_blocks = ceil_div(rows, SfAtomRows)
    col_blocks = ceil_div(cols, SfAtomCols)
    padded_rows = row_blocks * SfAtomRows
    padded_cols = col_blocks * SfAtomCols
    padded = scale_2d
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros(
            (padded_rows, padded_cols), dtype=scale_2d.dtype, device=scale_2d.device
        )
        padded[:rows, :cols] = scale_2d
    blocks = padded.view(row_blocks, SfAtomRows, col_blocks, SfAtomCols).permute(
        0, 2, 1, 3
    )
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return rearranged.flatten()


def swizzled_flat_sf_size(rows: int, cols: int) -> int:
    """numel of ``to_blocked`` output for a raw ``(rows, cols)`` SF plane."""
    return round_up(rows, SfAtomRows) * round_up(cols, SfAtomCols)


def from_blocked(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Recover the logical scale plane from one expert's swizzled bytes."""
    rb, cb = ceil_div(rows, SfAtomRows), ceil_div(cols, SfAtomCols)
    raw = scale.view(torch.uint8).reshape(rb, cb, 32, 4, 4)
    raw = raw.permute(0, 1, 3, 2, 4).reshape(rb, cb, SfAtomRows, SfAtomCols)
    raw = raw.permute(0, 2, 1, 3).reshape(rb * SfAtomRows, cb * SfAtomCols)
    return raw[:rows, :cols].contiguous().view(scale.dtype)


def interleave_gate_up_16(w13: torch.Tensor, *, intermediate_size: int) -> torch.Tensor:
    """Reorder canonical gate‖up halves into the kernel's 16-row pair stripes.

    ``w13`` is ``(..., 2*intermediate, hidden)`` with the gate rows first;
    the swap-AB gated-act epilogue's FC1 N axis expects
    ``(pair, {gate, up}, 16)`` stripes.
    """
    fc1_out = 2 * intermediate_size
    if w13.shape[-2] != fc1_out:
        raise ValueError(f"w13 N axis {w13.shape[-2]} != 2*intermediate {fc1_out}.")
    if intermediate_size % GateUpInterleave != 0:
        raise ValueError(
            f"intermediate_size ({intermediate_size}) must be a multiple of "
            f"the gate/up interleave {GateUpInterleave}."
        )
    pairs = intermediate_size // GateUpInterleave
    gate, up = w13.unflatten(-2, (2, intermediate_size)).unbind(dim=-3)
    gate = gate.unflatten(-2, (pairs, GateUpInterleave))
    up = up.unflatten(-2, (pairs, GateUpInterleave))
    return torch.stack((gate, up), dim=-3).flatten(-4, -2)


def default_weight_layout(quant_kind: str) -> str:
    """Block-major for MXFP4 weights, where it is qualified; K-major otherwise."""
    return "blockmajor" if quant_kind == "mxfp4_mxfp8" else "kmajor"


def apply_weight_layout(
    leg: Tuple[torch.Tensor, torch.Tensor], weight_layout: str, quant_kind: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Store a K-major (weight, scale) leg in ``weight_layout`` and tag the weight with it.

    The tag lets the launch path reject weights prepared for another layout: both
    layouts share one shape, dtype and stride signature.
    """
    weight, scale = leg
    if weight_layout == "blockmajor":
        if quant_kind != "mxfp4_mxfp8":
            raise ValueError("block-major weights are qualified for mxfp4_mxfp8 only.")
        weight = block_major_k_weights(weight)
    elif weight_layout != "kmajor":
        raise ValueError(
            f"weight_layout must be kmajor or blockmajor, got {weight_layout!r}."
        )
    weight._mega_weight_layout = weight_layout
    return weight, scale


def preprocess_block_scaled_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    quant_kind: str,
    intermediate_size: int,
    chunk_rows: int = 128,
    weight_layout: Optional[str] = None,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Quantize one expert at a time, with bounded row-wise scratch storage.

    Row chunks align with the 128-row SF swizzle atom, so their swizzled
    scales can be copied directly into the final plane. No full FP32 expert
    bank or eight-way FP4 distance bank is materialized. ``weight_layout``
    (default ``default_weight_layout(quant_kind)``) must match the config's.
    """
    if chunk_rows <= 0 or chunk_rows % SfAtomRows:
        raise ValueError(f"chunk_rows must be a positive multiple of {SfAtomRows}.")
    if quant_kind == "nvfp4":
        data_dtype = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        sf_dtype, sf_vec, packing = torch.float8_e4m3fn, Nvfp4BlockSize, 2
    elif quant_kind == "mxfp4_mxfp8":
        data_dtype = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        sf_dtype, sf_vec, packing = torch.float8_e8m0fnu, Mxfp8BlockSize, 2
    elif quant_kind in ("mxfp8_e4m3", "mxfp8_e5m2"):
        data_dtype = (
            torch.float8_e4m3fn if quant_kind == "mxfp8_e4m3" else torch.float8_e5m2
        )
        sf_dtype, sf_vec, packing = torch.float8_e8m0fnu, Mxfp8BlockSize, 1
    else:
        raise ValueError(f"unsupported quant_kind {quant_kind!r}.")

    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("canonical w13 and w2 must both be 3D tensors.")
    experts, rows, hidden = w13.shape
    if experts <= 0 or hidden <= 0 or intermediate_size <= 0:
        raise ValueError("expert count, hidden, and intermediate must be positive.")
    if rows != 2 * intermediate_size or w2.shape != (
        experts,
        hidden,
        intermediate_size,
    ):
        raise ValueError("canonical weight shapes must be [E, 2I, H] and [E, H, I].")
    intermediate_alignment = 4 * sf_vec if quant_kind == "mxfp4_mxfp8" else 2 * sf_vec
    if hidden % (4 * sf_vec) or intermediate_size % intermediate_alignment:
        raise ValueError(
            "weight dimensions do not satisfy the block-scaled scale-vector alignment."
        )
    if (
        w13.device != w2.device
        or not w13.is_floating_point()
        or not w2.is_floating_point()
    ):
        raise ValueError(
            "canonical weights must be floating-point tensors on the same device."
        )

    def transform(weight: torch.Tensor, *, gate_up: bool):
        experts, rows, cols = weight.shape
        data = torch.empty(
            (experts, rows, cols // packing), dtype=data_dtype, device=weight.device
        )
        sf_cols = round_up(cols // sf_vec, SfAtomCols)
        scales = torch.empty(
            (experts, swizzled_flat_sf_size(rows, cols // sf_vec)),
            dtype=torch.uint8,
            device=weight.device,
        )
        for expert in range(experts):
            source = weight[expert]
            if gate_up:
                source = interleave_gate_up_16(
                    source, intermediate_size=intermediate_size
                )
            for begin in range(0, rows, chunk_rows):
                end = min(begin + chunk_rows, rows)
                block = source[begin:end].to(torch.float32).contiguous()
                if quant_kind == "nvfp4":
                    q, sf = quantize_nvfp4_block16(block)
                elif quant_kind == "mxfp4_mxfp8":
                    q, sf = quantize_mxfp4_block32(block)
                else:
                    q, sf = quantize_mxfp8_block32(block, data_dtype)
                data[expert, begin:end].view(torch.uint8).copy_(q.view(torch.uint8))
                swizzled = to_blocked(sf.view(torch.uint8))
                offset = begin * sf_cols
                scales[expert, offset : offset + swizzled.numel()].copy_(swizzled)
        return data.permute(0, 2, 1), scales.view(sf_dtype)

    layout = weight_layout or default_weight_layout(quant_kind)
    return (
        apply_weight_layout(transform(w13, gate_up=True), layout, quant_kind),
        apply_weight_layout(transform(w2, gate_up=False), layout, quant_kind),
    )


def preprocess_prequantized_block_scaled_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    quant_kind: str,
    hidden_size: int,
    intermediate_size: int,
    weight_layout: Optional[str] = None,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Convert canonical packed weights and raw block scales without requantizing.

    FC1 contains all gate rows followed by all up rows. Both data and scales
    undergo the same 16-row interleave before scales are padded and swizzled.
    Packed FP4 data may use uint8 storage; scale tensors must carry their FP8 dtype
    so that the scale encoding is explicit. ``weight_layout`` (default
    ``default_weight_layout(quant_kind)``) must match the config's.
    """
    allowed_data: Tuple[torch.dtype, ...]
    if quant_kind == "nvfp4":
        data_dtype = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        sf_dtype, sf_vec, packing = torch.float8_e4m3fn, Nvfp4BlockSize, 2
        allowed_data = (data_dtype, torch.uint8)
    elif quant_kind == "mxfp4_mxfp8":
        data_dtype = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        sf_dtype, sf_vec, packing = torch.float8_e8m0fnu, Mxfp8BlockSize, 2
        allowed_data = (data_dtype, torch.uint8)
    elif quant_kind in ("mxfp8_e4m3", "mxfp8_e5m2"):
        data_dtype = (
            torch.float8_e4m3fn if quant_kind == "mxfp8_e4m3" else torch.float8_e5m2
        )
        sf_dtype, sf_vec, packing = torch.float8_e8m0fnu, Mxfp8BlockSize, 1
        allowed_data = (data_dtype,)
    else:
        raise ValueError(f"unsupported quant_kind {quant_kind!r}.")
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("prequantized w13 and w2 must both be 3D tensors.")
    experts = w13.shape[0]
    if experts <= 0 or hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("expert count, hidden, and intermediate must be positive.")
    intermediate_alignment = 4 * sf_vec if quant_kind == "mxfp4_mxfp8" else 2 * sf_vec
    if hidden_size % (4 * sf_vec) or intermediate_size % intermediate_alignment:
        raise ValueError(
            "weight dimensions do not satisfy the block-scaled scale-vector alignment."
        )
    legs = (
        ("w13", w13, w13_scale, 2 * intermediate_size, hidden_size),
        ("w2", w2, w2_scale, hidden_size, intermediate_size),
    )
    for name, weight, scale, rows, cols in legs:
        if tuple(weight.shape) != (experts, rows, cols // packing):
            raise ValueError(
                f"{name} must have shape {(experts, rows, cols // packing)}."
            )
        if tuple(scale.shape) != (experts, rows, cols // sf_vec):
            raise ValueError(
                f"{name}_scale must have shape {(experts, rows, cols // sf_vec)}."
            )
        if weight.dtype not in allowed_data or scale.dtype != sf_dtype:
            raise ValueError(
                f"{name} requires {allowed_data} data and {sf_dtype} block scales."
            )
        if weight.device != w13.device or scale.device != w13.device:
            raise ValueError("all prequantized weights and scales must share a device.")

    def transform(weight, scale, *, gate_up):
        data = weight.view(torch.uint8)
        sf = scale.view(torch.uint8)
        if gate_up:
            data = interleave_gate_up_16(data, intermediate_size=intermediate_size)
            sf = interleave_gate_up_16(sf, intermediate_size=intermediate_size)
        swizzled = torch.stack([to_blocked(s) for s in sf])
        data = data.contiguous()
        # A contiguous slice can retain an unaligned checkpoint-storage offset.
        if data.data_ptr() % 16:
            data = data.clone()
        return data.view(data_dtype).permute(0, 2, 1), swizzled.view(sf_dtype)

    layout = weight_layout or default_weight_layout(quant_kind)
    return (
        apply_weight_layout(
            transform(w13, w13_scale, gate_up=True), layout, quant_kind
        ),
        apply_weight_layout(transform(w2, w2_scale, gate_up=False), layout, quant_kind),
    )


def block_major_k_weights(
    weight: torch.Tensor, *, block_rows: int = 128, block_k: int = 128, packing: int = 2
) -> torch.Tensor:
    """Reorder a K-major transformed weight so every (block_rows, block_k) block is contiguous.

    ``weight`` is the (experts, K / packing, rows) K-major view that
    ``preprocess_prequantized_block_scaled_weights`` returns. The result keeps
    that shape, dtype, and strides, but its bytes are stored in
    (expert, row block, K block, row in block, K in block) order, which is what
    the kernel's ``weight_layout="blockmajor"`` A view addresses.
    """
    experts, k_bytes, rows = weight.shape
    block_k_bytes = block_k // packing
    if rows % block_rows or k_bytes % block_k_bytes:
        raise ValueError(
            f"weight ({rows} rows, {k_bytes} K bytes) is not divisible into blocks."
        )
    data = weight.permute(0, 2, 1).view(torch.uint8)
    blocked = (
        data.reshape(
            experts,
            rows // block_rows,
            block_rows,
            k_bytes // block_k_bytes,
            block_k_bytes,
        )
        .permute(0, 1, 3, 2, 4)
        .contiguous()
    )
    return blocked.view(experts, rows, k_bytes).view(weight.dtype).permute(0, 2, 1)


def concatenate_block_scaled_weights(
    parts: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Join expert chunks without changing the physical K-major layout."""
    if not parts:
        raise ValueError("at least one transformed weight chunk is required.")
    weights = torch.cat(
        [w.permute(0, 2, 1).view(torch.uint8) for w, _ in parts], dim=0
    ).view(parts[0][0].dtype)
    scales = torch.cat([sf.view(torch.uint8) for _, sf in parts], dim=0).view(
        parts[0][1].dtype
    )
    return weights.permute(0, 2, 1), scales


def _dequant_activation(
    quant_kind: str,
    x_data: torch.Tensor,
    x_sf: torch.Tensor,
    num_tokens: int,
    hidden: int,
) -> torch.Tensor:
    """Staged activation payload + raw per-token SF plane -> fp32 (tokens, hidden)."""
    if quant_kind == "nvfp4":
        data = unpack_fp4_to_f32(x_data[:num_tokens])[:, :hidden]
        vec = Nvfp4BlockSize
    else:
        data = x_data[:num_tokens, :hidden].to(torch.float32)
        vec = Mxfp8BlockSize
    sf = scale_to_f32(x_sf[:num_tokens, : hidden // vec])
    return data * sf.repeat_interleave(vec, dim=1)


def _dequant_weight_k_major(
    quant_kind: str, weight: torch.Tensor, sf_raw: torch.Tensor
) -> torch.Tensor:
    """K-major weight (N, K[packed]) + raw SF (N, K/vec) -> fp32 (N, K)."""
    if quant_kind in ("nvfp4", "mxfp4_mxfp8"):
        data = unpack_fp4_to_f32(weight)
        vec = Nvfp4BlockSize if quant_kind == "nvfp4" else Mxfp8BlockSize
    else:
        data = weight.to(torch.float32)
        vec = Mxfp8BlockSize
    return data * scale_to_f32(sf_raw).repeat_interleave(vec, dim=1)


def _quantize_fc2_wire(
    quant_kind: str, act: torch.Tensor, norm_const: float | torch.Tensor = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Emulate the in-kernel FC1->FC2 wire quantization for one expert."""
    if quant_kind == "nvfp4":
        return quantize_nvfp4_block16(act, norm_const)
    data_dtype = (
        torch.float8_e5m2 if quant_kind == "mxfp8_e5m2" else torch.float8_e4m3fn
    )
    return quantize_mxfp8_block32(act, data_dtype)


def round_trip_combine(tensor: torch.Tensor, combine_dtype: str) -> torch.Tensor:
    """Emulate FC2 return quantization and dequantization before top-k reduction."""
    value = tensor.to(torch.bfloat16).float()
    if combine_dtype == "bf16":
        return value
    if combine_dtype == "nvfp4":
        blocks = value.reshape(*value.shape[:-1], -1, 16)
        # The wire stores BF16 amax, unlike the E4M3 scales used by NVFP4 weights.
        amax = blocks.abs().amax(dim=-1)
        scale = amax * (1.0 / 6.0)
        encoded = blocks * torch.where(scale > 0, scale.reciprocal(), 0).unsqueeze(-1)
        packed = pack_f32_to_fp4(encoded.reshape(value.shape))
        return unpack_fp4_to_f32(packed) * scale.repeat_interleave(16, dim=-1)
    if combine_dtype == "mxfp8":
        data, sf = quantize_mxfp8_block32(value, torch.float8_e4m3fn)
        return data.float() * scale_to_f32(sf).repeat_interleave(32, dim=-1)
    raise ValueError(f"unsupported combine_dtype {combine_dtype!r}")


@deprecated_aliases(apply_topk_at_fc1="apply_routing_weights_before_fc2")
def compute_megamoe_reference_block_scaled(
    x_data: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    fc1_weight_k_major: torch.Tensor,
    fc1_weight_sf_raw: torch.Tensor,
    fc2_weight_k_major: torch.Tensor,
    fc2_weight_sf_raw: torch.Tensor,
    *,
    quant_kind: str,
    local_expert_offset: int,
    gate_up_clamp: Optional[float],
    apply_routing_weights_before_fc2: bool,
    num_tokens: Optional[int] = None,
    weight_scales_are_swizzled: bool = False,
    combine_dtype: str = "bf16",
    return_fp32: bool = False,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    fc1_alpha: Optional[torch.Tensor] = None,
    fc2_alpha: Optional[torch.Tensor] = None,
    fc1_norm_const: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-torch single-rank oracle for the Blackwell block-scaled kernel.

    Evaluates MoE math from staged quantized inputs and transformed weights.
    It shares quantization helpers with preprocessing. Activation evaluation,
    GEMM accumulation, intermediate requantization, and expert-output reduction
    can round differently from the kernel; compare outputs with tolerances.

    Weight tensors are K-MAJOR PHYSICAL layout (what the transforms build
    before the logical transpose view): ``fc1_weight_k_major
    (E, 2I, hidden[packed])`` with the 16-interleaved gate/up N axis and raw SF
    ``(E, 2I, hidden/vec)``; ``fc2_weight_k_major (E, hidden, I[packed])`` with
    raw SF ``(E, hidden, I/vec)``.
    """
    if (situ_beta is None) != (situ_linear_beta is None):
        raise ValueError("SiTU requires both beta parameters.")
    device = topk_idx.device
    tokens = x_data.shape[0] if num_tokens is None else num_tokens
    num_local_experts, fc1_out, _ = fc1_weight_k_major.shape
    hidden = fc2_weight_k_major.shape[1]
    intermediate = fc1_out // 2

    x = _dequant_activation(quant_kind, x_data, x_sf, tokens, hidden)

    idx = topk_idx[:tokens].to(torch.int64)
    output = torch.zeros((x_data.shape[0], hidden), dtype=torch.float32, device=device)

    for local_e in range(num_local_experts):
        routed = (idx == local_expert_offset + local_e).nonzero(as_tuple=False)
        if routed.shape[0] == 0:
            continue
        src_t, src_k = routed[:, 0], routed[:, 1]
        vec = Nvfp4BlockSize if quant_kind == "nvfp4" else Mxfp8BlockSize
        sf1, sf2 = fc1_weight_sf_raw[local_e], fc2_weight_sf_raw[local_e]
        if weight_scales_are_swizzled:
            sf1 = from_blocked(sf1, 2 * intermediate, hidden // vec)
            sf2 = from_blocked(sf2, hidden, intermediate // vec)
        w1 = _dequant_weight_k_major(quant_kind, fc1_weight_k_major[local_e], sf1)
        fc1 = x[src_t] @ w1.transpose(0, 1)  # (v, 2I): (pair, {gate,up}, 16)
        if fc1_alpha is not None:
            fc1 = fc1 * fc1_alpha[local_e]
        pairs = fc1.view(-1, intermediate // GateUpInterleave, 2, GateUpInterleave)
        gate, up = pairs[:, :, 0, :], pairs[:, :, 1, :]
        if gate_up_clamp is not None:
            gate = gate.clamp(max=gate_up_clamp)
            up = up.clamp(min=-gate_up_clamp, max=gate_up_clamp)
        if situ_beta is not None:
            gate = situ_beta * torch.tanh(gate / situ_beta) * torch.sigmoid(gate)
            up = situ_linear_beta * torch.tanh(up / situ_linear_beta)
            act = (up * gate).reshape(-1, intermediate)
        else:
            act = (up * (gate * torch.sigmoid(gate))).reshape(-1, intermediate)
        if apply_routing_weights_before_fc2:
            act = act * topk_weights[src_t, src_k].to(torch.float32).unsqueeze(-1)
        # In-kernel FC2-input requantization (the FC1->FC2 wire format).
        norm_const = 1.0 if fc1_norm_const is None else fc1_norm_const[local_e]
        act_q, act_sf = _quantize_fc2_wire(quant_kind, act, norm_const)
        vec = Nvfp4BlockSize if quant_kind == "nvfp4" else Mxfp8BlockSize
        if quant_kind == "nvfp4":
            act = unpack_fp4_to_f32(act_q)
        else:
            act = act_q.to(torch.float32)
        act = act * scale_to_f32(act_sf).repeat_interleave(vec, dim=1)
        w2 = _dequant_weight_k_major(quant_kind, fc2_weight_k_major[local_e], sf2)
        term = act @ w2.transpose(0, 1)
        if fc2_alpha is not None:
            term = term * fc2_alpha[local_e]
        term = round_trip_combine(term, combine_dtype)
        if not apply_routing_weights_before_fc2:
            term = term * topk_weights[src_t, src_k].to(torch.float32).unsqueeze(-1)
        output.index_add_(0, src_t, term)

    return output if return_fp32 else output.to(torch.bfloat16)


__all__ = [
    "GateUpInterleave",
    "Mxfp8BlockSize",
    "Nvfp4BlockSize",
    "ceil_div",
    "compute_megamoe_reference_block_scaled",
    "concatenate_block_scaled_weights",
    "e8m0_to_f32",
    "from_blocked",
    "interleave_gate_up_16",
    "pack_f32_to_fp4",
    "preprocess_block_scaled_weights",
    "preprocess_prequantized_block_scaled_weights",
    "quantize_mxfp4_block32",
    "quantize_mxfp8_block32",
    "quantize_nvfp4_block16",
    "round_up",
    "round_trip_combine",
    "scale_to_f32",
    "swizzled_flat_sf_size",
    "to_blocked",
    "unpack_fp4_to_f32",
]
