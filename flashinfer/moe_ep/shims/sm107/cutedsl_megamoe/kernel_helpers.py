# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Torch quantization, weight layouts, and numerical reference for SM107 MegaMoE.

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

from typing import Optional, Sequence, Tuple

import torch

from flashinfer.moe_ep._block_quantization import (
    Mxfp8BlockSize,
    Nvfp4BlockSize,
    pack_f32_to_fp4,
    quantize_mxfp4_block32,
    quantize_mxfp8_block32,
    quantize_nvfp4_block16,
    unpack_fp4_to_f32,
)
from flashinfer.moe_ep._compat import deprecated_aliases
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.activation import (
    fc1_rows_per_intermediate,
)

GateUpInterleave = 16  # fixed by the swap-AB gated-act epilogue (gate/up stripe)
SfAtomRows = 128  # to_blocked pads rows to 128 (32x4 atoms x 4-row group)
SfAtomCols = 4


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def round_up(a: int, b: int) -> int:
    return ceil_div(a, b) * b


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


def preprocess_block_scaled_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    quant_kind: str,
    intermediate_size: int,
    chunk_rows: int = 128,
    gated: bool = True,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Quantize one expert at a time, with bounded row-wise scratch storage.

    Row chunks align with the 128-row SF swizzle atom, so their swizzled
    scales can be copied directly into the final plane. No full FP32 expert
    bank or eight-way FP4 distance bank is materialized.
    """
    if chunk_rows <= 0 or chunk_rows % SfAtomRows:
        raise ValueError(f"chunk_rows must be a positive multiple of {SfAtomRows}.")
    if quant_kind == "nvfp4":
        data_dtype = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        sf_dtype, sf_vec, packing = torch.float8_e4m3fn, Nvfp4BlockSize, 2
    elif quant_kind in ("mxfp4", "mxfp4_mxfp8"):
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
    fc1_rows = (2 if gated else 1) * intermediate_size
    if rows != fc1_rows or w2.shape != (
        experts,
        hidden,
        intermediate_size,
    ):
        raise ValueError(
            f"canonical weight shapes must match FC1 {(experts, fc1_rows, hidden)} "
            f"and FC2 {(experts, hidden, intermediate_size)}."
        )
    intermediate_alignment = (
        4 * sf_vec
        if not gated or quant_kind in ("mxfp4", "mxfp4_mxfp8")
        else 2 * sf_vec
    )
    if hidden % (4 * sf_vec) or intermediate_size % intermediate_alignment:
        raise ValueError(
            "weight dimensions do not satisfy the SM107 scale-vector alignment."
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
                elif quant_kind in ("mxfp4", "mxfp4_mxfp8"):
                    q, sf = quantize_mxfp4_block32(block)
                else:
                    q, sf = quantize_mxfp8_block32(block, data_dtype)
                data[expert, begin:end].view(torch.uint8).copy_(q.view(torch.uint8))
                swizzled = to_blocked(sf.view(torch.uint8))
                offset = begin * sf_cols
                scales[expert, offset : offset + swizzled.numel()].copy_(swizzled)
        return data.permute(0, 2, 1), scales.view(sf_dtype)

    return transform(w13, gate_up=gated), transform(w2, gate_up=False)


def preprocess_prequantized_block_scaled_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    quant_kind: str,
    hidden_size: int,
    intermediate_size: int,
    gated: bool = True,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Convert canonical packed weights and raw block scales without requantizing.

    With gated=True, FC1 contains all gate rows followed by all up rows. Both data and scales
    undergo the same 16-row interleave before scales are padded and swizzled.
    Packed FP4 data may use uint8 storage; scale tensors must carry their FP8 dtype
    so that the scale encoding is explicit. With gated=False, FC1 has I rows
    and retains its row order (the nongated layout).
    """
    allowed_data: Tuple[torch.dtype, ...]
    if quant_kind == "nvfp4":
        data_dtype = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        sf_dtype, sf_vec, packing = torch.float8_e4m3fn, Nvfp4BlockSize, 2
        allowed_data = (data_dtype, torch.uint8)
    elif quant_kind in ("mxfp4", "mxfp4_mxfp8"):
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
    intermediate_alignment = (
        4 * sf_vec
        if not gated or quant_kind in ("mxfp4", "mxfp4_mxfp8")
        else 2 * sf_vec
    )
    if hidden_size % (4 * sf_vec) or intermediate_size % intermediate_alignment:
        raise ValueError(
            "weight dimensions do not satisfy the SM107 scale-vector alignment."
        )
    legs = (
        ("w13", w13, w13_scale, (2 if gated else 1) * intermediate_size, hidden_size),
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

    return transform(w13, w13_scale, gate_up=gated), transform(
        w2, w2_scale, gate_up=False
    )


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
    if quant_kind in ("nvfp4", "mxfp4"):
        data = unpack_fp4_to_f32(x_data[:num_tokens])[:, :hidden]
        vec = Nvfp4BlockSize if quant_kind == "nvfp4" else Mxfp8BlockSize
    else:
        data = x_data[:num_tokens, :hidden].to(torch.float32)
        vec = Mxfp8BlockSize
    sf = scale_to_f32(x_sf[:num_tokens, : hidden // vec])
    return data * sf.repeat_interleave(vec, dim=1)


def _dequant_weight_k_major(
    quant_kind: str, weight: torch.Tensor, sf_raw: torch.Tensor
) -> torch.Tensor:
    """K-major weight (N, K[packed]) + raw SF (N, K/vec) -> fp32 (N, K)."""
    if quant_kind in ("nvfp4", "mxfp4", "mxfp4_mxfp8"):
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
    if quant_kind == "mxfp4":
        return quantize_mxfp4_block32(act)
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
def compute_megamoe_reference_sm107_block_scaled(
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
    activation: str = "swiglu",
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
    fc1_alpha: Optional[torch.Tensor] = None,
    fc2_alpha: Optional[torch.Tensor] = None,
    fc1_norm_const: Optional[torch.Tensor] = None,
    swiglu_alpha: Optional[float] = None,
    swiglu_beta: Optional[float] = None,
) -> torch.Tensor:
    """Pure-torch single-rank oracle for the SM107 block-scaled inference kernel.

    Evaluates MoE math from staged quantized inputs and transformed weights.
    It shares quantization helpers with preprocessing. Activation evaluation,
    GEMM accumulation, intermediate requantization, and expert-output reduction
    can round differently from the kernel; compare outputs with tolerances.

    Weight tensors are K-MAJOR PHYSICAL layout (what the transforms build
    before the logical transpose view): ``fc1_weight_k_major
    (E, 2I, hidden[packed])`` with the 16-interleaved gate/up N axis and raw SF
    ``(E, 2I, hidden/vec)``; ``fc2_weight_k_major (E, hidden, I[packed])`` with
    raw SF ``(E, hidden, I/vec)``. Nongated FC1 uses I rather than 2I rows,
    with no gate/up interleave.
    """
    fc1_rows = fc1_rows_per_intermediate(activation)
    nongated = fc1_rows == 1
    if nongated and any(
        v is not None
        for v in (gate_up_clamp, situ_beta, situ_linear_beta, swiglu_alpha, swiglu_beta)
    ):
        raise ValueError("clamped_relu2 uses a fixed scale of 16")
    if situ_beta is None and situ_linear_beta is not None:
        raise ValueError("situ_linear_beta requires situ_beta.")
    if (swiglu_alpha is None) != (swiglu_beta is None):
        raise ValueError("swiglu_alpha and swiglu_beta must be set together.")
    device = topk_idx.device
    tokens = x_data.shape[0] if num_tokens is None else num_tokens
    num_local_experts, fc1_out, _ = fc1_weight_k_major.shape
    hidden = fc2_weight_k_major.shape[1]
    intermediate = fc1_out // fc1_rows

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
            sf1 = from_blocked(sf1, fc1_out, hidden // vec)
            sf2 = from_blocked(sf2, hidden, intermediate // vec)
        w1 = _dequant_weight_k_major(quant_kind, fc1_weight_k_major[local_e], sf1)
        fc1 = x[src_t] @ w1.transpose(
            0, 1
        )  # (v, I) nongated; otherwise (v, 2I) with gate/up stripes
        if fc1_alpha is not None:
            fc1 = fc1 * fc1_alpha[local_e]
        if nongated:
            act = (16.0 * torch.tanh(torch.relu(fc1) / 16.0)).square()
        else:
            pairs = fc1.view(-1, intermediate // GateUpInterleave, 2, GateUpInterleave)
            gate, up = pairs[:, :, 0, :], pairs[:, :, 1, :]
            if gate_up_clamp is not None:
                gate = gate.clamp(max=gate_up_clamp)
                up = up.clamp(min=-gate_up_clamp, max=gate_up_clamp)
            if situ_beta is not None:
                gate = situ_beta * torch.tanh(gate / situ_beta) * torch.sigmoid(gate)
                if situ_linear_beta is not None:
                    up = situ_linear_beta * torch.tanh(up / situ_linear_beta)
                act = (up * gate).reshape(-1, intermediate)
            elif swiglu_alpha is not None:
                act = (
                    (up + swiglu_beta) * gate * torch.sigmoid(swiglu_alpha * gate)
                ).reshape(-1, intermediate)
            else:
                act = (up * (gate * torch.sigmoid(gate))).reshape(-1, intermediate)
        if apply_routing_weights_before_fc2:
            act = act * topk_weights[src_t, src_k].to(torch.float32).unsqueeze(-1)
        # In-kernel FC2-input requantization (the FC1->FC2 wire format).
        norm_const = 1.0 if fc1_norm_const is None else fc1_norm_const[local_e]
        act_q, act_sf = _quantize_fc2_wire(quant_kind, act, norm_const)
        vec = Nvfp4BlockSize if quant_kind == "nvfp4" else Mxfp8BlockSize
        if quant_kind in ("nvfp4", "mxfp4"):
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
    "compute_megamoe_reference_sm107_block_scaled",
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
