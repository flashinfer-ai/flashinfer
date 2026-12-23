# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Combine format and tensor conversion helpers for MegaMoE references."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
import torch

from ..comm.token_comm import CombineFormat
from ..common.host_utils import mxfp8_quantize_per_block_32_row
from ..common.megamoe_constants import Nvfp4E2M1RcpLimit
from .runner_common import (
    unpack_fp4_to_f32,
    dequant_block_scale_to_fp32,
    _pack_f32_to_fp4,
    _rcp_approx_ftz_f32_cuda,
)


def combine_roundtrip_to_fp32(
    terms_fp32: torch.Tensor,           # (..., hidden) fp32 per-(token, topk) fc2 terms
    combine_format: CombineFormat,
) -> torch.Tensor:
    """Round-trip the fc2 terms through the combine wire format.

    Quantize then dequantize each block exactly as the device combine encoder +
    topk_reduce do, returning the fp32 values topk_reduce reduces over. The bf16
    baseline is identity (terms are already bf16). The fp4 path stores a per-16
    bf16 amax (decode scale = amax / 6) and packs e2m1 with the shared
    nearest-fp4 LUT; the mxfp8 path reuses the standard per-32 e8m0 quantizer.
    Decode mirrors topk_reduce: plain ``unpack * stored_scale``.
    """
    if not combine_format.is_quantized:
        return terms_fp32

    block = combine_format.scale_block
    *lead, hidden = terms_fp32.shape
    if hidden % block != 0:
        raise ValueError(
            f"hidden ({hidden}) must be a multiple of scale_block ({block})."
        )

    if combine_format.act_dtype is cutlass.Float4E2M1FN:
        blocked = terms_fp32.reshape(*lead, hidden // block, block)
        amax = blocked.abs().amax(dim=-1)
        # amax of a bf16 set is itself a bf16 value, so storing it as bf16 is
        # lossless; decode scale = amax / 6 (matches topk_reduce's * RcpLimit).
        decode_scale = amax.to(torch.bfloat16).float() * Nvfp4E2M1RcpLimit
        # Encode with the reciprocal of the *stored* scale (round-trip idiom);
        # rcp.approx.ftz matches the device encoder. amax==0 -> 0 (codes stay 0).
        enc_scale = _rcp_approx_ftz_f32_cuda(decode_scale.contiguous())
        enc_scale = torch.where(
            decode_scale > 0, enc_scale, torch.zeros_like(enc_scale)
        )
        codes = _pack_f32_to_fp4(blocked * enc_scale.unsqueeze(-1))
        deq = unpack_fp4_to_f32(codes) * decode_scale.unsqueeze(-1)
        return deq.reshape(*lead, hidden)

    # mxfp8-family combine (e4m3 or e5m2): standard per-32 e8m0 round-trip.
    torch_act_dtype = {
        cutlass.Float8E4M3FN: torch.float8_e4m3fn,
        cutlass.Float8E5M2: torch.float8_e5m2,
    }[combine_format.act_dtype]
    flat = terms_fp32.reshape(-1, hidden)
    codes, scale_e8m0 = mxfp8_quantize_per_block_32_row(flat, torch_act_dtype)
    deq = dequant_block_scale_to_fp32(codes, scale_e8m0, block)
    return deq.reshape(*lead, hidden)


def _to_cute_tensor(tensor: torch.Tensor, assumed_align: int = 32) -> cute.Tensor:
    cute_tensor = cutlass_torch.from_dlpack(tensor, assumed_align=assumed_align)
    if tensor.dim() <= 1:
        return cute_tensor
    leading_dim = cutlass_torch.get_leading_dim(tensor)
    return cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)
