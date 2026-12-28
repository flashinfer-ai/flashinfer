# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""E4M3FN MAGI-2 expert pair for SM100/SM103.

Both projections use one FP32 dequantization factor per expert. FC1 gathers
input rows and their dynamic scales through the same source indices. Hidden
activations get a bounded power-of-two gain for small source rows.
"""

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from . import _combine_cute, _route_cute

_FP8 = torch.float8_e4m3fn
_MAX = 448.0
_BLOCK_M = 128


@dataclass(frozen=True)
class _Weights:
    router: torch.Tensor
    experts: tuple[torch.Tensor, ...]
    backend: str = "fp8_2cta"


def _check_device(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in (
        (10, 0),
        (10, 3),
    ):
        raise ValueError("fp8_2cta requires SM100 or SM103")


def _pack_projection(source, target, factors):
    # Upcast the current slab only. A zero matrix is represented by zero
    # codes and a positive dequantization factor.
    matrix = source.float()
    scale = matrix.abs().amax(dim=(1, 2)).clamp_min_(1e-12).div_(_MAX)
    matrix.div_(scale[:, None, None]).clamp_(-_MAX, _MAX)
    target.copy_(matrix.to(_FP8))
    factors.copy_(scale)


@torch.no_grad()
def prepare_weights(gate, up, down, router, *, backend="fp8_2cta"):
    """Pack BF16 checkpoint views once, before capturing any CUDA graphs."""
    if backend != "fp8_2cta":
        raise ValueError("expected backend='fp8_2cta'")
    if (
        gate.shape != (512, 512, 2048)
        or up.shape != gate.shape
        or down.shape != (512, 2048, 512)
    ):
        raise ValueError("expected two local heads at D512, I2048 and E256")
    device = gate.device
    if any(t.device != device or t.dtype != torch.bfloat16 for t in (gate, up, down)):
        raise ValueError("expected BF16 expert weights on the same device")
    if (
        router.shape != (2, 256, 512)
        or router.dtype != torch.float32
        or router.device != device
    ):
        raise ValueError("expected an FP32 router [2, 256, 512] on the weight device")
    _check_device(device)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare fp8_2cta weights before CUDA graph capture")
        groups, dim, inter = gate.shape
        w13 = torch.empty((groups, 2 * inter, dim), device=device, dtype=_FP8)
        w2 = torch.empty((groups, dim, inter), device=device, dtype=_FP8)
        s13 = torch.empty(groups, device=device, dtype=torch.float32)
        s2 = torch.empty_like(s13)
        for first in range(0, groups, 8):
            slab = slice(first, first + 8)
            # Gate and up for column j occupy rows 2*j and 2*j+1 in the
            # SM100 layout. Reduce over both matrices for their shared scale.
            paired = torch.stack((gate[slab].mT, up[slab].mT), dim=2).flatten(1, 2)
            _pack_projection(paired, w13[slab], s13[slab])
            _pack_projection(down[slab].mT, w2[slab], s2[slab])
        valid = torch.isfinite(s13).all() & torch.isfinite(s2).all()
        if not valid.item():
            raise ValueError("fp8_2cta requires finite BF16 expert weights")
        return _Weights(
            _route_cute.split_router_weight(router),
            (w13, w2, s13, s2),
        )


@triton.jit
def _encode_rows(X, Q, S):
    row = tl.program_id(0)
    offset = row.to(tl.int64) * 512 + tl.arange(0, 512)
    a = tl.load(X + offset).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(a), 0), 1.0e-12)
    q = a * (448.0 / peak)
    tl.store(Q + offset, tl.maximum(-448.0, tl.minimum(448.0, q)).to(tl.float8e4nv))
    tl.store(S + row, peak / 448.0)


def _quantize_input(x_rows):
    quantized = torch.empty_like(x_rows, dtype=_FP8)
    scales = x_rows.new_empty(x_rows.shape[0], dtype=torch.float32)
    if x_rows.shape[0]:
        _encode_rows[(x_rows.shape[0],)](x_rows, quantized, scales, num_warps=1)
    return quantized, scales


@torch.no_grad()
def multi_head_latent_moe(
    x,
    w,
    bias,
    *,
    top_k=8,
    route_scale=5.16,
    return_routing=False,
):
    """Route BF16 activations and evaluate both E4M3 projections.

    FC1 applies the gain after clamped SwiGLU. FC2 applies its inverse when
    dequantizing. At the default gain, 7 * (7 + 1) * 8 fits in E4M3FN.
    For tiny inputs the FC1 scale bounds a larger power-of-two gain.
    """
    if x.ndim != 3 or x.shape[1:] != (2, 512) or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 activations [T, 2, 512]")
    if top_k != 8 or not math.isfinite(route_scale) or route_scale <= 0:
        raise ValueError("expected top_k=8 and a finite positive route scale")
    if (
        bias.shape != (2, 256)
        or bias.dtype != torch.float32
        or not bias.is_contiguous()
        or bias.device != x.device
    ):
        raise ValueError("expected contiguous FP32 bias [2, 256] on the input device")
    if w.backend != "fp8_2cta" or any(
        t.device != x.device for t in (w.router, *w.experts)
    ):
        raise ValueError("expected fp8_2cta weights on the input device")
    _check_device(x.device)
    tokens = x.shape[0]
    if not tokens:
        out = torch.empty_like(x)
        if not return_routing:
            return out
        shape = (0, 2, top_k)
        return (
            out,
            x.new_empty(shape, dtype=torch.int32),
            x.new_empty(shape, dtype=torch.float32),
        )

    from ._fp8_2cta_launch import run_experts

    with torch.cuda.device(x.device):
        x = x.contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        # Keep routing on the original BF16 data. Source indices in the
        # paired plan address the flattened token/head axis of both xq and xs.
        idx, probs, pos, blk_e, m_max, nvb, src, units = _route_cute.route_plan(
            x, w.router, bias, top_k, route_scale, _BLOCK_M, units=True
        )
        xq, xs = _quantize_input(x.view(-1, 512))
        w13, w2, s13, s2 = w.experts
        slots = run_experts(
            xq,
            xs,
            src,
            blk_e,
            nvb,
            w13,
            w2,
            s13,
            s2,
            m_max,
            units,
            1.702,
            7.0,
        )
        output = x.new_empty((tokens * 2, 512))
        _combine_cute.combine(slots, pos, probs, output)
        out = output.view_as(x)
        if not return_routing:
            return out
        shape = (tokens, 2, top_k)
        return out, idx.view(shape), probs.view(shape)
