# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""E4M3FN MAGI-2 expert pair for SM100/SM103.

Both projections use one FP32 dequantization factor per expert. FC1 gathers
input rows and their dynamic scales through the same source indices. Hidden
activations get a bounded power-of-two gain for small source rows.
"""

import torch
import triton
import triton.language as tl


_FP8 = torch.float8_e4m3fn
_MAX = 448.0
BLOCK_M = 128


def _pack_projection(source, target, factors):
    # Upcast the current slab only. A zero matrix is represented by zero
    # codes and a positive dequantization factor.
    matrix = source.float()
    scale = matrix.abs().amax(dim=(1, 2)).clamp_min_(1e-12).div_(_MAX)
    matrix.div_(scale[:, None, None]).clamp_(-_MAX, _MAX)
    target.copy_(matrix.to(_FP8))
    factors.copy_(scale)


def prepare_weights(gate, up, down):
    device = gate.device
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
    return w13, w2, s13, s2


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


def needs_units(dim, inter):
    return (dim, inter) == (512, 2048)


def run_experts(x, src, blk_e, nvb, weights, m_max, *, units):
    from ._fp8_2cta_launch import run_experts as launch

    xq, xs = _quantize_input(x)
    return launch(xq, xs, src, blk_e, nvb, *weights, m_max, units, 1.702, 7.0)
