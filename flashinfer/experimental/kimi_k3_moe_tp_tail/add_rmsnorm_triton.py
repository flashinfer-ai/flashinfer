# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""BF16 partial addition and RMSNorm with prepared output storage."""

from ctypes import c_float
import math
from numbers import Real

import torch
import triton
import triton.language as tl

ROWS_PER_CTA = 1
NUM_WARPS = 8


@triton.jit
def add_rmsnorm_kernel(
    A,
    B,
    G,
    Y,
    ROWS,
    COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_TILE: tl.constexpr,
    PEERS: tl.constexpr,
):
    ROWS = tl.cast(ROWS, tl.int64)
    row = tl.program_id(0).to(tl.int64) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, BLOCK)
    offset = row[:, None] * COLS + col[None, :]
    mask = (row[:, None] < ROWS) & (col[None, :] < COLS)
    a = tl.load(A + offset, mask, other=0).to(tl.float32)
    for peer in tl.static_range(PEERS):
        a += tl.load(B + peer * ROWS * COLS + offset, mask, other=0).to(tl.float32)
    summed = a.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(summed * summed, axis=1) / COLS + EPS)
    gamma = tl.load(G + col, col < COLS, other=0).to(tl.float32)
    value = (summed * inv[:, None]) * gamma[None, :]
    tl.store(Y + offset, value, mask)


def _arguments(local_partial, peer_partial, weight, out, eps):
    if (
        not isinstance(local_partial, torch.Tensor)
        or not local_partial.is_cuda
        or local_partial.ndim != 2
        or min(local_partial.shape) <= 0
    ):
        raise ValueError("AddNorm requires a nonempty CUDA matrix")
    rows, columns = local_partial.shape
    if (
        not isinstance(peer_partial, torch.Tensor)
        or peer_partial.ndim != 2
        or peer_partial.shape[0] not in (rows, 3 * rows)
    ):
        raise ValueError("AddNorm requires one or three matching peer planes")
    peers = peer_partial.shape[0] // rows
    for tensor, shape in (
        (local_partial, (rows, columns)),
        (peer_partial, (peers * rows, columns)),
        (weight, (columns,)),
        (out, (rows, columns)),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != local_partial.device
            or tensor.dtype != torch.bfloat16
            or tensor.shape != shape
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "AddNorm requires matching contiguous BF16 matrices and norm weight"
            )
    if (
        isinstance(eps, bool)
        or not isinstance(eps, Real)
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("AddNorm eps must be positive and finite")
    fp32_eps = c_float(float(eps)).value
    if not math.isfinite(fp32_eps) or fp32_eps < torch.finfo(torch.float32).tiny:
        raise ValueError(
            "AddNorm eps must round to a positive finite normal FP32 value"
        )
    start, end = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
    for tensor in (local_partial, peer_partial, weight):
        first, last = (
            tensor.data_ptr(),
            tensor.data_ptr() + tensor.numel() * tensor.element_size(),
        )
        if first < end and start < last:
            raise ValueError("AddNorm output must not alias readonly inputs")
    return (
        local_partial,
        peer_partial,
        weight,
        out,
        rows,
        columns,
        float(eps),
        triton.next_power_of_2(columns),
        ROWS_PER_CTA,
        peers,
    )


def compiled_kernel(local_partial, peer_partial, weight, out, *, eps):
    args = _arguments(local_partial, peer_partial, weight, out, eps)
    with torch.cuda.device(local_partial.device):
        return add_rmsnorm_kernel.warmup(
            *args,
            grid=(triton.cdiv(args[4], ROWS_PER_CTA),),
            num_warps=NUM_WARPS,
            enable_fp_fusion=False,
        )


def add_rmsnorm_triton(local_partial, peer_partial, weight, out, *, eps):
    """Inputs remain live until the current stream completes the prepared output."""
    args = _arguments(local_partial, peer_partial, weight, out, eps)
    with torch.cuda.device(local_partial.device):
        add_rmsnorm_kernel[(triton.cdiv(args[4], ROWS_PER_CTA),)](
            *args, num_warps=NUM_WARPS, enable_fp_fusion=False
        )
    return out
