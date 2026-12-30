# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 D512 experts. Split the MLP so a warp need not hold 512 output
columns and the input in registers throughout the intermediate loop.
"""

import torch
import triton
import triton.language as tl

from ._route_cute import MAX_EXPERTS

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None

# Bound the BF16 SwiGLU buffer to 256 MiB, aligned to all plan tile sizes.
_CHUNK_ROWS = 65536


def supports_sm120(dim, inter, experts, device):
    return (
        (dim, inter) == (512, 2048)
        and 1 <= experts <= MAX_EXPERTS
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] == 12
    )


def prepare_sm120_weights(w_gate, w_up, w_down):
    """Store both GEMMs in [group, N, K] order with adjacent gate/up rows."""
    groups, dim, inter = w_gate.shape
    if (
        (dim, inter) != (512, 2048)
        or w_up.shape != w_gate.shape
        or w_down.shape != (groups, inter, dim)
    ):
        raise ValueError("expected gate/up [G, 512, 2048] and down [G, 2048, 512]")
    # Interleave directly in K-major order to avoid a second full-size copy.
    w13 = torch.stack((w_gate.mT, w_up.mT), dim=2).flatten(1, 2)
    return w13, w_down.mT.contiguous()


def block_size(tokens, top_k, experts):
    # Use the smallest tile up to one 32-row tile per expert on average.
    if tokens * top_k <= 32 * experts:
        return 32
    # Trade less padding for more weight reuse at 1.5 large tiles per expert.
    return 128 if tokens * top_k >= 192 * experts else 64


@triton.jit
def _tile(
    X,
    W,
    Src,
    Y,
    coords,
    alpha,
    limit,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TMA: tl.constexpr,
    TRIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    N: tl.constexpr = 2048 if FIRST else 512
    K: tl.constexpr = 512 if FIRST else 2048
    WIDTH: tl.constexpr = 2 * BN if FIRST else BN
    e, tile, local_tile, col_tile = coords
    m = tile * BM + tl.arange(0, ROWS)
    local_m = local_tile * BM + tl.arange(0, ROWS)
    # The planner marks padding with -1. At low expert loads, skip moving
    # these rows through both the SwiGLU buffer and the slot outputs.
    src = tl.load(Src + m) if FIRST or TRIM else local_m
    rows = src if FIRST else local_m
    k = tl.arange(0, BK)
    # Expert row indices fit in int32. Element offsets can exceed 2**31.
    w_row = e * (2 * N if FIRST else N) + col_tile * WIDTH
    if not TMA:
        cols = w_row.to(tl.int64) + tl.arange(0, WIDTH)
        w_ptr = W + cols[:, None] * K + k[None, :]
    if FIRST or not TMA:
        x_ptr = X + rows[:, None].to(tl.int64) * K + k[None, :]
    acc = tl.full((ROWS, WIDTH), 0.0, tl.float32)
    for i in range(K // BK):
        if FIRST or not TMA:
            x = tl.load(x_ptr + i * BK, src[:, None] >= 0, other=0.0)
        else:
            x = X.load([local_tile * BM, i * BK])
        if TMA:
            w = W.load([w_row, i * BK])
        else:
            w = tl.load(
                w_ptr + i * BK,
                eviction_policy="evict_first" if TRIM and BM == 64 else "",
            )
        acc = tl.dot(x, tl.trans(w), acc)
    if FIRST:
        gate, up = tl.split(tl.reshape(acc, (ROWS, BN, 2)))
        gate = tl.minimum(gate, limit)
        acc = (
            gate
            * tl.sigmoid(alpha * gate)
            * (tl.maximum(-limit, tl.minimum(up, limit)) + 1.0)
        )
    n = col_tile * BN + tl.arange(0, BN)
    dst = local_m if FIRST else m
    out = Y + dst[:, None].to(tl.int64) * N + n[None, :]
    if TRIM:
        tl.store(
            out,
            acc.to(tl.bfloat16),
            src[:, None] >= 0,
            eviction_policy="evict_last" if FIRST else "",
        )
    else:
        # The next projection reads this intermediate immediately.
        tl.store(
            out,
            acc.to(tl.bfloat16),
            eviction_policy="evict_last" if TMA and FIRST else "",
        )


@triton.jit
def _gemm(
    X,
    X64,
    X32,
    W,
    Src,
    Experts,
    Count,
    tile_start,
    Y,
    alpha,
    limit,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TMA: tl.constexpr,
    TRIM: tl.constexpr,
):
    N: tl.constexpr = 2048 if FIRST else 512
    pid = tl.program_id(0)
    cols: tl.constexpr = N // BN
    tiles = tl.num_programs(0) // cols
    local_tile, stripe = pid // cols, pid % cols
    # Reuse a gate/up weight tile across adjacent blocks of the same expert.
    if TMA and FIRST:
        local_tile, stripe = tl.swizzle2d(local_tile, stripe, tiles, cols, 32)
    # Consume the most recently written SwiGLU tiles first for L2 reuse.
    if not FIRST:
        local_tile = tiles - 1 - local_tile
    tile = tile_start + local_tile
    # The plan is padded to a static capacity for graph replay.
    if tile >= tl.load(Count):
        return
    coords = (tl.load(Experts + tile), tile, local_tile, stripe)
    if TMA:
        # Each expert ends with consecutive -1 entries. Both projections use
        # the same prefix, so FC2 never reads unwritten SwiGLU rows.
        if tl.load(Src + tile * BM + 64) < 0:
            if tl.load(Src + tile * BM + 32) < 0:
                x32 = X if FIRST else X32
                _tile(
                    x32,
                    W,
                    Src,
                    Y,
                    coords,
                    alpha,
                    limit,
                    FIRST,
                    BM,
                    BN,
                    BK,
                    TMA,
                    TRIM,
                    32,
                )
            else:
                x64 = X if FIRST else X64
                _tile(
                    x64,
                    W,
                    Src,
                    Y,
                    coords,
                    alpha,
                    limit,
                    FIRST,
                    BM,
                    BN,
                    BK,
                    TMA,
                    TRIM,
                    64,
                )
            return
    _tile(X, W, Src, Y, coords, alpha, limit, FIRST, BM, BN, BK, TMA, TRIM, BM)


def run_experts_sm120(
    x_rows, src, blk_e, nvb, w13, w2, m_max, alpha, limit, *, block_m
):
    y = x_rows.new_empty((m_max, 512))
    if not m_max:
        return y
    large = block_m == 128
    # m_max includes up to block_m - 1 padding rows per expert.
    trim = not large and m_max <= (128 + block_m) * w13.shape[0]
    # Host descriptors require 16-byte alignment. Keep ordinary loads for
    # older Triton versions, unaligned weight views and small batches.
    # Only the FC1 input is an indirect gather. All other tiles are dense.
    tma = (
        large
        and TensorDescriptor is not None
        and not (w13.data_ptr() % 16 or w2.data_ptr() % 16)
    )
    chunk_rows = min(m_max, _CHUNK_ROWS)
    if block_m == 32:
        # Keep the short-batch intermediate to 16 MiB for L2 reuse.
        chunk_rows = min(chunk_rows, 4096)
    if tma:
        # FC2 uses four CTAs per 128-row tile. Size a wave for two CTAs
        # per SM. Once the plan holds at least six full tiles per expert
        # beyond padding, keep the intermediate small for L2 reuse.
        sms = torch.cuda.get_device_properties(x_rows.device).multi_processor_count
        wave_rows = ((sms + 1) // 2) * block_m
        waves = 1 if m_max >= 7 * block_m * w13.size(0) else 5
        chunk_rows = min(chunk_rows, waves * wave_rows)
    h = x_rows.new_empty((chunk_rows, 2048))
    with torch.cuda.device(x_rows.device):
        if tma:
            w13 = TensorDescriptor.from_tensor(w13.view(-1, 512), [128, 32])
            w2 = TensorDescriptor.from_tensor(w2.view(-1, 2048), [128, 32])
            hidden = TensorDescriptor.from_tensor(h, [128, 32])
            hidden64 = TensorDescriptor.from_tensor(h, [64, 32])
            hidden32 = TensorDescriptor.from_tensor(h, [32, 32])
        else:
            hidden = h
            hidden64 = hidden32 = None
        # Use the static plan bound so capture never reads the device tile count.
        for start in range(0, m_max, chunk_rows):
            tiles = min(m_max - start, chunk_rows) // block_m
            for x, weight, out, first in (
                (x_rows, w13, h, True),
                (hidden, w2, y, False),
            ):
                bn = 128 if large and not first else 64
                stages = 3 if large else 2
                if tma and not first:
                    stages = 4
                grid = (tiles * (out.shape[1] // bn),)
                _gemm[grid](
                    x,
                    None if first else hidden64,
                    None if first else hidden32,
                    weight,
                    src,
                    blk_e,
                    nvb,
                    start // block_m,
                    out,
                    float(alpha),
                    float(limit),
                    first,
                    block_m,
                    bn,
                    32 if large else 64,
                    tma,
                    trim,
                    num_warps=4,
                    num_stages=stages,
                )
    return y
