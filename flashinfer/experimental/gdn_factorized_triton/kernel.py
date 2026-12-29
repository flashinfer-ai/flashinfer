# SPDX-License-Identifier: Apache-2.0
"""Packed32. The block solver is adapted from vllm-project/vllm#74553."""

import triton
import triton.language as tl


@triton.jit
def _bounds(seq, n):
    start = tl.minimum(tl.maximum(tl.load(seq), 0), n).to(tl.int32)
    stop = tl.minimum(tl.maximum(tl.load(seq + 1), start), n).to(tl.int32)
    return start, stop


@triton.jit
def _rows(data, tokens, head, valid, heads: tl.constexpr):
    offsets = (tokens[:, None] * heads + head) * 128 + tl.arange(0, 128)[None, :]
    return tl.load(data + offsets, valid[:, None], 0.0)


@triton.jit
def _bf16_dot(left, right):
    return tl.dot(left.to(tl.bfloat16), right.to(tl.bfloat16), out_dtype=tl.float32)


@triton.jit
def _solve16(negative_lower):
    """Two FP32 8x8 solves packed into one 16x16 tile, then a BF16 merge."""
    rows = tl.arange(0, 16)
    same = (rows[:, None] // 8) == (rows[None, :] // 8)
    diagonal = tl.where(same, negative_lower, 0.0)
    result = diagonal + (rows[:, None] == rows[None, :]).to(tl.float32)
    # Strictly lower 8x8 blocks satisfy N^8 = 0, so the series ends at N^7.
    square = tl.dot(diagonal, diagonal, input_precision="ieee")
    fourth = tl.dot(square, square, input_precision="ieee")
    result = tl.dot(fourth, result, result, input_precision="ieee")
    result = tl.dot(square, result, result, input_precision="ieee")
    bridge = tl.where(same, 0.0, negative_lower)
    return result + _bf16_dot(result, _bf16_dot(bridge, result))


@triton.jit
def _blocks(matrix, HALF: tl.constexpr):
    top, bottom = tl.split(
        tl.permute(tl.reshape(matrix, (2, HALF, 2 * HALF)), (1, 2, 0))
    )
    left, _ = tl.split(tl.permute(tl.reshape(top, (HALF, 2, HALF)), (0, 2, 1)))
    bridge, right = tl.split(tl.permute(tl.reshape(bottom, (HALF, 2, HALF)), (0, 2, 1)))
    return left, bridge.to(tl.bfloat16), right


@triton.jit
def _merge(left, bridge, right, HALF: tl.constexpr):
    """The lower-left block of inv(I-N) is right @ N21 @ left."""
    product = _bf16_dot(bridge, left)
    solved = _bf16_dot(right, product)
    top = tl.join(left, tl.full((HALF, HALF), 0.0, tl.float32))
    bottom = tl.join(solved, right)
    return tl.reshape(
        tl.permute(tl.join(top, bottom), (3, 0, 2, 1)), (2 * HALF, 2 * HALF)
    )


@triton.jit
def _solve32(matrix):
    left, bridge, right = _blocks(matrix, 16)
    return _merge(_solve16(left), bridge, _solve16(right), 16)


@triton.jit
def produce(Q, K, G, Beta, Seq, N, Work, Logs, H: tl.constexpr):
    block, group = tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, 32)
    start, end = _bounds(Seq, N)
    if start + 32 * block >= end:
        return
    t = start + 32 * block + r
    key = _rows(K, t, group, t < end, H)
    query = _rows(Q, t, group, t < end, H)
    gram = tl.dot(key, tl.trans(key))
    lower = tl.where(r[:, None] > r[None, :], -gram, 0.0)
    cross = tl.dot(query, tl.trans(key))
    for member in tl.range(2, disable_licm=True):
        head = group * 2 + member
        pos = (block * 2 * H + head) * 32
        idx = t * 2 * H + head
        g = tl.load(G + idx, t < end, 1.0)
        b = tl.load(Beta + idx, t < end, 0.0)
        # Floor at the smallest positive FP32 subnormal to avoid log2(0) -> -inf/NaN,
        # while propagating NaN gates to match the native backend.
        # Keep the constant explicitly float32 so Triton does not promote it to float64.
        logs = tl.cumsum(
            tl.log2(
                tl.maximum(
                    g,
                    tl.full((), 1.4e-45, tl.float32),
                    propagate_nan=tl.PropagateNan.ALL,
                )
            ),
            0,
        )
        tl.store(Logs + pos + r, logs)
        decay = tl.exp2(tl.minimum(logs[:, None] - logs[None, :], 0.0))
        causal = tl.where(r[:, None] >= r[None, :], cross * decay, 0.0)
        mat = r[:, None] * 32 + r[None, :]
        # Factor out the diagonal decay before the unit-lower solve.
        transform = (_solve32(lower * b[:, None]) * b[None, :] * decay).to(tl.bfloat16)
        # Work packs two 32x32 BF16 tiles per (block, head): [causal, transform^T].
        # Storing transform transposed lets consume use a faster MMA operand layout (~4-5% faster on SM120).
        base = Work + pos * 64
        tl.store(base + mat, causal)
        tl.store(base + 1024 + mat, tl.trans(transform))


@triton.jit
def consume(
    Q,
    K,
    V,
    Pool,
    Seq,
    PoolStride,
    PoolRows,
    Read,
    Write,
    Out,
    Checks,
    Slots,
    Starts,
    SlotCount,
    CheckStride,
    CheckRows,
    Work,
    Logs,
    N,
    H: tl.constexpr,
    EVERY: tl.constexpr,
    BV: tl.constexpr,
):
    head = tl.program_id(0)
    c = tl.program_id(1) * BV + tl.arange(0, BV)
    r = tl.arange(0, 32)
    d = tl.arange(0, 128)
    tile = (head * 128 + c[:, None]) * 128 + d[None, :]
    start, stop = _bounds(Seq, N)
    src = tl.load(Read).to(tl.int64)
    state = tl.load(
        Pool + src * PoolStride + tile, (src >= 0) & (src < PoolRows), 0.0
    ).to(tl.float32)
    for block in tl.range(tl.cdiv(stop - start, 32), disable_licm=True):
        t = start + 32 * block + r
        key = _rows(K, t, head // 2, t < stop, H)
        query = _rows(Q, t, head // 2, t < stop, H)
        addr = (t[:, None] * 2 * H + head) * 128 + c[None, :]
        pos = (block * 2 * H + head) * 32
        logs = tl.load(Logs + pos + r)
        last = tl.load(Logs + pos + 31)
        prefix = tl.exp2(logs)[:, None]
        mat = r[:, None] * 32 + r[None, :]
        prev = tl.trans(state.to(tl.bfloat16))
        base = Work + pos * 64
        lower = tl.load(base + mat)
        transform = tl.load(base + 1024 + mat)
        val = tl.load(V + addr, t[:, None] < stop, 0.0)
        # T(V - diag(p) K S^T) avoids materializing two [32, 128] WY tiles.
        residual = (val.to(tl.float32) - tl.dot(key, prev) * prefix).to(tl.bfloat16)
        delta = tl.dot(tl.trans(transform), residual).to(tl.bfloat16)
        history = tl.dot(query, prev) * prefix
        result = tl.dot(lower, delta, history) * 0.08838834764831845  # 1 / sqrt(128)
        tl.store(Out + addr, result, t[:, None] < stop)
        scaled = (delta * tl.exp2(last - logs)[:, None]).to(tl.bfloat16)
        state = tl.dot(tl.trans(scaled), key, state * tl.exp2(last))
        if EVERY > 0:
            done = (block + 1) * 32
            if (start + done <= stop) & (done % EVERY == 0):
                idx = tl.load(Starts).to(tl.int64) + done // EVERY - 1
                slot = tl.load(Slots + idx, (idx >= 0) & (idx < SlotCount), -1).to(
                    tl.int64
                )
                tl.store(
                    Checks + slot * CheckStride + tile,
                    state,
                    (slot >= 0) & (slot < CheckRows),
                )
    dst = tl.load(Write).to(tl.int64)
    tl.store(
        Pool + dst * PoolStride + tile,
        state,
        (stop > start) & (dst >= 0) & (dst < PoolRows),
    )
