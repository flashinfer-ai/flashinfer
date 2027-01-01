# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton kernels for experimental single-sequence BF16 GVA dyadic prefill."""

import triton
import triton.language as tl


@triton.jit
def _bf16_dot(left, right):
    return tl.dot(left.to(tl.bfloat16), right.to(tl.bfloat16), out_dtype=tl.float32)


@triton.jit
def _solve16(negative_lower):
    """Two 8x8 solves packed into one 16x16 tile, then a BF16 merge."""
    rows = tl.arange(0, 16)
    same = (rows[:, None] // 8) == (rows[None, :] // 8)
    diagonal = tl.where(same, negative_lower, 0.0)
    # R = N - D1 + N @ D1 starts two diagonals down, so R**4 vanishes.
    sub1 = same & (rows[:, None] == rows[None, :] + 1)
    d1 = tl.where(sub1, diagonal, 0.0)
    cols = tl.broadcast_to(((rows + 1) % 16)[None, :], (16, 16))
    rem = diagonal - d1 + tl.gather(diagonal, cols, axis=1) * tl.sum(d1, 0)[None, :]
    square = _bf16_dot(rem, rem)
    cube = _bf16_dot(square, rem)
    u = (rows[:, None] == rows[None, :]).to(tl.float32) + rem + square + cube

    prev = tl.broadcast_to(((rows + 15) % 16)[:, None], (16, 16))
    result = u + tl.sum(d1, 1)[:, None] * tl.gather(u, prev, axis=0)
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
def _operators(Work, pos):
    r = tl.arange(0, 32)
    mat = r[:, None] * 32 + r[None, :]
    base = Work + pos * 33
    w = tl.load(base + mat)
    diag = tl.load(base + 1024 + r)
    ge = r[:, None] >= r[None, :]
    eq = r[:, None] == r[None, :]
    zero = tl.full((32, 32), 0.0, tl.bfloat16)
    return tl.where(ge, w, zero), tl.where(ge, tl.where(eq, diag[None, :], zero), w)


@triton.jit
def _tree(g):
    # At level s, p and u are the inclusive products in each aligned s-lane group.
    r = tl.arange(0, 32)
    p = g
    u = g
    d = (r[:, None] == r[None, :]).to(tl.float32)
    for level in tl.static_range(5):
        s = 1 << level
        left = (r & s) == 0
        end = r | (s - 1)
        start = r & (32 - s)
        suffix = tl.where(r == end, 1.0, tl.gather(u, (r + 1) % 32, axis=0))
        rect = (r[:, None] >> (level + 1)) == (r[None, :] >> (level + 1))
        d = tl.where(
            rect & (~left[:, None]) & left[None, :], p[:, None] * suffix[None, :], d
        )
        p = p * tl.where(left, 1.0, tl.gather(p, end ^ s, axis=0))
        u = u * tl.where(left, tl.gather(u, start ^ s, axis=0), 1.0)
    return d, p


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _read(X, t, h, N, S0, S1, NORMALIZE: tl.constexpr):
    addr = t[:, None] * S0 + h * S1 + tl.arange(0, 128)[None, :]
    x = tl.load(X + addr, t[:, None] < N, 0.0)
    if NORMALIZE:
        y = x.to(tl.float32)
        x = (y * tl.rsqrt(tl.sum(y * y, 1) + 1.0e-6)[:, None]).to(tl.bfloat16)
    return x


@triton.jit
def _produce(
    Q,
    K,
    G,
    Work,
    Vec,
    N,
    H: tl.constexpr,
    LOG: tl.constexpr,
    NORM: tl.constexpr,
    Qs,
    Ks,
    G0,
    Beta,
    B0,
):
    block, group = tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, 32)
    t = block * 32 + r
    key = _read(K, t, group, N, Ks[0], Ks[1], NORM)
    query = _read(Q, t, group, N, Qs[0], Qs[1], NORM)
    gram = tl.dot(key, tl.trans(key))
    cross = tl.dot(query, tl.trans(key))
    ge = r[:, None] >= r[None, :]
    lower = tl.where(r[:, None] > r[None, :], -gram, 0.0)
    for member in tl.range(2, disable_licm=True):
        head = group * 2 + member
        pos = (block * H + head) * 32
        raw = tl.load(G + t * G0 + head, t < N, 0.0 if LOG else 1.0).to(tl.float32)
        b = tl.load(Beta + t * B0 + head, t < N, 0.0).to(tl.float32)
        g = tl.exp(raw) if LOG else raw
        d, p = _tree(g)
        # 1024 packed BF16 entries + 32 BF16 betas + 32 FP32 prefixes.
        tl.store(Vec + pos + r, p)
        a1, bridge, a2 = _blocks(lower * b[:, None], 16)
        inv = _merge(_solve16(a1), bridge, _solve16(a2), 16)
        packed = tl.where(ge, cross * d, tl.trans(inv * b[None, :] * d))
        tl.store(Work + pos * 33 + r[:, None] * 32 + r[None, :], packed)
        tl.store(Work + pos * 33 + 1024 + r, b)


@triton.jit
def _consume(
    Q,
    K,
    G,
    Work,
    Vec,
    N,
    H: tl.constexpr,
    LOG: tl.constexpr,
    NORM: tl.constexpr,
    Qs,
    Ks,
    G0,
    V,
    Scale,
    Init,
    Final,
    Src,
    Dst,
    Out,
    Vs,
    Os,
    I0,
    F0,
):
    head = tl.program_id(0)
    c = tl.program_id(1) * 32 + tl.arange(0, 32)
    k = tl.arange(0, 128)
    tile = (head * 128 + c[:, None]) * 128 + k[None, :]
    if Init is None:
        state = tl.full((32, 128), 0.0, tl.float32)
    else:
        src = tl.load(Src) if Src is not None else tl.full((), 0, tl.int32)
        state = tl.load(
            Init + tl.maximum(src, 0).to(tl.int64) * I0 + tile, src >= 0, 0.0
        ).to(tl.float32)
    chunks = tl.cdiv(N, 32)
    for block in tl.range(chunks, disable_licm=True):
        r = tl.arange(0, 32)
        t = block * 32 + r
        pos = (block * H + head) * 32
        key = _read(K, t, head // 2, N, Ks[0], Ks[1], NORM)
        ptr = t[:, None] * Vs[0] + head * Vs[1] + c[None, :]
        val = tl.load(V + ptr, t[:, None] < N, 0.0)
        prefix = tl.load(Vec + pos + r)[:, None]
        # Form exclusive suffixes locally to keep workspace at 2240 bytes.
        raw = tl.load(
            G + (t + 1) * G0 + head, (r < 31) & (t + 1 < N), 0.0 if LOG else 1.0
        ).to(tl.float32)
        suffix = tl.associative_scan(
            tl.exp(raw) if LOG else raw, 0, _mul, reverse=True
        )[:, None]
        last = tl.load(Vec + pos + 31)
        causal, tt = _operators(Work, pos)
        prev = tl.trans(state.to(tl.bfloat16))
        residual = (val.to(tl.float32) - tl.dot(key, prev) * prefix).to(tl.bfloat16)
        delta = tl.dot(tl.trans(tt), residual).to(tl.bfloat16)
        q = _read(Q, t, head // 2, N, Qs[0], Qs[1], NORM)
        y = tl.dot(causal, delta, tl.dot(q, prev) * prefix)
        tl.store(
            Out + t[:, None] * Os[0] + head * Os[1] + c[None, :],
            y * Scale,
            t[:, None] < N,
        )
        state = tl.dot(tl.trans((delta * suffix).to(tl.bfloat16)), key, state * last)
    dest = tl.load(Dst) if Dst is not None else tl.full((), 0, tl.int32)
    tl.store(Final + tl.maximum(dest, 0).to(tl.int64) * F0 + tile, state, dest >= 0)
