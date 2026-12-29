# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A program holds a tile of recurrent state across the entire verify window."""

import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


@triton.jit
def _noise(seed, rows, ROUNDS: tl.constexpr, BLOCK_V: tl.constexpr):
    # Match Cake's Philox counter per group of four columns, shared across
    # both halves of K. The counter is relative to the read slot, even when
    # the destination is a different slot or changes at each token.
    offsets = rows[:, None] + 4 * tl.arange(0, 16)[None, :]
    r0, r1, r2, r3 = tl.randint4x(seed, offsets, n_rounds=ROUNDS)
    words = tl.join(tl.join(r0, r1), tl.join(r2, r3))
    halves = tl.permute(words, (0, 3, 1, 2))
    return tl.reshape(tl.join(halves, halves >> 16), (BLOCK_V, 128)) & 0x1FFF


@triton.jit
def _pool_tile(ptr):
    # Group four adjacent columns, including views with padding between rows.
    return tl.reshape(ptr, (ptr.shape[0], 32, 4))


@triton.jit
def _sum_k(x):
    # Fix all seven levels of the FP32 tree for K=128. Even the last
    # warp reduction can otherwise vary with the layout of the stores.
    for i in tl.static_range(7):
        halves = tl.reshape(x, (x.shape[0], 2, 64 >> i))
        lo, hi = tl.split(tl.permute(halves, (0, 2, 1)))
        x = lo + hi
    return tl.reshape(x, (x.shape[0],))


@triton.jit
def _row_dot(state, vector):
    return _sum_k(state * vector[None, :])


@triton.jit
def _normalize(x):
    return x * tl.rsqrt(_sum_k((x * x)[None, :]) + 1e-6)


@triton.jit
def _store(ptr, state, noise):
    ptr = _pool_tile(ptr)
    if noise is None:
        tl.store(ptr, tl.reshape(state, ptr.shape))
    else:
        # Express the magnitude in 2^-13 half-ULPs, including the FP16
        # subnormal interval. Round only the store, never the live state.
        bits = state.to(tl.int32, bitcast=True)
        mag = bits & 0x7FFFFFFF
        shift = tl.minimum(24, tl.maximum(0, 113 - (mag >> 23)))
        subnormal = ((mag & 0x7FFFFF) | 0x800000) >> shift
        fixed = tl.where(mag >= (113 << 23), mag - (112 << 23), subnormal)
        rounded = tl.minimum((fixed + noise.to(tl.int32)) >> 13, 0x7C00)
        rounded = tl.where(mag > 0x7F800000, 0x7E00, rounded)
        half = (rounded | ((bits >> 16) & 0x8000)).to(tl.uint16)
        tl.store(ptr, tl.reshape(half.to(tl.float16, bitcast=True), ptr.shape))


@triton.jit
def decode(
    Q,
    K,
    V,
    Pool,
    Read,
    A_log,
    A,
    Bias,
    B,
    Out,
    Scatter,
    Snapshots,
    Write,
    Seed,
    scale,
    lower_bound,
    slots,
    snapshot_slots,
    T,
    H,
    N: tl.constexpr,
    sq,
    sk,
    sv,
    sp,
    sr,
    slog,
    sa,
    sbias,
    sb,
    so,
    sc,
    sw,
    NORM: tl.constexpr,
    ROUNDS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // H
    h = pid % H
    src = tl.load(Read + row * sr).to(tl.int64)
    if src < 0 or src >= slots:
        return

    vk = tl.arange(0, 128)
    vv = tl.program_id(1).to(tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
    rows = h * sp[1] + vv * sp[2]
    offsets = rows[:, None] + vk[None, :]
    data = tl.load(_pool_tile(Pool + src * sp[0] + offsets))
    state = tl.reshape(data, (BLOCK_V, 128)).to(tl.float32)
    decay = -tl.exp(tl.load(A_log + h * slog))
    bias = tl.load(Bias + h * sbias).to(tl.float32)
    if ROUNDS:
        noise = _noise(tl.load(Seed), src * sp[0] + rows, ROUNDS, BLOCK_V)
    else:
        noise = None

    for t in range(T):
        # Decay once per real token, then apply all Householder updates in order.
        x = tl.load(A + row * sa[0] + t * sa[1] + h * sa[2]).to(tl.float32) + bias
        softplus = tl.maximum(x, 0.0) + libdevice.log1p(tl.exp(-tl.abs(x)))
        g = decay * softplus
        state *= tl.exp(tl.where(g < lower_bound, lower_bound, g))
        for j in tl.static_range(N):
            key = tl.load(
                K + row * sk[0] + t * sk[1] + j * sk[2] + h * sk[3] + vk * sk[4]
            ).to(tl.float32)
            if NORM:
                key = _normalize(key)
            value = tl.load(
                V + row * sv[0] + t * sv[1] + j * sv[2] + h * sv[3] + vv * sv[4]
            ).to(tl.float32)
            gate = tl.load(B + row * sb[0] + t * sb[1] + j * sb[2] + h * sb[3]).to(
                tl.float32
            )
            residual = (value - _row_dot(state, key)) * tl.sigmoid(gate)
            state = tl.fma(residual[:, None], key[None, :], state)

        query = tl.load(Q + row * sq[0] + t * sq[1] + h * sq[2] + vk * sq[3]).to(
            tl.float32
        )
        if NORM:
            query = _normalize(query)
        result = _row_dot(state, query) * scale
        tl.store(Out + row * so[0] + t * so[1] + h * so[2] + vv * so[3], result)
        if Scatter is not None:
            dst = tl.load(Scatter + row * sc[0] + t * sc[1]).to(tl.int64)
            limit = slots if Snapshots is None else snapshot_slots
            if dst >= 0 and dst < limit:
                if Snapshots is None:
                    ptr = Pool + dst * sp[0] + offsets
                else:
                    first = (dst * H + h) * 64
                    ptr = Snapshots + (first + vv[:, None]) * 128 + vk[None, :]
                _store(ptr, state, noise)

    if Write is not None:
        dst = tl.load(Write + row * sw).to(tl.int64)
        if dst >= 0 and dst < slots:
            _store(Pool + dst * sp[0] + offsets, state, noise)
