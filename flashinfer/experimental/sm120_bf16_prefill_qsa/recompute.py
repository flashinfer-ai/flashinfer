"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

The repair kernel of the experimental SM120 BF16 prefill QSA backend.

The rows of a group share one copy of the values. A row gives the tokens it did not select
the weight 0, but 0 * NaN is NaN, so a value that is not finite spoils rows that never
selected it. GroupedAttention flags the items this happens to, and RecomputeRows computes
their spoiled rows again, one at a time and from their own tokens only. A row that selected
such a value stays non-finite, as in the default backend.

Without a flag every block ends after one load, so ordinary calls hardly pay for it. The
code is written to be simple, not fast.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from .attention import HEAD_BYTES, HEADS, LOG2E, SCORE_SCALE, THREADS
from .primitives import nonfinite_bf16_pair
from .support import (
    BLOCK_TOKENS,
    GROUP_ROWS,
    HEAD_DIM,
    NUM_KV_HEADS,
    NUM_QO_HEADS,
)

LANE_DIMS = HEAD_DIM // 32  # a warp computes one query head, a lane 8 of its columns
WORDS = LANE_DIMS // 2


def _load_words(address):
    """This lane's 8 BF16 numbers at ``address``, as 32-bit words."""
    return [
        cute.arch.load(
            cute.make_ptr(cutlass.Int32, address + 4 * i, cute.AddressSpace.gmem),
            cutlass.Int32,
        )
        for i in range(WORDS)
    ]


def _floats(words):
    """The BF16 numbers in ``words`` as an FP32 vector."""
    fragment = cute.make_rmem_tensor(cute.make_layout(LANE_DIMS), cutlass.BFloat16)
    view = cute.make_tensor(
        cute.recast_ptr(fragment.iterator, dtype=cutlass.Int32), cute.make_layout(WORDS)
    )
    for i in range(WORDS):
        view[i] = words[i]
    return fragment.load().to(cutlass.Float32)


class RecomputeRows:
    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,  # bf16 [rows, 16, 256]
        kv: cute.Pointer,  # bf16 [cache rows, 2 KV heads, K then V, 256]
        gate: cute.Pointer,  # bf16 [rows, 16, 256]
        out: cute.Pointer,  # bf16 [rows, 16, 256]
        rows: cutlass.Int32,
        mCount: cute.Tensor,  # [groups]
        mCacheRow: cute.Tensor,  # [groups, MAX_GROUP_BLOCKS]
        mMask: cute.Tensor,  # [groups, MAX_GROUP_BLOCKS], 64-bit
        mBad: cute.Tensor,  # [2 * groups]
        stream: cuda.CUstream,
    ):
        self.kernel(q, kv, gate, out, rows, mCount, mCacheRow, mMask, mBad).launch(
            grid=[mBad.shape[0], 1, 1], block=[THREADS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        kv: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        rows: cutlass.Int32,
        mCount: cute.Tensor,
        mCacheRow: cute.Tensor,
        mMask: cute.Tensor,
        mBad: cute.Tensor,
    ):
        item, _, _ = cute.arch.block_idx()
        if mBad[item] != 0:
            g = item // NUM_KV_HEADS
            kv_head = item % NUM_KV_HEADS
            head = kv_head * HEADS + cute.arch.warp_idx()
            lane_bytes = cutlass.Int64(cute.arch.lane_idx() * (LANE_DIMS * 2))
            kv_base = (
                cutlass.Int64(kv.toint())
                + cutlass.Int64(kv_head * (2 * HEAD_BYTES))
                + lane_bytes
            )
            for r in range(GROUP_ROWS):
                row = g * GROUP_ROWS + r
                if row < rows:
                    offset = (
                        cutlass.Int64(row * NUM_QO_HEADS + head) * HEAD_BYTES
                        + lane_bytes
                    )
                    out_address = cutlass.Int64(out.toint()) + offset
                    bad = cutlass.Int32(0)
                    for word in _load_words(out_address):
                        bad = bad | nonfinite_bf16_pair(word)
                    if cute.arch.vote_any_sync(bad != 0):
                        self.compute_row(
                            cutlass.Int64(q.toint()) + offset,
                            kv_base,
                            cutlass.Int64(gate.toint()) + offset,
                            out_address,
                            mCount[g],
                            mCacheRow,
                            mMask,
                            g,
                            r,
                        )

    @cute.jit
    def compute_row(
        self,
        q_address: cutlass.Int64,
        kv_base: cutlass.Int64,
        gate_address: cutlass.Int64,
        out_address: cutlass.Int64,
        count: cutlass.Int32,
        mCacheRow: cute.Tensor,
        mMask: cute.Tensor,
        g: cutlass.Int32,
        r: cutlass.Int32,
    ):
        """One row and query head by one warp: online softmax, a token at a time."""
        layout = cute.make_layout(LANE_DIMS)
        rQ = cute.make_rmem_tensor(layout, cutlass.Float32)
        rO = cute.make_rmem_tensor(layout, cutlass.Float32)
        rQ.store(_floats(_load_words(q_address)))
        rO.fill(0.0)
        row_max = cutlass.Float32(-math.inf)
        row_sum = cutlass.Float32(0.0)
        for e in range(count):
            used = cutlass.Int32(mMask[g, e] >> cutlass.Int64(r * BLOCK_TOKENS)) & 0xF
            if used != 0:
                for j in range(BLOCK_TOKENS):
                    if ((used >> j) & 1) != 0:
                        address = kv_base + cutlass.Int64(mCacheRow[g, e] + j) * (
                            2 * NUM_KV_HEADS * HEAD_BYTES
                        )
                        score = (rQ.load() * _floats(_load_words(address))).reduce(
                            cute.ReductionOp.ADD, 0.0, 0
                        )
                        for i in cutlass.range_constexpr(5):
                            score = score + cute.arch.shuffle_sync_bfly(
                                score, offset=16 >> i, mask=-1, mask_and_clamp=31
                            )
                        top = row_max
                        if score > row_max:
                            top = score
                        top_finite = top
                        if top == -math.inf:
                            top_finite = cutlass.Float32(0.0)
                        p = cute.math.exp2(
                            (score - top_finite) * SCORE_SCALE, fastmath=True
                        )
                        factor = cute.math.exp2(
                            (row_max - top_finite) * SCORE_SCALE, fastmath=True
                        )
                        row_max = top
                        row_sum = row_sum * factor + p
                        rO.store(
                            rO.load() * factor
                            + _floats(_load_words(address + HEAD_BYTES)) * p
                        )
        inverse = cutlass.Float32(0.0)
        if row_sum > 0.0:
            inverse = 1.0 / row_sum
        # out = bf16(bf16(O / sum) * sigmoid(gate)), as in GroupedAttention.
        rHalf = cute.make_rmem_tensor(layout, cutlass.BFloat16)
        rHalf.store((rO.load() * inverse).to(cutlass.BFloat16))
        denominator = (
            cute.math.exp2(_floats(_load_words(gate_address)) * -LOG2E, fastmath=True)
            + 1.0
        )
        rHalf.store(
            (rHalf.load().to(cutlass.Float32) / denominator).to(cutlass.BFloat16)
        )
        words = cute.make_tensor(
            cute.recast_ptr(rHalf.iterator, dtype=cutlass.Int32),
            cute.make_layout(WORDS),
        )
        for i in cutlass.range_constexpr(WORDS):
            cute.arch.store(
                cute.make_ptr(
                    cutlass.Int32, out_address + 4 * i, cute.AddressSpace.gmem
                ),
                words[i],
            )
