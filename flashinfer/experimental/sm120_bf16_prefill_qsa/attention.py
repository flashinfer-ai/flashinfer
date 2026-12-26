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


The attention kernel of the experimental SM120 BF16 prefill QSA backend.

One block per SM stays resident and works through a list of items. An item is one group
of 16 query rows and one KV head, so it has 128 matrix rows (16 query rows, 8 heads). It
reads the group's union of 4-token blocks once, in tiles of 64 tokens (16 blocks):

    S = Q K^T        for all 128 rows, tokens a row did not select set to -inf
    P = exp(S)       with a running maximum and sum per row (online softmax)
    O = O + P V

Three things save time beyond sharing the reads:

- Skipping. Each warp computes two query rows. In a tile where these two rows select
  nothing from a 16-token slice, the warp skips that slice's products. Its scores are
  masked either way, so the result is the same.
- A two-slot ring for K and V. While the block computes on one half of the columns, the
  next half is on its way from global memory.
- Overlap between items. The next item is chosen and its first data is requested while
  the current item writes its output.

Which block computes an item depends on timing, but the item's values do not, so the
output is deterministic.
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass.cute.nvgpu import warp

from .prep import DENSE_SLICES, LOW_WORD
from .primitives import (
    barrier_arrive,
    barrier_arrive_after_copies,
    barrier_init,
    barrier_wait,
    copy_async,
    copy_shared_to_global,
    divide_candidate,
    divide_is_exact,
    keep_in_register,
    load_shared,
    no_speculate,
    nonfinite_bf16_pair,
    store_shared,
    sync_warp,
)
from .support import (
    GROUP_ROWS,
    HEAD_DIM,
    MAX_GROUP_BLOCKS,
    NUM_KV_HEADS,
    NUM_QO_HEADS,
)

THREADS = 256
WARPS = THREADS // 32
HEADS = NUM_QO_HEADS // NUM_KV_HEADS  # query heads per KV head
ITEM_ROWS = GROUP_ROWS * HEADS  # 128 matrix rows per item
TILE_TOKENS = 64
SLICES = TILE_TOKENS // 16  # a warp computes or skips 16 tokens at a time
TOKEN_BITS = 0x1111111111111111  # bit 0 of each of the 16 row nibbles of a mask
LOG2E = math.log2(math.e)
SCORE_SCALE = LOG2E / math.sqrt(HEAD_DIM)  # softmax scale, for exp2 instead of exp

# Shared memory holds 64-column blocks ("atoms") of 8 x 64 elements with swizzled rows.
ATOM_COLS = 64
ATOMS = HEAD_DIM // ATOM_COLS
ATOM_BYTES_Q = ITEM_ROWS * ATOM_COLS * 2
ATOM_BYTES_KV = TILE_TOKENS * ATOM_COLS * 2
ROW_BYTES = ATOM_COLS * 2
HEAD_BYTES = HEAD_DIM * 2

# O is accumulated in 4 parts of 64 columns, so that only the V fragments of one part are
# in registers at a time.
O_PARTS = HEAD_DIM // ATOM_COLS

# The K/V ring. A tile is copied as 4 units: K columns 0-127, K columns 128-255, then the
# same for V. Slot 0 of the buffer takes units 0 and 2, slot 1 units 1 and 3.
#
# Each slot has two barriers. FULL[slot] completes when all threads' copies into the slot
# have landed. EMPTY[slot] completes when all threads have done their last read of it.
# Every tile uses each slot exactly twice, so the parity to wait for is known at compile
# time: unit v is the slot's use number v // 2 of the tile.
SLOTS = 2
STEPS_PER_UNIT = HEAD_DIM // 16 // SLOTS  # Q K^T goes 16 columns at a time
PARTS_PER_UNIT = O_PARTS // SLOTS
ATOMS_PER_UNIT = ATOMS // SLOTS
FULL = 0  # byte offsets of the barriers
EMPTY = 8 * SLOTS
NEXT = 8 * 2 * SLOTS  # the next item's record has been written
NUM_BARRIERS = 8  # storage; 5 are used


# ---- Straight-line helpers ----------------------------------------------------------
# Plain Python functions, expanded in place. They contain no run-time control flow.


def _rows_and_columns(acc):
    """View an mma accumulator ((2, 2), M, N) as (rows, columns) of this thread."""
    layout = cute.make_layout(acc.layout.shape)
    view = cute.make_layout(
        (
            (layout.shape[0][1], layout.shape[1]),
            (layout.shape[0][0], layout.shape[2]),
        ),
        stride=(
            (layout.stride[0][1], layout.stride[1]),
            (layout.stride[0][0], layout.stride[2]),
        ),
    )
    return cute.make_tensor(acc.iterator, cute.composition(acc.layout, view))


def _split_slices(t, mode):
    """View t with ``mode`` (8 fragments of 8 tokens) as (2, 4): 4 slices of 16 tokens."""
    tiler = [None, None, None]
    tiler[mode] = 2
    return cute.make_tensor(t.iterator, cute.logical_divide(t.layout, tuple(tiler)))


def _words(t):
    """A BF16 register fragment as 32-bit words (word k holds elements 2k and 2k + 1)."""
    return cute.make_tensor(
        cute.recast_ptr(t.iterator, dtype=cutlass.Int32),
        cute.make_layout(cute.size(t) // 2),
    )


def _all_bits(values):
    """Bitwise AND of a list, as a balanced tree."""
    values = list(values)
    while len(values) > 1:
        pairs = [values[j] & values[j + 1] for j in range(0, len(values) - 1, 2)]
        if len(values) % 2 == 1:
            pairs.append(values[-1])
        values = pairs
    return values[0]


class _Operands:
    """The operands of the two matrix products.

    In shared memory, a row's 16-byte chunk c sits at place ``c ^ (row & 7)`` of its
    128-byte line. Steps of 16 rows and of whole atoms do not change that term, so every
    ldmatrix address is one of 4 per-lane offsets plus a constant. The offsets
    (``q_off``, ``k_off``, ``v_off``) are in units of 16 bytes.

    A plain record: the functions below read it. They are not methods because CuTe DSL
    would take a method call inside a run-time loop for a change of the record.
    """

    def __init__(self, **operands):
        self.__dict__.update(operands)


def _source(base, offset, layout):
    return cute.make_tensor(base[None, offset].iterator, layout)


def _load_q(ops, k):
    """Q, columns 16k .. 16k + 15."""
    cute.copy(
        ops.copy_q,
        _source(ops.q_smem, ops.q_off[k % 4] + (k // 4) * (ITEM_ROWS * 8), ops.q_lay),
        ops.q_view[None, 0, k],
    )


def _load_k(ops, k, s):
    """K of slice s, columns 16k .. 16k + 15."""
    cute.copy(
        ops.copy_k,
        _source(
            ops.kv_smem,
            ops.k_off[k % 4] + (s * 128 + (k // 4) * (TILE_TOKENS * 8)),
            ops.k_lay,
        ),
        ops.k_view[None, s, k],
    )


def _load_v(ops, part, s):
    """V of slice s, the 64 columns of O part ``part``."""
    for j in range(ops.v_loads):
        cute.copy(
            ops.copy_v,
            _source(
                ops.kv_smem,
                ops.v_off[j] + (s * 128 + part * (TILE_TOKENS * 8)),
                ops.v_lay,
            ),
            ops.v_view[None, j, s],
        )


def _load_score_step(ops, k):
    """Operands of ``_score_step``. The first Q fragment of each unit is loaded by the
    caller, ahead of the unit."""
    if k % STEPS_PER_UNIT != 0:
        _load_q(ops, k)
    for s in range(SLICES):
        _load_k(ops, k, s)


def _score_step(ops, acc_s, k):
    """S += Q[:, 16k .. 16k + 15] K[:, 16k .. 16k + 15]^T for the whole tile."""
    cute.gemm(ops.mma, acc_s, ops.q[None, None, k], ops.k[None, None, k], acc_s)


def _score_slice(ops, acc_s_slices, unit, s):
    """The columns of one unit, for slice s only."""
    for step in range(STEPS_PER_UNIT):
        k = unit * STEPS_PER_UNIT + step
        if step > 0:
            _load_q(ops, k)
        _load_k(ops, k, s)
        acc = acc_s_slices[None, None, (None, s)]
        cute.gemm(
            ops.mma, acc, ops.q[None, None, k], ops.k_slices[None, (None, s), k], acc
        )


def _output_step(ops, acc_o, p, part, s):
    """O[:, part] += P[:, slice s] V[slice s, part]."""
    cute.gemm(ops.mma, acc_o[part], p[None, None, s], ops.v[None, None, s], acc_o[part])


def _rescale(acc_o_rows, factor, parts):
    """Bring O from the old running maximum to the new one."""
    for part in parts:
        for r in range(cute.size(acc_o_rows[part], mode=[0])):
            acc_o_rows[part][r, None].store(
                acc_o_rows[part][r, None].load() * factor[r]
            )


class GroupedAttention:
    def __init__(self, num_sms: int):
        self.num_sms = num_sms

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
        mOrder: cute.Tensor,  # [2 * groups]
        mPerm: cute.Tensor,  # [groups]
        mNext: cute.Tensor,  # [1]: items handed out so far
        mBad: cute.Tensor,  # [2 * groups]: set to 1 if an item's output is not finite
        stream: cuda.CUstream,
    ):
        atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
        )
        q_layout = cute.tile_to_shape(atom, (ITEM_ROWS, HEAD_DIM), (0, 1))
        kv_layout = cute.tile_to_shape(atom, (TILE_TOKENS, HEAD_DIM), (0, 1))

        @cute.struct
        class SharedStorage:
            q: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(q_layout)], 1024
            ]
            kv: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(kv_layout)], 1024
            ]
            # The union entries of two tiles: tile t uses half t & 1.
            cache_row: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]
            mask: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 32], 16]
            # Two item records of 8 words, used in turn: list position, order entry,
            # row assignment (2 words), union size.
            item: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 16], 16]
            barriers: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, NUM_BARRIERS], 16
            ]

        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (WARPS, 1, 1),
            permutation_mnk=(WARPS * 16, 16, 16),
        )
        self.kernel(
            q,
            kv,
            gate,
            out,
            rows,
            mCount,
            mCacheRow,
            mMask,
            mOrder,
            mPerm,
            mNext,
            mBad,
            q_layout,
            kv_layout,
            mma,
            SharedStorage,
        ).launch(
            grid=[self.num_sms, 1, 1],
            block=[THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
        )

    # ---- Copies into shared memory ---------------------------------------------------

    @cute.jit
    def load_entries(
        self,
        mCacheRow: cute.Tensor,
        mMask: cute.Tensor,
        g: cutlass.Int32,
        tile: cutlass.Int32,
        count: cutlass.Int32,
        cache_row_addr: cutlass.Int32,
        mask_addr: cutlass.Int32,
        tid: cutlass.Int32,
    ):
        """The tile's 16 union entries, one per thread; zeros past the union's end."""
        if tid < 16:
            e = tile * 16 + tid
            present = cutlass.Int32(0)
            if e < count:
                present = cutlass.Int32(1)
            offset = g * MAX_GROUP_BLOCKS + e
            place = (tile & 1) * 16 + tid
            copy_async(
                cache_row_addr + place * 4,
                cutlass.Int64(mCacheRow.iterator.toint()) + cutlass.Int64(offset) * 4,
                present * 4,
                4,
            )
            copy_async(
                mask_addr + place * 8,
                cutlass.Int64(mMask.iterator.toint()) + cutlass.Int64(offset) * 8,
                present * 8,
                8,
            )

    @cute.jit
    def locate_rows(
        self,
        sCacheRow: cute.Tensor,
        sMask: cute.Tensor,
        kv_head: cutlass.Int32,
        copy_token: cutlass.Int32,
        kv_src: cutlass.Int64,
        row_src: cute.Tensor,
        row_used: cute.Tensor,
    ):
        """Find the cache rows of this thread's two tokens of a tile (``copy_token`` and
        ``copy_token + 32``). They serve all four units of the tile. A token that no row
        selects is not read; its place is filled with zeros."""
        j = copy_token & 3
        for m in cutlass.range_constexpr(2):
            e = (copy_token >> 2) + 8 * m
            used = (sMask[e] >> cutlass.Int64(j)) & TOKEN_BITS
            row = cutlass.Int32(0)
            size = cutlass.Int32(0)
            if used != 0:
                row = sCacheRow[e] + j
                size = cutlass.Int32(16)
            row_src[m] = (kv_src + cutlass.Int64(kv_head * (2 * HEAD_BYTES))) + (
                cutlass.Int64(row) * (2 * NUM_KV_HEADS * HEAD_BYTES)
            )
            row_used[m] = size

    @cute.jit
    def copy_unit(
        self,
        unit: cutlass.Constexpr,
        row_src: cute.Tensor,
        row_used: cute.Tensor,
        copy_dst: cutlass.Int32,
    ):
        """Request this thread's part of ring unit ``unit``: 16 bytes of each of two
        tokens in each of two atoms."""
        is_v = unit // SLOTS
        first_atom = (unit % SLOTS) * ATOMS_PER_UNIT
        for m in cutlass.range_constexpr(2):
            # Choosing between two constants here, instead of passing row_used on, lets
            # ptxas turn the size into a predicate: 5 fewer instructions per row.
            size = cutlass.Int32(0)
            if row_used[m] != 0:
                size = cutlass.Int32(16)
            for i in cutlass.range_constexpr(ATOMS_PER_UNIT):
                a = first_atom + i
                copy_async(
                    copy_dst + m * (32 * ROW_BYTES) + a * ATOM_BYTES_KV,
                    row_src[m] + (is_v * HEAD_BYTES + a * ROW_BYTES),
                    size,
                    16,
                )

    @cute.jit
    def refill(
        self,
        unit: cutlass.Constexpr,
        t: cutlass.Int32,
        tiles: cutlass.Int32,
        count: cutlass.Int32,
        g: cutlass.Int32,
        kv_head: cutlass.Int32,
        mCacheRow: cute.Tensor,
        mMask: cute.Tensor,
        sCacheRow_next: cute.Tensor,
        sMask_next: cute.Tensor,
        cache_row_addr: cutlass.Int32,
        mask_addr: cutlass.Int32,
        tid: cutlass.Int32,
        barriers: cutlass.Int32,
        copy_dst: cutlass.Int32,
        copy_token: cutlass.Int32,
        kv_src: cutlass.Int64,
        row_src: cute.Tensor,
        row_used: cute.Tensor,
    ):
        """Refill a ring slot as soon as every warp has left it. Units 1 to 3 belong to
        tile t, unit 4 is unit 0 of tile t + 1."""
        if cutlass.const_expr(unit < 2 * SLOTS):
            slot = unit % SLOTS
            barrier_wait(barriers + EMPTY + 8 * slot, 1 - ((unit // SLOTS) & 1))
            self.copy_unit(unit, row_src, row_used, copy_dst)
            barrier_arrive_after_copies(barriers + FULL + 8 * slot)
            if cutlass.const_expr(unit == 2 * SLOTS - 1):
                self.locate_rows(
                    sCacheRow_next,
                    sMask_next,
                    kv_head,
                    copy_token,
                    kv_src,
                    row_src,
                    row_used,
                )
        else:
            if t + 1 < tiles:
                barrier_wait(barriers + EMPTY, 1)
                self.copy_unit(0, row_src, row_used, copy_dst)
                # Tile t's entries are no longer needed: their last use comes before the
                # release of slot 0 that was just waited for.
                if t + 2 < tiles:
                    self.load_entries(
                        mCacheRow,
                        mMask,
                        g,
                        t + 2,
                        count,
                        cache_row_addr,
                        mask_addr,
                        tid,
                    )
                barrier_arrive_after_copies(barriers + FULL)

    @cute.jit
    def wait_full(self, unit: cutlass.Constexpr, barriers: cutlass.Int32):
        """Wait until the copies of ring unit ``unit`` have landed."""
        barrier_wait(barriers + FULL + 8 * (unit % SLOTS), (unit // SLOTS) & 1)

    @cute.jit
    def release(self, unit: cutlass.Constexpr, barriers: cutlass.Int32):
        """This thread has done its last read of ring unit ``unit``."""
        barrier_arrive(barriers + EMPTY + 8 * (unit % SLOTS))

    # Q, the gate and the output all go through the warp's own part of the Q buffer: the
    # 16 lines of its query rows A and B. No other warp reads them.

    @cute.jit
    def copy_rows_in(
        self,
        src: cute.Pointer,
        q_addr: cutlass.Int32,
        row0: cutlass.Int32,
        rows: cutlass.Int32,
        kv_head: cutlass.Int32,
        row_a: cutlass.Int32,
        row_b: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """Request rows A and B of the query or the gate (8 heads each). Rows past the
        end of the batch become zeros."""
        lane_src = cutlass.Int64(src.toint()) + cutlass.Int64(lane * 16)
        lane_dst = q_addr + (lane >> 3) * ATOM_BYTES_Q
        for i in cutlass.range_constexpr(2):
            row = row_a
            if cutlass.const_expr(i == 1):
                row = row_b
            r = row0 + row
            size = cutlass.Int32(0)
            safe = cutlass.Int32(0)
            if r < rows:
                size = cutlass.Int32(16)
                safe = r
            head_src = (
                lane_src
                + cutlass.Int64((safe * NUM_QO_HEADS + kv_head * HEADS) * HEAD_DIM) * 2
            )
            dst = lane_dst + row * (HEADS * ROW_BYTES)
            for h in cutlass.range_constexpr(HEADS):
                copy_async(
                    dst + h * ROW_BYTES + (((lane & 7) ^ h) << 4),
                    head_src + h * HEAD_BYTES,
                    size,
                    16,
                )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def copy_rows_out(
        self,
        dst: cute.Pointer,
        q_addr: cutlass.Int32,
        row0: cutlass.Int32,
        rows: cutlass.Int32,
        kv_head: cutlass.Int32,
        row_a: cutlass.Int32,
        row_b: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """Write the finished rows A and B to global memory."""
        lane_dst = cutlass.Int64(dst.toint()) + cutlass.Int64(lane * 16)
        lane_src = q_addr + (lane >> 3) * ATOM_BYTES_Q
        for i in cutlass.range_constexpr(2):
            row = row_a
            if cutlass.const_expr(i == 1):
                row = row_b
            r = row0 + row
            if r < rows:
                head_dst = (
                    lane_dst
                    + cutlass.Int64((r * NUM_QO_HEADS + kv_head * HEADS) * HEAD_DIM) * 2
                )
                src = lane_src + row * (HEADS * ROW_BYTES)
                for h in cutlass.range_constexpr(HEADS):
                    copy_shared_to_global(
                        src + h * ROW_BYTES + (((lane & 7) ^ h) << 4),
                        head_dst + h * HEAD_BYTES,
                    )

    # ---- Choosing the next item ------------------------------------------------------
    # Warp 0 does this in five steps, spread over the end of the current item so that
    # each step's load has landed when the next step needs it. All lanes hold:
    #   next32 = [list position, order entry, union size, cache row of entry `lane`]
    #   next64 = [row assignment, mask of entry `lane`]

    @cute.jit
    def next_take(self, next32: cute.Tensor, mNext: cute.Tensor, tid: cutlass.Int32):
        if tid == 0:
            next32[0] = cute.arch.atomic_add(mNext.iterator, cutlass.Int32(1))

    @cute.jit
    def next_order(
        self,
        next32: cute.Tensor,
        mOrder: cute.Tensor,
        items: cutlass.Int32,
        warp_id: cutlass.Int32,
    ):
        if warp_id == 0:
            position = cute.arch.shuffle_sync(next32[0], 0)
            next32[0] = position
            if position < items:
                next32[1] = mOrder[position]

    @cute.jit
    def next_group(
        self,
        next32: cute.Tensor,
        next64: cute.Tensor,
        mPerm: cute.Tensor,
        mCount: cute.Tensor,
        items: cutlass.Int32,
        warp_id: cutlass.Int32,
    ):
        if warp_id == 0:
            if next32[0] < items:
                g = next32[1] >> 1
                next64[0] = mPerm[g]
                next32[2] = mCount[g]

    @cute.jit
    def next_entries(
        self,
        next32: cute.Tensor,
        next64: cute.Tensor,
        mCacheRow: cute.Tensor,
        mMask: cute.Tensor,
        items: cutlass.Int32,
        warp_id: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        if warp_id == 0:
            if next32[0] < items:
                row = cutlass.Int32(0)
                mask = cutlass.Int64(0)
                if lane < next32[2]:
                    if lane < 16:
                        g = next32[1] >> 1
                        row = mCacheRow[g, lane]
                        mask = mMask[g, lane]
                next32[3] = row
                next64[1] = mask

    @cute.jit
    def next_publish(
        self,
        next32: cute.Tensor,
        next64: cute.Tensor,
        sItem: cute.Tensor,
        sCacheRow: cute.Tensor,
        sMask: cute.Tensor,
        record: cutlass.Int32,
        items: cutlass.Int32,
        barriers: cutlass.Int32,
        warp_id: cutlass.Int32,
        lane: cutlass.Int32,
        first: cutlass.Constexpr,
    ):
        """Write the item record, and the first tile's entries once the last tile of the
        current item no longer needs their place."""
        if warp_id == 0:
            position = next32[0]
            if cutlass.const_expr(not first):
                barrier_wait(barriers + EMPTY, 1)
            if position < items:
                if lane < 16:
                    sCacheRow[lane, 0] = next32[3]
                    sMask[lane, 0] = next64[1]
            if lane == 0:
                sItem[record] = position
                sItem[record + 1] = next32[1]
                perm = next64[0]
                sItem[record + 2] = cutlass.Int32(perm & cutlass.Int64(LOW_WORD))
                sItem[record + 3] = cutlass.Int32(perm >> cutlass.Int64(32))
                sItem[record + 4] = next32[2]
            if cutlass.const_expr(not first):
                sync_warp()
                barrier_arrive(barriers + NEXT)

    @cute.jit
    def next_load(
        self,
        q: cute.Pointer,
        mCacheRow: cute.Tensor,
        mMask: cute.Tensor,
        sItem: cute.Tensor,
        sCacheRow: cute.Tensor,
        sMask: cute.Tensor,
        record: cutlass.Int32,
        items: cutlass.Int32,
        rows: cutlass.Int32,
        q_addr: cutlass.Int32,
        row_a: cutlass.Int32,
        row_b: cutlass.Int32,
        lane: cutlass.Int32,
        tid: cutlass.Int32,
        barriers: cutlass.Int32,
        copy_token: cutlass.Int32,
        copy_dst: cutlass.Int32,
        kv_src: cutlass.Int64,
        row_src: cute.Tensor,
        row_used: cute.Tensor,
        cache_row_addr: cutlass.Int32,
        mask_addr: cutlass.Int32,
        with_q: cutlass.Constexpr,
        with_kv: cutlass.Constexpr,
    ):
        """Request the next item's Q rows, and its first ring unit with the second
        tile's entries. The item's first FULL barrier covers all of them."""
        if sItem[record] < items:
            entry = sItem[record + 1]
            g = entry >> 1
            kv_head = entry & 1
            count = sItem[record + 4]
            if cutlass.const_expr(with_q):
                self.copy_rows_in(
                    q, q_addr, g * GROUP_ROWS, rows, kv_head, row_a, row_b, lane
                )
            if cutlass.const_expr(with_kv):
                if count > 0:
                    barrier_wait(barriers + EMPTY, 1)
                    self.locate_rows(
                        sCacheRow[None, 0],
                        sMask[None, 0],
                        kv_head,
                        copy_token,
                        kv_src,
                        row_src,
                        row_used,
                    )
                    self.copy_unit(0, row_src, row_used, copy_dst)
                    if count > 16:
                        self.load_entries(
                            mCacheRow,
                            mMask,
                            g,
                            cutlass.Int32(1),
                            count,
                            cache_row_addr,
                            mask_addr,
                            tid,
                        )
                    cute.arch.cp_async_commit_group()

    # ---- The kernel ------------------------------------------------------------------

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
        mOrder: cute.Tensor,
        mPerm: cute.Tensor,
        mNext: cute.Tensor,
        mBad: cute.Tensor,
        q_layout: cute.ComposedLayout,
        kv_layout: cute.ComposedLayout,
        mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        items = ((rows + GROUP_ROWS - 1) // GROUP_ROWS) * NUM_KV_HEADS

        storage = cutlass_utils.SmemAllocator().allocate(SharedStorage)
        sQ = storage.q.get_tensor(q_layout)
        sKV = storage.kv.get_tensor(kv_layout)
        sCacheRow = storage.cache_row.get_tensor(cute.make_layout((16, 2)))
        sMask = storage.mask.get_tensor(cute.make_layout((16, 2)))
        sItem = storage.item.get_tensor(cute.make_layout(16))
        cache_row_addr = sCacheRow.iterator.toint()
        mask_addr = sMask.iterator.toint()
        barriers = storage.barriers.get_tensor(
            cute.make_layout(NUM_BARRIERS)
        ).iterator.toint()

        # ---- Fragments and accumulators ----------------------------------------------
        thr_mma = mma.get_slice(tid)
        rQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        rK = thr_mma.make_fragment_B(thr_mma.partition_B(sKV))
        sV = cute.composition(
            sKV, cute.make_layout((HEAD_DIM, TILE_TOKENS), stride=(TILE_TOKENS, 1))
        )
        sV_part = cute.local_tile(sV, (ATOM_COLS, TILE_TOKENS), (0, 0))
        acc_o = []
        for _ in cutlass.range_constexpr(O_PARTS):
            acc_o.append(
                cute.make_rmem_tensor(
                    thr_mma.partition_shape_C((ITEM_ROWS, ATOM_COLS)), cutlass.Float32
                )
            )
        rV = thr_mma.make_fragment_B(thr_mma.partition_B(sV_part))

        ldmatrix = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
        )
        ldmatrix_t = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
        )
        copy_q = cute.make_tiled_copy_A(ldmatrix, mma)
        copy_k = cute.make_tiled_copy_B(ldmatrix, mma)
        copy_v = cute.make_tiled_copy_B(ldmatrix_t, mma)
        q_parts = copy_q.get_slice(tid).partition_S(sQ)
        k_parts = copy_k.get_slice(tid).partition_S(sKV)
        v_parts = copy_v.get_slice(tid).partition_S(sV_part)

        # The buffers without their swizzle, in units of 16 bytes.
        q_smem = storage.q.get_tensor(
            cute.make_layout((8, cute.cosize(q_layout) // 8), stride=(1, 8))
        )
        kv_smem = storage.kv.get_tensor(
            cute.make_layout((8, cute.cosize(kv_layout) // 8), stride=(1, 8))
        )
        q_addr = q_smem.iterator.toint()

        # ---- Per-lane addresses ------------------------------------------------------
        # What lane l loads with the ldmatrix of 16-column step j: row l % 16 of Q, chunk
        # 2j + l / 16; token l % 8 + 8 * (l / 16) of K, chunk 2j + (l / 8) % 2; token
        # l % 16 of V, chunk 2j + l / 16.
        #
        # They are computed from the lane, not from the thread index: with the latter,
        # ptxas for sm_120 dropped the read of %tid.x and used an undefined register,
        # although the PTX was correct.
        lane = cute.arch.lane_idx()
        lane8 = lane & 7
        upper = lane >> 4
        k_token = lane8 + (upper << 3)
        k_chunk = (lane >> 3) & 1
        entry = lane & 15
        odd = lane & 1
        entry_odd = (lane >> 1) & 1
        k_off = []
        v_off = []
        for j in cutlass.range_constexpr(4):
            k_lane = k_token * 8 + ((2 * j + k_chunk) ^ lane8)
            v_lane = entry * 8 + ((2 * j + upper) ^ lane8)
            k_off.append(keep_in_register(k_lane))
            v_off.append(keep_in_register(v_lane))

        # The K/V copies: thread t copies chunk t % 8 of tokens t / 8 and t / 8 + 32.
        copy_token = (cute.arch.warp_idx() << 2) + (lane >> 3)
        copy_dst = (
            kv_smem.iterator.toint()
            + copy_token * ROW_BYTES
            + (((lane & 7) ^ (copy_token & 7)) << 4)
        )
        copy_dst = keep_in_register(copy_dst)
        copy_token = keep_in_register(copy_token)
        kv_src = cutlass.Int64(kv.toint()) + cutlass.Int64((lane & 7) * 16)
        row_src = cute.make_rmem_tensor(cute.make_layout(2), cutlass.Int64)
        row_used = cute.make_rmem_tensor(cute.make_layout(2), cutlass.Int32)

        # ---- Per-row softmax state ---------------------------------------------------
        s_coords = _rows_and_columns(
            thr_mma.partition_C(cute.make_identity_tensor((ITEM_ROWS, TILE_TOKENS)))
        )
        s_coords0 = _rows_and_columns(
            mma.get_slice(0).partition_C(
                cute.make_identity_tensor((ITEM_ROWS, TILE_TOKENS))
            )
        )
        acc_o_rows = []
        for part in cutlass.range_constexpr(O_PARTS):
            acc_o_rows.append(_rows_and_columns(acc_o[part]))
        # A thread holds 2 matrix rows: one of query row A and one of query row B.
        own_rows = cute.size(acc_o_rows[0], mode=[0])
        row_max = cute.make_rmem_tensor(cute.make_layout(own_rows), cutlass.Float32)
        row_sum = cute.make_rmem_tensor(cute.make_layout(own_rows), cutlass.Float32)
        rescale = cute.make_rmem_tensor(cute.make_layout(own_rows), cutlass.Float32)

        # The end of an item relies on the order of the values in an accumulator: value i
        # of thread 0 is matrix row 8 * ((i >> 1) & 1), column 8 * (i >> 2) + (i & 1).
        o_coords0 = mma.get_slice(0).partition_C(
            cute.local_tile(
                cute.make_identity_tensor((ITEM_ROWS, HEAD_DIM)),
                (ITEM_ROWS, ATOM_COLS),
                (0, 0),
            )
        )
        for i in cutlass.range_constexpr(cute.size(o_coords0)):
            coord = o_coords0[i]
            if cutlass.const_expr(
                isinstance(coord[0], int) and isinstance(coord[1], int)
            ):
                assert coord[0] == 8 * ((i >> 1) & 1), (i, coord)
                assert coord[1] == 8 * (i >> 2) + (i & 1), (i, coord)

        if tid == 0:
            for slot in cutlass.range_constexpr(SLOTS):
                barrier_init(barriers + FULL + 8 * slot, THREADS)
                barrier_init(barriers + EMPTY + 8 * slot, THREADS)
            barrier_init(barriers + NEXT, 32)
            cute.arch.mbarrier_init_fence()

        # ---- The first item ----------------------------------------------------------
        done = cutlass.Int32(
            0
        )  # items finished by this block; its parity picks a record
        warp_id = cute.arch.warp_idx()
        next32 = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
        next64 = cute.make_rmem_tensor(cute.make_layout(2), cutlass.Int64)
        next32.fill(0)
        next64.fill(0)
        self.next_take(next32, mNext, tid)
        self.next_order(next32, mOrder, items, warp_id)
        self.next_group(next32, next64, mPerm, mCount, items, warp_id)
        self.next_entries(next32, next64, mCacheRow, mMask, items, warp_id, lane)
        self.next_publish(
            next32,
            next64,
            sItem,
            sCacheRow,
            sMask,
            cutlass.Int32(0),
            items,
            barriers,
            warp_id,
            lane,
            True,
        )
        cute.arch.barrier()
        position = sItem[0]
        self.next_load(
            q,
            mCacheRow,
            mMask,
            sItem,
            sCacheRow,
            sMask,
            cutlass.Int32(0),
            items,
            rows,
            q_addr,
            warp_id * 2,
            warp_id * 2 + 1,
            lane,
            tid,
            barriers,
            copy_token,
            copy_dst,
            kv_src,
            row_src,
            row_used,
            cache_row_addr,
            mask_addr,
            True,
            True,
        )
        while position < items:
            record = (done & 1) * 8
            order_entry = sItem[record + 1]
            g = order_entry >> 1
            kv_head = order_entry & 1
            row0 = g * GROUP_ROWS

            # ---- The warp's query rows ---------------------------------------------------
            # Nibbles 2w and 2w + 1 of the assignment are warp w's rows A and B. Q keeps
            # its natural place in shared memory; the warp's ldmatrix addresses pick the
            # rows.
            perm = (cutlass.Int64(sItem[record + 2]) & cutlass.Int64(LOW_WORD)) | (
                cutlass.Int64(sItem[record + 3]) << cutlass.Int64(32)
            )
            w = cute.arch.warp_idx()
            row_a = cutlass.Int32((perm >> cutlass.Int64(w * 8)) & cutlass.Int64(0xF))
            row_b = cutlass.Int32(
                (perm >> cutlass.Int64(w * 8 + 4)) & cutlass.Int64(0xF)
            )
            q_line = ((row_a + (row_b - row_a) * ((lane >> 3) & 1)) << 3) + lane8
            q_off = []
            for j in cutlass.range_constexpr(4):
                q_off.append(q_line * 8 + ((2 * j + upper) ^ lane8))
            shift_a = cutlass.Int64(row_a * 4)
            shift_b = cutlass.Int64(row_b * 4)
            row_bit = []  # 4 * query row, for the thread's matrix rows in A and in B
            for r in cutlass.range_constexpr(own_rows):
                place = s_coords[r, 0][0] >> 3
                row_bit.append(
                    cutlass.Int32(
                        (perm >> cutlass.Int64(place * 4)) & cutlass.Int64(0xF)
                    )
                    * 4
                )
            # For the masking below, lanes 0-15 handle row A and lanes 16-31 row B.
            mask_shift = row_bit[0] + (row_bit[1] - row_bit[0]) * upper
            ops = _Operands(
                mma=mma,
                copy_q=copy_q,
                q_smem=q_smem,
                q_off=q_off,
                q_lay=cute.make_layout(q_parts[None, 0, 0].shape),
                q=rQ,
                q_view=copy_q.get_slice(tid).retile(rQ),
                copy_k=copy_k,
                kv_smem=kv_smem,
                k_off=k_off,
                k_lay=cute.make_layout(k_parts[None, 0, 0].shape),
                k=rK,
                k_view=copy_k.get_slice(tid).retile(rK),
                k_slices=_split_slices(rK, 1),
                copy_v=copy_v,
                v_off=v_off,
                v_lay=cute.make_layout(v_parts[None, 0, 0].shape),
                v=rV,
                v_view=copy_v.get_slice(tid).retile(rV),
                v_loads=cute.size(v_parts, mode=[1]),
            )

            for part in cutlass.range_constexpr(O_PARTS):
                acc_o[part].fill(0.0)
            row_max.fill(-math.inf)
            row_sum.fill(0.0)

            count = sItem[record + 4]
            tiles = (count + 15) >> 4
            # The item's first data was requested before this point (next_load).
            if tiles > 0:
                barrier_arrive_after_copies(barriers + FULL)
            for t in range(tiles):
                half = t & 1
                sMask_t = sMask[None, half]
                sCacheRow_next = sCacheRow[None, half ^ 1]
                sMask_next = sMask[None, half ^ 1]

                # Which slices does this warp need? `need` has bit 4s set for slice s.
                # Lanes l and l + 16 look at the same entry, so both halves of the ballot
                # agree and `again` is always false. The compiler cannot know that, so
                # "while go: ...; go = again" is an if that stays a branch: as a plain if,
                # ptxas would predicate every instruction of the body instead.
                mask = sMask_t[entry]
                needed = ((mask >> shift_a) | (mask >> shift_b)) & 0xF
                votes = cute.arch.vote_ballot_sync(needed != 0)
                blocks = votes & 0xFFFF
                again = ((votes >> 16) & 0xFFFF) != blocks
                need = (blocks | (blocks >> 1) | (blocks >> 2) | (blocks >> 3)) & 0x1111
                num_needed = (need + (need >> 4) + (need >> 8) + (need >> 12)) & 0xF

                # ---- S = Q K^T ---------------------------------------------------------------
                # Scores of skipped slices stay 0 and are masked below.
                acc_s = cute.make_rmem_tensor(
                    thr_mma.partition_shape_C((ITEM_ROWS, TILE_TOKENS)), cutlass.Float32
                )
                acc_s.fill(0.0)
                acc_s_slices = _split_slices(acc_s, 2)
                for unit in cutlass.range_constexpr(SLOTS):
                    if cutlass.const_expr(unit > 0):
                        _load_q(ops, unit * STEPS_PER_UNIT)
                    self.wait_full(unit, barriers)
                    if cutlass.const_expr(unit == 0):
                        # The first Q fragment stays in registers for the whole item.
                        if t == 0:
                            _load_q(ops, 0)
                    go = num_needed >= DENSE_SLICES
                    while go:
                        for step in cutlass.range_constexpr(STEPS_PER_UNIT):
                            _load_score_step(ops, unit * STEPS_PER_UNIT + step)
                            if cutlass.const_expr(step == STEPS_PER_UNIT - 1):
                                self.release(unit, barriers)
                            _score_step(ops, acc_s, unit * STEPS_PER_UNIT + step)
                            if cutlass.const_expr(step == 1):
                                self.refill(
                                    unit + 1,
                                    t,
                                    tiles,
                                    count,
                                    g,
                                    kv_head,
                                    mCacheRow,
                                    mMask,
                                    sCacheRow_next,
                                    sMask_next,
                                    cache_row_addr,
                                    mask_addr,
                                    tid,
                                    barriers,
                                    copy_dst,
                                    copy_token,
                                    kv_src,
                                    row_src,
                                    row_used,
                                )
                        go = again
                    go = num_needed < DENSE_SLICES
                    go_slice = again
                    while go:
                        for s in cutlass.range_constexpr(SLICES):
                            if cutlass.const_expr(s == 1):
                                self.refill(
                                    unit + 1,
                                    t,
                                    tiles,
                                    count,
                                    g,
                                    kv_head,
                                    mCacheRow,
                                    mMask,
                                    sCacheRow_next,
                                    sMask_next,
                                    cache_row_addr,
                                    mask_addr,
                                    tid,
                                    barriers,
                                    copy_dst,
                                    copy_token,
                                    kv_src,
                                    row_src,
                                    row_used,
                                )
                            go_slice = (need & (1 << (4 * s))) != 0
                            while go_slice:
                                _score_slice(ops, acc_s_slices, unit, s)
                                go_slice = again
                        self.release(unit, barriers)
                        go = again

                # ---- Mask the tokens a row did not select ------------------------------------
                # Ballot k: bit e says row A takes token k of entry e, bit 16 + e row B.
                # The thread's score (r, c) belongs to entry 2 * (c >> 1) + entry_odd and
                # token 2 * odd + (c & 1).
                s_rows = _rows_and_columns(acc_s)
                tokens = cutlass.Int32(
                    (sMask_t[entry] >> cutlass.Int64(mask_shift)) & cutlass.Int64(0xF)
                )
                ballots = []
                for k in cutlass.range_constexpr(4):
                    ballots.append(
                        cutlass.Int32(
                            cute.arch.vote_ballot_sync((tokens & (1 << k)) != 0)
                        )
                    )
                selected = []
                for k in cutlass.range_constexpr(2):
                    votes_k = ballots[k]
                    if odd != 0:
                        votes_k = ballots[2 + k]
                    selected.append(votes_k >> entry_odd)
                for r in cutlass.range_constexpr(cute.size(s_rows, mode=[0])):
                    for c in cutlass.range_constexpr(cute.size(s_rows, mode=[1])):
                        col = s_coords0[0, c][1]
                        assert isinstance(col, int) and (col & 3) in (0, 1), col
                        assert (col >> 2) < 15, col
                        if (selected[col & 3] & (1 << (16 * r + (col >> 2)))) == 0:
                            s_rows[r, c] = -math.inf

                # ---- Online softmax ----------------------------------------------------------
                # A row that has selected nothing so far keeps maximum -inf and sum 0.
                for r in cutlass.range_constexpr(cute.size(s_rows, mode=[0])):
                    scores = s_rows[r, None].load()
                    new_max = scores.reduce(cute.ReductionOp.MAX, -math.inf, 0)
                    other = cute.arch.shuffle_sync_bfly(
                        new_max, offset=2, mask=-1, mask_and_clamp=31
                    )
                    if other > new_max:
                        new_max = other
                    other1 = cute.arch.shuffle_sync_bfly(
                        new_max, offset=1, mask=-1, mask_and_clamp=31
                    )
                    if other1 > new_max:
                        new_max = other1
                    old_max = row_max[r]
                    top = old_max
                    if new_max > old_max:
                        top = new_max
                    top_finite = top
                    if top == -math.inf:
                        top_finite = cutlass.Float32(0.0)
                    # Subtract before scaling: as a fused multiply-add, a * s - b * s can
                    # come out far above 0 for large scores, and exp2 of it overflows.
                    p_row = cute.math.exp2(
                        (scores - top_finite) * SCORE_SCALE, fastmath=True
                    )
                    factor = cute.math.exp2(
                        (old_max - top_finite) * SCORE_SCALE, fastmath=True
                    )
                    row_sum[r] = row_sum[r] * factor + p_row.reduce(
                        cute.ReductionOp.ADD, 0.0, 0
                    )
                    row_max[r] = top
                    s_rows[r, None].store(p_row)
                    rescale[r] = factor

                # P in BF16, viewed as the left operand of the next product.
                rP = cute.make_rmem_tensor_like(acc_s, cutlass.BFloat16)
                rP.store(acc_s.load().to(cutlass.BFloat16))
                split = cute.logical_divide(rP.layout, (None, None, 2))
                p = cute.make_tensor(
                    rP.iterator,
                    cute.make_layout(
                        (
                            (split.shape[0], split.shape[2][0]),
                            split.shape[1],
                            split.shape[2][1],
                        ),
                        stride=(
                            (split.stride[0], split.stride[2][0]),
                            split.stride[1],
                            split.stride[2][1],
                        ),
                    ),
                )

                # ---- O = O + P V -------------------------------------------------------------
                # P is 0 in a skipped slice, so leaving it out changes nothing.
                for unit in cutlass.range_constexpr(SLOTS):
                    if cutlass.const_expr(unit == 1):
                        if t == tiles - 1:
                            # Q is no longer needed: request the gate into its place.
                            self.copy_rows_in(
                                gate,
                                q_addr,
                                row0,
                                rows,
                                kv_head,
                                row_bit[0] >> 2,
                                row_bit[1] >> 2,
                                lane,
                            )
                    self.wait_full(SLOTS + unit, barriers)
                    go = num_needed >= DENSE_SLICES
                    while go:
                        for i in cutlass.range_constexpr(PARTS_PER_UNIT):
                            _rescale(acc_o_rows, rescale, [unit * PARTS_PER_UNIT + i])
                            for s in cutlass.range_constexpr(SLICES):
                                # Slice 3 of the first part is loaded early, just before
                                # the refill that follows slice 2.
                                if cutlass.const_expr(i * SLICES + s != 3):
                                    _load_v(ops, unit * PARTS_PER_UNIT + i, s)
                                if cutlass.const_expr(
                                    i == PARTS_PER_UNIT - 1 and s == SLICES - 1
                                ):
                                    self.release(SLOTS + unit, barriers)
                                _output_step(
                                    ops, acc_o, p, unit * PARTS_PER_UNIT + i, s
                                )
                                if cutlass.const_expr(i * SLICES + s == 2):
                                    _load_v(ops, unit * PARTS_PER_UNIT, 3)
                                    self.refill(
                                        SLOTS + unit + 1,
                                        t,
                                        tiles,
                                        count,
                                        g,
                                        kv_head,
                                        mCacheRow,
                                        mMask,
                                        sCacheRow_next,
                                        sMask_next,
                                        cache_row_addr,
                                        mask_addr,
                                        tid,
                                        barriers,
                                        copy_dst,
                                        copy_token,
                                        kv_src,
                                        row_src,
                                        row_used,
                                    )
                        go = again
                    go = num_needed < DENSE_SLICES
                    go_slice = again
                    while go:
                        _rescale(
                            acc_o_rows,
                            rescale,
                            [unit * PARTS_PER_UNIT + i for i in range(PARTS_PER_UNIT)],
                        )
                        for s in cutlass.range_constexpr(SLICES):
                            if cutlass.const_expr(s == 0):
                                self.refill(
                                    SLOTS + unit + 1,
                                    t,
                                    tiles,
                                    count,
                                    g,
                                    kv_head,
                                    mCacheRow,
                                    mMask,
                                    sCacheRow_next,
                                    sMask_next,
                                    cache_row_addr,
                                    mask_addr,
                                    tid,
                                    barriers,
                                    copy_dst,
                                    copy_token,
                                    kv_src,
                                    row_src,
                                    row_used,
                                )
                            go_slice = (need & (1 << (4 * s))) != 0
                            while go_slice:
                                for i in cutlass.range_constexpr(PARTS_PER_UNIT):
                                    _load_v(ops, unit * PARTS_PER_UNIT + i, s)
                                    _output_step(
                                        ops, acc_o, p, unit * PARTS_PER_UNIT + i, s
                                    )
                                go_slice = again
                        self.release(SLOTS + unit, barriers)
                        go = again

            # ---- End of the item: out = bf16(bf16(O / sum) * sigmoid(gate)) --------------
            self.next_take(next32, mNext, tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            if tiles == 0:
                # No FULL barrier was waited for: wait for all threads' Q copies before
                # their place is reused.
                cute.arch.barrier()
            next_record = ((done + 1) & 1) * 8
            out_a = row_bit[0] >> 2
            out_b = row_bit[1] >> 2
            if tiles == 0:
                self.copy_rows_in(gate, q_addr, row0, rows, kv_head, out_a, out_b, lane)
            inv_sum = cute.make_rmem_tensor(cute.make_layout(own_rows), cutlass.Float32)
            for r in cutlass.range_constexpr(own_rows):
                total = row_sum[r]
                total = total + cute.arch.shuffle_sync_bfly(
                    total, offset=2, mask=-1, mask_and_clamp=31
                )
                total = total + cute.arch.shuffle_sync_bfly(
                    total, offset=1, mask=-1, mask_and_clamp=31
                )
                inverse = cutlass.Float32(0.0)
                if total > 0.0:
                    inverse = 1.0 / total
                inv_sum[r] = inverse
            # Word k of an O part goes to line_addr[k & 1] + chunk_addr[k >> 1].
            line_addr = []
            chunk_addr = []
            head = lane >> 2
            for j in cutlass.range_constexpr(8):
                chunk_addr.append((j ^ head) << 4)
            for i in cutlass.range_constexpr(2):
                row = out_a
                if cutlass.const_expr(i == 1):
                    row = out_b
                line_addr.append(
                    q_addr + ((row << 3) + head) * ROW_BYTES + (lane & 3) * 4
                )
            cute.arch.cp_async_wait_group(0)
            sync_warp()  # the gate is visible to the whole warp
            self.next_order(next32, mOrder, items, warp_id)
            for part in cutlass.range_constexpr(O_PARTS):
                for r in cutlass.range_constexpr(own_rows):
                    acc_o_rows[part][r, None].store(
                        acc_o_rows[part][r, None].load() * inv_sum[r]
                    )
                rO = cute.make_rmem_tensor_like(acc_o[part], cutlass.BFloat16)
                rO.store(acc_o[part].load().to(cutlass.BFloat16))
                rGate = cute.make_rmem_tensor_like(acc_o[part], cutlass.BFloat16)
                gate_words = _words(rGate)
                num_words = cute.size(rGate) // 2
                for k in cutlass.range_constexpr(num_words):
                    gate_words[k] = load_shared(
                        line_addr[k & 1] + part * ATOM_BYTES_Q + chunk_addr[k >> 1]
                    )
                # sigmoid(gate) * o = o / (1 + exp(-gate)). The quotients are IEEE exact:
                # a branch-free candidate, checked, and a normal division if any of the
                # 32 checks fails.
                numerator = rO.load().to(cutlass.Float32)
                denominator = (
                    cute.math.exp2(
                        rGate.load().to(cutlass.Float32) * -LOG2E, fastmath=True
                    )
                    + 1.0
                )
                rNum = cute.make_rmem_tensor_like(acc_o[part], cutlass.Float32)
                rNum.store(numerator)
                rDen = cute.make_rmem_tensor_like(acc_o[part], cutlass.Float32)
                rDen.store(denominator)
                rQuot = cute.make_rmem_tensor_like(acc_o[part], cutlass.Float32)
                exact = []
                for i in cutlass.range_constexpr(cute.size(rQuot)):
                    candidate = divide_candidate(rNum[i], rDen[i])
                    rQuot[i] = candidate
                    exact.append(divide_is_exact(rNum[i], rDen[i], candidate))
                if _all_bits(exact) == 0:
                    no_speculate()
                    rQuot.store(numerator / denominator)
                    # A value that is not finite also reaches rows that did not select
                    # it, because 0 * NaN is NaN. Such values always fail the check
                    # above, so looking for them here costs other calls nothing.
                    # RecomputeRows then repairs the item.
                    rCheck = cute.make_rmem_tensor_like(acc_o[part], cutlass.BFloat16)
                    rCheck.store(rQuot.load().to(cutlass.BFloat16))
                    check_words = _words(rCheck)
                    bad = cutlass.Int32(0)
                    for k in cutlass.range_constexpr(num_words):
                        bad = bad | nonfinite_bf16_pair(check_words[k])
                    if bad != 0:
                        mBad[order_entry] = cutlass.Int32(1)
                rOut = cute.make_rmem_tensor_like(acc_o[part], cutlass.BFloat16)
                rOut.store(rQuot.load().to(cutlass.BFloat16))
                out_words = _words(rOut)
                for k in cutlass.range_constexpr(num_words):
                    store_shared(
                        line_addr[k & 1] + part * ATOM_BYTES_Q + chunk_addr[k >> 1],
                        out_words[k],
                    )
                if cutlass.const_expr(part == 0):
                    self.next_group(next32, next64, mPerm, mCount, items, warp_id)
                if cutlass.const_expr(part == 1):
                    self.next_entries(
                        next32, next64, mCacheRow, mMask, items, warp_id, lane
                    )
                if cutlass.const_expr(part == 2):
                    self.next_publish(
                        next32,
                        next64,
                        sItem,
                        sCacheRow,
                        sMask,
                        next_record,
                        items,
                        barriers,
                        warp_id,
                        lane,
                        False,
                    )

            # ---- Request the next item's data, and write the output ----------------------
            barrier_wait(barriers + NEXT, done & 1)
            self.next_load(
                q,
                mCacheRow,
                mMask,
                sItem,
                sCacheRow,
                sMask,
                next_record,
                items,
                rows,
                q_addr,
                out_a,
                out_b,
                lane,
                tid,
                barriers,
                copy_token,
                copy_dst,
                kv_src,
                row_src,
                row_used,
                cache_row_addr,
                mask_addr,
                False,
                True,
            )
            sync_warp()  # all lanes' results are in shared memory
            self.copy_rows_out(out, q_addr, row0, rows, kv_head, out_a, out_b, lane)
            sync_warp()  # and have been read again: their place is free for Q
            self.next_load(
                q,
                mCacheRow,
                mMask,
                sItem,
                sCacheRow,
                sMask,
                next_record,
                items,
                rows,
                q_addr,
                out_a,
                out_b,
                lane,
                tid,
                barriers,
                copy_token,
                copy_dst,
                kv_src,
                row_src,
                row_used,
                cache_row_addr,
                mask_addr,
                True,
                False,
            )
            cute.arch.barrier()
            done = done + 1
            position = sItem[(done & 1) * 8]
