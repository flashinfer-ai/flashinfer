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


The two kernels of the experimental SM120 BF16 prefill QSA backend that plan the reads.
They only do integer work, so their output is exact and deterministic.

``UnionPrep``, one block per group of 16 query rows, lists the 4-token blocks that at
least one row of the group selects. Per list entry it stores the block's first cache row
and a 64-bit mask: bit ``4 * row + j`` says that the row reads token j of the block.

``OrderPerm`` makes two decisions for the attention kernel:

- the order of the work items (a group and a KV head): all groups for the first KV head,
  then all for the second, each with the longest union first, so that the last items to
  finish are short ones;
- which two rows each warp computes. The attention kernel skips 16 tokens at a time if
  neither row of a warp reads them, so rows that read the same tokens belong together.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils

from .primitives import (
    min_shared,
    or_shared,
    permute_bytes,
    popc,
)
from .support import (
    BLOCK_TOKENS,
    GROUP_ROWS,
    MAX_GROUP_BLOCKS,
    NUM_KV_HEADS,
    PAGE_SIZE,
)

INT_MAX = 0x7FFFFFFF
LOW_WORD = 0xFFFFFFFF
THREADS = 512
WARPS = THREADS // 32
BLOCKS_PER_PAGE = PAGE_SIZE // BLOCK_TOKENS  # 272: a block never crosses a page

# UnionPrep. An "entry" is a block number with the request's slot above it:
# slot << BLOCK_BITS | block. The slot is the first row of the group with the same
# request, so equal blocks of different requests stay apart.
BLOCK_BITS = 23
WINDOW_BITS = 32768  # entries per pass, one bit each: 128K tokens of one request
WORDS_PER_THREAD = WINDOW_BITS // 32 // THREADS
HALF_ROWS = GROUP_ROWS // 2  # the 64-bit masks are built 8 rows (32 bits) at a time

# OrderPerm.
SORT_CHUNK = 1024  # groups ranked per pass
TILE_BLOCKS = 16  # union blocks per tile (64 tokens) of the attention kernel
MAX_TILES = (MAX_GROUP_BLOCKS + TILE_BLOCKS - 1) // TILE_BLOCKS
STREAM_WORDS = (MAX_TILES + 7) // 8  # 32-bit words with 4 bits per tile
ROW_PAIRS = GROUP_ROWS * (GROUP_ROWS - 1) // 2
UNIT_PAIRINGS = 105  # ways to split 8 warps into 4 pairs: 7 * 5 * 3
# The attention kernel runs all four 16-token slices of a tile, without branches, if a
# warp needs at least this many of them. Below that it runs only the ones needed.
DENSE_SLICES = 3


class UnionPrep:
    """Build the union of each group's selected blocks.

    The union comes from a bitmap: one bit per entry, set by whichever thread sees the
    entry first or last, which makes the order irrelevant. A prefix sum over the bitmap
    then gives every entry its position in the list. Contexts longer than one window
    take more passes.
    """

    @cute.jit
    def __call__(
        self,
        mTok: cute.Tensor,  # [rows, width + 1]: token positions, then their count
        mTable: cute.Tensor,  # [requests, pages]: cache block of each page
        mReq: cute.Tensor,  # [rows]
        num_blocks: cutlass.Int32,  # cache blocks
        mCount: cute.Tensor,  # out [groups]: union size
        mCacheRow: cute.Tensor,  # out [groups, MAX_GROUP_BLOCKS]
        mMask: cute.Tensor,  # out [groups, MAX_GROUP_BLOCKS, 2]: rows 0-7, rows 8-15
        mNext: cute.Tensor,  # out [1]: the attention kernel's work counter, set to 0
        mBad: cute.Tensor,  # out [2 * groups]: the attention kernel's flags, set to 0
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            # Per 32 entries: the bitmap word, and above it the entries before it.
            bits: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, WINDOW_BITS // 32], 16
            ]
            mask: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, MAX_GROUP_BLOCKS], 16
            ]
            warp_sum: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, WARPS], 16]
            next_base: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            count: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, GROUP_ROWS], 16
            ]
            slot: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP_ROWS], 16]
            req: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP_ROWS], 16]

        groups = (mTok.shape[0] + GROUP_ROWS - 1) // GROUP_ROWS
        self.kernel(
            mTok,
            mTable,
            mReq,
            num_blocks,
            mCount,
            mCacheRow,
            mMask,
            mNext,
            mBad,
            SharedStorage,
        ).launch(
            grid=[groups, 1, 1],
            block=[THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mTok: cute.Tensor,
        mTable: cute.Tensor,
        mReq: cute.Tensor,
        num_blocks: cutlass.Int32,
        mCount: cute.Tensor,
        mCacheRow: cute.Tensor,
        mMask: cute.Tensor,
        mNext: cute.Tensor,
        mBad: cute.Tensor,
        SharedStorage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        # OrderPerm is launched as a dependent: it may start now and waits for this grid.
        cute.arch.griddepcontrol_launch_dependents()
        rows = mTok.shape[0]
        width = mTok.shape[1] - 1
        pages = mTable.shape[1]
        max_token = pages * PAGE_SIZE
        row0 = g * GROUP_ROWS
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        st = cutlass_utils.SmemAllocator().allocate(SharedStorage)
        sBits = st.bits.get_tensor(cute.make_layout(WINDOW_BITS // 32))
        sMask = st.mask.get_tensor(cute.make_layout(MAX_GROUP_BLOCKS))
        sWarpSum = st.warp_sum.get_tensor(cute.make_layout(WARPS))
        sNextBase = st.next_base.get_tensor(cute.make_layout(4))
        sCount = st.count.get_tensor(cute.make_layout(GROUP_ROWS))
        sSlot = st.slot.get_tensor(cute.make_layout(GROUP_ROWS))
        sReq = st.req.get_tensor(cute.make_layout(GROUP_ROWS))
        bits_addr = sBits.iterator.toint()
        mask_addr = sMask.iterator.toint()
        next_base_addr = sNextBase.iterator.toint()

        # ---- Row data: valid columns, request, slot ----------------------------------
        for w in cutlass.range_constexpr(WORDS_PER_THREAD):
            sBits[tid * WORDS_PER_THREAD + w] = cutlass.Int64(0)
        if tid == 0:
            sNextBase[0] = cutlass.Int32(INT_MAX)
            if g == 0:
                mNext[0] = cutlass.Int32(0)
        if tid < NUM_KV_HEADS:
            mBad[g * NUM_KV_HEADS + tid] = cutlass.Int32(0)
        if tid < GROUP_ROWS:
            row = row0 + tid
            req = cutlass.Int32(-1)
            count = cutlass.Int32(0)
            if row < rows:
                req = mReq[row]
                count = mTok[row, width]
                if count > width:
                    count = width
            if req < 0:
                count = cutlass.Int32(0)
            if req >= mTable.shape[0]:
                count = cutlass.Int32(0)
            slot = tid
            for i in cutlass.range_constexpr(GROUP_ROWS):
                other = GROUP_ROWS - 1 - i
                other_req = cutlass.Int32(-1)
                if row0 + other < rows:
                    other_req = mReq[row0 + other]
                if other_req == req:
                    if other <= tid:
                        slot = cutlass.Int32(other)
            sCount[tid] = count
            sSlot[tid] = slot
            sReq[tid] = req
        cute.arch.barrier()

        # ---- Read the selection ------------------------------------------------------
        # Thread t reads columns 4t .. 4t + 3 of every row. Four such tokens are normally
        # one whole block, so they are packed into one word: entry << 4 | tokens used.
        # Rows where that is not so are flagged in `strays` and read again token by token.
        packed = []
        strays = cutlass.Int32(0)
        for r in cutlass.range_constexpr(GROUP_ROWS):
            count = sCount[r]
            block = cutlass.Int32(-1)
            used = cutlass.Int32(0)
            for j in cutlass.range_constexpr(BLOCK_TOKENS):
                col = tid * BLOCK_TOKENS + j
                tok = cutlass.Int32(-1)
                if col < count:
                    tok = mTok[row0 + r, col]
                if tok >= 0:
                    if tok < max_token:
                        if block < 0:
                            block = tok >> 2
                        if (tok >> 2) == block:
                            used = used | (cutlass.Int32(1) << (tok & 3))
                        else:
                            strays = strays | (1 << r)
            word = cutlass.Int32(-1)
            if block >= 0:
                word = (((sSlot[r] << BLOCK_BITS) | block) << 4) | used
            packed.append(word)
        # The columns past 4 * THREADS (at most 3 per row), one per thread.
        tail_row = tid >> 2
        tail_word = cutlass.Int32(-1)
        if tid < GROUP_ROWS * 4:
            col = THREADS * BLOCK_TOKENS + (tid & 3)
            if col < sCount[tail_row]:
                tok = mTok[row0 + tail_row, col]
                if tok >= 0:
                    if tok < max_token:
                        tail_word = (
                            ((sSlot[tail_row] << BLOCK_BITS) | (tok >> 2)) << 4
                        ) | (cutlass.Int32(1) << (tok & 3))
        packed.append(tail_word)

        # ---- One pass per window of entries, in ascending order ----------------------
        base = cutlass.Int32(0)
        total = cutlass.Int32(0)
        while base != INT_MAX:
            # Mark the entries of this window, and find where the next one starts.
            nxt = cutlass.Int32(INT_MAX)
            for i in cutlass.range_constexpr(GROUP_ROWS + 1):
                e = packed[i] >> 4
                if e >= base:
                    d = e - base
                    if d < WINDOW_BITS:
                        or_shared(
                            bits_addr + ((d >> 5) << 3), cutlass.Int32(1) << (d & 31)
                        )
                    else:
                        if e < nxt:
                            nxt = e
            if strays != 0:
                for r in range(GROUP_ROWS):
                    if ((strays >> r) & 1) != 0:
                        for j in cutlass.range_constexpr(BLOCK_TOKENS):
                            col = tid * BLOCK_TOKENS + j
                            tok = cutlass.Int32(-1)
                            if col < sCount[r]:
                                tok = mTok[row0 + r, col]
                            if tok >= 0:
                                if tok < max_token:
                                    e = (sSlot[r] << BLOCK_BITS) | (tok >> 2)
                                    if e >= base:
                                        d = e - base
                                        if d < WINDOW_BITS:
                                            or_shared(
                                                bits_addr + ((d >> 5) << 3),
                                                cutlass.Int32(1) << (d & 31),
                                            )
                                        else:
                                            if e < nxt:
                                                nxt = e
            for i in cutlass.range_constexpr(5):
                other = _swap(nxt, 16 >> i)
                if other < nxt:
                    nxt = other
            if lane == 0:
                if nxt != INT_MAX:
                    min_shared(next_base_addr, nxt)
            cute.arch.barrier()
            next_base = sNextBase[0]

            # Count the entries before each bitmap word.
            word0 = cutlass.Int32(sBits[tid * WORDS_PER_THREAD])
            word1 = cutlass.Int32(sBits[tid * WORDS_PER_THREAD + 1])
            count0 = popc(word0)
            own = count0 + popc(word1)
            upto = own
            for i in cutlass.range_constexpr(5):
                before = cute.arch.shuffle_sync_up(upto, 1 << i)
                if lane >= (1 << i):
                    upto = upto + before
            if lane == 31:
                sWarpSum[warp] = upto
            cute.arch.barrier()
            if tid == 0:
                sNextBase[0] = cutlass.Int32(INT_MAX)
            first = upto - own
            found = cutlass.Int32(0)
            for w in cutlass.range_constexpr(WARPS):
                part = sWarpSum[w]
                found = found + part
                if w < warp:
                    first = first + part
            sBits[tid * WORDS_PER_THREAD] = _pair64(word0, first)
            sBits[tid * WORDS_PER_THREAD + 1] = _pair64(word1, first + count0)

            # Token masks, 8 rows at a time to fit them in shared memory.
            for half in cutlass.range_constexpr(2):
                for i in range((found + THREADS - 1) // THREADS):
                    u = i * THREADS + tid
                    if u < found:
                        if u < MAX_GROUP_BLOCKS:
                            sMask[u] = cutlass.Int32(0)
                cute.arch.barrier()
                for r in cutlass.range_constexpr(HALF_ROWS):
                    word = packed[half * HALF_ROWS + r]
                    e = word >> 4
                    if e >= base:
                        d = e - base
                        if d < WINDOW_BITS:
                            u = _position(sBits[d >> 5], d)
                            if u < MAX_GROUP_BLOCKS:
                                or_shared(mask_addr + (u << 2), (word & 15) << (4 * r))
                e = tail_word >> 4
                if e >= base:
                    d = e - base
                    if d < WINDOW_BITS:
                        if (tail_row >> 3) == half:
                            u = _position(sBits[d >> 5], d)
                            if u < MAX_GROUP_BLOCKS:
                                or_shared(
                                    mask_addr + (u << 2),
                                    (tail_word & 15) << (4 * (tail_row & 7)),
                                )
                if strays != 0:
                    for r in range(HALF_ROWS):
                        row = half * HALF_ROWS + r
                        if ((strays >> row) & 1) != 0:
                            for j in cutlass.range_constexpr(BLOCK_TOKENS):
                                col = tid * BLOCK_TOKENS + j
                                tok = cutlass.Int32(-1)
                                if col < sCount[row]:
                                    tok = mTok[row0 + row, col]
                                if tok >= 0:
                                    if tok < max_token:
                                        e = (sSlot[row] << BLOCK_BITS) | (tok >> 2)
                                        if e >= base:
                                            d = e - base
                                            if d < WINDOW_BITS:
                                                u = _position(sBits[d >> 5], d)
                                                if u < MAX_GROUP_BLOCKS:
                                                    or_shared(
                                                        mask_addr + (u << 2),
                                                        cutlass.Int32(1)
                                                        << (4 * r + (tok & 3)),
                                                    )
                cute.arch.barrier()

                # Each thread writes out the entries of its own two bitmap words.
                for w in cutlass.range_constexpr(WORDS_PER_THREAD):
                    todo = word0
                    u = first
                    if cutlass.const_expr(w == 1):
                        todo = word1
                        u = first + count0
                    while todo != 0:
                        low = todo & (0 - todo)
                        e = base + ((tid * WORDS_PER_THREAD + w) << 5) + popc(low - 1)
                        todo = todo ^ low
                        if total + u < MAX_GROUP_BLOCKS:
                            block = e & ((1 << BLOCK_BITS) - 1)
                            page = block // BLOCKS_PER_PAGE
                            cache_block = mTable[sReq[e >> BLOCK_BITS], page]
                            mask = sMask[u]
                            # An unmapped page: nobody reads the entry.
                            if cache_block < 0:
                                mask = cutlass.Int32(0)
                            if cache_block >= num_blocks:
                                mask = cutlass.Int32(0)
                            mMask[g, total + u, half] = mask
                            if cutlass.const_expr(half == 0):
                                mCacheRow[g, total + u] = (
                                    cache_block * PAGE_SIZE
                                    + (block - page * BLOCKS_PER_PAGE) * BLOCK_TOKENS
                                )
                        u = u + 1
                cute.arch.barrier()

            for w in cutlass.range_constexpr(WORDS_PER_THREAD):
                sBits[tid * WORDS_PER_THREAD + w] = cutlass.Int64(0)
            total = total + found
            base = next_base
            cute.arch.barrier()

        if tid == 0:
            # More blocks than the lists hold: the selection breaks the contract
            # (support.check_selection). Nothing is written or read out of bounds.
            if total > MAX_GROUP_BLOCKS:
                total = cutlass.Int32(MAX_GROUP_BLOCKS)
            mCount[g] = total


def _swap(x, distance):
    """The value of lane ``lane ^ distance``."""
    return cute.arch.shuffle_sync_bfly(x, offset=distance, mask=-1, mask_and_clamp=31)


def _pair64(low, high):
    return (cutlass.Int64(low) & cutlass.Int64(LOW_WORD)) | (
        cutlass.Int64(high) << cutlass.Int64(32)
    )


def _position(word_and_before, d):
    """Position of the entry at distance ``d`` in the window among those present."""
    below = cutlass.Int32(word_and_before) & (
        (cutlass.Int32(-1) << (d & 31)) ^ cutlass.Int32(-1)
    )
    return cutlass.Int32(word_and_before >> cutlass.Int64(32)) + popc(below)


# ---- OrderPerm ----------------------------------------------------------------------
# The helpers below are plain integer arithmetic without branches.


def _at_least(x, c):
    """1 if x >= c, else 0, for |x| and |c| below 2^30."""
    return ((c - 1 - x) >> 31) & 1


def _row_pair(p):
    """Pair p of the 120 row pairs, in the order (0,1), (0,2), .., (0,15), (1,2), .."""
    a = cutlass.Int32(0)
    for x in range(1, GROUP_ROWS - 1):
        a = a + _at_least(p, 15 * x - (x * (x - 1)) // 2)
    b = a + 1 + p - (15 * a - ((a * (a - 1)) >> 1))
    return a, b


def _kth_set_bit(bits, k):
    """Index of set bit number k (from 0) of an 8-bit value."""
    found = cutlass.Int32(0)
    seen = cutlass.Int32(0)
    for i in range(8):
        bit = (bits >> i) & 1
        differs = seen ^ k
        is_kth = ((differs - 1) >> 31) & 1
        found = found + i * (bit & is_kth)
        seen = seen + bit
    return found


def _unit_pairing(p):
    """Pairing p of the 105 ways to split 8 units into 4 pairs: (first, second) lists.
    The lowest free unit is paired with free unit number p % 7, then (p // 7) % 5, .."""
    free = cutlass.Int32(0xFF)
    first = []
    second = []
    for k in [p % 7, (p // 7) % 5, p // 35, cutlass.Int32(0)]:
        a = popc((free & (0 - free)) - 1)
        free = free ^ (cutlass.Int32(1) << a)
        b = _kth_set_bit(free, k)
        free = free ^ (cutlass.Int32(1) << b)
        first.append(a)
        second.append(b)
    return first, second


def _slice_cost(n):
    """Slices a warp runs, over both matrix products, for a tile of which it needs n."""
    return (
        n
        + (4 - n) * _at_least(n, DENSE_SLICES)
        + n
        + (4 - n) * _at_least(n, DENSE_SLICES)
    )


def _slice_cost_of_8_tiles(x):
    """Sum of ``_slice_cost`` over the 8 nibbles of x, one per tile with a bit per
    needed slice. The nibbles are processed in parallel; none can carry into the next."""
    n = x - ((x >> 1) & 0x55555555)
    n = (n & 0x33333333) + ((n >> 2) & 0x33333333)
    dense_s = ((n + (8 - DENSE_SLICES) * 0x11111111) >> 3) & 0x11111111
    dense_v = ((n + (8 - DENSE_SLICES) * 0x11111111) >> 3) & 0x11111111
    rest = 0x44444444 - n
    cost = (n << 1) + (rest & (dense_s * 15)) + (rest & (dense_v * 15))
    pairs = (cost & 0x0F0F0F0F) + ((cost >> 4) & 0x0F0F0F0F)
    return ((pairs * 0x01010101) >> 24) & 0xFF


class OrderPerm:
    """Order the work items, and assign each group's rows to warps.

    The first blocks of the grid rank the groups by union size; the others handle one
    group each. A warp computes two rows, and two warps share one of the SM's four
    execution partitions. The cost of a warp is the number of 16-token slices it runs.
    The assignment first pairs rows so that the pairs cost little (greedily, then with
    two rounds of pairwise exchanges), then pairs the warps so that the slowest partition
    of each tile, summed over the tiles, costs the least (all 105 pairings are tried).
    """

    @cute.jit
    def __call__(
        self,
        mCount: cute.Tensor,  # [groups]
        mMask: cute.Tensor,  # [groups, MAX_GROUP_BLOCKS], 64-bit
        mPerm: cute.Tensor,  # out [groups]: 16 nibbles, the row at each place
        mOrder: cute.Tensor,  # out [2 * groups]: group * 2 + KV head
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            keys: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, SORT_CHUNK], 16]
            tile_rows: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, MAX_TILES], 16
            ]
            unit_cost_lo: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, MAX_TILES], 16
            ]
            pair_cost: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, GROUP_ROWS * GROUP_ROWS], 16
            ]
            unit: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP_ROWS], 16]
            warp_best: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, WARPS], 16]
            stream: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, STREAM_WORDS * GROUP_ROWS], 16
            ]
            unit_cost_hi: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, MAX_TILES], 16
            ]
            pair_rows: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 128], 16]

        groups = mCount.shape[0]
        order_blocks = (groups + THREADS - 1) // THREADS
        self.kernel(mCount, mMask, mPerm, mOrder, SharedStorage).launch(
            grid=[order_blocks + groups, 1, 1],
            block=[THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=3,
        )

    @cute.kernel
    def kernel(
        self,
        mCount: cute.Tensor,
        mMask: cute.Tensor,
        mPerm: cute.Tensor,
        mOrder: cute.Tensor,
        SharedStorage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        groups = mCount.shape[0]
        st = cutlass_utils.SmemAllocator().allocate(SharedStorage)
        # Until UnionPrep has finished, nothing may read global memory.
        cute.arch.griddepcontrol_wait()
        order_blocks = (groups + THREADS - 1) // THREADS
        if b < order_blocks:
            self.order_items(
                mCount,
                mOrder,
                st.keys.get_tensor(cute.make_layout(SORT_CHUNK)),
                b,
                tid,
                groups,
            )
        else:
            self.assign_rows(
                mCount,
                mMask,
                mPerm,
                st.tile_rows.get_tensor(cute.make_layout(MAX_TILES)),
                st.unit_cost_lo.get_tensor(cute.make_layout(MAX_TILES)),
                st.unit_cost_hi.get_tensor(cute.make_layout(MAX_TILES)),
                st.stream.get_tensor(cute.make_layout(STREAM_WORDS * GROUP_ROWS)),
                st.pair_cost.get_tensor(cute.make_layout(GROUP_ROWS * GROUP_ROWS)),
                st.pair_rows.get_tensor(cute.make_layout(128)),
                st.unit.get_tensor(cute.make_layout(GROUP_ROWS)),
                st.warp_best.get_tensor(cute.make_layout(WARPS)),
                b - order_blocks,
                tid,
                lane,
                warp,
            )

    @cute.jit
    def order_items(
        self,
        mCount: cute.Tensor,
        mOrder: cute.Tensor,
        sKey: cute.Tensor,
        b: cutlass.Int32,
        tid: cutlass.Int32,
        groups: cutlass.Int32,
    ):
        """One group per thread: its rank is the number of groups with a larger key.
        Equal union sizes are ordered by group number, so all keys differ."""
        g = b * THREADS + tid
        mine = cutlass.Int64(-1)
        if g < groups:
            mine = (cutlass.Int64(mCount[g]) << cutlass.Int64(32)) | cutlass.Int64(
                INT_MAX - g
            )
        rank = cutlass.Int32(0)
        for base in range(0, groups, SORT_CHUNK):
            for k in cutlass.range_constexpr(SORT_CHUNK // THREADS):
                j = base + k * THREADS + tid
                key = cutlass.Int64(-1)
                if j < groups:
                    key = (
                        cutlass.Int64(mCount[j]) << cutlass.Int64(32)
                    ) | cutlass.Int64(INT_MAX - j)
                sKey[k * THREADS + tid] = key
            cute.arch.barrier()
            end = groups - base
            if end > SORT_CHUNK:
                end = cutlass.Int32(SORT_CHUNK)
            for i in range(end):
                if sKey[i] > mine:
                    rank = rank + 1
            cute.arch.barrier()
        if g < groups:
            mOrder[rank] = g * 2
            mOrder[groups + rank] = g * 2 + 1

    @cute.jit
    def assign_rows(
        self,
        mCount: cute.Tensor,
        mMask: cute.Tensor,
        mPerm: cute.Tensor,
        sTileRows: cute.Tensor,
        sUnitCostLo: cute.Tensor,
        sUnitCostHi: cute.Tensor,
        sStream: cute.Tensor,
        sPairCost: cute.Tensor,
        sPairRows: cute.Tensor,
        sUnit: cute.Tensor,
        sWarpBest: cute.Tensor,
        g: cutlass.Int32,
        tid: cutlass.Int32,
        lane: cutlass.Int32,
        warp: cutlass.Int32,
    ):
        count = mCount[g]
        tiles = (count + 15) >> 4
        words = (tiles + 7) >> 3

        # ---- 1. Which slices each row needs, in two arrangements ---------------------
        # A thread handles one 16-token slice (4 union blocks), a warp 32 slices (8 tiles).
        # sStream: a word per row and 8 tiles, bit 4 * tile + slice. sTileRows: a 64-bit
        # word per tile, bit 4 * row + slice.
        chunk = THREADS * 2
        slice_ = lane & 3
        for c in range((words * 32 + chunk - 1) // chunk):
            masks = []
            for k in cutlass.range_constexpr(2):
                s = c * chunk + k * THREADS + tid
                for i in cutlass.range_constexpr(4):
                    m = cutlass.Int64(0)
                    if s * 4 + i < count:
                        m = mMask[g, s * 4 + i]
                    masks.append(m)
            for k in cutlass.range_constexpr(2):
                s = c * chunk + k * THREADS + tid
                m = (
                    masks[4 * k]
                    | masks[4 * k + 1]
                    | masks[4 * k + 2]
                    | masks[4 * k + 3]
                )
                lo = cutlass.Int32(m)
                hi = cutlass.Int32(m >> cutlass.Int64(32))
                lo = (lo | (lo >> 1) | (lo >> 2) | (lo >> 3)) & 0x11111111
                hi = (hi | (hi >> 1) | (hi >> 2) | (hi >> 3)) & 0x11111111
                word = s >> 5
                mine = cutlass.Int32(0)
                for r in cutlass.range_constexpr(GROUP_ROWS):
                    src = lo
                    if cutlass.const_expr(r >= 8):
                        src = hi
                    bits = cute.arch.vote_ballot_sync(((src >> (4 * (r % 8))) & 1) != 0)
                    if lane == r:
                        mine = bits
                if lane < GROUP_ROWS:
                    if word < words:
                        sStream[word * GROUP_ROWS + lane] = mine
                tile_lo = lo << slice_
                tile_hi = hi << slice_
                tile_lo = tile_lo | _swap(tile_lo, 1)
                tile_hi = tile_hi | _swap(tile_hi, 1)
                tile_lo = tile_lo | _swap(tile_lo, 2)
                tile_hi = tile_hi | _swap(tile_hi, 2)
                t = s >> 2
                if slice_ == 0:
                    if t < tiles:
                        both = (cutlass.Int64(tile_hi) << cutlass.Int64(32)) | (
                            cutlass.Int64(tile_lo) & cutlass.Int64(LOW_WORD)
                        )
                        sTileRows[t] = both
        cute.arch.barrier()

        # ---- 2. The cost of every row pair, 4 threads per pair -----------------------
        p = tid >> 2
        part = tid & 3
        ra, rb = _row_pair(p)
        cost = cutlass.Int32(0)
        if p < ROW_PAIRS:
            for w in range(part, words, 4):
                cost = cost + _slice_cost_of_8_tiles(
                    sStream[w * GROUP_ROWS + ra] | sStream[w * GROUP_ROWS + rb]
                )
        cost = cost + _swap(cost, 1)
        cost = cost + _swap(cost, 2)
        if p < ROW_PAIRS:
            if part == 0:
                sPairCost[ra * GROUP_ROWS + rb] = cost
                sPairCost[rb * GROUP_ROWS + ra] = cost
                sPairRows[p] = ra | (rb << 4)
        cute.arch.barrier()

        # ---- 3. Pair the rows (warp 0) -----------------------------------------------
        if warp == 0:
            keys = []
            members = []
            for q in cutlass.range_constexpr(4):
                pq = lane + 32 * q
                ca, cb = _row_pair(pq)
                key = cutlass.Int32(INT_MAX)
                if pq < ROW_PAIRS:
                    key = (sPairCost[ca * GROUP_ROWS + cb] << 7) | pq
                keys.append(key)
                members.append((cutlass.Int32(1) << ca) | (cutlass.Int32(1) << cb))
            # Greedy: take the cheapest pair of free rows, 8 times.
            taken = cutlass.Int32(0)
            ua = []
            ub = []
            for _ in cutlass.range_constexpr(GROUP_ROWS // 2):
                best = cutlass.Int32(INT_MAX)
                for q in cutlass.range_constexpr(4):
                    if (taken & members[q]) == 0:
                        if keys[q] < best:
                            best = keys[q]
                for i in cutlass.range_constexpr(5):
                    other = _swap(best, 16 >> i)
                    if other < best:
                        best = other
                rows = sPairRows[best & 127]
                pa = rows & 15
                pb = rows >> 4
                taken = taken | (cutlass.Int32(1) << pa) | (cutlass.Int32(1) << pb)
                ua.append(pa)
                ub.append(pb)
            # Exchange rows between two pairs where that is cheaper, two rounds.
            for _ in cutlass.range_constexpr(2):
                for x in cutlass.range_constexpr(GROUP_ROWS // 2):
                    for y in cutlass.range_constexpr(x + 1, GROUP_ROWS // 2):
                        a = ua[x]
                        b = ub[x]
                        c = ua[y]
                        d = ub[y]
                        now = (
                            sPairCost[a * GROUP_ROWS + b]
                            + sPairCost[c * GROUP_ROWS + d]
                        )
                        ac_bd = (
                            sPairCost[a * GROUP_ROWS + c]
                            + sPairCost[b * GROUP_ROWS + d]
                        )
                        ad_bc = (
                            sPairCost[a * GROUP_ROWS + d]
                            + sPairCost[b * GROUP_ROWS + c]
                        )
                        new_bx = b
                        new_ay = c
                        new_by = d
                        if ac_bd < now:
                            if ac_bd <= ad_bc:
                                new_bx = c
                                new_ay = b
                                new_by = d
                        if ad_bc < now:
                            if ad_bc < ac_bd:
                                new_bx = d
                                new_ay = b
                                new_by = c
                        ub[x] = new_bx
                        ua[y] = new_ay
                        ub[y] = new_by
            if lane == 0:
                for m in cutlass.range_constexpr(GROUP_ROWS // 2):
                    sUnit[m] = ua[m]
                    sUnit[GROUP_ROWS // 2 + m] = ub[m]
        cute.arch.barrier()

        # ---- 4. The cost of each row pair ("unit") in each tile, one byte per unit ---
        shifts = []
        for u in cutlass.range_constexpr(GROUP_ROWS // 2):
            shifts.append(
                (
                    cutlass.Int64(4 * sUnit[u]),
                    cutlass.Int64(4 * sUnit[GROUP_ROWS // 2 + u]),
                )
            )
        for i in range((tiles + THREADS - 1) // THREADS):
            t = i * THREADS + tid
            if t < tiles:
                both = sTileRows[t]
                cost_lo = cutlass.Int32(0)
                cost_hi = cutlass.Int32(0)
                for u in cutlass.range_constexpr(GROUP_ROWS // 2):
                    sa, sb = shifts[u]
                    needed = cutlass.Int32(
                        ((both >> sa) | (both >> sb)) & cutlass.Int64(0xF)
                    )
                    unit_cost = _slice_cost(popc(needed))
                    if cutlass.const_expr(u < 4):
                        cost_lo = cost_lo | (unit_cost << (8 * u))
                    else:
                        cost_hi = cost_hi | (unit_cost << (8 * (u - 4)))
                sUnitCostLo[t] = cost_lo
                sUnitCostHi[t] = cost_hi
        cute.arch.barrier()

        # ---- 5. The best pairing of units, 4 threads per pairing ---------------------
        pairing = tid >> 2
        u1, u2 = _unit_pairing(pairing)
        sel1 = u1[0] | (u1[1] << 4) | (u1[2] << 8) | (u1[3] << 12)
        sel2 = u2[0] | (u2[1] << 4) | (u2[2] << 8) | (u2[3] << 12)
        slowest = cutlass.Int32(0)
        if pairing < UNIT_PAIRINGS:
            for t in range(part, tiles, 4):
                cost_lo = sUnitCostLo[t]
                cost_hi = sUnitCostHi[t]
                sums = permute_bytes(cost_lo, cost_hi, sel1) + permute_bytes(
                    cost_lo, cost_hi, sel2
                )
                m0 = sums & 0xFF
                m1 = (sums >> 8) & 0xFF
                m2 = (sums >> 16) & 0xFF
                m3 = (sums >> 24) & 0xFF
                if m1 > m0:
                    m0 = m1
                if m3 > m2:
                    m2 = m3
                if m2 > m0:
                    m0 = m2
                slowest = slowest + m0
        slowest = slowest + _swap(slowest, 1)
        slowest = slowest + _swap(slowest, 2)
        key = cutlass.Int32(INT_MAX)
        if pairing < UNIT_PAIRINGS:
            if part == 0:
                key = (slowest << 7) | pairing
        for i in cutlass.range_constexpr(5):
            other = _swap(key, 16 >> i)
            if other < key:
                key = other
        if lane == 0:
            sWarpBest[warp] = key
        cute.arch.barrier()
        if tid == 0:
            best = sWarpBest[0]
            for w in cutlass.range_constexpr(1, WARPS):
                if sWarpBest[w] < best:
                    best = sWarpBest[w]
            v1, v2 = _unit_pairing(best & 127)
            # Warps k and k + 4 share a partition; nibbles 2w and 2w + 1 are warp w's rows.
            perm = cutlass.Int64(0)
            for k in cutlass.range_constexpr(4):
                perm = (
                    perm
                    | (cutlass.Int64(sUnit[v1[k]]) << cutlass.Int64(8 * k))
                    | (
                        cutlass.Int64(sUnit[GROUP_ROWS // 2 + v1[k]])
                        << cutlass.Int64(8 * k + 4)
                    )
                    | (cutlass.Int64(sUnit[v2[k]]) << cutlass.Int64(8 * (k + 4)))
                    | (
                        cutlass.Int64(sUnit[GROUP_ROWS // 2 + v2[k]])
                        << cutlass.Int64(8 * (k + 4) + 4)
                    )
                )
            mPerm[g] = perm
