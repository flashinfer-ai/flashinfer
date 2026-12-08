# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The gather load stage of the Swaps-AB body for paged pools of 1-, 2- and 4-key pages: the gather warps copy K / V rows
through the page table, 16 bytes per ``cp.async``, next to the TMA boxes of the load warps.

A tile of such pages is hundreds of one- to four-row boxes and the TMA path, not the softmax, paces the unit. The asynchronous
copies of ordinary threads go another way into shared memory, so the two run side by side: the boxes keep the first
``k_box_keys`` keys of every K slot and the gather warps copy the rest of K and all of V. The slots, their order and their bytes
are those of ``producer.load_loop``.

A ring slot is ``128 keys x halves x 8`` granules of 16 bytes, the unit the SW128 swizzle permutes inside a 128-byte line: a
granule of the pool lands whole at ``half (128 x 64) + 64 key + 8 (granule ^ key % 8)`` elements of its slot
(the 128-byte lines ``blocks.mma.zero_v_rows`` zeroes whole), the position the page's TMA box gives it. Gather thread ``l`` owns granule column
``l % (8 halves)`` of the keys ``l // (8 halves) + i key_stride``; the stride is a multiple of 8 and of the page size, so its
copies of one slot share the swizzle term and the offset inside the page and differ by constants.

The page indices of a tile are read once, by the gather threads together, and staged in shared memory as the pages' offsets in
the K and in the V pool (``s_off``: four tiles per pool, by the tile's index in the unit mod 4) a step ahead of the slots that
use them: no copy waits on the global load of its index and the address of a copy is one add. A page past the request's count
reads the clamped last page, as under the TMA (masked / zeroed alike); an index outside the pool is clamped into it.

A gathered slot (a V slot; the gather warps' share of a K slot, which has a barrier pair of its own beside the boxes') is full
once every gather thread has arrived behind its copies; a thread arrives through ``cp.async.mbarrier.arrive.noinc`` and does
not wait for them.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cute.nvgpu import cpasync

from ..blocks.operands import HALF, IN_DTYPE
from .operands import BAR_GATHER, GRAN, IDX_TILES


def gather_atom() -> cute.CopyAtom:
    """One 16-byte asynchronous copy from the pool to shared memory."""
    return cute.make_copy_atom(
        cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
        IN_DTYPE,
        num_bits_per_copy=128,
    )


@cute.jit
def stage_page_offsets(
    st,
    s_off: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mKvIndices: cute.Tensor,
    kv_ptr0: Int32,
    n_pages: Int32,
    t: Int32,
    n: Int32,
    ltid: Int32,
):
    """Gather thread ``ltid``'s page of absolute tile ``t`` (the unit's tile ``n``): its element offset in the K pool and in the V
    pool into ``s_off``."""
    if ltid < st.pages_per_tile:
        pslot = t * st.pages_per_tile + ltid
        if pslot > n_pages - 1:
            pslot = n_pages - 1
        page_id = mKvIndices[kv_ptr0 + pslot]
        last_page = mV.shape[3] - 1
        if page_id > last_page:
            page_id = last_page
        if page_id < 0:
            page_id = Int32(0)
        e = (n % IDX_TILES) * st.T + ltid
        s_off[e] = page_id.to(Int64) * mK.stride[3]
        s_off[IDX_TILES * st.T + e] = page_id.to(Int64) * mV.stride[3]


@cute.jit
def gather_slot(
    st,
    atom: cute.CopyAtom,
    mKV: cute.Tensor,
    pool: cutlass.Constexpr,
    sKV_flat: cute.Tensor,
    s_off: cute.Tensor,
    prod,
    n: Int32,
    sl: cutlass.Constexpr,
    kv_head: Int32,
    ltid: Int32,
):
    """One ring slot (the unit's tile ``n`` of pool ``pool``, 0 = K and 1 = V, dims slice ``sl``) as gather thread ``ltid``:
    acquire it, issue the thread's copies of the keys from ``k_box_keys`` (K) or of every key (V), arrive behind them."""
    CH = GRAN * st.halves  # granules per key
    KS = st.key_stride
    key_lo = st.k_box_keys if pool == 0 else 0
    slot0 = 0 if pool == 0 else st.v_slot0
    h = prod.acquire_and_advance()
    c = ltid % CH
    key0 = ltid // CH
    src0 = kv_head.to(Int64) * mKV.stride[2] + (sl * st.slot_dims + c * GRAN)
    if cutlass.const_expr(st.page > 1):
        src0 = src0 + (key0 % st.page).to(Int64) * mKV.stride[1]
    dst0 = (
        (h.index + slot0) * st.kv_slot_elems
        + (c // GRAN) * (st.T * HALF)
        + key0 * HALF
        + (((c % GRAN) ^ (key0 % 8)) * GRAN)
    )
    idx0 = (pool * IDX_TILES + n % IDX_TILES) * st.T + key0 // st.page
    for i in cutlass.range_constexpr(key_lo // KS, st.T // KS):
        src = s_off[idx0 + i * (KS // st.page)] + src0
        cute.copy(
            atom,
            cute.make_tensor(
                mKV.iterator + cute.assume(src, divby=GRAN),
                cute.make_layout((GRAN,)),
            ),
            cute.make_tensor(
                sKV_flat.iterator + cute.assume(dst0 + i * KS * HALF, divby=GRAN),
                cute.make_layout((GRAN,)),
            ),
        )
    cute.arch.cp_async_mbarrier_arrive_noinc(h.barrier)
    return prod


@cute.jit
def gather_tile(
    st,
    atom: cute.CopyAtom,
    mKV: cute.Tensor,
    pool: cutlass.Constexpr,
    sKV_flat: cute.Tensor,
    s_off: cute.Tensor,
    prod,
    n: Int32,
    kv_head: Int32,
    ltid: Int32,
):
    """One K or V tile: its ``slots_per_tile`` slots (the dims slices of the same 128 keys)."""
    for sl in cutlass.range_constexpr(st.slots_per_tile):
        prod = gather_slot(
            st, atom, mKV, pool, sKV_flat, s_off, prod, n, sl, kv_head, ltid
        )
    return prod


@cute.jit
def gather_loop(
    st,
    atom: cute.CopyAtom,
    mK: cute.Tensor,
    mV: cute.Tensor,
    sKV_flat: cute.Tensor,
    s_off: cute.Tensor,
    kg_prod,
    v_prod,
    mKvIndices: cute.Tensor,
    kv_ptr0: Int32,
    n_pages: Int32,
    kv_head: Int32,
    tile_lo: Int32,
    tile_hi: Int32,
    ltid: Int32,
):
    """One unit's copies as gather thread ``ltid``: its share of the K slots (``kg_prod``) and the V slots (``v_prod``) in the
    order the MMA warp consumes them, K two tiles ahead of V (``K_0, K_1, V_0, K_2, V_1, ...``). The offsets of the unit's first
    three tiles are staged up front, behind a barrier of the gather threads (a thread ahead of the others would overwrite
    the offsets the previous unit's last slots still read); step ``n`` stages tile ``n + 3`` over the entry of tile ``n - 1``,
    whose V slot was issued a step ago, behind the barrier that closed that step."""
    N = tile_hi - tile_lo
    # every gather thread has issued the previous unit's last slots: their staged offsets may be overwritten
    cute.arch.barrier(barrier_id=BAR_GATHER, number_of_threads=st.gather_threads)
    for n0 in cutlass.range_constexpr(3):
        stage_page_offsets(
            st,
            s_off,
            mK,
            mV,
            mKvIndices,
            kv_ptr0,
            n_pages,
            tile_lo + n0,
            Int32(n0),
            ltid,
        )
    cute.arch.barrier(barrier_id=BAR_GATHER, number_of_threads=st.gather_threads)
    kg_prod = gather_tile(
        st, atom, mK, 0, sKV_flat, s_off, kg_prod, Int32(0), kv_head, ltid
    )
    if N > 1:
        kg_prod = gather_tile(
            st, atom, mK, 0, sKV_flat, s_off, kg_prod, Int32(1), kv_head, ltid
        )
    for n in range(N):
        if n + 2 < N:
            kg_prod = gather_tile(
                st, atom, mK, 0, sKV_flat, s_off, kg_prod, n + 2, kv_head, ltid
            )
        v_prod = gather_tile(st, atom, mV, 1, sKV_flat, s_off, v_prod, n, kv_head, ltid)
        if n + 3 < N:
            stage_page_offsets(
                st,
                s_off,
                mK,
                mV,
                mKvIndices,
                kv_ptr0,
                n_pages,
                tile_lo + n + 3,
                n + 3,
                ltid,
            )
            cute.arch.barrier(
                barrier_id=BAR_GATHER, number_of_threads=st.gather_threads
            )
    return kg_prod, v_prod
