# SPDX-License-Identifier: Apache-2.0
from functools import cache
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_ptr
from flashinfer.cute_dsl.attention.deco_attention.runtime import not_under_capture
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    load_invariant,
    sptr,
)
from .kernel import cta_state, run_unit, store_zero_rows
from .layout import NTHR, SMEM_BYTES
from .mma import DIST, load_q
from .relx import ld_global_nc_u32_keep, num_sm_ids, prefetch_l2


@cute.jit
def _kv_limit(block_sizes, batch, tiles, index):
    length = load_invariant(
        Int32, block_sizes.toint() + Int64(batch * tiles + index) * 4
    )
    return Int32(cutlass.select_(length == 64, 128, 64 * (index & 1) + length))


# The cached index row (16-bit entries: the key tile in bits 0-14, bit 15 set for a full K64) fits behind the stages of
# three resident CTAs up to this many selected tiles
CACHE_CAP = 400
CACHE_TILES = 1 << 15  # key tiles a cache entry holds
FULL_BIT = 1 << 15  # the entry's tile has kv_sizes == 64


@cute.jit
def _attention_body(
    q,
    qsf,
    ss,
    vs,
    out,
    flags,
    k,
    v,
    index,
    counts,
    q_sizes,
    kv_sizes,
    sq,
    sk,
    hq,
    hkv,
    cap,
    cached,
    pv_mass_skip: cutlass.Constexpr,
    skip_v_mean_compensation: cutlass.Constexpr,
    lse_ptr=None,
):
    slot, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    # the units in launch order (CTA slot s takes unit s)
    unit = Int32(slot)
    nq = sq // 64
    nk = sk // 64
    qt, head, batch = unit % nq, unit // nq % hq, unit // (nq * hq)
    kv_head = head // (hq // hkv)
    st = cta_state(
        Int32(tid), qt, head, batch, DIST, pv_mass_skip, skip_v_mean_compensation
    )
    # the Q' fragments and scale words of the thread go out first, right behind the unit (load_operands takes them):
    # the 64 query rows of a head are H * 128 bytes apart, and nothing else of the CTA start waits on them
    st.pre_q = load_q(
        q.toint(), qsf, qt, st.warp, st.lane, st.g, st.q, batch, head, sq, hq, sq // 128
    )
    index_row = index.toint() + Int64(unit) * cap * 4
    # thread 0 reads the key tiles of steps 0 and 1 together with the count (not after it): they address the row of
    # the unit, which holds cap >= 1 entries, so the first two stage copies wait for one global round trip, not two
    first_tiles = (Int32(0), Int32(0))
    if tid == 0:
        first_tiles = (
            load_invariant(Int32, index_row),
            load_invariant(Int32, index_row + Int64(cutlass.min(1, cap - 1)) * 4),
        )
    n = load_invariant(Int32, counts.toint() + Int64(unit) * 4)
    nv = load_invariant(Int32, q_sizes.toint() + Int64(batch * nq + qt) * 4)
    # L2 prefetch of what the CTA start of the unit one wave of three CTAs per SM later reads first: its count, index
    # row, Q' rows and scale words (read once per unit, so from DRAM otherwise); the CTA that runs it reads them from L2
    ahead = unit + 3 * num_sm_ids()
    if ahead < Int32(cute.arch.grid_dim()[0]):
        qt2, head2, batch2 = ahead % nq, ahead // nq % hq, ahead // (nq * hq)
        if tid < 64:
            prefetch_l2(
                q.toint() + Int64((batch2 * sq + qt2 * 64 + tid) * hq + head2) * 128
            )
        elif tid < 76:
            prefetch_l2(
                qsf.toint()
                + Int64((batch2 * hq + head2) * (sq // 128) + qt2 // 2) * 1536
                + (tid - 64) * 128
            )
        else:
            # the 128-byte lines the index row of the unit occupies (none past its last byte)
            row_start = index.toint() + Int64(ahead) * cap * 4
            line = (row_start >> 7) + Int64(tid - 76)
            if tid < 127 and line <= (row_start + Int64(cap) * 4 - 1) >> 7:
                prefetch_l2(line << 7)
            if tid == 127:
                prefetch_l2(counts.toint() + Int64(ahead) * 4)
    local_index = st.smem + SMEM_BYTES
    if n > 0 and nv > 0:
        if cutlass.const_expr(cached):
            # the row, cached behind the stages as 16-bit key tiles (cap <= CACHE_CAP, SK // 64 <= CACHE_TILES)
            kv_row = kv_sizes.toint() + Int64(batch * nk) * 4

            def cache():
                # each entry: the key tile and, in bit 15, whether its K64 is full (kv_sizes == 64)
                # two entries per thread per pass: both keys, then both valid sizes, so a pass waits for two
                # dependent global round trips, not four
                for j in cutlass.range(tid, n, 2 * NTHR, unroll=1):
                    j2 = cutlass.min(j + NTHR, n - 1)
                    key = load_invariant(Int32, index_row + Int64(j) * 4)
                    key2 = load_invariant(Int32, index_row + Int64(j2) * 4)
                    length = load_invariant(Int32, kv_row + Int64(key) * 4)
                    length2 = load_invariant(Int32, kv_row + Int64(key2) * 4)
                    cute.arch.store(
                        sptr(cutlass.Uint16, local_index + j * 2),
                        cutlass.Uint16(key | (Int32(length == 64) << 15)),
                    )
                    # j2 = n - 1 past the row's end: the same value, stored twice
                    cute.arch.store(
                        sptr(cutlass.Uint16, local_index + j2 * 2),
                        cutlass.Uint16(key2 | (Int32(length2 == 64) << 15)),
                    )

            entry_of = lambda j: Int32(
                cute.arch.load(
                    sptr(cutlass.Uint16, local_index + j * 2), cutlass.Uint16
                )
            )  # noqa: E731
            tile_of = lambda j: entry_of(j) & (FULL_BIT - 1)  # noqa: E731
        else:

            def cache():
                # the row is read from global memory (L1) by the phases: no shared-memory copy
                pass

            tile_of = lambda j: load_invariant(Int32, index_row + Int64(j) * 4)  # noqa: E731
            entry_of = None
        # run_phases caches the row and has a CTA barrier before any warp consumes it.
        # rng[5]: the valid keys (kv_sizes) of a tile, loaded where the loop places it (not sunk to its use)
        # rng[6]: the cache entry of step j (tile and full flag; None when the row is not cached)
        rng = (
            lambda: Int32(0),
            lambda: n,
            lambda: Int32(0),
            lambda tile: _kv_limit(kv_sizes, batch, nk, tile),
            tile_of,
            lambda tile: ld_global_nc_u32_keep(
                kv_sizes.toint() + Int64(batch * nk + tile) * 4
            ),
            entry_of,
        )
        ops = (q, qsf, ss, flags, (k, v))
        row = lambda j: load_invariant(Int32, index_row + Int64(j) * 4)  # noqa: E731
        run_unit(
            st,
            ops,
            rng,
            True,
            vs,
            out,
            out,
            Int32(0),
            sq,
            hq,
            qt * 64 + nv,
            None,
            None,
            (hkv, kv_head, nk // 2),
            (row, cache, first_tiles),
            lse_ptr,
        )
    else:
        store_zero_rows(st.lane, st.warp, qt, out.toint(), batch, head, sq, hq)


@cute.kernel
def gqa_attention_kernel(
    q: cute.Pointer,
    qsf: cute.Pointer,
    ss: cute.Pointer,
    vs: cute.Pointer,
    out: cute.Pointer,
    flags: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    index: cute.Pointer,
    counts: cute.Pointer,
    q_sizes: cute.Pointer,
    kv_sizes: cute.Pointer,
    sq: Int32,
    sk: Int32,
    hq: Int32,
    hkv: Int32,
    cap: Int32,
    pv_mass_skip: cutlass.Constexpr,
    skip_v_mean_compensation: cutlass.Constexpr,
    lse_ptr=None,
):
    _attention_body(
        q,
        qsf,
        ss,
        vs,
        out,
        flags,
        k,
        v,
        index,
        counts,
        q_sizes,
        kv_sizes,
        sq,
        sk,
        hq,
        hkv,
        cap,
        False,
        pv_mass_skip,
        skip_v_mean_compensation,
        lse_ptr,
    )


@cute.kernel
def gqa_attention_kernel_cached(
    q: cute.Pointer,
    qsf: cute.Pointer,
    ss: cute.Pointer,
    vs: cute.Pointer,
    out: cute.Pointer,
    flags: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    index: cute.Pointer,
    counts: cute.Pointer,
    q_sizes: cute.Pointer,
    kv_sizes: cute.Pointer,
    sq: Int32,
    sk: Int32,
    hq: Int32,
    hkv: Int32,
    cap: Int32,
    pv_mass_skip: cutlass.Constexpr,
    skip_v_mean_compensation: cutlass.Constexpr,
    lse_ptr=None,
):
    _attention_body(
        q,
        qsf,
        ss,
        vs,
        out,
        flags,
        k,
        v,
        index,
        counts,
        q_sizes,
        kv_sizes,
        sq,
        sk,
        hq,
        hkv,
        cap,
        True,
        pv_mass_skip,
        skip_v_mean_compensation,
        lse_ptr,
    )


@cute.jit
def _attend(
    q: cute.Pointer,
    qsf: cute.Pointer,
    ss: cute.Pointer,
    vs: cute.Pointer,
    out: cute.Pointer,
    flags: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    index: cute.Pointer,
    counts: cute.Pointer,
    q_sizes: cute.Pointer,
    kv_sizes: cute.Pointer,
    sq: Int32,
    sk: Int32,
    hq: Int32,
    hkv: Int32,
    cap: Int32,
    units: Int32,
    stream: cuda.CUstream,
    pv_mass_skip: cutlass.Constexpr,
    skip_v_mean_compensation: cutlass.Constexpr,
    lse_ptr=None,
):
    gqa_attention_kernel(
        q,
        qsf,
        ss,
        vs,
        out,
        flags,
        k,
        v,
        index,
        counts,
        q_sizes,
        kv_sizes,
        sq,
        sk,
        hq,
        hkv,
        cap,
        pv_mass_skip,
        skip_v_mean_compensation,
        lse_ptr,
    ).launch(
        grid=(units, 1, 1),
        block=(NTHR, 1, 1),
        smem=SMEM_BYTES,
        stream=stream,
        min_blocks_per_mp=3,
        preferred_smem_carveout=100,
    )


@cute.jit
def _attend_cached(
    q: cute.Pointer,
    qsf: cute.Pointer,
    ss: cute.Pointer,
    vs: cute.Pointer,
    out: cute.Pointer,
    flags: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    index: cute.Pointer,
    counts: cute.Pointer,
    q_sizes: cute.Pointer,
    kv_sizes: cute.Pointer,
    sq: Int32,
    sk: Int32,
    hq: Int32,
    hkv: Int32,
    cap: Int32,
    units: Int32,
    stream: cuda.CUstream,
    pv_mass_skip: cutlass.Constexpr,
    skip_v_mean_compensation: cutlass.Constexpr,
    lse_ptr=None,
):
    gqa_attention_kernel_cached(
        q,
        qsf,
        ss,
        vs,
        out,
        flags,
        k,
        v,
        index,
        counts,
        q_sizes,
        kv_sizes,
        sq,
        sk,
        hq,
        hkv,
        cap,
        pv_mass_skip,
        skip_v_mean_compensation,
        lse_ptr,
    ).launch(
        grid=(units, 1, 1),
        block=(NTHR, 1, 1),
        smem=SMEM_BYTES + (cap * 2 + 15) // 16 * 16,
        stream=stream,
        min_blocks_per_mp=3,
        preferred_smem_carveout=100,
    )


_pointer_types = (
    cutlass.Uint8,
    cutlass.Uint8,
    cutlass.Float32,
    cutlass.Float32,
    cutlass.BFloat16,
    cutlass.Int32,
    cutlass.Uint8,
    cutlass.Uint8,
    *([cutlass.Int32] * 4),
)


@cache
def _compile_attention(
    device,
    cached=False,
    pv_mass_skip=False,
    skip_v_mean_compensation=False,
    return_lse=False,
):
    not_under_capture(torch.device("cuda", device), "GQA attention kernel")
    pointers = [
        make_ptr(kind, 0, cute.AddressSpace.gmem, assumed_align=4 if i >= 8 else 16)
        for i, kind in enumerate(_pointer_types)
    ]
    return cute.compile(
        _attend_cached if cached else _attend,
        *pointers,
        *[Int32(1)] * 6,
        cute.runtime.make_fake_stream(),
        pv_mass_skip,
        skip_v_mean_compensation,
        make_ptr(cutlass.Float32, 0, cute.AddressSpace.gmem, assumed_align=4)
        if return_lse
        else None,
    )
