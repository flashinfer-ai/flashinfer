# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Routing plan of the multi-head latent MoE, CuTe DSL (SIMT, any SM90+ GPU): deterministic integer work, no host sync.

Inputs: ``idx`` [T*H, K] int32 (expert within its head), per-(head, expert) ``counts`` and per-slot ``ranks`` (the slot's index
inside its group, from the router's atomics or :func:`plan_fast`'s rank kernel). Group of slot s: ``g = (s // K % H) * E + idx[s]``.

- scan (one CTA): ``nb[g] = ceil(counts[g] / bm)``; ``offs[g] = bm * sum_{g' < g} nb[g']`` (first sorted row of the group),
  ``ends[g] = sum_{g' <= g} nb[g']`` and ``nvb = sum nb``.
- fill: ``pos[s] = offs[g] + ranks[s]``, ``src[pos[s]] = s // K``; ``blk_e[b]`` = first g with ``ends[g] > b`` (``groups`` for
  unused blocks), ``src = -1`` on every row of a block that is not one of its group's slots.
- pair units (SM100 2-CTA kernels): see :func:`pair_units`.

``m_max = ceil((n + min(groups, n) * (bm - 1)) / bm) * bm`` with ``n = T*H*K`` is a host-known bound on the sorted rows. All
indices are int32 (m_max <= 2^31 - 1024, see :func:`max_sorted_rows`); nothing here scales by D, so slot rows x D beyond 2^31
elements need no 64-bit math.
"""

import functools

import cutlass
import cutlass.cute as cute
import torch

SCAN_THREADS = 1024
FILL_THREADS = 256
FILL_ITEMS = 4  # slots and sorted rows per thread: a fill CTA covers 1024 of each
_FILL_SPAN = FILL_THREADS * FILL_ITEMS
UNIT_THREADS = 1024
UNIT_ITEMS = 4  # blocks per thread per chunk of the pair-units scan


def _arch(device_index: int) -> str:
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a"


def _vec(dtype=cutlass.Int32):
    return cute.runtime.make_fake_tensor(
        dtype, (cute.sym_int(),), (1,), assumed_align=4
    )


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


@cute.jit
def _warp_scan_add(v: cutlass.Int32, lane: cutlass.Int32) -> cutlass.Int32:
    for i in cutlass.range_constexpr(5):
        u = cute.arch.shuffle_sync_up(v, 1 << i)
        if lane >= (1 << i):
            v = v + u
    return v


@cute.jit
def _warp_scan_max(v: cutlass.Int32, lane: cutlass.Int32) -> cutlass.Int32:
    for i in cutlass.range_constexpr(5):
        u = cute.arch.shuffle_sync_up(v, 1 << i)
        if lane >= (1 << i):
            v = cutlass.max(v, u)
    return v


@cute.jit
def _block_scan_add(
    v: cutlass.Int32, sWarp: cute.Tensor, tidx: cutlass.Int32, warps: cutlass.Constexpr
):
    """Inclusive sum over the CTA's threads (thread order) and the CTA total. ``sWarp``: ``warps + 1`` int32 of shared memory;
    the caller syncs before reusing it."""
    lane, warp = tidx % 32, tidx // 32
    v = _warp_scan_add(v, lane)
    if lane == 31:
        sWarp[warp] = v
    cute.arch.sync_threads()
    if warp == 0:
        w = cutlass.Int32(0)
        if lane < warps:
            w = sWarp[lane]
        w = _warp_scan_add(w, lane)
        if lane < warps:
            sWarp[lane] = w  # inclusive warp totals
    cute.arch.sync_threads()
    if warp > 0:
        v = v + sWarp[warp - 1]
    return v, sWarp[warps - 1]


@cute.jit
def _block_scan_max(
    v: cutlass.Int32, sWarp: cute.Tensor, tidx: cutlass.Int32, warps: cutlass.Constexpr
):
    lane, warp = tidx % 32, tidx // 32
    v = _warp_scan_max(v, lane)
    if lane == 31:
        sWarp[warp] = v
    cute.arch.sync_threads()
    if warp == 0:
        w = cutlass.Int32(-1)
        if lane < warps:
            w = sWarp[lane]
        w = _warp_scan_max(w, lane)
        if lane < warps:
            sWarp[lane] = w
    cute.arch.sync_threads()
    if warp > 0:
        v = cutlass.max(v, sWarp[warp - 1])
    return v


class _Scan:
    """One CTA: thread t owns groups [t * per, (t + 1) * per); block offsets by a CTA-wide scan of the per-thread block counts."""

    def __init__(self, bm: int):
        self.bm = bm

    @cute.jit
    def __call__(
        self,
        mCnt: cute.Tensor,
        mOffs: cute.Tensor,
        mEnds: cute.Tensor,
        mNvb: cute.Tensor,
        stream,
    ):
        self.kernel(mCnt, mOffs, mEnds, mNvb).launch(
            grid=(1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        mCnt: cute.Tensor,
        mOffs: cute.Tensor,
        mEnds: cute.Tensor,
        mNvb: cute.Tensor,
    ):
        BM = self.bm
        tidx, _, _ = cute.arch.thread_idx()
        groups = mCnt.shape[0]
        per = (groups + SCAN_THREADS - 1) // SCAN_THREADS
        g0 = tidx * per
        g1 = cutlass.min(g0 + per, groups)
        s = cutlass.Int32(0)
        for g in cutlass.range(g0, g1, unroll=1):
            s += (mCnt[g] + BM - 1) // BM
        sWarp = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout(SCAN_THREADS // 32 + 1), 16
        )
        incl, total = _block_scan_add(s, sWarp, tidx, SCAN_THREADS // 32)
        run = incl - s
        for g in cutlass.range(g0, g1, unroll=1):
            mOffs[g] = run * BM
            run += (mCnt[g] + BM - 1) // BM
            mEnds[g] = run
        if tidx == 0:
            mNvb[0] = total


class _Fill:
    """CTA c: slots [1024 c, 1024 c + 1024) (pos, src of slot rows) and sorted rows [1024 c, 1024 c + 1024) (blk_e of their
    1024 / bm blocks, src = -1 on padding rows). The two kinds of src writes cover disjoint rows."""

    def __init__(self, experts: int, top_k: int, bm: int):
        if bm < 1 or _FILL_SPAN % bm:
            raise ValueError(f"bm={bm} must divide {_FILL_SPAN}")
        self.experts, self.top_k, self.bm = experts, top_k, bm
        self.blocks = _FILL_SPAN // bm  # blocks per CTA

    @cute.jit
    def __call__(
        self,
        mIdx: cute.Tensor,  # (n,) int32
        mRank: cute.Tensor,  # (n,) int32
        mCnt: cute.Tensor,  # (groups,) int32
        mOffs: cute.Tensor,  # (groups,) int32
        mEnds: cute.Tensor,  # (groups,) int32
        mPos: cute.Tensor,  # (n,) int32
        mSrc: cute.Tensor,  # (m_max,) int32
        mBlk: cute.Tensor,  # (m_max / bm,) int32
        heads: cutlass.Int32,
        stream,
    ):
        m_max = mSrc.shape[0]
        self.kernel(mIdx, mRank, mCnt, mOffs, mEnds, mPos, mSrc, mBlk, heads).launch(
            grid=((m_max + _FILL_SPAN - 1) // _FILL_SPAN, 1, 1),
            block=(FILL_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mCnt: cute.Tensor,
        mOffs: cute.Tensor,
        mEnds: cute.Tensor,
        mPos: cute.Tensor,
        mSrc: cute.Tensor,
        mBlk: cute.Tensor,
        heads: cutlass.Int32,
    ):
        E, K, BM, NB = self.experts, self.top_k, self.bm, self.blocks
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n = mIdx.shape[0]
        groups = mCnt.shape[0]
        n_blocks = mBlk.shape[0]
        base = bidx * _FILL_SPAN
        # slot rows (coalesced: item j of thread t is slot base + 256 j + t)
        for j in cutlass.range_constexpr(FILL_ITEMS):
            s = base + j * FILL_THREADS + tidx
            if s < n:
                row = s // K
                g = (row % heads) * E + mIdx[s]
                p = mOffs[g] + mRank[s]
                mPos[s] = p
                mSrc[p] = row
        # blocks of this CTA's sorted rows: one thread per block, binary search for the first group with ends > b
        sLo = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout((NB, 3)), 16
        )
        if tidx < NB:
            b = bidx * NB + tidx
            if b < n_blocks:
                lo = cutlass.Int32(0)
                hi = groups
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if mEnds[mid] <= b:
                        lo = mid + 1
                    else:
                        hi = mid
                mBlk[b] = lo
                seg = cutlass.Int32(0)
                cnt = cutlass.Int32(0)
                if lo < groups:
                    seg = mOffs[lo]
                    cnt = mCnt[lo]
                sLo[tidx, 0] = seg
                sLo[tidx, 1] = cnt
        cute.arch.sync_threads()
        m_max = mSrc.shape[0]
        for j in cutlass.range_constexpr(FILL_ITEMS):
            r = base + j * FILL_THREADS + tidx
            if r < m_max:
                lb = (j * FILL_THREADS + tidx) // BM
                if r - sLo[lb, 0] >= sLo[lb, 1]:  # unused blocks: seg = cnt = 0
                    mSrc[r] = -1


class _Rank:
    """ranks[s] = atomic_add(counts[g(s)], 1): the slot's index inside its group (atomic order)."""

    def __init__(self, experts: int, top_k: int):
        self.experts, self.top_k = experts, top_k

    @cute.jit
    def __call__(
        self,
        mIdx: cute.Tensor,
        mCnt: cute.Tensor,
        mRank: cute.Tensor,
        heads: cutlass.Int32,
        stream,
    ):
        n = mIdx.shape[0]
        self.kernel(mIdx, mCnt, mRank, heads).launch(
            grid=((n + _FILL_SPAN - 1) // _FILL_SPAN, 1, 1),
            block=(FILL_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mIdx: cute.Tensor,
        mCnt: cute.Tensor,
        mRank: cute.Tensor,
        heads: cutlass.Int32,
    ):
        E, K = self.experts, self.top_k
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n = mIdx.shape[0]
        for j in cutlass.range_constexpr(FILL_ITEMS):
            s = bidx * _FILL_SPAN + j * FILL_THREADS + tidx
            if s < n:
                g = (s // K % heads) * E + mIdx[s]
                mRank[s] = cute.arch.atomic_add(
                    mCnt.iterator + g, cutlass.Int32(1), sem="relaxed", scope="gpu"
                )


class _PairUnits:
    """One CTA scans ``blk_e[0 : nvb]`` in chunks of 4096 blocks (4 consecutive blocks per thread): run start of every block by
    a max-scan of the run starts (carried across chunks), leaders = blocks at an even rank within their expert's run, written
    in block order by a sum-scan of the leader flags."""

    @cute.jit
    def __call__(
        self,
        mBlk: cute.Tensor,
        mNvb: cute.Tensor,
        mUnits: cute.Tensor,
        mN: cute.Tensor,
        stream,
    ):
        self.kernel(mBlk, mNvb, mUnits, mN).launch(
            grid=(1, 1, 1), block=(UNIT_THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, mBlk: cute.Tensor, mNvb: cute.Tensor, mUnits: cute.Tensor, mN: cute.Tensor
    ):
        IT, W = UNIT_ITEMS, UNIT_THREADS // 32
        CH = UNIT_THREADS * IT
        tidx, _, _ = cute.arch.thread_idx()
        nvb = cutlass.min(mNvb[0], mBlk.shape[0])
        sWarp = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout(W + 1), 16
        )
        e = cute.make_rmem_tensor(cute.make_layout(IT + 1), cutlass.Int32)
        n = cutlass.Int32(0)
        run_start = cutlass.Int32(
            0
        )  # first block of the run that continues into the chunk
        for c0 in cutlass.range(0, nvb, CH, unroll=1):
            b0 = c0 + tidx * IT
            # e[0] = blk_e[b0 - 1] (-1 before block 0), e[1 + i] = blk_e[b0 + i]
            e[0] = -1
            if b0 > 0 and b0 - 1 < nvb:
                e[0] = mBlk[b0 - 1]
            last = cutlass.Int32(-1)  # last run start among this thread's blocks
            for i in cutlass.range_constexpr(IT):
                e[1 + i] = -2
                if b0 + i < nvb:
                    e[1 + i] = mBlk[b0 + i]
                if b0 + i < nvb and e[1 + i] != e[i]:
                    last = b0 + i
            incl = _block_scan_max(last, sWarp, tidx, W)
            seg = cute.arch.shuffle_sync_up(
                incl, 1
            )  # exclusive: run start before this thread's blocks
            if tidx % 32 == 0:
                seg = cutlass.Int32(-1)
                if tidx > 0:
                    seg = sWarp[tidx // 32 - 1]
            if seg < 0:
                seg = run_start
            cnt = cutlass.Int32(0)
            lead = cutlass.Int32(0)  # leader bits of this thread's blocks
            for i in cutlass.range_constexpr(IT):
                if b0 + i < nvb:
                    if e[1 + i] != e[i]:
                        seg = b0 + i
                    if (b0 + i - seg) % 2 == 0:
                        lead = lead | (1 << i)
                        cnt += 1
            chunk_start = sWarp[
                W - 1
            ]  # max run start of the chunk (all threads read it before the next scan's writes)
            cute.arch.sync_threads()
            incl_n, total = _block_scan_add(cnt, sWarp, tidx, W)
            w = n + incl_n - cnt
            for i in cutlass.range_constexpr(IT):
                if (lead & (1 << i)) != 0:
                    mUnits[w] = b0 + i
                    w += 1
            n += total
            if chunk_start >= 0:
                run_start = chunk_start
            cute.arch.sync_threads()
        if tidx == 0:
            mN[0] = n


@functools.cache
def _scan(bm: int, device_index: int):
    return cute.compile(
        _Scan(bm),
        _vec(),
        _vec(),
        _vec(),
        _vec(),
        _stream(),
        options=_arch(device_index),
    )


@functools.cache
def _fill(experts: int, top_k: int, bm: int, device_index: int):
    v = [_vec() for _ in range(8)]
    return cute.compile(
        _Fill(experts, top_k, bm),
        *v,
        cutlass.Int32(1),
        _stream(),
        options=_arch(device_index),
    )


@functools.cache
def _rank(experts: int, top_k: int, device_index: int):
    return cute.compile(
        _Rank(experts, top_k),
        _vec(),
        _vec(),
        _vec(),
        cutlass.Int32(1),
        _stream(),
        options=_arch(device_index),
    )


@functools.cache
def _pair(device_index: int):
    return cute.compile(
        _PairUnits(),
        _vec(),
        _vec(),
        _vec(),
        _vec(),
        _stream(),
        options=_arch(device_index),
    )


def _dev(t: torch.Tensor) -> int:
    return t.device.index if t.device.index is not None else torch.cuda.current_device()


_MAX_ROWS = (
    2**31 - _FILL_SPAN
)  # the fill grid's last CTA indexes up to m_max + _FILL_SPAN - 1 rows in int32


def max_sorted_rows(n: int, groups: int, bm: int) -> int:
    """``m_max`` of ``n`` slots in ``groups`` groups; raises ``ValueError`` when the plan's int32 slot and row indices cannot
    hold it (element offsets ``row * D`` are 64-bit in the kernels, so only the row count is bounded)."""
    m_max = (
        (n + min(groups, n) * (bm - 1) + bm - 1) // bm * bm
    )  # every used group pads by < bm rows
    if m_max > _MAX_ROWS:
        raise ValueError(
            f"{n} slots (T * H * top_k) need {m_max} sorted rows; the plan's int32 indices hold at most {_MAX_ROWS}"
        )
    return m_max


def plan_buffers(n: int, groups: int, device):
    """Zeroed per-group ``counts`` and per-slot ``ranks`` for the router's (or :func:`plan_fast`'s) rank atomics."""
    if groups > 65536:
        raise ValueError("the plan supports up to 65536 (head, expert) groups")
    return torch.zeros(groups, dtype=torch.int32, device=device), torch.empty(
        n, dtype=torch.int32, device=device
    )


_SEG = 32  # workspace segments start at 128-byte boundaries


def _seg(n: int) -> int:
    return -(-n // _SEG) * _SEG


def _memset0(t: torch.Tensor) -> None:
    """Zero an int32 tensor with one ``cuMemsetD32Async`` on the current stream (cheaper on the host than ``zero_``)."""
    import cuda.bindings.driver as drv

    (err,) = drv.cuMemsetD32Async(
        t.data_ptr(), 0, t.numel(), torch._C._cuda_getCurrentRawStream(_dev(t))
    )
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD32Async failed: {err}")


class Workspace:
    """All per-call int32 / fp32 buffers of :func:`route_plan`-style launches in ONE allocation (one ``torch.empty`` and one
    memset of ``counts`` [+ optional ``work_cnt``] instead of a dozen allocator calls). Segments, in order: counts [G]
    (zeroed), optional work_cnt [1] (zeroed in the same pre-router memset), ranks [n], idx [n], probs [n] (fp32 bits),
    offs [G], ends [G], nvb [1], blk_e [m_max / bm], pos [n], src [m_max], then (``units``) the SM100 pair units
    [m_max / bm] and their count [1]. Every segment starts 128-byte aligned."""

    __slots__ = (
        "counts",
        "work_cnt",
        "ranks",
        "idx",
        "probs",
        "offs",
        "ends",
        "nvb",
        "blk_e",
        "pos",
        "src",
        "units",
        "m_max",
    )

    def __init__(
        self,
        n: int,
        groups: int,
        bm: int,
        m_max: int,
        device,
        units=False,
        work_cnt=False,
    ):
        mb = m_max // bm
        sizes = [groups]
        if work_cnt:
            sizes.append(1)
        sizes += [n, n, n, groups, groups, 1, mb, n, m_max]
        if units:
            sizes += [mb, 1]
        parts: list[int] = []
        for k in sizes:
            parts += (k, _seg(k) - k)
        buf = torch.empty(sum(parts), dtype=torch.int32, device=device)
        segs = buf.split(parts)[::2]
        zero_len = (_seg(groups) + 1) if work_cnt else groups
        if zero_len:
            _memset0(buf[:zero_len])
        self.counts = segs[0]
        off = 1
        if work_cnt:
            self.work_cnt = segs[1]
            off = 2
        else:
            self.work_cnt = None
        (
            self.ranks,
            self.idx,
            probs,
            self.offs,
            self.ends,
            self.nvb,
            self.blk_e,
            self.pos,
            self.src,
        ) = segs[off : off + 9]
        self.probs = probs.view(torch.float32)
        self.units = (segs[off + 9], segs[off + 10]) if units else None
        self.m_max = m_max


def plan_into(ws: Workspace, top_k: int, heads: int, experts: int, bm: int):
    """Plan launches (scan, fill, and the SM100 pair units when ``ws.units``) on a :class:`Workspace` whose counts / ranks /
    idx the router (or the rank kernel) filled."""
    d = _dev(ws.counts)
    _scan(bm, d)(ws.counts, ws.offs, ws.ends, ws.nvb)
    if ws.m_max:
        _fill(experts, top_k, bm, d)(
            ws.idx,
            ws.ranks,
            ws.counts,
            ws.offs,
            ws.ends,
            ws.pos,
            ws.src,
            ws.blk_e,
            heads,
        )
    if ws.units is not None:
        _pair(d)(ws.blk_e, ws.nvb, *ws.units)


def plan_finish(
    idx: torch.Tensor,
    counts: torch.Tensor,
    ranks: torch.Tensor,
    heads: int,
    experts: int,
    bm: int,
):
    """Plan from per-group counts and per-slot ranks: one scan launch, then one fill launch that writes pos, src (slot rows and
    -1 padding rows) and blk_e. Returns ``(pos [n], blk_e [m_max / bm], m_max, nvb [1], src [m_max])``, all int32."""
    rows, top_k = idx.shape
    groups = heads * experts
    n = rows * top_k
    if groups > 65536:
        raise ValueError("the plan supports up to 65536 (head, expert) groups")
    if not (idx.is_contiguous() and ranks.is_contiguous() and counts.is_contiguous()):
        raise ValueError("idx, counts and ranks must be contiguous")
    m_max = max_sorted_rows(n, groups, bm)
    dev = idx.device
    offs = torch.empty(groups, dtype=torch.int32, device=dev)
    ends = torch.empty(groups, dtype=torch.int32, device=dev)
    nvb = torch.empty(1, dtype=torch.int32, device=dev)
    blk_e = torch.empty(m_max // bm, dtype=torch.int32, device=dev)
    pos = torch.empty(n, dtype=torch.int32, device=dev)
    src = torch.empty(m_max, dtype=torch.int32, device=dev)
    d = _dev(idx)
    _scan(bm, d)(counts, offs, ends, nvb)
    if m_max:
        _fill(experts, top_k, bm, d)(
            idx.view(-1), ranks.view(-1), counts, offs, ends, pos, src, blk_e, heads
        )
    return pos, blk_e, m_max, nvb, src


def plan_fast(idx: torch.Tensor, heads: int, experts: int, bm: int):
    """Plan of ``idx`` [T*H, K] int32 without a sort: per-group counts and slot ranks by atomics (rows inside a group come out
    in atomic order; every sorted row is computed on its own, so the op output is still bitwise deterministic), then
    :func:`plan_finish`."""
    rows, top_k = idx.shape
    n = rows * top_k
    counts, ranks = plan_buffers(n, heads * experts, idx.device)
    if n:
        _rank(experts, top_k, _dev(idx))(
            idx.contiguous().view(-1), counts, ranks, heads
        )
    return plan_finish(idx, counts, ranks, heads, experts, bm)


def pair_units(blk_e: torch.Tensor, nvb: torch.Tensor):
    """SM100 2-CTA work units: pairs of consecutive blocks of the same (head, expert). A unit starts at every used block whose
    rank within its expert's run of blocks is even (its partner is the next block when that has the same expert). Returns
    ``(units [m_blocks] int32, n_units [1] int32)``: the first block of every unit in block order (entries past n_units are
    unspecified), and their count. One launch, no host sync."""
    mb = blk_e.numel()
    units = torch.empty(mb, dtype=torch.int32, device=blk_e.device)
    n_units = torch.empty(1, dtype=torch.int32, device=blk_e.device)
    _pair(_dev(blk_e))(blk_e, nvb, units, n_units)
    return units, n_units
