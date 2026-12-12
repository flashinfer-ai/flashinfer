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
"""Sampled-threshold top-512 over fp32 rows for SM90 (one CTA per row): the
SM90 path of :func:`flashinfer.top_k_ragged_transform` for ``k == 512``.

Row ``r`` selects the 512 largest of ``scores[r, start[r] : start[r] + len[r]]``
and writes their window-relative indices plus ``add[r]`` (any order) to
``out[r, :512]``; a row with ``len <= 512`` selects every index (``0 .. len-1``,
plus ``add[r]``, then ``-1``) without reading its scores.  Exact ties at the
cutoff are filled in arbitrary order.  Values are ranked by an order-preserving
signed 32-bit key of their fp32 bit pattern (``-0.0`` ranks as ``+0.0``).  The
deterministic form gives the cutoff ties to the larger indices and stores each
row sorted ascending with its scores.

The kernel is bandwidth-bound, so it is built to read each row from HBM once at
full occupancy (~41 KB of shared memory, 4 CTAs per SM):

1. **estimate** -- 64 evenly spaced 32-element chunks of the row (2048 values)
   are radix-selected in shared memory for a value ``est`` that about
   ``2 x 512`` row elements should reach;
2. **collect** -- one vectorized pass over the row appends every element
   ``>= est`` to a shared-memory candidate list;
3. **select** -- if the list holds between 512 and ``CAP`` candidates, it is a
   superset of the top-512, which is selected exactly in shared memory by an
   11 + 11 + 10 bit radix select on the key.

If the estimate misses (fewer than 512 or more than ``CAP`` candidates) the row
falls back to the two-pass form: a full-row level-1 histogram, then an
emit/collect pass, then the same refinement (from global memory if the cutoff
bin overflows the candidate buffer).
"""

from typing import Optional

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import from_dlpack

from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel

TOPK = 512
NT = 512  # threads per CTA
NW = NT // 32
CAP = 4096  # shared-memory candidate capacity
SCHUNK = 32  # elements per sample chunk
NCHUNK = 64  # sample chunks per row (NCHUNK * SCHUNK = 4 * NT samples)
OVERSAMPLE = (
    2  # target candidates ~= OVERSAMPLE * TOPK (underflow, ~4 sigma, falls back)
)
# (shift, bins) of the three radix levels over the 32 key bits
L1_SHIFT, L1_BINS = 21, 2048
L2_SHIFT, L2_BINS = 10, 2048
L3_BINS = 1024
NB = 2048
KEY_MIN = -(1 << 31)


@cute.jit
def _key(b):
    """Order-preserving signed key of an fp32 bit pattern: negative values get
    their magnitude bits flipped, so signed integer order is value order
    (``-0.0`` ranks as ``+0.0``)."""
    x = b ^ ((b >> 31) & cutlass.Int32(0x7FFFFFFF))
    if x == -1:
        x = cutlass.Int32(0)
    return x


@cute.jit
def _b1(x):
    """Level-1 bin (the top 11 key bits, as an unsigned bin index)."""
    return (x >> L1_SHIFT) + (L1_BINS // 2)


@cute.jit
def _b2(x):
    return (x >> L2_SHIFT) & (L2_BINS - 1)


@cute.jit
def _block_threshold(hist, nbins: cutlass.Constexpr, need, wsum, ctr, tid):
    """Find bin ``t`` with  sum(hist[b] for b > t) < need <= sum(hist[b] for b >= t).

    Writes ctr[2] = t and ctr[3] = need - sum(hist[b] for b > t).  Thread i owns
    the ``nbins // NT`` bins just below ``nbins - i * (nbins // NT)``, so thread 0
    holds the highest bins and an inclusive scan over thread order is a suffix
    scan over bins.  If the histogram holds fewer than ``need`` elements, ctr[2]
    and ctr[3] are left untouched (callers preset them)."""
    bpt = nbins // NT
    top = nbins - tid * bpt
    local = cutlass.Int32(0)
    for j in cutlass.range_constexpr(bpt):
        local = local + hist[top - 1 - j]
    lane = tid % 32
    warp = tid // 32
    inc = local
    for sh in cutlass.range_constexpr(5):
        o = cute.arch.shuffle_sync_up(inc, offset=1 << sh)
        if lane >= (1 << sh):
            inc = inc + o
    if lane == 31:
        wsum[warp] = inc
    cute.arch.sync_threads()
    before = cutlass.Int32(0)
    for w in cutlass.range_constexpr(NW):
        if w < warp:
            before = before + wsum[w]
    excl = before + inc - local
    if excl < need and excl + local >= need:
        cum = excl
        found = cutlass.Boolean(False)
        for j in cutlass.range_constexpr(bpt):
            b = top - 1 - j
            h = hist[b]
            if not found:
                if cum + h >= need:
                    ctr[2] = b
                    ctr[3] = need - cum
                    found = cutlass.Boolean(True)
                else:
                    cum = cum + h
    cute.arch.sync_threads()


@cute.jit
def _clear(hist, nbins: cutlass.Constexpr, tid):
    for b in cutlass.range(tid, nbins, NT, unroll=1):
        hist[b] = 0


@cute.jit
def _emit(ctr, mOut: cute.Tensor, r, idx):
    slot = cute.arch.atomic_add(ctr.iterator, cutlass.Int32(1))
    mOut[r, slot] = idx + ctr[5]


@cute.jit
def _edge_elem(tid, ga, gb, off, n):
    """Window index of the edge element thread ``tid`` reads (``-1``: none): the
    at most 3 elements before group ``ga`` (threads 0-3) and the at most 3 from
    group ``gb`` on (threads 4-7), which a 16-byte load could read past the
    window and, at a row's end, past the tensor's storage."""
    i = cutlass.Int32(-1)
    if tid < 4:
        if tid < 4 * ga - off:
            i = tid
    else:
        if tid < 8:
            j = 4 * gb - off + tid - 4
            if j < n:
                i = j
    return i


@cute.jit
def _fallback_take(x, i, t1, ctr, dst, r, cb, ci):
    """Second fallback pass: emit element ``i`` (key ``x``) above the level-1
    cutoff bin ``t1``, collect it as a candidate in that bin."""
    b = _b1(x)
    if b > t1:
        _emit(ctr, dst, r, i)
    elif b == t1:
        c = cute.arch.atomic_add(ctr.iterator + 1, cutlass.Int32(1))
        if c < CAP:
            cb[c] = x
            ci[c] = i


@cute.jit
def _hist_add(hist, b):
    cute.arch.red(
        hist.iterator + b,
        cutlass.Int32(1),
        op="add",
        dtype="s32",
        sem="relaxed",
        scope="cta",
    )


# (shift, bins, prefix shift) of the three radix levels over a 31-bit key id
_ID_LEVELS = ((20, 2048, 31), (9, 2048, 20), (0, 512, 9))


@cute.jit
def _tie_bin(i, lvl: cutlass.Constexpr, pre):
    """Level-``lvl`` id bin of tie ``i``, or -1 when its higher id bits differ
    from the prefix already selected."""
    shift, bins, pshift = _ID_LEVELS[lvl]
    b = (i >> shift) & (bins - 1)
    if cutlass.const_expr(lvl > 0):
        if (i >> pshift) != pre:
            b = cutlass.Int32(-1)
    return b


@cute.jit
def _ties_by_id(
    from_global: cutlass.Constexpr,
    mSi: cute.Tensor,
    r,
    off,
    n,
    cb,
    ci,
    ncand,
    full,
    need,
    hist,
    wsum,
    ctr,
    mOut: cute.Tensor,
    tid,
):
    """Emit the ``need`` largest key ids among the elements whose key is exactly
    ``full`` (the cutoff ties): a radix select on the non-negative 31-bit id."""
    pre = cutlass.Int32(0)
    for lvl in cutlass.range_constexpr(3):
        bins = _ID_LEVELS[lvl][1]
        _clear(hist, bins, tid)
        cute.arch.sync_threads()
        if cutlass.const_expr(from_global):
            for i in cutlass.range(tid, n, NT, unroll=4):
                if _key(mSi[r, off + i]) == full:
                    b = _tie_bin(i, lvl, pre)
                    if b >= 0:
                        _hist_add(hist, b)
        else:
            for c in cutlass.range(tid, ncand, NT, unroll=1):
                if cb[c] == full:
                    b = _tie_bin(ci[c], lvl, pre)
                    if b >= 0:
                        _hist_add(hist, b)
        cute.arch.sync_threads()
        _block_threshold(hist, bins, need, wsum, ctr, tid)
        u = ctr[2]
        need = ctr[3]
        # bins above the cutoff are all taken; ids are unique, so the last
        # level's cutoff bin holds exactly the one remaining id
        lo = u + 1
        if cutlass.const_expr(lvl == 2):
            lo = u
        if cutlass.const_expr(from_global):
            for i in cutlass.range(tid, n, NT, unroll=4):
                if _key(mSi[r, off + i]) == full:
                    if _tie_bin(i, lvl, pre) >= lo:
                        _emit(ctr, mOut, r, i)
        else:
            for c in cutlass.range(tid, ncand, NT, unroll=1):
                if cb[c] == full:
                    if _tie_bin(ci[c], lvl, pre) >= lo:
                        _emit(ctr, mOut, r, ci[c])
        pre = (pre << (_ID_LEVELS[lvl][2] - _ID_LEVELS[lvl][0])) | u
        cute.arch.sync_threads()


@cute.jit
def _select_tail(
    from_global: cutlass.Constexpr,
    with_level1: cutlass.Constexpr,
    mSi: cute.Tensor,
    r,
    off,
    n,
    cb,
    ci,
    ncand,
    t1,
    need,
    hist,
    wsum,
    ctr,
    mOut: cute.Tensor,
    tid,
    det: cutlass.Constexpr = False,
):
    """Emit the ``need`` largest of a candidate set into ``mOut[r, ctr[0]:]``
    (``det``: ties at the cutoff go to the larger ids).

    Candidates are ``cb/ci[0:ncand]`` (shared) or, with ``from_global``, the row
    elements whose level-1 bin is ``t1``.  ``with_level1`` first runs the level-1
    radix step over the shared candidates (otherwise they all share bin t1)."""
    if cutlass.const_expr(with_level1):
        _clear(hist, L1_BINS, tid)
        cute.arch.sync_threads()
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            _hist_add(hist, _b1(cb[c]))
        cute.arch.sync_threads()
        _block_threshold(hist, L1_BINS, need, wsum, ctr, tid)
        t1 = ctr[2]
        need = ctr[3]
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            if _b1(cb[c]) > t1:
                _emit(ctr, mOut, r, ci[c])
    # ---- level 2 ----
    _clear(hist, L2_BINS, tid)
    cute.arch.sync_threads()
    if cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _key(mSi[r, off + i])
            if _b1(x) == t1:
                _hist_add(hist, _b2(x))
    else:
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            x = cb[c]
            if _b1(x) == t1:
                _hist_add(hist, _b2(x))
    cute.arch.sync_threads()
    _block_threshold(hist, L2_BINS, need, wsum, ctr, tid)
    t2 = ctr[2]
    need = ctr[3]
    if cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _key(mSi[r, off + i])
            if _b1(x) == t1:
                if _b2(x) > t2:
                    _emit(ctr, mOut, r, i)
    else:
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            x = cb[c]
            if _b1(x) == t1:
                if _b2(x) > t2:
                    _emit(ctr, mOut, r, ci[c])
    # ---- level 3 ----
    _clear(hist, L3_BINS, tid)
    cute.arch.sync_threads()
    # key >> L2_SHIFT of the level-3 candidates (signed: the level-1 bin is biased)
    pre2 = ((t1 - L1_BINS // 2) << (L1_SHIFT - L2_SHIFT)) | t2
    if cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _key(mSi[r, off + i])
            if (x >> L2_SHIFT) == pre2:
                _hist_add(hist, x & (L3_BINS - 1))
    else:
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            x = cb[c]
            if (x >> L2_SHIFT) == pre2:
                _hist_add(hist, x & (L3_BINS - 1))
    cute.arch.sync_threads()
    _block_threshold(hist, L3_BINS, need, wsum, ctr, tid)
    t3 = ctr[2]
    need = ctr[3]
    full = (pre2 << L2_SHIFT) | t3  # exact value at the cutoff
    # the level-3 cutoff bin is the exact key, so it counts the ties
    take_all = need >= hist[t3]
    if tid == 0:
        ctr[4] = 0
    cute.arch.sync_threads()
    if cutlass.const_expr(det):
        if cutlass.const_expr(from_global):
            for i in cutlass.range(tid, n, NT, unroll=4):
                x = _key(mSi[r, off + i])
                if (x >> L2_SHIFT) == pre2:
                    if x > full:
                        _emit(ctr, mOut, r, i)
                    elif x == full:
                        if take_all:
                            _emit(ctr, mOut, r, i)
        else:
            for c in cutlass.range(tid, ncand, NT, unroll=1):
                x = cb[c]
                if (x >> L2_SHIFT) == pre2:
                    if x > full:
                        _emit(ctr, mOut, r, ci[c])
                    elif x == full:
                        if take_all:
                            _emit(ctr, mOut, r, ci[c])
        if not take_all:
            _ties_by_id(
                from_global,
                mSi,
                r,
                off,
                n,
                cb,
                ci,
                ncand,
                full,
                need,
                hist,
                wsum,
                ctr,
                mOut,
                tid,
            )
    elif cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _key(mSi[r, off + i])
            if (x >> L2_SHIFT) == pre2:
                if x > full:
                    _emit(ctr, mOut, r, i)
                elif x == full:
                    t = cute.arch.atomic_add(ctr.iterator + 4, cutlass.Int32(1))
                    if t < need:
                        _emit(ctr, mOut, r, i)
    else:
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            x = cb[c]
            if (x >> L2_SHIFT) == pre2:
                if x > full:
                    _emit(ctr, mOut, r, ci[c])
                elif x == full:
                    t = cute.arch.atomic_add(ctr.iterator + 4, cutlass.Int32(1))
                    if t < need:
                        _emit(ctr, mOut, r, ci[c])


# compare-exchange steps (block size, stride) of a 512-element bitonic sort
_BITONIC = tuple(
    (1 << kb, 1 << jb) for kb in range(1, 10) for jb in range(kb - 1, -1, -1)
)


@cute.jit
def _sort_and_store(sel, mSf, r, off, n, add, mOut, mVal, write_vals, tid):
    """Sort the row's selected ids ascending (one per thread; ``n > 512``), then
    store ``id + add`` and, with ``write_vals``, the id's score (``-0.0`` stored
    as ``+0.0``)."""
    cute.arch.sync_threads()
    for st in cutlass.range_constexpr(len(_BITONIC)):
        kk, jj = _BITONIC[st]
        lo = tid ^ jj
        if lo > tid:
            a = sel[0, tid]
            b = sel[0, lo]
            swap = a > b
            if (tid & kk) != 0:
                swap = a < b
            if swap:
                sel[0, tid] = b
                sel[0, lo] = a
        cute.arch.sync_threads()
    i = sel[0, tid]
    mOut[r, tid] = i + add
    if write_vals != 0:
        mVal[r, tid] = mSf[r, off + i] + cutlass.Float32(0.0)


@cute.kernel
def _topk_kernel(
    mSi: cute.Tensor,
    mSf: cute.Tensor,
    mOff: cute.Tensor,
    mLen: cute.Tensor,
    mAdd: cute.Tensor,
    mOut: cute.Tensor,
    mVal: cute.Tensor,
    write_vals: cutlass.Int32,
    det: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    r, _, _ = cute.arch.block_idx()
    off = mOff[r]
    n = mLen[r]
    add = mAdd[r]

    smem = utils.SmemAllocator()
    hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NB), byte_alignment=16)
    cb = smem.allocate_tensor(cutlass.Int32, cute.make_layout(CAP), byte_alignment=16)
    ci = smem.allocate_tensor(cutlass.Int32, cute.make_layout(CAP), byte_alignment=16)
    wsum = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NW), byte_alignment=16)
    ctr = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), byte_alignment=16)
    # ctr: [0] output slots used, [1] candidates, [2]/[3] threshold results,
    # [4] cutoff ties taken, [5] the offset added to emitted ids
    # det: the selection goes to shared memory (one row, any order), then is
    # sorted and stored with its scores
    sel = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout((1, TOPK), stride=(0, 1)), byte_alignment=16
    )
    dst = mOut
    if cutlass.const_expr(det):
        dst = sel
    if tid == 0:
        ctr[5] = add
        if cutlass.const_expr(det):
            ctr[5] = 0

    if n <= TOPK:
        for j in cutlass.range(tid, TOPK, NT, unroll=1):
            v = cutlass.Int32(-1)
            if j < n:
                v = j + add
            mOut[r, j] = v
            if cutlass.const_expr(det):
                if write_vals != 0:
                    sv = cutlass.Float32(-float("inf"))
                    if j < n:
                        sv = mSf[r, off + j] + cutlass.Float32(0.0)
                    mVal[r, j] = sv
    else:
        # The row is read in 16-byte groups (the row pitch is a multiple of 4
        # elements and the base is 16-byte aligned); lanes mask the elements of the
        # first and last group that fall outside [off, off + n).
        rowp = (mSi.iterator + r * mSi.layout.stride[0]).align(16)
        g0 = off // 4
        g1 = (off + n + 3) // 4
        v4 = cute.make_tensor(rowp, cute.make_layout((g1, 4), stride=(4, 1)))

        # ---------------- 1. threshold estimate from a sample ----------------
        # (rows that fit the candidate buffer keep est = KEY_MIN: every element)
        est = cutlass.Int32(KEY_MIN)
        if n > CAP:
            ns = NCHUNK * SCHUNK
            # c0 = floor(q * (n - SCHUNK) / (NCHUNK - 1)) for chunk q, without the
            # int32 overflow of the product on long rows
            qc = tid // (SCHUNK // 4)
            span = n - SCHUNK
            c0 = (span // (NCHUNK - 1)) * qc + ((span % (NCHUNK - 1)) * qc) // (
                NCHUNK - 1
            )
            for e in cutlass.range_constexpr(4):
                j = c0 + (tid % (SCHUNK // 4)) * 4 + e
                cb[tid * 4 + e] = _key(mSi[r, off + j])
            _clear(hist, L1_BINS, tid)
            if tid == 0:
                ctr[2] = 0
                ctr[3] = 1
            cute.arch.sync_threads()
            # the sample rank whose row-wide count is ~OVERSAMPLE * TOPK
            ks = (OVERSAMPLE * TOPK * ns + n - 1) // n
            if ks > ns:
                ks = cutlass.Int32(ns)
            for c in cutlass.range(tid, ns, NT, unroll=1):
                _hist_add(hist, _b1(cb[c]))
            cute.arch.sync_threads()
            _block_threshold(hist, L1_BINS, ks, wsum, ctr, tid)
            s1 = ctr[2]
            ks2 = ctr[3]
            # No reset of ctr[2] / ctr[3] here: a warp may still be reading them.
            # Bin s1 holds at least ks2 samples, so the level-2 threshold below
            # always finds its bin and overwrites both (after its first barrier,
            # which every warp reaches only after these reads).
            _clear(hist, L2_BINS, tid)
            cute.arch.sync_threads()
            for c in cutlass.range(tid, ns, NT, unroll=1):
                x = cb[c]
                if _b1(x) == s1:
                    _hist_add(hist, _b2(x))
            cute.arch.sync_threads()
            _block_threshold(hist, L2_BINS, ks2, wsum, ctr, tid)
            est = ((s1 - L1_BINS // 2) << L1_SHIFT) | (ctr[2] << L2_SHIFT)

        # ---------------- 2. collect candidates >= est ----------------
        if tid == 0:
            ctr[0] = 0
            ctr[1] = 0
        cute.arch.sync_threads()
        # Interior 16-byte groups lie entirely inside the window: one key
        # transform and one integer compare per element.
        ga = (off + 3) // 4
        gb = (off + n) // 4
        if ga > gb:
            ga = gb
        for g in cutlass.range(ga + tid, gb, NT, unroll=4):
            v = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            cute.autovec_copy(v4[g, None], v)
            for e in cutlass.range_constexpr(4):
                x = _key(v[e])
                if x >= est:
                    c = cute.arch.atomic_add(ctr.iterator + 1, cutlass.Int32(1))
                    if c < CAP:
                        cb[c] = x
                        ci[c] = 4 * g + e - off
        # the (at most two) partial groups at the window edges
        if tid < 2:
            g = g0
            if tid == 1:
                g = gb
            # (DSL: and/or are only rewritten inside if-conditions, so nest them)
            todo = cutlass.Boolean(False)
            if tid == 0:
                if g0 < ga:
                    todo = cutlass.Boolean(True)
            if tid == 1:
                if gb < g1:
                    if gb >= ga:
                        todo = cutlass.Boolean(True)
            if todo:
                for e in cutlass.range_constexpr(4):
                    i = 4 * g + e - off
                    if i >= 0 and i < n:
                        x = _key(mSi[r, off + i])
                        if x >= est:
                            c = cute.arch.atomic_add(ctr.iterator + 1, cutlass.Int32(1))
                            if c < CAP:
                                cb[c] = x
                                ci[c] = i
        cute.arch.sync_threads()
        m = ctr[1]

        if m >= TOPK and m <= CAP:
            # ---------------- 3. exact top-512 of the candidates ----------------
            _select_tail(
                False,
                True,
                mSi,
                r,
                off,
                n,
                cb,
                ci,
                m,
                cutlass.Int32(0),
                cutlass.Int32(TOPK),
                hist,
                wsum,
                ctr,
                dst,
                tid,
                det,
            )
        else:
            # ---------------- fallback: two-pass ----------------
            # (a thread that reads m after the reset below reads 0 and takes this
            # branch as well)
            _clear(hist, L1_BINS, tid)
            if tid == 0:
                ctr[0] = 0
                ctr[1] = 0
            cute.arch.sync_threads()
            # interior groups by 16-byte loads, the edge elements one by one
            for g in cutlass.range(ga + tid, gb, NT, unroll=4):
                v = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
                cute.autovec_copy(v4[g, None], v)
                for e in cutlass.range_constexpr(4):
                    _hist_add(hist, _b1(_key(v[e])))
            ie = _edge_elem(tid, ga, gb, off, n)
            if ie >= 0:
                _hist_add(hist, _b1(_key(mSi[r, off + ie])))
            cute.arch.sync_threads()
            _block_threshold(hist, L1_BINS, cutlass.Int32(TOPK), wsum, ctr, tid)
            t1 = ctr[2]
            need = ctr[3]
            for g in cutlass.range(ga + tid, gb, NT, unroll=4):
                v = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
                cute.autovec_copy(v4[g, None], v)
                for e in cutlass.range_constexpr(4):
                    _fallback_take(_key(v[e]), 4 * g + e - off, t1, ctr, dst, r, cb, ci)
            if ie >= 0:
                _fallback_take(_key(mSi[r, off + ie]), ie, t1, ctr, dst, r, cb, ci)
            cute.arch.sync_threads()
            ncand = ctr[1]
            if ncand <= CAP:
                _select_tail(
                    False,
                    False,
                    mSi,
                    r,
                    off,
                    n,
                    cb,
                    ci,
                    ncand,
                    t1,
                    need,
                    hist,
                    wsum,
                    ctr,
                    dst,
                    tid,
                    det,
                )
            else:
                _select_tail(
                    True,
                    False,
                    mSi,
                    r,
                    off,
                    n,
                    cb,
                    ci,
                    ncand,
                    t1,
                    need,
                    hist,
                    wsum,
                    ctr,
                    dst,
                    tid,
                    det,
                )
        if cutlass.const_expr(det):
            _sort_and_store(sel, mSf, r, off, n, add, mOut, mVal, write_vals, tid)


@cute.jit
def _topk_host(
    mSi: cute.Tensor,
    mSf: cute.Tensor,
    mOff: cute.Tensor,
    mLen: cute.Tensor,
    mAdd: cute.Tensor,
    mOut: cute.Tensor,
    mVal: cute.Tensor,
    write_vals: cutlass.Int32,
    stream: cuda.CUstream,
    det: cutlass.Constexpr,
):
    _topk_kernel(mSi, mSf, mOff, mLen, mAdd, mOut, mVal, write_vals, det).launch(
        grid=[mOut.shape[0], 1, 1], block=[NT, 1, 1], stream=stream
    )


_COMPILED: dict = {}
_STREAMS: dict = {}


def _stream(device):
    h = torch.cuda.current_stream(device).cuda_stream
    s = _STREAMS.get(h)
    if s is None:
        s = cuda.CUstream(h)
        _STREAMS[h] = s
    return s


def supports(scores: torch.Tensor) -> bool:
    """Layout requirements of :func:`run` (16-byte aligned rows)."""
    return (
        scores.dim() == 2
        and scores.dtype == torch.float32
        and scores.stride(1) == 1
        and scores.stride(0) % 4 == 0
        and scores.data_ptr() % 16 == 0
    )


def _dyn(t: torch.Tensor, align: int, leading: int):
    return from_dlpack(t, assumed_align=align, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=leading
    )


def run(
    scores: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    add: torch.Tensor,
    out: torch.Tensor,
    *,
    deterministic: bool = False,
    values: Optional[torch.Tensor] = None,
) -> None:
    """``scores [rows, ld]`` fp32 (unit column stride, 16-byte aligned rows),
    ``starts``/``lengths``/``add [rows]`` int32, ``out [rows, 512]`` int32.

    ``deterministic``: ties at the cutoff go to the larger index, ``out`` rows are
    sorted ascending (then ``-1``) and ``values [rows, 512]`` fp32, if given,
    receives the aligned scores (``-inf`` past the row's length)."""
    if not supports(scores):
        raise ValueError("sampled top-k needs fp32 rows with a 16-byte aligned pitch")
    if values is not None and not deterministic:
        raise ValueError("values are written by the deterministic form only")
    with torch.cuda.device(scores.device):
        si = scores.view(torch.int32)
        vals = values if values is not None else out.view(torch.float32)
        det = bool(deterministic)
        fn = _COMPILED.get(det)
        if fn is None:
            args = (
                _dyn(si, 16, 1),
                _dyn(scores, 16, 1),
                _dyn(starts, 4, 0),
                _dyn(lengths, 4, 0),
                _dyn(add, 4, 0),
                _dyn(out, 4, 1),
                _dyn(vals, 4, 1),
                cutlass.Int32(0),
            )
            fn = build_and_load_cute_dsl_kernel(
                "sampled_topk_sm90",
                f"k{TOPK}_nt{NT}_cap{CAP}_s{NCHUNK}x{SCHUNK}_os{OVERSAMPLE}_signed"
                + ("_det" if det else ""),
                lambda: cute.compile(
                    _topk_host,
                    *args,
                    _stream(scores.device),
                    det,
                    options="--enable-tvm-ffi",
                ),
                (__file__,),
            )
            _COMPILED[det] = fn
        fn(
            si,
            scores,
            starts,
            lengths,
            add,
            out,
            vals,
            int(values is not None),
            _stream(scores.device),
        )
