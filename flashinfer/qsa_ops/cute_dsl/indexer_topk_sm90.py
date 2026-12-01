"""Top-512 block selection over QSA indexer scores (one CTA per row).

Row ``r`` selects the 512 largest of ``scores[r, off[r] : off[r] + len[r]]`` and
writes their window-relative indices (any order) to ``out[r, :512]``; a row with
``len <= 512`` selects every index (``0 .. len-1``, then ``-1``) without reading
its scores.  Exact ties at the cutoff are filled in arbitrary order.  QSA scores
are sums of ReLUs, so they are non-negative and their fp32 bit patterns order
like the values (``-0.0`` is folded to ``+0.0``).

The kernel is bandwidth-bound, so it is built to read each row from HBM once at
full occupancy (~41 KB of shared memory, 4 CTAs per SM):

1. **estimate** -- 64 evenly spaced 32-element chunks of the row (2048 values)
   are radix-selected in shared memory for a value ``est`` that about
   ``2 x 512`` row elements should reach;
2. **collect** -- one vectorized pass over the row appends every element
   ``>= est`` to a shared-memory candidate list;
3. **select** -- if the list holds between 512 and ``CAP`` candidates, it is a
   superset of the top-512, which is selected exactly in shared memory by an
   11 + 11 + 9 bit radix select on the bit pattern.

If the estimate misses (fewer than 512 or more than ``CAP`` candidates) the row
falls back to the two-pass form: a full-row level-1 histogram, then an
emit/collect pass, then the same refinement (from global memory if the cutoff
bin overflows the candidate buffer).
"""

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
# (shift, bins) of the three radix levels over the 31 value bits
L1_SHIFT, L1_BINS = 20, 2048
L2_SHIFT, L2_BINS = 9, 2048
L3_BINS = 512
NB = 2048


@cute.jit
def _bits(v):
    """Order-preserving key of a non-negative fp32 score (-0.0 -> 0)."""
    b = v
    if b < 0:
        b = cutlass.Int32(0)
    return b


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
    mOut[r, slot] = idx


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
):
    """Emit the ``need`` largest of a candidate set into ``mOut[r, ctr[0]:]``.

    Candidates are ``cb/ci[0:ncand]`` (shared) or, with ``from_global``, the row
    elements whose level-1 bin is ``t1``.  ``with_level1`` first runs the level-1
    radix step over the shared candidates (otherwise they all share bin t1)."""
    if cutlass.const_expr(with_level1):
        _clear(hist, L1_BINS, tid)
        cute.arch.sync_threads()
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            _hist_add(hist, cb[c] >> L1_SHIFT)
        cute.arch.sync_threads()
        _block_threshold(hist, L1_BINS, need, wsum, ctr, tid)
        t1 = ctr[2]
        need = ctr[3]
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            if (cb[c] >> L1_SHIFT) > t1:
                _emit(ctr, mOut, r, ci[c])
    # ---- level 2 ----
    _clear(hist, L2_BINS, tid)
    cute.arch.sync_threads()
    if cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _bits(mSi[r, off + i])
            if (x >> L1_SHIFT) == t1:
                _hist_add(hist, (x >> L2_SHIFT) & (L2_BINS - 1))
    else:
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            x = cb[c]
            if (x >> L1_SHIFT) == t1:
                _hist_add(hist, (x >> L2_SHIFT) & (L2_BINS - 1))
    cute.arch.sync_threads()
    _block_threshold(hist, L2_BINS, need, wsum, ctr, tid)
    t2 = ctr[2]
    need = ctr[3]
    if cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _bits(mSi[r, off + i])
            if (x >> L1_SHIFT) == t1:
                if ((x >> L2_SHIFT) & (L2_BINS - 1)) > t2:
                    _emit(ctr, mOut, r, i)
    else:
        for c in cutlass.range(tid, ncand, NT, unroll=1):
            x = cb[c]
            if (x >> L1_SHIFT) == t1:
                if ((x >> L2_SHIFT) & (L2_BINS - 1)) > t2:
                    _emit(ctr, mOut, r, ci[c])
    # ---- level 3 ----
    _clear(hist, L3_BINS, tid)
    cute.arch.sync_threads()
    pre2 = (t1 << (L1_SHIFT - L2_SHIFT)) | t2  # bits [30:9] of the level-3 candidates
    if cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _bits(mSi[r, off + i])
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
    if tid == 0:
        ctr[4] = 0
    cute.arch.sync_threads()
    if cutlass.const_expr(from_global):
        for i in cutlass.range(tid, n, NT, unroll=4):
            x = _bits(mSi[r, off + i])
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


@cute.kernel
def _topk_kernel(
    mSi: cute.Tensor, mOff: cute.Tensor, mLen: cute.Tensor, mOut: cute.Tensor
):
    tid, _, _ = cute.arch.thread_idx()
    r, _, _ = cute.arch.block_idx()
    off = mOff[r]
    n = mLen[r]

    smem = utils.SmemAllocator()
    hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NB), byte_alignment=16)
    cb = smem.allocate_tensor(cutlass.Int32, cute.make_layout(CAP), byte_alignment=16)
    ci = smem.allocate_tensor(cutlass.Int32, cute.make_layout(CAP), byte_alignment=16)
    wsum = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NW), byte_alignment=16)
    ctr = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), byte_alignment=16)

    if n <= TOPK:
        for j in cutlass.range(tid, TOPK, NT, unroll=1):
            v = cutlass.Int32(-1)
            if j < n:
                v = j
            mOut[r, j] = v
    else:
        # The row is read in 16-byte groups (the row pitch is a multiple of 4
        # elements and the base is 16-byte aligned); lanes mask the elements of the
        # first and last group that fall outside [off, off + n).
        rowp = (mSi.iterator + r * mSi.layout.stride[0]).align(16)
        g0 = off // 4
        g1 = (off + n + 3) // 4
        v4 = cute.make_tensor(rowp, cute.make_layout((g1, 4), stride=(4, 1)))

        # ---------------- 1. threshold estimate from a sample ----------------
        # (rows that fit the candidate buffer keep est = 0: every element)
        est = cutlass.Int32(0)
        if n > CAP:
            ns = NCHUNK * SCHUNK
            c0 = ((tid // (SCHUNK // 4)) * (n - SCHUNK)) // (NCHUNK - 1)
            for e in cutlass.range_constexpr(4):
                j = c0 + (tid % (SCHUNK // 4)) * 4 + e
                cb[tid * 4 + e] = _bits(mSi[r, off + j])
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
                _hist_add(hist, cb[c] >> L1_SHIFT)
            cute.arch.sync_threads()
            _block_threshold(hist, L1_BINS, ks, wsum, ctr, tid)
            s1 = ctr[2]
            ks2 = ctr[3]
            _clear(hist, L2_BINS, tid)
            if tid == 0:
                ctr[2] = 0
            cute.arch.sync_threads()
            for c in cutlass.range(tid, ns, NT, unroll=1):
                x = cb[c]
                if (x >> L1_SHIFT) == s1:
                    _hist_add(hist, (x >> L2_SHIFT) & (L2_BINS - 1))
            cute.arch.sync_threads()
            _block_threshold(hist, L2_BINS, ks2, wsum, ctr, tid)
            est = (s1 << L1_SHIFT) | (ctr[2] << L2_SHIFT)

        # ---------------- 2. collect candidates >= est ----------------
        if tid == 0:
            ctr[0] = 0
            ctr[1] = 0
        cute.arch.sync_threads()
        # Interior 16-byte groups lie entirely inside the window: one integer
        # compare per element.  With est > 0 the raw bit pattern compares like
        # _bits() (-0.0 is a negative int, below any est > 0); est == 0 keeps
        # every element, -0.0 included, so only the folded value is stored.
        ga = (off + 3) // 4
        gb = (off + n) // 4
        if ga > gb:
            ga = gb
        for g in cutlass.range(ga + tid, gb, NT, unroll=4):
            v = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
            cute.autovec_copy(v4[g, None], v)
            for e in cutlass.range_constexpr(4):
                if v[e] >= est or est == 0:
                    c = cute.arch.atomic_add(ctr.iterator + 1, cutlass.Int32(1))
                    if c < CAP:
                        cb[c] = _bits(v[e])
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
                        x = _bits(mSi[r, off + i])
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
                mOut,
                tid,
            )
        else:
            # ---------------- fallback: two-pass ----------------
            _clear(hist, L1_BINS, tid)
            if tid == 0:
                ctr[0] = 0
                ctr[1] = 0
            cute.arch.sync_threads()
            for g in cutlass.range(g0 + tid, g1, NT, unroll=4):
                v = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
                cute.autovec_copy(v4[g, None], v)
                for e in cutlass.range_constexpr(4):
                    i = 4 * g + e - off
                    if i >= 0 and i < n:
                        _hist_add(hist, _bits(v[e]) >> L1_SHIFT)
            cute.arch.sync_threads()
            _block_threshold(hist, L1_BINS, cutlass.Int32(TOPK), wsum, ctr, tid)
            t1 = ctr[2]
            need = ctr[3]
            for g in cutlass.range(g0 + tid, g1, NT, unroll=4):
                v = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32)
                cute.autovec_copy(v4[g, None], v)
                for e in cutlass.range_constexpr(4):
                    i = 4 * g + e - off
                    if i >= 0 and i < n:
                        x = _bits(v[e])
                        b = x >> L1_SHIFT
                        if b > t1:
                            _emit(ctr, mOut, r, i)
                        elif b == t1:
                            c = cute.arch.atomic_add(ctr.iterator + 1, cutlass.Int32(1))
                            if c < CAP:
                                cb[c] = x
                                ci[c] = i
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
                    mOut,
                    tid,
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
                    mOut,
                    tid,
                )


@cute.jit
def _topk_host(
    mSi: cute.Tensor,
    mOff: cute.Tensor,
    mLen: cute.Tensor,
    mOut: cute.Tensor,
    stream: cuda.CUstream,
):
    _topk_kernel(mSi, mOff, mLen, mOut).launch(
        grid=[mOut.shape[0], 1, 1], block=[NT, 1, 1], stream=stream
    )


_COMPILED: dict = {}
_STREAMS: dict = {}


def _stream():
    h = torch.cuda.current_stream().cuda_stream
    s = _STREAMS.get(h)
    if s is None:
        s = cuda.CUstream(h)
        _STREAMS[h] = s
    return s


def run(
    scores: torch.Tensor,
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``scores [rows, ld]`` fp32 (unit column stride, 16-byte aligned rows),
    ``offsets``/``lengths [rows]`` int32, ``out [rows, 512]`` int32."""
    if scores.stride(0) % 4 or scores.data_ptr() % 16:
        raise ValueError("QSA top-k scores need a 16-byte aligned row pitch")
    si = scores.view(torch.int32)
    fn = _COMPILED.get("k")
    if fn is None:
        args = (
            from_dlpack(si, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
                leading_dim=1
            ),
            from_dlpack(
                offsets, assumed_align=4, enable_tvm_ffi=True
            ).mark_layout_dynamic(leading_dim=0),
            from_dlpack(
                lengths, assumed_align=4, enable_tvm_ffi=True
            ).mark_layout_dynamic(leading_dim=0),
            from_dlpack(out, assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
                leading_dim=1
            ),
        )
        fn = build_and_load_cute_dsl_kernel(
            "qsa_indexer_topk_sm90",
            f"k{TOPK}_nt{NT}_cap{CAP}_s{NCHUNK}x{SCHUNK}_os{OVERSAMPLE}",
            lambda: cute.compile(
                _topk_host, *args, _stream(), options="--enable-tvm-ffi"
            ),
            (__file__,),
        )
        _COMPILED["k"] = fn
    fn(si, offsets, lengths, out, _stream())
