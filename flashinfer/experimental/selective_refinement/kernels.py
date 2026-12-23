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

Triton kernels of the selective vocabulary head.

``run``, in launch order:

1. ``hidden_norm``: one outward-rounded L2 norm per hidden state.
2. the INT8 screen GEMM (``screen.py``).
3. ``score_intervals``: an interval around every BF16 score, the upper limits
   in ``UP`` and one lower-limit witness per (hidden state, 128-row tile).
4. ``kth_cutoff``: the k-th largest witness of each hidden state. Witnesses of
   distinct tiles belong to distinct tokens, so the k-th largest is a lower
   limit of the k-th largest score.
5. ``select_tiles``: per group of 32 hidden states, the list of vocabulary
   rows whose upper limit reaches the cutoff of at least one live member.
6. ``rescore``: BF16 scores of the listed rows in 64-row tiles.
7. ``select_topk``: the ordered top k of the rescored rows.

The reference of the tests (``_run_all_rows``) runs ``rescore`` over every
vocabulary row, takes the cutoff from the per-tile maxima of the exact scores
and ends in ``select_topk``. It computes a score with the same tile size and
accumulation order as ``run``.

Error bits written to ``ERR``: 1 a row list is longer than its capacity,
2 the live count is outside [1, max_batch_size], 4 a live row has fewer than
k scores at or above its cutoff that are neither -inf nor NaN, 8 a penalty of
a live row is positive.

The dense head (``dense.py``) uses ``group_maxima`` and ``expand_groups`` on
the logits of a dense projection.
"""

import triton
import triton.language as tl

VOCAB_TILE = 128  # vocabulary rows per interval tile
QUERY_TILE = 32  # hidden states per rescoring group
RESCORE_ROWS = 64  # vocabulary rows per rescoring task
SELECT_ROWS = 256  # vocabulary rows per program of select_tiles
DEPTH_TILE = 128  # hidden-size chunk of one rescoring MMA
SURVIVOR_CAPACITY = 512  # scores sorted in one pass by select_topk
SCAN_BLOCK = 1024  # scores read per step by select_topk
GROUP_WIDTH = 16  # consecutive tokens per group of the dense head
GROUP_BLOCK = 128  # groups per program of group_maxima

ERR_CAPACITY = 1
ERR_LIVE = 2
ERR_SHORT = 4
ERR_PENALTY = 8


@triton.jit
def hidden_norm(H, HN, ERR, D: tl.constexpr, X: tl.constexpr):
    """HN[row] = ||H[row]|| rounded outward. First launch of ``run``, so
    program 0 also clears the error bits of the previous call."""
    row = tl.program_id(0)
    k = tl.arange(0, X)
    h = tl.load(H + row * D + k, k < D, 0).to(tl.float64)
    tl.store(HN + row, tl.sqrt(tl.sum(h * h, 0)).to(tl.float32) * 1.000001 + 1.0e-30)
    if row == 0:
        tl.store(ERR, 0)


@triton.jit
def score_intervals(
    Y,
    SCALE,
    FACTOR,
    HN,
    UP,
    LIVE,
    PEN,
    PSTRIDE,
    THR,
    ERR,
    V: tl.constexpr,
    VP: tl.constexpr,
    M: tl.constexpr,
    ROWS: tl.constexpr,
    BV: tl.constexpr,
    QB: tl.constexpr,
    NVT: tl.constexpr,
    HAS_PEN: tl.constexpr,
):
    """Intervals from the screen output Y ([M, VP] BF16).

    Compiled without FMA contraction: the error term is a sum of separately
    rounded FP32 operations, as ``bank.interval_reference`` states it.
    """
    pv = tl.program_id(0)
    pq = tl.program_id(1)
    vi = pv * BV + tl.arange(0, BV)
    hi = pq * QB + tl.arange(0, QB)
    mv = vi < V
    mq = hi < M
    y = tl.load(Y + hi[None, :] * VP + vi[:, None], mv[:, None] & mq[None, :], 0.0)
    y = y.to(tl.float32)
    scale = tl.load(SCALE + vi, mv, 1.0)
    factor = tl.load(FACTOR + vi, mv, 0.0)
    hn = tl.load(HN + hi, mq, 0.0)
    c = y * scale[:, None]
    error = (factor[:, None] * hn[None, :] + 1.0e-6 * tl.abs(c)) * 1.00001 + 1.0e-25
    rel: tl.constexpr = 2.0**-8 / (1.0 - 2.0**-8)
    ab: tl.constexpr = 2.0**-120
    error = error + (rel * tl.abs(c) * 1.00001 + ab)
    lo = (c - error).to(tl.bfloat16).to(tl.float32)
    up = (c + error).to(tl.bfloat16).to(tl.float32)
    # A limit that is not a number carries no information: drop it as a
    # witness and keep the row as a candidate.
    lo = tl.where(lo == lo, lo, -float("inf"))
    up = tl.where(up == up, up, float("inf"))
    live = tl.load(LIVE)
    ok = mv[:, None] & (hi < live)[None, :]
    lo = tl.where(ok, lo, -float("inf"))
    up = tl.where(ok, up, -float("inf"))
    tl.store(UP + vi[:, None] * M + hi[None, :], up, mv[:, None] & mq[None, :])
    witness = tl.max(lo, 0)
    if HAS_PEN:
        # The row with the largest lower limit scores at least that limit plus
        # the smallest penalty of the tile. PEN has ROWS rows, and the rows of
        # the batch above ROWS are padding.
        held = ok & (hi < ROWS)[None, :]
        pen = tl.load(PEN + hi[None, :] * PSTRIDE + vi[:, None], held, 0.0)
        witness = witness + tl.min(pen, 0)
        positive = tl.max(tl.max(pen, 0), 0) > 0
        if positive:
            tl.atomic_or(ERR, 8)
    tl.store(THR + hi * NVT + pv, witness, mq)


@triton.jit
def kth_cutoff(
    THR,
    CUT,
    COUNT,
    ERR,
    LIVE,
    LIVE_MAX: tl.constexpr,
    NVT: tl.constexpr,
    X: tl.constexpr,
    K: tl.constexpr,
    NT: tl.constexpr,
    XT: tl.constexpr,
    RESET: tl.constexpr,
):
    """CUT[row] = k-th largest of THR[row, :NVT], counted with multiplicity.

    Program 0 checks the live count, which must be in [1, LIVE_MAX], and,
    with RESET, clears the row-list counts, so ``run`` needs no separate
    reset launch.
    """
    row = tl.program_id(0)
    i = tl.arange(0, X)
    x = tl.load(THR + row * NVT + i, i < NVT, -float("inf"))
    xs = tl.sort(x, descending=True)
    tl.store(CUT + row, tl.max(tl.where(i == K - 1, xs, -float("inf")), 0))
    if row == 0:
        live = tl.load(LIVE)
        tl.atomic_or(ERR, tl.where((live < 1) | (live > LIVE_MAX), 2, 0))
        if RESET:
            t = tl.arange(0, XT)
            tl.store(COUNT + t, tl.zeros((XT,), tl.int32), t < NT)


@triton.jit
def select_tiles(
    UP,
    CUT,
    WORK,
    COUNT,
    LIVE,
    V: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    QC: tl.constexpr,
    NQ: tl.constexpr,
    CAPW: tl.constexpr,
):
    """Append to WORK[q] the rows of this program that group q has to rescore.

    COUNT[q] counts every kept row, also those beyond the capacity CAPW, so a
    later kernel can tell that the list was cut.
    """
    vi = tl.program_id(0) * R + tl.arange(0, R)
    live = tl.load(LIVE)
    for q in tl.static_range(NQ):
        hi = q * QC + tl.arange(0, QC)
        up = tl.load(
            UP + vi[:, None] * M + hi[None, :],
            (vi < V)[:, None] & (hi < M)[None, :],
            -float("inf"),
        ).to(tl.float32)
        cut = tl.load(CUT + hi, hi < M, float("inf"))
        cut = tl.where(hi < live, cut, float("inf"))
        hits = tl.sum((up >= cut[None, :]).to(tl.int32), 1)
        keep = (hits > 0) & (vi < V)
        local = tl.cumsum(keep.to(tl.int32), 0) - 1
        n = tl.sum(keep.to(tl.int32), 0)
        base = tl.atomic_add(COUNT + q, n, sem="relaxed")
        slot = base + local
        tl.store(WORK + q * CAPW + slot, vi, keep & (slot < CAPW))


@triton.jit
def rescore(
    W,
    H,
    WORK,
    COUNT,
    PEN,
    PSTRIDE,
    SC,
    TMAX,
    ERR,
    V: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    ROWS: tl.constexpr,
    CAPW: tl.constexpr,
    BR: tl.constexpr,
    BD: tl.constexpr,
    BH: tl.constexpr,
    G: tl.constexpr,
    NS: tl.constexpr,
    XS: tl.constexpr,
    NTILE: tl.constexpr,
    HAS_PEN: tl.constexpr,
    FULL: tl.constexpr,
):
    """SC[q, p] = float(bf16(W[row_p] . H[q])) + PEN[q, row_p].

    ``row_p`` is WORK[q // BH, p], or p itself when FULL. The G programs share
    the tasks (one task = BR rows of one group) round-robin. FULL also writes
    the maximum of every task to TMAX for the cutoff of the reference.
    """
    pid = tl.program_id(0)
    s_ix = tl.arange(0, XS)
    if FULL:
        # First launch of the reference, so clear the previous call's error bits.
        if pid == 0:
            tl.store(ERR, 0)
        cnt = tl.where(s_ix < NS, V, 0)
    else:
        cnt = tl.load(COUNT + s_ix, s_ix < NS, 0)
        bad = (s_ix < NS) & ((cnt < 0) | (cnt > CAPW))
        if pid == 0:
            tl.atomic_or(ERR, tl.where(tl.sum(bad.to(tl.int32), 0) > 0, 1, 0))
        cnt = tl.where(bad, 0, cnt)
    tiles = (cnt + BR - 1) // BR
    cum = tl.cumsum(tiles, 0)
    start = cum - tiles
    total = tl.sum(tiles, 0)
    hd = tl.make_tensor_descriptor(
        H, shape=[M, D], strides=[D, 1], block_shape=[BH, BD]
    )
    for g in tl.range(pid, total, G):
        s = tl.sum((cum <= g).to(tl.int32), 0)
        s_start = tl.sum(tl.where(s_ix == s, start, 0), 0)
        count = tl.sum(tl.where(s_ix == s, cnt, 0), 0)
        group = g - s_start
        hi = s * BH + tl.arange(0, BH)
        rr = group * BR + tl.arange(0, BR)
        if FULL:
            rows = tl.minimum(rr, V - 1)
        else:
            rows = tl.load(WORK + s * CAPW + rr, rr < count, 0)
            rows = tl.minimum(tl.maximum(rows, 0), V - 1)
        acc = tl.zeros((BR, BH), tl.float32)
        for k in range(0, D, BD):
            ks = k + tl.arange(0, BD)
            w = tl.load(W + rows[:, None] * D + ks[None, :])
            h = hd.load([s * BH, k])
            acc = tl.dot(w, h.T, acc=acc)
        z = acc.to(tl.bfloat16).to(tl.float32)
        ok = (rr < count)[:, None] & (hi < M)[None, :]
        if HAS_PEN:
            # PEN has ROWS rows, and the rows of the batch above ROWS are padding.
            held = ok & (hi < ROWS)[None, :]
            z = z + tl.load(PEN + hi[None, :] * PSTRIDE + rows[:, None], held, 0.0)
        tl.store(SC + hi[None, :] * V + rr[:, None], z, ok)
        if FULL:
            best = tl.max(tl.where(ok, z, -float("inf")), 0)
            tl.store(TMAX + hi * NTILE + group, best, hi < M)


@triton.jit
def _key(z, token):
    """int64 key that sorts by score descending, then token id ascending."""
    b = z.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    order = tl.where(b >= 0x80000000, 0xFFFFFFFF - b, b + 0x80000000)
    return ((order - 0x80000000) << 32) + (0xFFFFFFFF - token.to(tl.int64))


@triton.jit
def _head(sorted_keys, N: tl.constexpr, KS: tl.constexpr):
    """First KS keys of a descending sort of N keys (KS divides N)."""
    k2 = tl.reshape(sorted_keys, [N // KS, KS])
    r = tl.arange(0, N // KS)[:, None]
    return tl.sum(tl.where(r == 0, k2, 0), 0)


@triton.jit
def select_topk(
    SC,
    COUNT,
    CUT,
    LIVE,
    WORK,
    WSV,
    WSI,
    VALS,
    IDS,
    ERR,
    V: tl.constexpr,
    CAPW: tl.constexpr,
    BH: tl.constexpr,
    K: tl.constexpr,
    KS: tl.constexpr,
    CAP: tl.constexpr,
    BLK: tl.constexpr,
    FULL: tl.constexpr,
):
    """Ordered top K of row q of SC: score descending, then token id ascending.

    Every score at or above the cutoff is collected. Up to CAP of them are
    sorted in one pass; a row with more is reduced block by block instead.
    Rows at or beyond the live count get 0.0 in slot 0, -inf elsewhere and
    token id 0, so a softmax over a padding row stays finite.
    """
    MINK: tl.constexpr = -9223372036854775807
    q = tl.program_id(0)
    live = tl.load(LIVE)
    is_live = q < live
    if FULL:
        n = V
    else:
        n = tl.load(COUNT + q // BH)
        n = tl.where((n < 0) | (n > CAPW), 0, n)
    t = tl.load(CUT + q)
    t = tl.where(is_live, t, float("inf"))
    row = SC + q.to(tl.int64) * V
    ob = tl.arange(0, BLK)
    base = 0
    for s in range(0, n, BLK):
        o = s + ob
        m = o < n
        z = tl.load(row + o, m, -float("inf"))
        if FULL:
            token = o
        else:
            token = tl.load(WORK + (q // BH) * CAPW + o, m, 0)
        hit = m & (z >= t)
        pos = base + tl.cumsum(hit.to(tl.int32), 0) - 1
        st = hit & (pos < CAP)
        tl.store(WSV + q * CAP + pos, z, st)
        tl.store(WSI + q * CAP + pos, token, st)
        base += tl.sum(hit.to(tl.int32), 0)
    # The scattered stores above are read back by other lanes below.
    tl.debug_barrier()
    if base <= CAP:
        c = tl.arange(0, CAP)
        ok = c < base
        v = tl.load(WSV + q * CAP + c, ok, 0.0)
        token = tl.load(WSI + q * CAP + c, ok, 0)
        keys = tl.where(ok, _key(v, token), MINK)
        top = _head(tl.sort(keys, descending=True), CAP, KS)
        nvalid = tl.minimum(base, KS)
    else:
        top = tl.full([KS], MINK, tl.int64)
        for s in range(0, n, BLK):
            o = s + ob
            m = o < n
            z = tl.load(row + o, m, 0.0)
            if FULL:
                token = o
            else:
                token = tl.load(WORK + (q // BH) * CAPW + o, m, 0)
            keys = tl.where(m, _key(z, token), MINK)
            block = _head(tl.sort(keys, descending=True), BLK, KS)
            both = tl.reshape(tl.join(top, block), [2 * KS])
            top = _head(tl.sort(both, descending=True), 2 * KS, KS)
        nvalid = KS
    j = tl.arange(0, KS)
    valid = (j < nvalid) & is_live
    hi32 = (top >> 32) + 0x80000000
    bits = tl.where(hi32 >= 0x80000000, hi32 - 0x80000000, 0xFFFFFFFF - hi32)
    val = bits.to(tl.uint32).to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    token = 0xFFFFFFFF - (top & 0xFFFFFFFF)
    pad = tl.where(j == 0, 0.0, -float("inf"))
    tl.store(VALS + q * K + j, tl.where(valid, val, pad), j < K)
    tl.store(IDS + q * K + j, tl.where(valid, token, 0), j < K)
    usable = valid & (j < K) & (val == val) & (val > -float("inf"))
    short = is_live & (tl.sum(usable.to(tl.int32), 0) < K)
    if short:
        tl.atomic_or(ERR, 4)


@triton.jit
def group_maxima(
    Y,
    PEN,
    PSTRIDE,
    OUT,
    V,
    G,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_PEN: tl.constexpr,
):
    """OUT[row, g] = largest score among the W consecutive tokens of group g.

    Y holds BF16 logits [rows, V]; the score of a token is its logit plus its
    penalty. -0.0 is stored as 0.0 because the selection that follows compares
    bit patterns.
    """
    row = tl.program_id(0)
    group = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col = group[:, None] * W + tl.arange(0, W)[None, :]
    inside = col < V
    z = tl.load(Y + row.to(tl.int64) * V + col, inside, 0.0).to(tl.float32)
    if HAS_PEN:
        z += tl.load(PEN + row.to(tl.int64) * PSTRIDE + col, inside, 0.0)
    z = tl.where(z == 0.0, 0.0, z)
    z = tl.where(inside, z, -float("inf"))
    tl.store(OUT + row * G + group, tl.max(z, axis=1), group < G)


@triton.jit
def expand_groups(
    Y,
    PEN,
    PSTRIDE,
    GROUPS,
    VALS,
    IDS,
    V,
    G,
    K: tl.constexpr,
    KS: tl.constexpr,
    W: tl.constexpr,
    HAS_PEN: tl.constexpr,
):
    """Ordered top K of the W * KS tokens in the KS groups listed for a row:
    score descending, then token id ascending. A score of -0.0 is returned as
    0.0."""
    MINK: tl.constexpr = -9223372036854775807
    row = tl.program_id(0)
    slot = tl.arange(0, W * KS)
    group = tl.load(GROUPS + row * KS + slot // W).to(tl.int32)
    group = tl.minimum(tl.maximum(group, 0), G - 1)
    col = group * W + slot % W
    inside = col < V
    z = tl.load(Y + row.to(tl.int64) * V + col, inside, 0.0).to(tl.float32)
    if HAS_PEN:
        z += tl.load(PEN + row.to(tl.int64) * PSTRIDE + col, inside, 0.0)
    z = tl.where(z == 0.0, 0.0, z)
    keys = tl.where(inside, _key(z, col), MINK)
    top = _head(tl.sort(keys, descending=True), W * KS, KS)
    j = tl.arange(0, KS)
    hi32 = (top >> 32) + 0x80000000
    bits = tl.where(hi32 >= 0x80000000, hi32 - 0x80000000, 0xFFFFFFFF - hi32)
    val = bits.to(tl.uint32).to(tl.int32, bitcast=True).to(tl.float32, bitcast=True)
    tl.store(VALS + row * K + j, val, j < K)
    tl.store(IDS + row * K + j, 0xFFFFFFFF - (top & 0xFFFFFFFF), j < K)
