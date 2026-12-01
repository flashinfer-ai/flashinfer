"""Tests for the SM90 QSA indexer (flashinfer.qsa_ops).

Integer-valued bf16 inputs make every fp32-accumulating implementation exact, so
scores are compared bit-for-bit and selections as exact sets (with tie
tolerance at the cutoff)."""

import math

import pytest
import torch

import flashinfer.qsa_ops as qo


def _is_sm90():
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 9


pytestmark = pytest.mark.skipif(
    not _is_sm90(), reason="QSA indexer kernels require SM90"
)

SCALE = 1.0 / math.sqrt(128)


def _ints(shape, scale, g):
    return (
        torch.randn(shape, generator=g, device="cuda")
        .mul(scale)
        .round()
        .clamp(-60, 60)
        .bfloat16()
    )


def _prefill_batch(T, B, prefix, seed=0, ints=True):
    """Ragged prefill batch: request b has a prefix and extends by its share of T rows;
    the keys of all requests are packed back to back (SGLang's gather layout)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    ext = [T // B] * B
    ext[0] += T - sum(ext)
    pre = [prefix] + [prefix // (b + 2) // 4 * 4 for b in range(1, B)]
    seqs = [p + e for p, e in zip(pre, ext, strict=True)]
    nblk = [s // 4 for s in seqs]
    cu = [0]
    for nb in nblk:
        cu.append(cu[-1] + nb)
    if ints:
        q = _ints((T, 4, 128), 6, g)
        k = _ints((cu[-1], 128), 6, g)
    else:
        q = torch.randn(T, 4, 128, generator=g, device="cuda").bfloat16()
        k = torch.randn(cu[-1], 128, generator=g, device="cuda").bfloat16()
    starts, ends = [], []
    for b in range(B):
        for i in range(ext[b]):
            pos = seqs[b] - ext[b] + i
            starts.append(cu[b])
            ends.append(cu[b] + min((pos + 1) // 4, nblk[b]))
    st = torch.tensor(starts, dtype=torch.int32, device="cuda")
    en = torch.tensor(ends, dtype=torch.int32, device="cuda")
    return q, k, st, en, max(nblk)


def _ref_scores(q, k, st, en, width):
    rows = q.shape[0]
    out = torch.full((rows, width), float("nan"), device="cuda")
    kf = k.float()
    for r0 in range(0, rows, 256):
        r1 = min(rows, r0 + 256)
        s = (
            torch.relu(torch.einsum("mhd,nd->mnh", q[r0:r1].float(), kf)).sum(-1)
            * SCALE
        )
        for r in range(r0, r1):
            a, b = int(st[r]), int(en[r])
            out[r, : b - a] = s[r - r0, a:b]
    return out


def _check_selection(scores_rows, lens, sel, k=512):
    """scores_rows[r]: the row's window scores (len lens[r]); sel: [rows, k] ids."""
    for r in range(sel.shape[0]):
        n = int(lens[r])
        s = sel[r]
        if n <= k:
            exp = torch.cat(
                [
                    torch.arange(n, device="cuda"),
                    torch.full((k - n,), -1, device="cuda"),
                ]
            ).int()
            assert (
                torch.equal(torch.sort(s[:n]).values, exp[:n]) and (s[n:] == -1).all()
            ), f"row {r}"
            continue
        assert (s >= 0).all() and (s < n).all() and s.unique().numel() == k, (
            f"row {r}: ids"
        )
        row = scores_rows[r][:n]
        kth = torch.topk(row, k).values[-1]
        assert (row[s.long()] >= kth).all(), (
            f"row {r}: a selected score is below the cutoff"
        )
        must = (row > kth).nonzero().flatten()
        assert torch.isin(must, s.long()).all(), (
            f"row {r}: a score above the cutoff is missing"
        )


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize(
    "T,B,prefix",
    [
        (64, 1, 0),
        (100, 1, 300),
        (256, 2, 4096),
        (1000, 3, 20000),
        (777, 5, 33333),
        (2048, 1, 65536),
    ],
)
def test_score_prefill_exact(T, B, prefix, aligned):
    q, k, st, en, width = _prefill_batch(T, B, prefix)
    w = qo.prefill_scores_width(width, aligned_columns=aligned)
    out = qo.qsa_indexer_score_prefill(q, k, st, en, w, aligned_columns=aligned)
    ref = _ref_scores(q, k, st, en, width)
    off = (st % 64).long() if aligned else torch.zeros_like(st).long()
    cols = torch.arange(width, device="cuda")[None]
    valid = cols < (en - st)[:, None]
    got = out.gather(1, (cols + off[:, None]).clamp(max=w - 1))
    assert torch.equal(got[valid], ref[valid])


def test_score_prefill_float_inputs():
    q, k, st, en, width = _prefill_batch(512, 2, 10000, ints=False)
    out = qo.qsa_indexer_score_prefill(q, k, st, en, width)
    ref = _ref_scores(q, k, st, en, width)
    valid = torch.arange(width, device="cuda")[None] < (en - st)[:, None]
    torch.testing.assert_close(out[valid], ref[valid], rtol=2e-5, atol=1e-4)


def test_score_prefill_min_scored_len_skips_short_rows():
    q, k, st, en, width = _prefill_batch(300, 1, 1500)
    out = torch.full((300, width), -7.0, device="cuda")
    qo.qsa_indexer_score_prefill(q, k, st, en, width, min_scored_len=512, out=out)
    lens = en - st
    assert (out[lens <= 512] == -7.0).all()
    ref = _ref_scores(q, k, st, en, width)
    valid = (torch.arange(width, device="cuda")[None] < lens[:, None]) & (lens > 512)[
        :, None
    ]
    assert torch.equal(out[valid], ref[valid])


def _topk_case(scores, off, lens):
    sel = qo.qsa_indexer_topk(scores, lens, offsets=off)
    rows = [scores[r, int(off[r]) :] for r in range(scores.shape[0])]
    _check_selection(rows, lens, sel)


@pytest.mark.parametrize(
    "kind",
    [
        "uniform",
        "mostly_zero",
        "all_equal",
        "integer_ties",
        "negative_zero",
        "tight_band",
        "long_rows",
    ],
)
def test_topk_edge_cases(kind):
    torch.manual_seed(0)
    R, W = (16, 60000) if kind == "long_rows" else (48, 40000)
    if kind == "uniform":
        s = torch.rand(R, W, device="cuda") * 100
    elif kind == "mostly_zero":
        s = torch.relu(torch.randn(R, W, device="cuda")) * (
            torch.rand(R, W, device="cuda") < 0.005
        )
    elif kind == "all_equal":
        s = torch.full((R, W), 3.5, device="cuda")
    elif kind == "integer_ties":
        s = (torch.rand(R, W, device="cuda") * 50).round()
    elif kind == "negative_zero":
        s = -torch.zeros(R, W, device="cuda")
        s[:, ::7] = 1.0
    elif kind == "tight_band":
        s = torch.randn(R, W, device="cuda").abs() * 1e-3 + 1.0
    else:
        s = torch.rand(R, W, device="cuda")
    off = torch.randint(0, 64, (R,), device="cuda", dtype=torch.int32)
    lo = 41000 if kind == "long_rows" else 100
    lens = torch.randint(lo, W - 64, (R,), device="cuda", dtype=torch.int32)
    if kind != "long_rows":
        lens[:5] = torch.tensor([0, 1, 511, 512, 513], device="cuda", dtype=torch.int32)
    _topk_case(s, off, lens)


@pytest.mark.parametrize(
    "T,B,prefix", [(1000, 3, 20000), (4096, 1, 100000), (300, 2, 1000)]
)
def test_select_prefill_exact(T, B, prefix):
    q, k, st, en, width = _prefill_batch(T, B, prefix, ints=False)
    sel = qo.qsa_indexer_select_prefill(q, k, st, en, width)
    ref = _ref_scores(q, k, st, en, width)
    _check_selection(ref, en - st, sel)


def test_select_prefill_small_workspace_chunks():
    q, k, st, en, width = _prefill_batch(1000, 2, 30000, ints=False)
    w = qo.prefill_scores_width(width)
    ws = torch.empty(
        200 * w, dtype=torch.float32, device="cuda"
    )  # forces 192-row chunks
    sel = qo.qsa_indexer_select_prefill(q, k, st, en, width, workspace=ws)
    _check_selection(_ref_scores(q, k, st, en, width), en - st, sel)


def _decode_batch(B, Q, ctx, seed=0, ints=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    L = [
        ctx if b == 0 else max(8, ctx - (b * 40961 + 7919) % max(1, ctx // 2))
        for b in range(B)
    ]
    npg = [(l + 63) // 64 for l in L]
    W = max(npg) + 2
    P = sum(npg) + 8
    perm = torch.randperm(P - 1, generator=g, device="cuda").int() + 1
    tab = torch.zeros(B, W, dtype=torch.int32, device="cuda")
    o = 0
    for b in range(B):
        tab[b, : npg[b]] = perm[o : o + npg[b]]
        o += npg[b]
    if ints:
        kc = _ints((P, 16, 1, 128), 6, g)
    else:
        kc = torch.randn(P, 16, 1, 128, generator=g, device="cuda").bfloat16()
    q8 = torch.zeros(B * Q, 8, 128, device="cuda", dtype=torch.bfloat16)
    q8[:, :4] = (
        _ints((B * Q, 4, 128), 6, g)
        if ints
        else torch.randn(B * Q, 4, 128, generator=g, device="cuda").bfloat16()
    )
    return q8, kc, tab, torch.tensor(L, dtype=torch.int32, device="cuda")


def _decode_ref(q8, kc, tab, L, Q):
    rows = []
    lens = []
    for r in range(q8.shape[0]):
        b = r // Q
        pos = int(L[b]) - Q + r % Q
        n = (pos + 1) // 4
        j = torch.arange(n, device="cuda")
        keys = kc[tab[b, j // 16].long(), j % 16, 0].float()
        rows.append(torch.relu(q8[r, :4].float() @ keys.t()).sum(0) * SCALE)
        lens.append(n)
    return rows, torch.tensor(lens, dtype=torch.int32, device="cuda")


@pytest.mark.parametrize(
    "B,Q,ctx", [(1, 1, 5000), (3, 4, 40000), (8, 4, 131072), (5, 2, 1500), (4, 1, 2047)]
)
def test_decode_scores_and_selection(B, Q, ctx):
    q8, kc, tab, L = _decode_batch(B, Q, ctx)
    ref_rows, ref_lens = _decode_ref(q8, kc, tab, L, Q)
    scores, counts = qo.qsa_indexer_score_decode(q8, kc, tab, L, rows_per_seq=Q)
    assert torch.equal(counts, ref_lens)
    for r, row in enumerate(ref_rows):
        assert torch.equal(scores[r, : row.numel()], row), f"row {r}"
    sel = qo.qsa_indexer_select_decode(q8, kc, tab, L, rows_per_seq=Q)
    _check_selection(ref_rows, ref_lens, sel)


@pytest.mark.parametrize("B,Q,ctx", [(3, 4, 40000), (4, 1, 9000), (2, 3, 20000)])
def test_decode_scores_match_prefill_scorer_bitwise(B, Q, ctx):
    # Float inputs.  Both scorers run the same WGMMA with the same relu / head-sum /
    # scale order (that of SGLang's TileLang scorers), so a sequence's decode rows
    # scored over its paged keys must equal the prefill scorer over the gathered
    # keys bit for bit.
    q8, kc, tab, L = _decode_batch(B, Q, ctx, ints=False)
    scores, counts = qo.qsa_indexer_score_decode(q8, kc, tab, L, rows_per_seq=Q)
    for b in range(B):
        rows = slice(b * Q, (b + 1) * Q)
        n = int(counts[rows].max())
        keys = kc[tab[b, : -(-n // 16)].long()].reshape(-1, 128)[:n].contiguous()
        st = torch.zeros(Q, dtype=torch.int32, device="cuda")
        ref = qo.qsa_indexer_score_prefill(
            q8[rows, :4].contiguous(), keys, st, counts[rows], max(n, 1)
        )
        for i in range(Q):
            c = int(counts[b * Q + i])
            assert torch.equal(scores[b * Q + i, :c], ref[i, :c]), f"seq {b} row {i}"


def test_cuda_graph_capture():
    q, k, st, en, width = _prefill_batch(512, 2, 20000, ints=False)
    out = torch.empty((512, 512), dtype=torch.int32, device="cuda")
    ws = torch.empty(
        512 * qo.prefill_scores_width(width), dtype=torch.float32, device="cuda"
    )
    # float inputs: no exact ties at the cutoff, so eager and replay must agree exactly
    q8, kc, tab, L = _decode_batch(4, 4, 30000, ints=False)
    dsel = torch.empty((16, 512), dtype=torch.int32, device="cuda")
    dsc = torch.empty((16, tab.shape[1] * 16), dtype=torch.float32, device="cuda")

    def step():
        qo.qsa_indexer_select_prefill(q, k, st, en, width, out=out, workspace=ws)
        qo.qsa_indexer_select_decode(
            q8, kc, tab, L, rows_per_seq=4, out=dsel, scores=dsc
        )

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        step()
    torch.cuda.synchronize()
    eager_p, eager_d = out.clone(), dsel.clone()
    out.fill_(-5)
    dsel.fill_(-5)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.sort(1).values, eager_p.sort(1).values)
    assert torch.equal(dsel.sort(1).values, eager_d.sort(1).values)
