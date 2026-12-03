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

# Correctness tests of the experimental SM90 DSA indexer backend
# (dsa_indexer_det_topk / dsa_indexer_logits with backend="sm90"): the BF16
# 4-head indexer without head weights of Qwen3.8's QSA, ragged (prefill) and
# paged (decode) forms.
#
# Integer-valued BF16 inputs make every product and sum exact in FP32 whatever
# the accumulation order, so scores are compared bit for bit and the
# deterministic selection (score descending, then the larger key id) exactly,
# ties included.

import warnings

import pytest
import torch

import flashinfer
from flashinfer.api_logging import ExperimentalWarning
from flashinfer.dsa_indexer import dsa_indexer_det_topk, dsa_indexer_logits
from flashinfer.experimental.sm90_dsa_indexer import logits_width

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="backend='sm90' requires an SM90 GPU",
)

K = 512


@pytest.fixture(autouse=True)
def _quiet_experimental():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        yield


def _vals(shape, g, ints):
    x = torch.randn(shape, generator=g, device="cuda")
    if ints:  # few distinct values: exact scores with many ties
        x = x.mul(6).round().clamp(-60, 60)
    return x.bfloat16()


def _ragged_batch(ext, pre, seed=0, ints=True, ratio=4):
    """Requests with ``pre[b]`` cached tokens extended by ``ext[b]`` query rows;
    keys (one per ``ratio`` tokens) of all requests packed back to back."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    nkeys = [(p + e) // ratio for p, e in zip(pre, ext, strict=True)]
    T, Tkv = sum(ext), sum(nkeys)
    q = _vals((T, 4, 128), g, ints)
    k = _vals((Tkv, 128), g, ints)
    cu_q = torch.tensor([0] + ext, device="cuda").cumsum(0).int()
    cu_k = torch.tensor([0] + nkeys, device="cuda").cumsum(0).int()
    starts, ends = [], []
    for b in range(len(ext)):
        for u in range(ext[b]):
            starts.append(int(cu_k[b]))
            ends.append(int(cu_k[b]) + min((pre[b] + u + 1) // ratio, nkeys[b]))
    st = torch.tensor(starts, dtype=torch.int32, device="cuda")
    en = torch.tensor(ends, dtype=torch.int32, device="cuda")
    offs = torch.tensor(pre, dtype=torch.int64, device="cuda")
    return q, k, cu_q, cu_k, offs, st, en, max(nkeys)


def _scores(q_rows, keys):
    """fp32 ``sum_h relu(q . k)`` of ``q_rows [R, 4, 128]`` against ``keys [N, 128]``."""
    return torch.relu(torch.einsum("rhd,nd->rnh", q_rows.float(), keys.float())).sum(-1)


def _det_ref(s):
    """The deterministic top-512 of one row's scores: (ascending ids, scores)."""
    n = s.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.long, device="cuda"), s
    ids = torch.arange(n - 1, -1, -1, device="cuda")  # larger id first among ties
    order = torch.sort(s[ids], descending=True, stable=True).indices
    sel = ids[order[:K]].sort().values
    return sel, s[sel]


def _check_det(idx, sc, rows_scores):
    for r, s in enumerate(rows_scores):
        sel, val = _det_ref(s)
        m = sel.numel()
        assert torch.equal(idx[r, :m].long(), sel), f"row {r}: ids"
        assert (idx[r, m:] == -1).all(), f"row {r}: id padding"
        if sc is not None:
            assert torch.equal(sc[r, :m], val), f"row {r}: scores"
            assert (sc[r, m:] == -float("inf")).all(), f"row {r}: score padding"


def _row_scores(q, k, st, en):
    out = []
    for r0 in range(0, q.shape[0], 256):
        r1 = min(q.shape[0], r0 + 256)
        a, b = int(st[r0:r1].min()), int(en[r0:r1].max())
        s = _scores(q[r0:r1], k[a:b])
        for r in range(r0, r1):
            out.append(s[r - r0, int(st[r]) - a : int(en[r]) - a])
    return out


RAGGED = [
    ([64], [0]),
    ([100], [300]),
    ([300, 200], [4096, 1000]),
    ([700, 1, 333], [20000, 5, 0]),
    ([1500], [65536]),
]


@pytest.mark.parametrize("ext,pre", RAGGED)
@pytest.mark.parametrize("return_scores", [True, False])
def test_det_topk_ragged_exact(ext, pre, return_scores):
    q, k, cu_q, cu_k, offs, st, en, _ = _ragged_batch(ext, pre)
    idx, sc = dsa_indexer_det_topk(
        q,
        k,
        None,
        cu_q,
        cu_k,
        top_k=K,
        q_causal_offsets=offs,
        ratio=4,
        return_scores=return_scores,
        backend="sm90",
    )
    assert (sc is None) == (not return_scores)
    _check_det(idx, sc, _row_scores(q, k, st, en))


def test_det_topk_ragged_ratio1_default_offsets():
    # ratio 1 without offsets: each segment's queries are the tail of its keys
    g = torch.Generator(device="cuda").manual_seed(1)
    lq, lk = [200, 50], [3000, 700]
    q = _vals((sum(lq), 4, 128), g, True)
    k = _vals((sum(lk), 128), g, True)
    cu_q = torch.tensor([0] + lq, device="cuda").cumsum(0).int()
    cu_k = torch.tensor([0] + lk, device="cuda").cumsum(0).int()
    idx, sc = dsa_indexer_det_topk(q, k, None, cu_q, cu_k, top_k=K, backend="sm90")
    st, en = [], []
    for b in range(2):
        for u in range(lq[b]):
            st.append(int(cu_k[b]))
            en.append(int(cu_k[b]) + lk[b] - lq[b] + u + 1)
    st = torch.tensor(st, device="cuda")
    en = torch.tensor(en, device="cuda")
    _check_det(idx, sc, _row_scores(q, k, st, en))


def test_det_topk_bitwise_invariance():
    # float inputs; the result does not depend on the chunking, the batch, or the run
    q, k, cu_q, cu_k, offs, st, en, w = _ragged_batch(
        [1000, 300], [30000, 9000], ints=False
    )
    kw = dict(top_k=K, q_causal_offsets=offs, ratio=4, backend="sm90")
    i0, s0 = dsa_indexer_det_topk(q, k, None, cu_q, cu_k, **kw)
    ws = torch.empty(200 * logits_width(w) * 4, dtype=torch.uint8, device="cuda")
    i1, s1 = dsa_indexer_det_topk(
        q, k, None, cu_q, cu_k, workspace_buffer=ws, max_seqlen_k=w, **kw
    )
    i2, s2 = dsa_indexer_det_topk(q, k, None, cu_q, cu_k, **kw)
    assert torch.equal(i0, i1) and torch.equal(s0, s1)
    assert torch.equal(i0, i2) and torch.equal(s0, s2)
    # the second request alone
    j, sj = dsa_indexer_det_topk(
        q[1000:],
        k[int(cu_k[1]) :],
        None,
        cu_q[1:] - 1000,
        cu_k[1:] - cu_k[1],
        top_k=K,
        q_causal_offsets=offs[1:],
        ratio=4,
        backend="sm90",
    )
    assert torch.equal(i0[1000:], j) and torch.equal(s0[1000:], sj)


def _paged_batch(B, next_n, ctx, seed=0, ints=True, heads=4):
    """Paged cache of 16-key pages (64 tokens each, ratio 4); ``q [B, next_n,
    heads, 128]``; row ``j`` of request ``b`` sees ``(pos + 1) // 4`` keys."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    L = [
        ctx if b == 0 else max(8, ctx - (b * 40961 + 7919) % max(1, ctx // 2))
        for b in range(B)
    ]
    npg = [(n + 63) // 64 for n in L]
    W = max(npg) + 2
    P = sum(npg) + 8
    perm = torch.randperm(P - 1, generator=g, device="cuda").int() + 1
    table = torch.zeros(B, W, dtype=torch.int32, device="cuda")
    o = 0
    for b in range(B):
        table[b, : npg[b]] = perm[o : o + npg[b]]
        o += npg[b]
    kc = _vals((P, 16, 1, 128), g, ints)
    q = torch.zeros(B, next_n, heads, 128, device="cuda", dtype=torch.bfloat16)
    q[:, :, :4] = _vals((B, next_n, 4, 128), g, ints)
    lens = torch.tensor(
        [[(L[b] - next_n + j + 1) // 4 for j in range(next_n)] for b in range(B)],
        dtype=torch.int32,
        device="cuda",
    )
    return q, kc, table, lens


def _paged_scores(q, kc, table, lens):
    B, next_n = lens.shape
    out = []
    for b in range(B):
        n = int(lens[b].max())
        j = torch.arange(n, device="cuda")
        keys = kc[table[b, j // 16].long(), j % 16, 0]
        s = _scores(q[b, :, :4], keys)
        out += [s[i, : int(lens[b, i])] for i in range(next_n)]
    return out


PAGED = [
    (1, 1, 5000),
    (3, 4, 40000),
    (8, 4, 131072),
    (5, 2, 1500),
    (4, 1, 2047),
    (2, 3, 300),
]


@pytest.mark.parametrize("B,next_n,ctx", PAGED)
def test_det_topk_paged_exact(B, next_n, ctx):
    q, kc, table, lens = _paged_batch(B, next_n, ctx, heads=8)
    q4 = q[:, :, :4]  # a head slice, read in place
    idx, sc = dsa_indexer_det_topk(
        q4,
        kc,
        None,
        None,
        None,
        top_k=K,
        block_table=table,
        context_lens=lens,
        backend="sm90",
    )
    _check_det(idx, sc, _paged_scores(q, kc, table, lens))


@pytest.mark.parametrize("ext,pre", RAGGED)
def test_logits_ragged_exact(ext, pre):
    q, k, cu_q, cu_k, offs, st, en, w = _ragged_batch(ext, pre)
    logits, col = dsa_indexer_logits(q, k, None, st, en, max_row_keys=w, backend="sm90")
    assert logits.shape == (q.shape[0], logits_width(w))
    assert torch.equal(col, st % 64)
    for r, s in enumerate(_row_scores(q, k, st, en)):
        c = int(col[r])
        assert torch.equal(logits[r, c : c + s.numel()], s), f"row {r}"


def test_logits_ragged_min_scored_len_and_topk():
    # the second request's rows see 475 .. 525 keys from column 900 % 64 = 4:
    # warpgroups that mix skipped and scored rows
    q, k, cu_q, cu_k, offs, st, en, w = _ragged_batch(
        [600, 200], [3000, 1900], ints=False
    )
    lens = en - st
    assert (lens[600:] <= K).any() and (lens[600:] > K).any()
    out = torch.full((q.shape[0], logits_width(w)), -7.0, device="cuda")
    logits, col = dsa_indexer_logits(
        q, k, None, st, en, max_row_keys=w, min_scored_len=K, out=out, backend="sm90"
    )
    assert logits.data_ptr() == out.data_ptr()
    assert (out[lens <= K] == -7.0).all()
    for r, s in enumerate(_row_scores(q, k, st, en)):
        if s.numel() > K:  # (float inputs: the reference sums in another order)
            c = int(col[r])
            torch.testing.assert_close(logits[r, c : c + s.numel()], s)
    # the logits feed top_k_ragged_transform: the same scores as the
    # deterministic selection (ids may differ among ties at the cutoff, e.g. the
    # exact zeros of relu sums in rows just over 512 keys)
    zeros = torch.zeros_like(lens)
    ids = flashinfer.top_k_ragged_transform(logits, zeros, lens, K, row_starts=col)
    det, _ = dsa_indexer_det_topk(
        q,
        k,
        None,
        cu_q,
        cu_k,
        top_k=K,
        q_causal_offsets=offs,
        ratio=4,
        return_scores=False,
        backend="sm90",
    )

    def picked(sel):
        cols = (sel + col[:, None]).clamp(min=0).long()
        v = torch.where(sel >= 0, logits.gather(1, cols), -float("inf"))
        return v.sort(1).values

    assert torch.equal(ids[lens <= K].sort(1).values, det[lens <= K].sort(1).values)
    assert torch.equal(picked(ids)[lens > K], picked(det)[lens > K])


@pytest.mark.parametrize("B,next_n,ctx", PAGED)
def test_logits_paged_exact(B, next_n, ctx):
    q, kc, table, lens = _paged_batch(B, next_n, ctx)
    logits, col = dsa_indexer_logits(
        q,
        kc,
        None,
        None,
        None,
        block_table=table,
        context_lens=lens,
        backend="sm90",
    )
    assert col is None and logits.shape == (B * next_n, table.shape[1] * 16)
    for r, s in enumerate(_paged_scores(q, kc, table, lens)):
        assert torch.equal(logits[r, : s.numel()], s), f"row {r}"


@pytest.mark.parametrize("B,next_n,ctx", [(3, 4, 40000), (4, 1, 9000), (2, 3, 20000)])
def test_paged_matches_ragged_bitwise(B, next_n, ctx):
    # float inputs: both scorers use the same WGMMA and the same relu / head-sum
    # order, so a request's paged rows equal the ragged scorer over its gathered keys
    q, kc, table, lens = _paged_batch(B, next_n, ctx, ints=False)
    paged, _ = dsa_indexer_logits(
        q, kc, None, None, None, block_table=table, context_lens=lens, backend="sm90"
    )
    for b in range(B):
        n = int(lens[b].max())
        keys = kc[table[b, : -(-n // 16)].long()].reshape(-1, 128)[:n].contiguous()
        st = torch.zeros(next_n, dtype=torch.int32, device="cuda")
        ragged, _ = dsa_indexer_logits(
            q[b], keys, None, st, lens[b], max_row_keys=n, backend="sm90"
        )
        for i in range(next_n):
            c = int(lens[b, i])
            assert torch.equal(paged[b * next_n + i, :c], ragged[i, :c]), f"{b}/{i}"


def test_logits_ragged_arbitrary_windows():
    # windows of any origin in any row order (rows of one warpgroup with
    # different 64-key origins, middle rows included)
    g = torch.Generator(device="cuda").manual_seed(3)
    rows, nk = 200, 9000
    q = _vals((rows, 4, 128), g, True)
    k = _vals((nk, 128), g, True)
    st = torch.randint(0, 6000, (rows,), generator=g, device="cuda").int()
    st[:32] = 130  # one shared origin (TMA stores)
    st[32:64] = 700  # a shared first / last origin with a middle outlier
    st[45] = 64
    ln = torch.randint(0, 3000, (rows,), generator=g, device="cuda").int()
    en = st + ln
    logits, col = dsa_indexer_logits(
        q, k, None, st, en, max_row_keys=int(ln.max()), backend="sm90"
    )
    for r, s in enumerate(_row_scores(q, k, st, en)):
        c = int(col[r])
        assert torch.equal(logits[r, c : c + s.numel()], s), f"row {r}"


def test_inputs_and_workspaces_of_any_layout():
    q, k, cu_q, cu_k, offs, st, en, w = _ragged_batch([300, 200], [4096, 1000])
    kw = dict(top_k=K, q_causal_offsets=offs, ratio=4, max_seqlen_k=w, backend="sm90")
    i0, s0 = dsa_indexer_det_topk(q, k, None, cu_q, cu_k, **kw)
    # keys at a 2-byte (not 16-byte) aligned base
    kbuf = torch.empty(k.numel() + 1, dtype=k.dtype, device="cuda")
    k_mis = kbuf[1:].view_as(k)
    k_mis.copy_(k)
    i1, s1 = dsa_indexer_det_topk(q, k_mis, None, cu_q, cu_k, **kw)
    assert torch.equal(i0, i1) and torch.equal(s0, s1)
    width = logits_width(w)
    # an fp32 workspace with more rows than the chunk, and a byte workspace one
    # byte longer than its floats (64-row chunks)
    for ws in (
        torch.empty((1024, width), dtype=torch.float32, device="cuda"),
        torch.empty(64 * width * 4 + 1, dtype=torch.uint8, device="cuda"),
    ):
        i2, s2 = dsa_indexer_det_topk(q, k, None, cu_q, cu_k, workspace_buffer=ws, **kw)
        assert torch.equal(i0, i2) and torch.equal(s0, s2)


def test_extreme_causal_offsets():
    # off + u + 1 overflows int64; every key stays visible (or none, for the minimum)
    g = torch.Generator(device="cuda").manual_seed(4)
    q = _vals((2, 4, 128), g, True)
    k = _vals((3, 128), g, True)
    cu_q = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, 1, 3], dtype=torch.int32, device="cuda")
    offs = torch.tensor([2**63 - 1, -(2**63)], dtype=torch.int64, device="cuda")
    for ratio in (1, 4):
        idx, _ = dsa_indexer_det_topk(
            q,
            k,
            None,
            cu_q,
            cu_k,
            top_k=K,
            q_causal_offsets=offs,
            ratio=ratio,
            backend="sm90",
        )
        assert idx[0, 0] == 0 and (idx[0, 1:] == -1).all()
        assert (idx[1] == -1).all()


def test_paged_layout_edges():
    B, next_n = 3, 2
    q, kc, table, lens = _paged_batch(B, next_n, 6000, heads=8)
    ref, _ = dsa_indexer_logits(
        q[:, :, :4].contiguous(),
        kc,
        None,
        None,
        None,
        block_table=table,
        context_lens=lens,
        backend="sm90",
    )
    # a head slice whose storage ends at the last row's fourth head, and stale
    # page ids in the table slots past each request's keys
    buf = torch.zeros(B * next_n * 8 * 128 - 4 * 128, dtype=q.dtype, device="cuda")
    qs = buf.as_strided((B, next_n, 4, 128), (next_n * 8 * 128, 8 * 128, 128, 1))
    qs.copy_(q[:, :, :4])
    stale = table.clone()
    for b in range(B):
        stale[b, -(-int(lens[b].max()) // 16) :] = 2**30
    got, _ = dsa_indexer_logits(
        qs, kc, None, None, None, block_table=stale, context_lens=lens, backend="sm90"
    )
    for r in range(B * next_n):
        n = int(lens.view(-1)[r])
        assert torch.equal(got[r, :n], ref[r, :n]), f"row {r}"
    # a table without slots: [1, 0] logits
    z, _ = dsa_indexer_logits(
        q[:1, :1, :4],
        kc,
        None,
        None,
        None,
        block_table=torch.zeros(1, 0, dtype=torch.int32, device="cuda"),
        context_lens=torch.zeros(1, 1, dtype=torch.int32, device="cuda"),
        backend="sm90",
    )
    assert z.shape == (1, 0)


def test_cuda_graph_capture():
    q, k, cu_q, cu_k, offs, st, en, w = _ragged_batch(
        [400, 112], [20000, 5000], ints=False
    )
    pq, kc, table, lens = _paged_batch(4, 4, 30000, ints=False)
    idx = torch.empty((512, K), dtype=torch.int32, device="cuda")
    pidx = torch.empty((16, K), dtype=torch.int32, device="cuda")
    ws = torch.empty(512 * logits_width(w) * 4, dtype=torch.uint8, device="cuda")

    def step():
        dsa_indexer_det_topk(
            q,
            k,
            None,
            cu_q,
            cu_k,
            top_k=K,
            q_causal_offsets=offs,
            ratio=4,
            max_seqlen_k=w,
            workspace_buffer=ws,
            indices=idx,
            return_scores=False,
            backend="sm90",
        )
        dsa_indexer_det_topk(
            pq,
            kc,
            None,
            None,
            None,
            top_k=K,
            block_table=table,
            context_lens=lens,
            indices=pidx,
            return_scores=False,
            backend="sm90",
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()
    torch.cuda.synchronize()
    eager, peager = idx.clone(), pidx.clone()
    idx.fill_(-5)
    pidx.fill_(-5)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        step()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(idx, eager) and torch.equal(pidx, peager)


def test_argument_errors():
    q, k, cu_q, cu_k, offs, st, en, w = _ragged_batch([64], [1000])
    wts = torch.ones(64, 4, device="cuda")
    with pytest.raises(ValueError, match="w=None"):
        dsa_indexer_det_topk(q, k, wts, cu_q, cu_k, top_k=K, backend="sm90")
    with pytest.raises(NotImplementedError, match="top_k=512"):
        dsa_indexer_det_topk(q, k, None, cu_q, cu_k, top_k=2048, backend="sm90")
    with pytest.raises(ValueError, match="softmax_scale"):
        dsa_indexer_det_topk(
            q, k, None, cu_q, cu_k, top_k=K, softmax_scale=0.1, backend="sm90"
        )
    with pytest.raises(ValueError, match="requires w"):
        dsa_indexer_det_topk(q, k, None, cu_q, cu_k, backend="sm120")
    with pytest.raises(ValueError, match="w=None"):
        dsa_indexer_logits(q, k, wts, st, en, max_row_keys=w, backend="sm90")
    with pytest.raises(ValueError, match="sm90"):
        dsa_indexer_logits(q, k, None, st, en, max_row_keys=w, backend="sm120")
    with pytest.raises(ValueError, match="max_row_keys"):
        dsa_indexer_logits(q, k, None, st, en, backend="sm90")
    # rows that overlap in memory
    shared = torch.empty(1, logits_width(w), device="cuda").expand(64, -1)
    with pytest.raises(ValueError, match="out must be"):
        dsa_indexer_logits(
            q, k, None, st, en, max_row_keys=w, out=shared, backend="sm90"
        )
    pq, kc, table, lens = _paged_batch(2, 1, 3000)
    pshared = torch.empty(1, table.shape[1] * 16, device="cuda").expand(2, -1)
    with pytest.raises(ValueError, match="out must be"):
        dsa_indexer_logits(
            pq,
            kc,
            None,
            None,
            None,
            block_table=table,
            context_lens=lens,
            out=pshared,
            backend="sm90",
        )
