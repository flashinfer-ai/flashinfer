# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""QSA stage-1 prefill top-k block indexer over flat BF16 or FP8 keys (SM107)
against an exact PyTorch reference and a tie-aware selection rule."""

from types import SimpleNamespace

import pytest
import torch

from flashinfer import qsa_prefill_topk_indexer
from flashinfer.qsa import (
    QSA_INDEXER_BLOCK_SIZE,
    QSA_INDEXER_BLOCK_TOPK,
    QSA_INDEXER_HEAD_DIM,
    QSA_INDEXER_NUM_HEADS,
    QSA_PREFILL_INDEXER_WIDTH,
)
from flashinfer.utils import get_compute_capability

CR = QSA_INDEXER_BLOCK_SIZE
BLOCK_TOPK = QSA_INDEXER_BLOCK_TOPK
WIDTH = QSA_PREFILL_INDEXER_WIDTH
# Selected blocks may score below the exact 512th-best score by at most this
# many float32 ulps of the row's score scale (sum_h |q_h| * max |key|).
TOL_ULPS = 16.0

SM107 = torch.cuda.is_available() and get_compute_capability(torch.device("cuda")) == (
    10,
    7,
)
pytestmark = pytest.mark.skipif(not SM107, reason="requires SM107 (Rubin)")


def make_inputs(prefix, extend, seed=0, device="cuda"):
    """One prefill call: request ``i`` has ``prefix[i]`` cached tokens and
    ``extend[i]`` new tokens. Keys of a request are one contiguous run."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos, starts, ends, seqs = [], [], [], []
    key_base = 0
    for p, e in zip(prefix, extend, strict=True):
        seq = p + e
        qpos = torch.arange(p, seq, dtype=torch.int64)
        n = torch.minimum((qpos + 1) // CR, torch.tensor(seq // CR))
        pos.append(qpos)
        starts.append(torch.full((e,), key_base, dtype=torch.int32))
        ends.append((key_base + n).to(torch.int32))
        seqs.append(torch.full((e,), seq, dtype=torch.int32))
        key_base += seq // CR
    rows = sum(extend)
    q = torch.randn(rows, QSA_INDEXER_NUM_HEADS, QSA_INDEXER_HEAD_DIM, generator=g)
    keys = torch.randn(key_base, 1, QSA_INDEXER_HEAD_DIM, generator=g)
    row_starts = torch.cat(starts).to(device)
    row_ends = torch.cat(ends).to(device)
    max_row_keys = int((row_ends - row_starts).max()) if rows else 0
    return (
        q.to(torch.bfloat16).to(device),
        keys.to(torch.bfloat16).to(device),
        row_starts,
        row_ends,
        torch.cat(pos).to(device),
        torch.cat(seqs).to(device),
        max_row_keys,
    )


def exact_scores(q_row, keys_row):
    """float64 scores of one row: BF16 products and their sums are exact."""
    return torch.relu(q_row.double() @ keys_row.double().T).sum(0)


def ref_qsa_prefill_topk_indexer(
    q, compressed_keys, row_starts, row_ends, query_positions, seq_lens, max_row_keys
):
    """Exact reference: float64 scores, stable descending top-512 (lower block
    index first among equal scores), x4 expansion, causal tail, -1 padding."""
    rows = q.shape[0]
    out = torch.full((rows, WIDTH), -1, dtype=torch.int32, device=q.device)
    keys = compressed_keys[:, 0]
    for r in range(rows):
        s, e = int(row_starts[r]), int(row_ends[r])
        n = e - s
        if n > BLOCK_TOPK:
            score = exact_scores(q[r], keys[s:e])
            blocks = torch.argsort(score, descending=True, stable=True)[:BLOCK_TOPK]
        else:
            blocks = torch.arange(n, device=q.device)
        kb = blocks.numel()
        tok = blocks[:, None] * CR + torch.arange(CR, device=q.device)
        out[r, : kb * CR] = tok.reshape(-1).to(torch.int32)
        pos, seq = int(query_positions[r]), int(seq_lens[r])
        tail_start = (pos + 1) // CR * CR
        tail = torch.arange(tail_start, min(pos + 1, seq), device=q.device)
        out[r, kb * CR : kb * CR + tail.numel()] = tail.to(torch.int32)
    return out


def check_selection(
    out, q, compressed_keys, row_starts, row_ends, query_positions, seq_lens
):
    """Tie-aware rule. Layout is exact; the block set may differ from the
    reference only among blocks within TOL_ULPS of the 512th-best score."""
    rows = q.shape[0]
    assert out.shape == (rows, WIDTH) and out.dtype == torch.int32
    keys = compressed_keys[:, 0]
    key_norm = keys.double().norm(dim=-1)
    for r in range(rows):
        s, e = int(row_starts[r]), int(row_ends[r])
        n = e - s
        kb = min(n, BLOCK_TOPK)
        pos, seq = int(query_positions[r]), int(seq_lens[r])
        tail_start = (pos + 1) // CR * CR
        tail = list(range(tail_start, min(pos + 1, seq)))
        row = out[r].tolist()
        head = torch.tensor(row[: kb * CR]).reshape(kb, CR)
        blocks = head[:, 0] // CR
        assert torch.equal(head, blocks[:, None] * CR + torch.arange(CR)), r
        assert row[kb * CR : kb * CR + len(tail)] == tail, r
        assert all(v == -1 for v in row[kb * CR + len(tail) :]), r
        assert blocks.unique().numel() == kb, f"row {r}: duplicate block"
        assert kb == 0 or (int(blocks.min()) >= 0 and int(blocks.max()) < n), r
        if n <= BLOCK_TOPK:
            continue
        score = exact_scores(q[r], keys[s:e]).cpu()
        kth = torch.topk(score, BLOCK_TOPK).values[-1]
        scale = float(q[r].double().norm(dim=-1).sum() * key_norm[s:e].max())
        tol = TOL_ULPS * 2.0**-24 * scale
        assert float(score[blocks].min()) >= float(kth) - tol, f"row {r}: weak block"
        picked = torch.zeros(n, dtype=torch.bool)
        picked[blocks] = True
        assert not bool((~picked & (score > kth + tol)).any()), f"row {r}: missed"


LAYOUTS = [
    ((0,), (1,)),
    ((0,), (3,)),
    ((0,), (2051,)),  # every row fits the budget
    ((0,), (2056,)),  # 512/513 boundary
    ((0,), (5000,)),
    ((2044,), (9,)),  # prefix crossing the boundary
    ((4099,), (777,)),
    ((40000,), (3000,)),  # long cached prefix
    ((0, 0), (100, 4000)),
    ((30000, 0, 9), (900, 2500, 1)),  # mixed prefix / no prefix
    ((0,) * 64, (70,) * 64),
    ((4096,) * 8, (300,) * 8),
]


@pytest.mark.parametrize("prefix,extend", LAYOUTS)
def test_correctness(prefix, extend):
    inp = make_inputs(prefix, extend, seed=len(prefix) + sum(extend))
    out = qsa_prefill_topk_indexer(*inp, backend="specialized")
    check_selection(out, *inp[:6])


def test_rows_within_budget_match_reference_exactly():
    """Rows with at most 512 visible blocks have no selection freedom."""
    inp = make_inputs((0, 1000), (2051, 1051), seed=1)
    out = qsa_prefill_topk_indexer(*inp, backend="specialized")
    assert torch.equal(out, ref_qsa_prefill_topk_indexer(*inp))


def test_well_separated_scores_match_reference_set():
    """With distinct keys scaled apart, the selected block set is unique."""
    inp = list(make_inputs((0,), (4000,), seed=2))
    n = inp[1].shape[0]
    q = torch.zeros_like(inp[0])
    q[:, :, 0] = 1.0
    keys = torch.zeros_like(inp[1])
    keys[:, 0, 0] = (torch.randperm(n, device=keys.device) + 1).to(keys.dtype) / 8
    inp[0], inp[1] = q, keys
    out = qsa_prefill_topk_indexer(*inp, backend="specialized")
    ref = ref_qsa_prefill_topk_indexer(*inp)
    assert torch.equal(out[:, 2048:], ref[:, 2048:])
    got = out[:, :2048].reshape(-1, BLOCK_TOPK, CR).sort(dim=1).values
    want = ref[:, :2048].reshape(-1, BLOCK_TOPK, CR).sort(dim=1).values
    assert torch.equal(got, want)


def test_preallocated_out_and_determinism():
    inp = make_inputs((6000,), (2600,), seed=7)
    out = torch.full((inp[0].shape[0], WIDTH), 123, dtype=torch.int32, device="cuda")
    ret = qsa_prefill_topk_indexer(*inp, out=out, backend="specialized")
    assert ret.data_ptr() == out.data_ptr()
    check_selection(out, *inp[:6])
    again = qsa_prefill_topk_indexer(*inp, backend="specialized")
    assert torch.equal(out, again)  # bitwise repeatable, every element written


def test_inputs_not_modified():
    inp = make_inputs((3000, 0), (1500, 2500), seed=8)
    saved = [t.clone() for t in inp[:6]]
    qsa_prefill_topk_indexer(*inp, backend="specialized")
    for before, after in zip(saved, inp[:6], strict=True):
        assert torch.equal(before.view(torch.uint8), after.view(torch.uint8))


def assert_lowest_blocks_selected(out, row_starts, row_ends):
    """Every row holds exactly its ``min(n, 512)`` lowest block indices, the
    documented choice when all of its visible blocks score the same."""
    kept = (row_ends - row_starts).clamp(max=BLOCK_TOPK).long()
    slot = torch.arange(BLOCK_TOPK, device=out.device).expand(out.shape[0], -1)
    valid = slot < kept[:, None]
    blocks = torch.div(out[:, : BLOCK_TOPK * CR : CR], CR, rounding_mode="floor")
    got = torch.where(valid, blocks.long(), BLOCK_TOPK).sort(dim=1).values
    assert torch.equal(got, torch.where(valid, slot, BLOCK_TOPK))


def test_ties_keep_lower_block_indices_and_are_repeatable():
    """Identical keys: every visible block of a row scores the same, so the
    lower block indices are kept, and the output is repeatable."""
    inp = list(make_inputs((0,), (2600,), seed=3))
    inp[1] = inp[1][:1].expand_as(inp[1]).contiguous()
    out = qsa_prefill_topk_indexer(*inp, backend="specialized")
    check_selection(out, *inp[:6])
    assert_lowest_blocks_selected(out, inp[2], inp[3])
    assert torch.equal(out, qsa_prefill_topk_indexer(*inp, backend="specialized"))


def test_zero_scores():
    """relu-sum scores that are exactly zero tie on every block, so the lower
    block indices are kept."""
    inp = list(make_inputs((0,), (2404,), seed=11))
    inp[0] = (-inp[0].float().abs()).to(torch.bfloat16)
    inp[1] = inp[1].float().abs().to(torch.bfloat16)
    out = qsa_prefill_topk_indexer(*inp, backend="specialized")
    check_selection(out, *inp[:6])
    assert_lowest_blocks_selected(out, inp[2], inp[3])


FP8 = torch.float8_e4m3fn


def to_fp8(inp):
    """The same call with q and keys stored as FP8 (e4m3), and the BF16
    tensors holding exactly those stored values."""
    fp8 = list(inp)
    fp8[0] = inp[0].float().clamp(-448.0, 448.0).to(FP8)
    fp8[1] = inp[1].float().clamp(-448.0, 448.0).to(FP8)
    wide = list(inp)
    wide[0] = fp8[0].to(torch.bfloat16)
    wide[1] = fp8[1].to(torch.bfloat16)
    return fp8, wide


def test_fp8_widening_is_exact():
    """Every finite e4m3 code widens to the BF16 value it encodes."""
    codes = torch.arange(256, dtype=torch.uint8, device="cuda")
    finite = (codes & 0x7F) != 0x7F
    sign = 1.0 - 2.0 * (codes >> 7).float()
    exp = ((codes >> 3) & 0xF).float()
    mant = (codes & 0x7).float()
    value = torch.where(
        exp == 0,
        mant / 8.0 * 2.0**-6,
        (1.0 + mant / 8.0) * torch.pow(torch.tensor(2.0, device="cuda"), exp - 7.0),
    )
    widened = codes.view(FP8).to(torch.bfloat16).float()
    assert torch.equal(widened[finite], (sign * value)[finite])


@pytest.mark.parametrize(
    "prefix,extend",
    [((0,), (2404,)), ((20000,), (700,)), ((9000, 0, 300), (40, 900, 1100))],
)
def test_fp8_inputs(prefix, extend):
    """FP8 queries and keys select exactly what the BF16 tensors holding the
    same values select, and satisfy the selection rule on those values."""
    fp8, wide = to_fp8(make_inputs(prefix, extend, seed=31 + len(prefix)))
    out = qsa_prefill_topk_indexer(*fp8, backend="specialized")
    assert torch.equal(out, qsa_prefill_topk_indexer(*wide, backend="specialized"))
    check_selection(out, *wide[:6])
    assert fp8[0].dtype == FP8 and fp8[1].dtype == FP8


def test_fp8_cuda_graph_replay_and_unaligned_view():
    fp8, wide = to_fp8(make_inputs((5000,), (3000,), seed=33))
    # FP8 inputs are widened into fresh buffers, so a storage-offset view is fine.
    flat = torch.zeros(fp8[1].numel() + 1, dtype=FP8, device="cuda")
    fp8[1] = flat[1:].view_as(fp8[1]).copy_(fp8[1])
    eager = qsa_prefill_topk_indexer(*fp8, backend="specialized").clone()
    check_selection(eager, *wide[:6])
    out = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qsa_prefill_topk_indexer(*fp8, out=out, backend="specialized")
    out.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_fp8_rows_within_budget_skip_widening(monkeypatch):
    """With max_row_keys <= 512 nothing is scored, so FP8 inputs are not
    widened: the native runner receives zero-copy byte views of the caller's
    storage (a storage-offset view included) and the output is the
    reference's. Above the budget it receives BF16 copies."""
    from flashinfer.experimental.qsa_prefill_topk_indexer import backend

    module = backend._get_qsa_prefill_topk_indexer_module()
    seen = []

    def run(selected, q, compressed_keys, *rest):
        seen.append((q, compressed_keys))
        return module.run(selected, q, compressed_keys, *rest)

    monkeypatch.setattr(
        backend,
        "_get_qsa_prefill_topk_indexer_module",
        lambda: SimpleNamespace(run=run, scratch_bytes=module.scratch_bytes),
    )
    fp8, wide = to_fp8(make_inputs((0, 1000), (2051, 1051), seed=35))
    assert fp8[6] <= BLOCK_TOPK
    flat = torch.zeros(fp8[1].numel() + 1, dtype=FP8, device="cuda")
    fp8[1] = flat[1:].view_as(fp8[1]).copy_(fp8[1])
    out = qsa_prefill_topk_indexer(*fp8, backend="specialized")
    assert torch.equal(out, ref_qsa_prefill_topk_indexer(*wide))
    for passed, given in zip(seen.pop(), fp8[:2], strict=True):
        assert passed.dtype == torch.uint8 and passed.shape == given.shape
        assert passed.data_ptr() == given.data_ptr()  # no copy

    fp8, _ = to_fp8(make_inputs((0,), (2056,), seed=36))
    assert fp8[6] > BLOCK_TOPK
    qsa_prefill_topk_indexer(*fp8, backend="specialized")
    for passed, given in zip(seen.pop(), fp8[:2], strict=True):
        assert passed.dtype == torch.bfloat16
        assert passed.data_ptr() != given.data_ptr()


def test_mixed_dtypes_are_rejected():
    fp8, wide = to_fp8(make_inputs((0,), (600,), seed=34))
    with pytest.raises(ValueError, match="both be"):
        qsa_prefill_topk_indexer(fp8[0], *wide[1:])
    with pytest.raises(ValueError, match="both be"):
        qsa_prefill_topk_indexer(wide[0], fp8[1], *wide[2:])


def test_cuda_graph_replay():
    inp = make_inputs((5000,), (3000,), seed=12)
    eager = qsa_prefill_topk_indexer(*inp, backend="specialized").clone()
    out = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qsa_prefill_topk_indexer(*inp, out=out, backend="specialized")
    out.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_out_overlapping_an_input_is_rejected():
    inp = list(make_inputs((0,), (2600,), seed=13))
    rows = inp[0].shape[0]
    backing = torch.zeros(rows * WIDTH + 8, dtype=torch.int32, device="cuda")
    out = backing[: rows * WIDTH].view(rows, WIDTH)
    aliased = backing[:rows]
    aliased.copy_(inp[2])
    inp[2] = aliased
    with pytest.raises(ValueError, match="share storage"):
        qsa_prefill_topk_indexer(*inp, out=out, backend="specialized")


def test_misaligned_views_are_rejected():
    """Storage-offset views that break the kernel's 16-byte loads and stores
    must fail in Python, before anything is launched."""
    inp = list(make_inputs((0,), (600,), seed=15))
    rows = inp[0].shape[0]
    backing = torch.zeros((rows + 1, WIDTH), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="16-byte aligned"):
        qsa_prefill_topk_indexer(*inp, out=backing[1:], backend="specialized")
    flat = torch.zeros(inp[0].numel() + 1, dtype=torch.bfloat16, device="cuda")
    bad = list(inp)
    bad[0] = flat[1:].view_as(inp[0]).copy_(inp[0])
    with pytest.raises(ValueError, match="16-byte aligned"):
        qsa_prefill_topk_indexer(*bad, backend="specialized")
    # The device is still usable afterwards.
    check_selection(qsa_prefill_topk_indexer(*inp, backend="specialized"), *inp[:6])


def test_input_validation():
    inp = list(make_inputs((0,), (600,), seed=14))
    bad = list(inp)
    bad[0] = inp[0].float()
    with pytest.raises(ValueError, match="bfloat16"):
        qsa_prefill_topk_indexer(*bad)
    bad = list(inp)
    bad[4] = inp[4].to(torch.int32)
    with pytest.raises(ValueError, match="query_positions"):
        qsa_prefill_topk_indexer(*bad)
    bad = list(inp)
    bad[2] = inp[2][:-1]
    with pytest.raises(ValueError, match="row_starts"):
        qsa_prefill_topk_indexer(*bad)
    bad = list(inp)
    bad[6] = inp[1].shape[0] + 1
    with pytest.raises(ValueError, match="max_row_keys"):
        qsa_prefill_topk_indexer(*bad)
    with pytest.raises(ValueError, match="backend"):
        qsa_prefill_topk_indexer(*inp, backend="fa2")


def test_lazy_negative_views_are_rejected():
    """A lazy negative view is contiguous and aligned, but its storage holds
    the opposite sign, and the kernel reads storage. Every input and a
    caller-provided out are rejected on the host."""
    inp = list(make_inputs((0,), (2056,), seed=14))
    names = (
        "q",
        "compressed_keys",
        "row_starts",
        "row_ends",
        "query_positions",
        "sequence_lengths_for_rows",
    )
    for i, name in enumerate(names):
        bad = list(inp)
        bad[i] = torch._neg_view(-inp[i])  # same values, negated storage
        assert bad[i].is_neg() and torch.equal(bad[i], inp[i])
        for backend in ("auto", "specialized"):
            with pytest.raises(ValueError, match=f"{name} must not be a lazy negative"):
                qsa_prefill_topk_indexer(*bad, backend=backend)
    out = torch._neg_view(
        torch.zeros((inp[0].shape[0], WIDTH), dtype=torch.int32, device="cuda")
    )
    with pytest.raises(ValueError, match="out must not be a lazy negative"):
        qsa_prefill_topk_indexer(*inp, out=out, backend="specialized")


def test_kill_switch_never_dispatches(monkeypatch):
    """FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 must never dispatch the
    specialized kernel; with no other implementation of this contract the
    call raises NotImplementedError and records the reason."""
    from flashinfer import qsa as qsa_mod

    inp = make_inputs((0,), (64,), seed=9)
    monkeypatch.setenv("FLASHINFER_SPECIALIZED_KERNEL_DISABLE", "1")
    reasons = qsa_mod.qsa_prefill_topk_indexer_fallback_reasons
    reasons.clear()
    stats = qsa_mod.qsa_prefill_topk_indexer_dispatch_stats["specialized"]
    for backend in ("auto", "specialized"):
        with pytest.raises(NotImplementedError, match="DISABLE"):
            qsa_prefill_topk_indexer(*inp, backend=backend)
    assert len(reasons) == 2 and all("DISABLE" in r for r in reasons)
    assert qsa_mod.qsa_prefill_topk_indexer_dispatch_stats["specialized"] == stats


def test_fallback_history_is_bounded(monkeypatch):
    """Refusals are an ordinary serving event: only the most recent reasons are
    retained, while every raised error still carries its own reason."""
    from flashinfer import qsa as qsa_mod

    inp = make_inputs((0,), (64,), seed=9)
    monkeypatch.setenv("FLASHINFER_SPECIALIZED_KERNEL_DISABLE", "1")
    reasons = qsa_mod.qsa_prefill_topk_indexer_fallback_reasons
    limit = qsa_mod.QSA_PREFILL_TOPK_INDEXER_FALLBACK_HISTORY
    for _ in range(limit + 8):
        with pytest.raises(NotImplementedError, match="DISABLE"):
            qsa_prefill_topk_indexer(*inp)
    assert len(reasons) == limit


def test_dispatch_stats_recorded():
    from flashinfer import qsa as qsa_mod

    inp = make_inputs((0,), (64,), seed=10)
    before = qsa_mod.qsa_prefill_topk_indexer_dispatch_stats["specialized"]
    qsa_prefill_topk_indexer(*inp, backend="specialized")
    assert qsa_mod.qsa_prefill_topk_indexer_dispatch_stats["specialized"] == before + 1


def longest_request_rows(prefix, extend):
    """Rows of the request with the most compressed blocks (host lengths)."""
    blocks = [(p + e) // CR for p, e in zip(prefix, extend, strict=True)]
    return max(e for b, e in zip(blocks, extend, strict=True) if b == max(blocks))


def test_auto_gate():
    """backend="auto" dispatches only inside the measured gate (no row with more
    than 512 visible blocks, or at least 512 rows in the request with the
    longest context, a count the caller passes); outside it the call raises and
    records why, while an explicit "specialized" request still runs."""
    from flashinfer import qsa as qsa_mod

    stats = qsa_mod.qsa_prefill_topk_indexer_dispatch_stats
    # Inside: many rows on a long context, few rows on a short context, a long
    # request with enough rows next to uncached ones or next to a request with
    # a cached prefix, and uncached requests only.
    for prefix, extend in (
        ((30000,), (600,)),
        ((1024,), (64,)),
        ((30000, 0), (600, 900)),
        ((30000, 8000), (600, 600)),
        ((0, 0, 0), (2400, 2400, 300)),
    ):
        inp = make_inputs(prefix, extend, seed=21)
        before = stats["specialized"]
        out = qsa_prefill_topk_indexer(
            *inp, longest_request_rows=longest_request_rows(prefix, extend)
        )
        assert stats["specialized"] == before + 1
        assert torch.equal(out, qsa_prefill_topk_indexer(*inp, backend="specialized"))
    # Inside without the count: no row sees more than 512 blocks.
    inp = make_inputs((1024,), (64,), seed=21)
    before = stats["specialized"]
    qsa_prefill_topk_indexer(*inp)
    assert stats["specialized"] == before + 1
    # Outside: few rows on a longer context, including just past the bound, and
    # many rows in total of which the long-context request has few.
    for prefix, extend in (((2048,), (511,)), ((30000, 0), (64, 2000))):
        with pytest.raises(NotImplementedError, match="auto gate"):
            qsa_prefill_topk_indexer(
                *make_inputs(prefix, extend, seed=23),
                longest_request_rows=longest_request_rows(prefix, extend),
            )
    # Outside: rows can see more than 512 blocks and the count is not given. It
    # cannot be derived: the second request here is shorter than one block, so
    # it adds a row and no keys, and the long request has 511 rows of the 512.
    for prefix, extend in (((30000,), (600,)), ((30000, 0), (511, 1))):
        with pytest.raises(NotImplementedError, match="longest_request_rows"):
            qsa_prefill_topk_indexer(*make_inputs(prefix, extend, seed=24))

    # FP8 inputs need 1024 rows of the longest request instead of 512.
    fp8, _ = to_fp8(make_inputs((30000,), (600,), seed=25))
    with pytest.raises(NotImplementedError, match="auto gate"):
        qsa_prefill_topk_indexer(*fp8, longest_request_rows=600)
    fp8, wide = to_fp8(make_inputs((30000,), (1024,), seed=26))
    before = stats["specialized"]
    out = qsa_prefill_topk_indexer(*fp8, longest_request_rows=1024)
    assert stats["specialized"] == before + 1
    check_selection(out, *wide[:6])

    inp = make_inputs((30000,), (64,), seed=22)
    reasons = qsa_mod.qsa_prefill_topk_indexer_fallback_reasons
    reasons.clear()
    before = stats["specialized"]
    with pytest.raises(NotImplementedError, match="auto gate"):
        qsa_prefill_topk_indexer(*inp, longest_request_rows=64)
    assert len(reasons) == 1 and "auto gate" in reasons[0]
    assert stats["specialized"] == before
    out = qsa_prefill_topk_indexer(*inp, backend="specialized")
    check_selection(out, *inp[:6])


def test_auto_gate_rule():
    from flashinfer.experimental.qsa_prefill_topk_indexer.backend import (
        auto_gate_reason,
    )

    # (rows, num_keys, max_row_keys, longest_request_rows) -> inside
    cases = [
        ((512, 20000, 20000, 512), True),
        ((511, 20000, 20000, 511), False),
        ((64, 512, 512), True),  # no row above 512 blocks: no count needed
        ((100000, 400000, 512), True),
        ((600, 100, 100, 0), True),
        ((1500, 7650 + 225, 7650, 600), True),  # 600 long rows + 900 uncached rows
        ((2064, 7516 + 500, 7516, 64), False),  # 64 long rows + 2000 uncached rows
        ((1200, 7650 + 2150, 7650, 600), True),  # second request has a prefix
        ((1500, 7650 + 225, 7650, 511), False),
        ((24000, 6000, 2000, 8000), True),  # three uncached requests
        # Rows can see more than 512 blocks and the count is not given.
        ((512, 20000, 20000), False),
        ((24000, 6000, 2000), False),
        ((512, 639, 639), False),  # 511 long rows + 1 row of a blockless request
    ]
    for args, inside in cases:
        assert (auto_gate_reason(*args) is None) == inside, args
    # FP8 inputs: 1024 rows of the longest request instead of 512.
    for args, inside in [
        ((1024, 20000, 20000, 1024), True),
        ((1023, 20000, 20000, 1023), False),
        ((64, 512, 512), True),
        ((1500, 7650 + 225, 7650, 600), False),  # 600 long rows + 900 uncached rows
        ((1300, 7650 + 2150, 7650, 1024), True),
        ((1024, 20000, 20000), False),
    ]:
        assert (auto_gate_reason(*args, fp8=True) is None) == inside, args


def test_auto_gate_longest_request_rows():
    """The count is validated against the row count of the call."""
    inp = make_inputs((30000, 8000), (600, 600), seed=24)
    with pytest.raises(ValueError, match="longest_request_rows"):
        qsa_prefill_topk_indexer(*inp, longest_request_rows=1201)
    with pytest.raises(ValueError, match="longest_request_rows"):
        qsa_prefill_topk_indexer(*inp, longest_request_rows=True)
