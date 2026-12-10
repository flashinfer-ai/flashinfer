# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""SM107 H96 sparse MLA kernel behind BatchSparseMLADecodePagedTSWrapper.

Plans with 96 heads, D576 E4M3 Q, a native E4M3 pool and an explicit
``softmax_rescale_threshold_log2`` use it for launches of at least four rows per
SM. Its tests live apart from test_attention_ts_sparse_mla.py so an SM107 lane can
run them without Triton (that module prepares indices with Triton kernels).
"""

import pytest
import torch

pytest.importorskip("cutlass", minversion="4.8.0")
from flashinfer.attention.prims_ts import (
    BatchSparseMLADecodePagedTSWrapper,
    MLAAttentionTuning,
    batch_sparse_mla_decode_with_paged_kv_cache,
    get_prims_ts_sparse_mla_decode_workspace_size,
)
from flashinfer.attention.prims_ts.variants.mla_decode import rubin_h96_sparse
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) != (10, 7)
    or not rubin_h96_sparse.rubin_h96_compile_target_ok(),
    reason="Requires SM107 (Rubin) and a CuTe DSL targeting sm_107a",
)

H, D, DV = 96, 576, 512
FP8 = torch.float8_e4m3fn
T4 = MLAAttentionTuning(softmax_rescale_threshold_log2=4.0)


@pytest.fixture
def launches(monkeypatch):
    """Counts H96 kernel launches (any wrapper)."""
    calls = []
    original = rubin_h96_sparse.RubinH96SparseRunner.__call__

    def counting(self, *args):
        calls.append(args[-1])
        return original(self, *args)

    monkeypatch.setattr(rubin_h96_sparse.RubinH96SparseRunner, "__call__", counting)
    return calls


@pytest.fixture
def force_h96(monkeypatch):
    """Use the H96 kernel for launches of any size (documented test hook)."""
    monkeypatch.setattr(rubin_h96_sparse, "ROW_THRESHOLD_OVERRIDE", 1)


def _threshold():
    device = torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return rubin_h96_sparse.row_threshold(sms)


def _reference(q, pool, indices, lengths, softmax_scale, output_scale, headroom=4.0):
    """FP64 attention over each row's live, non-negative indices and an E4M3-P bound.

    The kernel stores each probability as E4M3 (relative error <= 2**-4) at
    ``448 * 2**-headroom`` relative to its anchor, so values below 2**-10 of that
    scale may flush. Empty rows give exactly 0.
    """
    rows = q.shape[0]
    p_scale = 448.0 * 2.0**-headroom
    out = torch.zeros(rows, H, DV, dtype=torch.float64, device=q.device)
    bound = torch.zeros_like(out)
    kv_all = pool.double()
    for r in range(rows):
        sel = indices[r, : int(lengths[r])]
        sel = sel[sel >= 0].long()
        if sel.numel() == 0:
            continue
        kv = kv_all[sel]
        weights = ((q[r].double() @ kv.T) * softmax_scale).softmax(-1)
        v = kv[:, :DV]
        out[r] = (weights @ v) * output_scale
        bound[r] = (
            output_scale
            * (
                (2**-4 + 3 * 2**-8 + 1e-5) * (weights @ v.abs())
                + (2**-10 / p_scale) * weights.amax(-1, keepdim=True) * v.abs().sum(0)
            )
            + 1e-6
        )
    return out, bound


def _check(out, expected, indices, lengths):
    ref, bound = expected
    out = out.double()
    assert bool(torch.isfinite(out).all())
    empty = torch.tensor(
        [
            bool((indices[r, : int(lengths[r])] < 0).all())
            for r in range(indices.shape[0])
        ],
        device=out.device,
    )
    assert bool((~empty).any())
    assert int(torch.count_nonzero(out[empty])) == 0
    excess = ((out - ref).abs() - bound).max().item()
    assert excess <= 0, excess


def _inputs(rows, topk, pool_rows, seed, row_stride=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, H, D, device="cuda", generator=g).to(FP8)
    pool = torch.randn(pool_rows, D, device="cuda", generator=g).to(FP8)
    width = row_stride or topk
    storage = torch.randint(
        pool_rows, (rows, width), device="cuda", dtype=torch.int32, generator=g
    )
    indices = storage[:, :topk]
    indices[min(1, rows - 1), ::5] = -1
    if rows > 2:
        indices[2].fill_(-1)
    lengths = torch.randint(
        topk + 1, (rows,), device="cuda", dtype=torch.int32, generator=g
    )
    # Row 1 keeps one live key behind a hole; row 2 is empty (and all holes).
    special = torch.tensor([topk, 2, 0, 1, topk - 1, topk], device="cuda")
    lengths[: min(rows, 6)] = special[:rows].clamp(max=topk).to(torch.int32)
    return q, pool, indices, lengths


def _plan_args(rows, topk, packed, softmax_scale, output_scale, tuning, **kwargs):
    args = ("cuda", 1 if packed else rows, H)
    options = dict(
        max_topk=topk,
        max_q_len=rows if packed else 1,
        packed_query=packed,
        q_dtype=FP8,
        qk_rope_head_dim=64,
        kv_cache_format="native",
        softmax_scale=softmax_scale,
        output_scale=output_scale,
        tuning=tuning,
        **kwargs,
    )
    return args, options


def _plan(
    rows, topk, *, packed, softmax_scale=0.0625, output_scale=0.5, tuning=T4, **kwargs
):
    args, options = _plan_args(
        rows, topk, packed, softmax_scale, output_scale, tuning, **kwargs
    )
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(*args, **options)
    options.pop("compile", None)
    assert get_prims_ts_sparse_mla_decode_workspace_size(*args, **options) == (
        w.workspace_size_bytes
    )
    return w


@pytest.mark.parametrize(
    "rows,topk,packed,row_stride",
    [
        (3, 320, False, None),
        (1, 33, True, None),
        (64, 100, True, 128),
        (40, 2048, False, None),
        # At the row threshold the plan dispatches without forcing; the row
        # counter balances the CTAs.
        (0, 2048, True, None),
    ],
)
def test_rubin_h96_matches_reference(
    rows, topk, packed, row_stride, launches, monkeypatch
):
    if rows:
        monkeypatch.setattr(rubin_h96_sparse, "ROW_THRESHOLD_OVERRIDE", 1)
    rows = rows or _threshold() + 7
    q, pool, indices, lengths = _inputs(rows, topk, 3 * topk + 5, 7, row_stride)
    w = _plan(rows, topk, packed=packed)
    query = q if packed else q.view(rows, 1, H, D)
    qo_indptr = (
        torch.tensor([0, rows], device="cuda", dtype=torch.int32) if packed else None
    )
    out = w.run(query, pool, indices, lengths, qo_indptr=qo_indptr)
    assert launches == [rows]
    ref = _reference(q, pool.float(), indices, lengths, 0.0625, 0.5)
    _check(out.view(rows, H, DV), ref, indices, lengths)


def test_rubin_h96_headroom_8(force_h96, launches):
    """T binades of headroom quantize P at 448 * 2**-T, as on the generic schedules."""
    rows, topk = 50, 1024
    q, pool, indices, lengths = _inputs(rows, topk, 2048, 9)
    tuning = MLAAttentionTuning(softmax_rescale_threshold_log2=8.0)
    w = _plan(rows, topk, packed=True, tuning=tuning)
    qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = w.run(q, pool, indices, lengths, qo_indptr=qo_indptr)
    assert launches == [rows]
    ref = _reference(q, pool.float(), indices, lengths, 0.0625, 0.5, headroom=8.0)
    _check(out, ref, indices, lengths)


def test_rubin_h96_many_short_rows(launches):
    """Rows of 0-2 tiles let softmax finish the next row before the epilogue has read
    this one's normalization; repeated launches must stay exact and identical."""
    rows, topk = 6 * _threshold() + 5, 128
    q, pool, indices, lengths = _inputs(rows, topk, 4096, 13)
    w = _plan(rows, topk, packed=True)
    qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = torch.empty(rows, H, DV, device="cuda", dtype=torch.bfloat16)
    w.run(q, pool, indices, lengths, qo_indptr=qo_indptr, out=out)
    first = out.clone()
    for _ in range(4):
        w.run(q, pool, indices, lengths, qo_indptr=qo_indptr, out=out, validate=False)
        assert torch.equal(out.view(torch.int16), first.view(torch.int16))
    assert len(launches) == 5
    sample = torch.arange(0, rows, 7, device="cuda")
    ref = _reference(
        q[sample], pool.float(), indices[sample], lengths[sample], 0.0625, 0.5
    )
    _check(out[sample], ref, indices[sample], lengths[sample])


def test_rubin_h96_small_launches_keep_generic(launches):
    """A row-capacity plan uses the H96 kernel only from four rows per SM."""
    capacity, topk = _threshold() + 8, 256
    q, pool, indices, lengths = _inputs(capacity, topk, 1024, 5)
    w = _plan(capacity, topk, packed=True)
    for rows, expected in ((8, []), (capacity, [capacity])):
        launches.clear()
        qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
        out = w.run(q[:rows], pool, indices[:rows], lengths[:rows], qo_indptr=qo_indptr)
        assert launches == expected
        ref = _reference(
            q[:rows], pool.float(), indices[:rows], lengths[:rows], 0.0625, 0.5
        )
        _check(out, ref, indices[:rows], lengths[:rows])


def test_rubin_h96_caller_lse_keeps_generic(launches):
    """A caller-provided LSE buffer is filled by the generic schedule."""
    rows, topk = _threshold() + 3, 256
    q, pool, indices, lengths = _inputs(rows, topk, 1024, 4)
    w = _plan(rows, topk, packed=True)
    qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    ref = _reference(q, pool.float(), indices, lengths, 0.0625, 0.5)
    lse = torch.empty(rows, H, device="cuda", dtype=torch.float32)
    out = w.run(q, pool, indices, lengths, qo_indptr=qo_indptr, lse=lse)
    _check(out, ref, indices, lengths)
    assert launches == []
    w.run(q, pool, indices, lengths, qo_indptr=qo_indptr)
    assert launches == [rows]


def test_rubin_h96_one_shot_paged_pool(launches):
    """The eager helper takes the same dispatch; a paged [pages, page, 576] pool is flattened."""
    rows, topk = _threshold() + 3, 256
    q, pool, indices, lengths = _inputs(rows, topk, 4 * 64, 3)
    pages = pool.view(4, 64, D)
    qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = batch_sparse_mla_decode_with_paged_kv_cache(
        q,
        pages,
        indices,
        lengths,
        qo_indptr=qo_indptr,
        softmax_scale=0.0625,
        output_scale=0.5,
        tuning=T4,
    )
    assert launches == [rows]
    ref = _reference(q, pool.float(), indices, lengths, 0.0625, 0.5)
    _check(out, ref, indices, lengths)


def test_rubin_h96_graph_replay(force_h96):
    rows, topk = 300, 512
    q, pool, indices, lengths = _inputs(rows, topk, 2048, 11)
    w = _plan(rows, topk, packed=True)
    # A workspace shared with other plans may hold anything in the counter word.
    counter = w.state["buffers"]["rubin_h96_counter"]
    qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = torch.empty(rows, H, DV, device="cuda", dtype=torch.bfloat16)

    def run():
        w.run(q, pool, indices, lengths, qo_indptr=qo_indptr, out=out, validate=False)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for changed in (False, True):
        if changed:
            q.copy_((q.float() * -0.5).to(FP8))
            indices.copy_(indices.roll(1, dims=0))
            lengths.copy_(lengths.roll(3))
        counter.fill_(12345)
        graph.replay()
        first = out.clone()
        graph.replay()
        assert torch.equal(out.view(torch.int16), first.view(torch.int16))
        ref = _reference(q, pool.float(), indices, lengths, 0.0625, 0.5)
        _check(out, ref, indices, lengths)


def test_rubin_h96_graphs_alternate_kernels(launches):
    """Graphs captured below and above the row threshold on one plan replay in turn."""
    capacity, topk = _threshold() + 16, 384
    q, pool, indices, lengths = _inputs(capacity, topk, 2048, 17)
    w = _plan(capacity, topk, packed=True)
    small = 16
    graphs, outs = [], []
    for rows in (small, capacity):
        qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
        out = torch.empty(rows, H, DV, device="cuda", dtype=torch.bfloat16)

        def run(rows=rows, qo_indptr=qo_indptr, out=out):
            w.run(
                q[:rows],
                pool,
                indices[:rows],
                lengths[:rows],
                qo_indptr=qo_indptr,
                out=out,
                validate=False,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graphs.append(graph)
        outs.append(out)
    # Warmup and capture: only the graph at or above the threshold holds the H96 kernel.
    assert launches == [capacity, capacity]
    for step in range(4):
        if step == 2:
            q.copy_((q.float() * 0.75).to(FP8))
            lengths.copy_(lengths.roll(5))
        graphs[step % 2].replay()
        graphs[(step + 1) % 2].replay()
        for rows, out in zip((small, capacity), outs, strict=True):
            ref = _reference(
                q[:rows], pool.float(), indices[:rows], lengths[:rows], 0.0625, 0.5
            )
            _check(out, ref, indices[:rows], lengths[:rows])


def test_rubin_h96_extreme_scales(force_h96, launches):
    q = torch.ones(1, H, D, device="cuda")
    # Heads 0 and 1 score +578 and -578 against pool row 0.
    q[0, 0, 0] = 3
    q[0, 1] = -q[0, 0]
    q = q.to(FP8)
    pool = torch.ones(2, D, device="cuda").to(FP8)
    indices = torch.full((1, 128), -1, dtype=torch.int32, device="cuda")
    indices[0, 64] = 0
    lengths = torch.tensor([128], dtype=torch.int32, device="cuda")
    qo_indptr = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    # A large score scale: the anchor is kept in dot-product units, so one live key
    # still has weight exactly one.
    w = _plan(1, 128, packed=True, softmax_scale=2.0**24, output_scale=1.0)
    out = w.run(q, pool, indices, lengths, qo_indptr=qo_indptr)
    torch.testing.assert_close(
        out.float(), torch.ones_like(out.float()), rtol=0, atol=0
    )
    # Output scales whose ``scale / sum`` would leave the normal range keep the generic
    # schedule; a normal override on the same plan runs the H96 kernel again.
    pool.fill_(128)
    indices.fill_(0)
    w = _plan(1, 128, packed=True, softmax_scale=0.03125, output_scale=2.0**-140)
    out = w.run(q, pool, indices, lengths, qo_indptr=qo_indptr)
    assert bool(torch.isfinite(out.float()).all())
    assert launches == [1]
    out = w.run(q, pool, indices, lengths, qo_indptr=qo_indptr, output_scale=0.5)
    torch.testing.assert_close(out.float(), torch.full_like(out.float(), 64.0))
    assert launches == [1, 1]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tuning=None),
        dict(tuning=MLAAttentionTuning(softmax_rescale_threshold_log2=0.0)),
        dict(softmax_scale=torch.tensor([0.0625], device="cuda")),
        dict(return_lse=True),
        dict(use_attention_sinks=True),
        dict(max_extra_topk=64),
        dict(topk=4096),
        dict(rows="below"),
    ],
)
def test_rubin_h96_ineligible_plans_keep_generic_dispatch(kwargs):
    rows = kwargs.pop("rows", _threshold())
    rows = _threshold() - 1 if rows == "below" else rows
    topk = kwargs.pop("topk", 256)
    w = _plan(rows, topk, packed=True, compile=False, **kwargs)
    assert w.state["rubin_h96"] is None


def test_rubin_h96_needs_sm107(monkeypatch):
    options = dict(
        num_qo_heads=H,
        qk_rope_head_dim=64,
        kv_lora_rank=512,
        q_dtype=FP8,
        kv_cache_format="native",
        max_topk=2048,
        max_extra_topk=0,
        max_rows=1 << 16,
        sm_count=208,
        use_attention_sinks=False,
        return_lse=False,
        output_quant_block_size=None,
        rescale_threshold=4.0,
    )
    device = torch.device("cuda", torch.cuda.current_device())
    assert rubin_h96_sparse.rubin_h96_sparse_shape_eligible(device, **options)
    for capability in ((10, 0), (10, 3), (12, 0)):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda *a, c=capability: c
        )
        assert not rubin_h96_sparse.rubin_h96_sparse_shape_eligible(device, **options)
