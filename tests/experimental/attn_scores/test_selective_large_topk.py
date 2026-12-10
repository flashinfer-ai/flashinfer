# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Exactness of the selective backend for top_k above 2048.

Large top_k has two routes on the H64 FP8 path. Up to 2 K + 4096 physical keys
the filter stores dense scores and a dense exact top-k selects (no sampling, no
candidate records); longer contexts keep the sampled chain. Both are checked
against an independent FP32 reference, eagerly and under caller-owned graphs.
"""

import importlib.util

import pytest
import torch

from flashinfer.attn_scores import FP8MQATopKWrapper


def _selective_available():
    return (
        torch.cuda.is_available()
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    )


pytestmark = pytest.mark.skipif(
    not _selective_available(), reason="requires SM100 or SM103 and CuTe DSL"
)

HEADS = 64


def _inputs(rows, keys, seed, distinct_keys=None):
    torch.manual_seed(seed)
    q = torch.randn((rows, HEADS, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn((rows, HEADS), device="cuda")
    if distinct_keys is None:
        k = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
    else:
        # A few distinct key rows repeated in a fixed pattern: every score value
        # occurs keys / distinct_keys times, so the k-th value is heavily tied.
        base = torch.randn((distinct_keys, 128), device="cuda").to(torch.float8_e4m3fn)
        k = base[torch.arange(keys, device="cuda") % distinct_keys].contiguous()
    scales = torch.rand(keys, device="cuda") * 0.5 + 0.75
    if distinct_keys is not None:
        scales.fill_(1)
    return q, weights, k, scales


def _reference(q, weights, k, scales):
    """Independent FP32 scores [rows, keys]; chunked to bound the temporary."""
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        keys = k.float()
        scores = torch.empty((q.shape[0], keys.shape[0]), device="cuda")
        for begin in range(0, keys.shape[0], 4096):
            stop = min(begin + 4096, keys.shape[0])
            dots = torch.einsum("rhd,kd->rhk", q.float(), keys[begin:stop]).relu_()
            scores[:, begin:stop] = (dots * weights[:, :, None]).sum(1) * scales[
                None, begin:stop
            ]
        return scores
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _assert_exact(selected, scores, ends, top_k):
    """Per row: indices unique and visible, selected scores equal the top-k."""
    for row in range(selected.shape[0]):
        end = int(ends[row])
        count = min(top_k, end)
        indices = selected[row, :count].long()
        assert bool(((indices >= 0) & (indices < end)).all()), row
        assert indices.unique().numel() == count, row
        assert bool((selected[row, count:] == -1).all()), row
        if count:
            torch.testing.assert_close(
                scores[row, indices].sort().values,
                scores[row, :end].topk(count).values.sort().values,
                rtol=1e-4,
                atol=1e-4,
                msg=lambda message, row=row: f"row {row}: {message}",
            )


def _wrapper(top_k, rows, keys, **options):
    return FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=HEADS,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        num_keys=keys,
        **options,
    )


def _causal_ends(rows, context):
    return context - rows + torch.arange(1, rows + 1, device="cuda")


@pytest.mark.parametrize(
    "top_k,keys,dense,rows",
    [
        (4096, 8192, True, 64),
        (4096, 10240, True, 64),
        (4096, 16384, False, 64),
        (8192, 16384, True, 64),
        (8192, 32768, False, 64),
        (16384, 32768, True, 64),
        (16384, 65536, False, 64),
        # The dense route's top-k stage picks its backend from the shape: more
        # than 16384 columns with few rows is the multi-CTA radix, 256 rows or
        # more is the filtered radix.
        (8192, 20480, True, 64),
        (4096, 8192, True, 320),
    ],
)
def test_large_topk_routes_capture_and_replan(top_k, keys, dense, rows):
    """Both routes stay exact when the payload and the plan change on replay."""
    q, weights, k, scales = _inputs(rows, keys, seed=5)
    op = _wrapper(top_k, rows, keys)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    eager = op.run(q, weights, k, k_scale=scales).clone()
    torch.cuda.synchronize()
    assert op._capacity_plan._engine.dense_route is dense
    assert op.error.item() == 0 and op.repair_error.item() == 0
    _assert_exact(
        eager, _reference(q, weights, k, scales), _causal_ends(rows, keys), top_k
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.plan(qo, kv)
        result = op.run(q, weights, k, k_scale=scales)
    # Replay 1: new queries and weights. Replay 2: a shorter live context, so
    # every row length changes on device. Replay 3: all rows shorter than top_k.
    for context in (keys, keys - 1500, top_k - 100):
        q.copy_(torch.randn(q.shape, device="cuda").to(q.dtype))
        weights.copy_(torch.randn(weights.shape, device="cuda"))
        kv[1] = context
        graph.replay()
        torch.cuda.synchronize()
        assert op.error.item() == 0 and op.repair_error.item() == 0
        _assert_exact(
            result,
            _reference(q, weights, k, scales),
            _causal_ends(rows, context),
            top_k,
        )


@pytest.mark.parametrize("top_k,keys,dense", [(4096, 8192, True), (4096, 16384, False)])
def test_large_topk_rows_around_k(top_k, keys, dense):
    """Rows just below, at and just above top_k visible keys.

    Short rows return every visible key and -1 padding. On the sampled route a
    row barely wider than top_k clamps K1's proposal rank to the sample count;
    it must be selected in place, not sent to the dense K4 recovery.
    """
    rows = 64
    q, weights, k, scales = _inputs(rows, keys, seed=11)
    op = _wrapper(top_k, rows, keys)
    context = top_k + rows // 2
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, context], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    selected = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    engine = op._capacity_plan._engine
    assert engine.dense_route is dense
    assert op.error.item() == 0 and op.repair_error.item() == 0
    ends = _causal_ends(rows, context)
    assert int(ends.min()) < top_k < int(ends.max())
    _assert_exact(selected, _reference(q, weights, k, scales), ends, top_k)
    short = ends <= top_k
    expected = torch.arange(top_k, device="cuda")[None, :].expand(int(short.sum()), -1)
    expected = torch.where(expected < ends[short, None], expected, -1)
    assert torch.equal(selected[short].sort(1).values, expected.sort(1).values)
    if not dense:
        assert int(engine.recovery_queue[0]) == 0


@pytest.mark.parametrize("top_k,keys,dense", [(4096, 8192, True), (4096, 16384, False)])
def test_large_topk_heavy_ties(top_k, keys, dense):
    """Many keys share each score; any top_k keys with the right scores are exact."""
    rows = 64
    q, weights, k, scales = _inputs(rows, keys, seed=17, distinct_keys=48)
    op = _wrapper(top_k, rows, keys)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    selected = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    assert op._capacity_plan._engine.dense_route is dense
    assert op.error.item() == 0 and op.repair_error.item() == 0
    _assert_exact(
        selected, _reference(q, weights, k, scales), _causal_ends(rows, keys), top_k
    )


def test_large_topk_dense_route_pools_and_invalid_plan():
    """A second K binding selects from its own keys; a rejected plan fails closed."""
    rows, keys, top_k = 64, 8192, 4096
    q, weights, k, scales = _inputs(rows, keys, seed=23)
    other = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
    other_scales = torch.rand(keys, device="cuda") * 0.5 + 0.75
    op = _wrapper(top_k, rows, keys)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    hints = (torch.tensor([0, rows]), torch.tensor([keys]))
    ends = _causal_ends(rows, keys)
    op.plan(qo, kv, host_length_hints=hints)
    first = op.run(q, weights, k, k_scale=scales).clone()
    second = op.run(q, weights, other, k_scale=other_scales).clone()
    torch.cuda.synchronize()
    assert op._capacity_plan._engine.dense_route
    assert op.error.item() == 0 and op.repair_error.item() == 0
    _assert_exact(first, _reference(q, weights, k, scales), ends, top_k)
    _assert_exact(second, _reference(q, weights, other, other_scales), ends, top_k)
    op.plan(qo, kv, host_length_hints=(hints[0], torch.tensor([keys - 128])))
    invalid = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    assert op.error.item() & 2
    assert torch.all(invalid == -1)
    op.plan(qo, kv, host_length_hints=hints)
    recovered = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    assert op.error.item() == 0 and op.repair_error.item() == 0
    _assert_exact(recovered, _reference(q, weights, k, scales), ends, top_k)


def test_large_topk_caller_output_buffer():
    """A caller-supplied out receives the dense route's selection."""
    rows, keys, top_k = 64, 8192, 4096
    q, weights, k, scales = _inputs(rows, keys, seed=29)
    op = _wrapper(top_k, rows, keys)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    out = torch.full((rows, top_k), -7, device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    returned = op.run(q, weights, k, k_scale=scales, out=out)
    torch.cuda.synchronize()
    assert returned.data_ptr() == out.data_ptr()
    _assert_exact(
        out, _reference(q, weights, k, scales), _causal_ends(rows, keys), top_k
    )


@pytest.mark.parametrize("top_k,keys,dense", [(4096, 8192, True), (4096, 16384, False)])
def test_large_topk_nan_scores_rank_as_negative_infinity(top_k, keys, dense):
    """A NaN score never displaces a numeric one, on either route."""
    rows = 64
    q, weights, k, scales = _inputs(rows, keys, seed=31)
    weights.fill_(1)
    scales.fill_(1)
    k[0, 0] = float("nan")  # key 0 scores NaN for every row
    q[0, 0, 0] = float("nan")  # row 0 scores NaN for every key
    op = _wrapper(top_k, rows, keys)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    result = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    assert op._capacity_plan._engine.dense_route is dense
    assert op.error.item() == 0 and op.repair_error.item() == 0
    ends = _causal_ends(rows, keys)
    assert torch.all(result >= 0) and torch.all(result < ends[:, None])
    assert not torch.any(result[1:] == 0)
    ordered = result.sort(1).values
    assert not torch.any(ordered[:, 1:] == ordered[:, :-1])
    # Rows other than 0 select exactly the numeric top-k of the remaining keys.
    scores = _reference(q[1:], weights[1:], k, scales)
    scores[:, 0] = -torch.inf
    _assert_exact(result[1:], scores, ends[1:], top_k)


def test_large_topk_raw_windows_keep_the_sampled_route():
    """The raw kernel interface accepts any [start, end) window per row.

    The dense route selects inside a row prefix, so it is reserved for the
    public adapter, whose rows start at key 0. A raw caller with the same
    shape and nonzero starts must get the sampled route and the exact top-k
    of its window.
    """
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    rows, keys, top_k, first = 64, 8192, 4096, 100
    q, weights, k, scales = _inputs(rows, keys, seed=37)
    starts = torch.full((rows,), first, device="cuda", dtype=torch.int32)
    ends = _causal_ends(rows, keys).to(torch.int32)
    engine = ThrowawayTopK(
        q,
        k,
        weights,
        starts,
        ends,
        k_scale=scales,
        top_k=top_k,
        logits_dtype=torch.float32,
        compression_ratio=1,
        math_mode="relu_fast",
    )
    assert not engine.dense_route
    selected = engine.run().clone()
    torch.cuda.synchronize()
    assert bool((selected >= first).all())
    scores = _reference(q, weights, k, scales)
    scores[:, :first] = -torch.inf
    _assert_exact(selected, scores, ends, top_k)


@pytest.mark.parametrize(
    "top_k,keys,dense", [(4096, 8192, True), (4096, 16384, False), (16384, 32768, True)]
)
def test_large_topk_sorted_output(top_k, keys, dense):
    """sort=True orders both routes' rows by index with the -1 padding last."""
    rows = 64
    q, weights, k, scales = _inputs(rows, keys, seed=41)
    op = _wrapper(top_k, rows, keys, sort=True)
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys - 700], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    selected = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    assert op._capacity_plan._engine.dense_route is dense
    assert op.error.item() == 0 and op.repair_error.item() == 0
    ends = _causal_ends(rows, keys - 700)
    _assert_exact(selected, _reference(q, weights, k, scales), ends, top_k)
    counts = ends.clamp(max=top_k)
    live = torch.arange(top_k, device="cuda")[None, :] < counts[:, None]
    assert torch.equal(selected >= 0, live)
    steps = selected[:, 1:] - selected[:, :-1]
    assert bool((steps > 0)[live[:, 1:]].all())


@pytest.mark.parametrize("top_k", [4096, 8192])
def test_large_topk_packed_requests(top_k):
    """Packed plans start rows at request offsets: the sampled chain serves them."""
    rows = (64, 64)
    lengths = (3 * top_k, 2 * top_k + 500)
    q, weights, k, scales = _inputs(sum(rows), sum(lengths), seed=43)
    op = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=HEADS,
        top_k=top_k,
        max_context_length=max(lengths),
        max_chunk_size=sum(rows),
        max_batch_size=2,
        device="cuda",
        num_keys=sum(lengths),
    )
    qo = torch.tensor([0, rows[0], sum(rows)], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32)
    op.plan(qo, kv)
    selected = op.run(q, weights, k, k_scale=scales)
    torch.cuda.synchronize()
    assert not op._capacity_plan._engine.dense_route
    assert op.error.item() == 0 and op.repair_error.item() == 0
    for request in range(2):
        r0, r1 = int(qo[request]), int(qo[request + 1])
        k0, k1 = int(kv[request]), int(kv[request + 1])
        scores = _reference(q[r0:r1], weights[r0:r1], k[k0:k1], scales[k0:k1])
        _assert_exact(selected[r0:r1], scores, _causal_ends(r1 - r0, k1 - k0), top_k)


@pytest.mark.parametrize("top_k", [0, 256, 3000, 4095, 32768])
def test_large_topk_rejects_unsupported_values(top_k):
    with pytest.raises(ValueError, match="top_k"):
        _wrapper(top_k, 64, 65536)
