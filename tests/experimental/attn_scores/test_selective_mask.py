# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""DiDA interval masks (cuDNN DSA endpoint layout) through FP8MQATopKWrapper.plan_mask."""

import pytest
import torch

HEADS = 64


def _blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("selective MQA TopK requires an SM100-family GPU")
    pytest.importorskip("cutlass")


def _wrapper(top_k, keys, rows, math_mode, logits_dtype, qkv_dtype="mxfp8", **options):
    from flashinfer import FP8MQATopKWrapper

    return FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=HEADS,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        num_keys=keys,
        device="cuda",
        qkv_dtype=qkv_dtype,
        math_mode=math_mode,
        logits_dtype=logits_dtype,
        weights_dtype=torch.bfloat16,
        **options,
    )


def _exact_inputs(rows, keys):
    """MXFP8 operands whose scores are exact in FP32 and BF16; scores tie heavily."""
    torch.manual_seed(97)
    q = torch.zeros((rows, HEADS, 128), device="cuda")
    q[:, :, (0, 32, 64, 96)] = 1
    key_values = (torch.arange(keys, device="cuda") % 16 + 1) / 16
    k = torch.zeros((keys, 128), device="cuda")
    k[:, (0, 32, 64, 96)] = key_values[:, None]
    weights = torch.ones((rows, HEADS), device="cuda", dtype=torch.bfloat16)
    k_scale = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
    k_scale[::3] = 128
    q_exponent = torch.randint(126, 129, (rows,), device="cuda", dtype=torch.uint8)
    q_scale = q_exponent[:, None, None].expand(rows, HEADS, 4).contiguous()
    row_factor = 4 * HEADS * torch.exp2(q_exponent.float() - 127)
    scores = (
        row_factor[:, None]
        * (key_values * torch.exp2(k_scale[:, 0].float() - 127))[None, :]
    )
    return (
        q.to(torch.float8_e4m3fn),
        k.to(torch.float8_e4m3fn),
        weights,
        q_scale,
        k_scale,
        scores,
    )


def _visible(mask, keys):
    """Parity rule: key k is visible iff an even number of endpoints are <= k."""
    ends = mask.reshape(-1, mask.shape[-1]).T.long()  # [Q, F]
    cols = torch.arange(keys, device="cuda")
    return (cols[None, None, :] >= ends[:, :, None]).sum(1) % 2 == 0


def _check(wrapper, result, reference, visible, top_k, sort):
    indices, scores, lengths = result
    assert indices.shape == scores.shape == (reference.shape[0], top_k)
    assert scores.dtype == reference.dtype
    assert lengths.shape == (reference.shape[0],) and lengths.dtype == torch.int32
    assert torch.equal(lengths.long(), visible.sum(1).clamp(max=top_k))
    valid = torch.arange(top_k, device="cuda")[None, :] < lengths[:, None]
    assert bool((indices[~valid] == -1).all())
    idx = indices.clamp_min(0).long()
    assert bool(visible.gather(1, idx)[valid].all()), "selected a hidden key"
    by_index = indices.masked_fill(~valid, -1).sort(1, descending=True).values
    assert not bool(
        ((by_index[:, 1:] == by_index[:, :-1]) & (by_index[:, 1:] >= 0)).any()
    )
    if sort:
        assert bool((indices[:, 1:] > indices[:, :-1])[valid[:, 1:]].all())
    reference = reference.masked_fill(~visible, -torch.inf)
    picked = reference.gather(1, idx)
    assert bool(scores[~valid].isneginf().all())
    assert torch.equal(scores[valid], picked[valid])
    got = picked.float().masked_fill(~valid, -torch.inf).sort(1, descending=True).values
    assert torch.equal(got, reference.float().topk(top_k, dim=1).values)
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0
    assert wrapper.active_shape.tolist() == [reference.shape[0], 1]


def _same(rows, *endpoints):
    e = torch.tensor(endpoints, dtype=torch.int32, device="cuda")
    return e[None, :, None].expand(1, len(endpoints), rows).contiguous()


def _masks(rows, keys):
    q = torch.arange(rows, device="cuda", dtype=torch.int32)
    return {
        # one window in DSA's encoding: empty leading and trailing intervals
        "one window": _same(rows, 0, 2500, 11000, 11000, 11000),
        # touching intervals join into one band
        "touching intervals": _same(rows, 0, 0, 3000, 3000, 7000, 7000, 7000),
        # key holes shared by every query
        "shared holes": _same(rows, 2000, 5000, 9000, 12000, keys),
        # attention sink plus a window sliding with the query
        "sink and window": torch.stack((256 + 0 * q, 3904 + 32 * q, 8000 + 32 * q))[
            None
        ].contiguous(),
        # per-query intervals; the last one is empty for query 0
        "per-query intervals": torch.stack(
            (300 + 16 * q, 4000 + 8 * q, 6000 + 8 * q, 9000 + 0 * q, 9000 + 64 * q)
        )[None].contiguous(),
        # bands narrower than top_k go through recovery
        "narrow bands": _same(rows, 100, 1000, 1400, 8000, 8300),
    }


@pytest.mark.parametrize(
    "name",
    [
        "one window",
        "touching intervals",
        "shared holes",
        "sink and window",
        "per-query intervals",
        "narrow bands",
    ],
)
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize(
    "math_mode,logits_dtype",
    [("relu_strict", torch.float32), ("native_bf16", torch.bfloat16)],
)
@pytest.mark.parametrize("sort", [False, True])
def test_interval_masks_against_oracle(name, top_k, math_mode, logits_dtype, sort):
    _blackwell()
    rows, keys = 64, 16384
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(rows, keys)
    mask = _masks(rows, keys)[name]
    wrapper = _wrapper(
        top_k,
        keys,
        rows,
        math_mode,
        logits_dtype,
        return_topk_scores=True,
        return_valid_lengths=True,
        sort=sort,
    )
    wrapper.plan_mask(mask)
    wrapper.prepare_pool(k, k_scale=k_scale)
    result = wrapper.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)
    torch.cuda.synchronize()
    _check(wrapper, result, scores.to(logits_dtype), _visible(mask, keys), top_k, sort)


@pytest.mark.parametrize("top_k", [4096, 8192, 16384])
def test_large_mask_scores_without_lengths(top_k):
    """The original (indices, scores) contract also holds with interval masks."""
    _blackwell()
    rows, keys = 16, 32768
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(rows, keys)
    mask = _same(rows, 8192, 16384, keys)
    wrapper = _wrapper(
        top_k,
        keys,
        rows,
        "relu_strict",
        torch.float32,
        return_topk_scores=True,
        sort=True,
    )
    wrapper.plan_mask(mask)
    ids, logits = wrapper.run_scaled((q, q_scale), (k, k_scale), weights)
    reference = scores.masked_fill(~_visible(mask, keys), -torch.inf)
    assert ids.shape == logits.shape == (rows, top_k)
    assert (ids[:, 1:] > ids[:, :-1]).all()
    assert torch.equal(logits, reference.gather(1, ids.long()))
    assert torch.equal(
        logits.sort(1, descending=True).values, reference.topk(top_k).values
    )
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0


def _fp8_inputs(rows, keys):
    torch.manual_seed(5)
    q = torch.randn((rows, HEADS, 128), device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn((keys, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn((rows, HEADS), device="cuda").to(torch.bfloat16)
    dots = torch.einsum("rhd,kd->rhk", q.float(), k.float()).relu_()
    return q, k, weights, (dots * weights.float()[:, :, None]).sum(1)


def _check_fp8(wrapper, result, reference, mask, top_k):
    """Unordered rows: compare the selected scores with the visible TopK."""
    visible = _visible(mask, reference.shape[1])
    valid = result >= 0
    assert torch.equal(valid.sum(1), visible.sum(1).clamp(max=top_k))
    idx = result.clamp_min(0).long()
    assert bool(visible.gather(1, idx)[valid].all()), "selected a hidden key"
    masked = reference.masked_fill(~visible, -torch.inf)
    got = (
        masked.gather(1, idx)
        .masked_fill(~valid, -torch.inf)
        .sort(1, descending=True)
        .values
    )
    torch.testing.assert_close(
        got, masked.topk(top_k, dim=1).values, rtol=1e-4, atol=1e-4
    )
    assert wrapper.error.item() == 0


@pytest.mark.parametrize("options", [{}, {"sort": True, "deterministic": True}])
def test_one_band_any_configuration_with_captured_plan(options):
    """One band needs no scores: FP8, with plan_mask and run captured together."""
    _blackwell()
    rows, keys, top_k = 64, 8192, 512
    q, k, weights, reference = _fp8_inputs(rows, keys)
    k_scale = torch.ones(keys, device="cuda")
    wrapper = _wrapper(
        top_k, keys, rows, "relu_strict", torch.float32, qkv_dtype="fp8", **options
    )
    tail = 4000 + 16 * torch.arange(rows, device="cuda", dtype=torch.int32)

    def endpoints(shift):
        # F=5 with one non-empty interval [1000 + shift, tail + shift)
        start = torch.full_like(tail, 1000 + shift)
        return torch.stack((0 * tail, start, tail + shift, tail + shift, tail + shift))[
            None
        ]

    mask = endpoints(0).contiguous()
    wrapper.plan_mask(mask)
    wrapper.prepare_pool(k, k_scale=k_scale)
    wrapper.run(q, weights, k, k_scale=k_scale)
    # Changing F during capture fails on the host before any device validation.
    other = _same(rows, 2000)
    with (
        pytest.raises(RuntimeError, match="same endpoint count"),
        torch.cuda.graph(torch.cuda.CUDAGraph()),
    ):
        wrapper.plan_mask(other)
    assert wrapper.error.item() == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan_mask(mask)
        result = wrapper.run(q, weights, k, k_scale=k_scale)
    for shift in (0, 1500, 0):
        mask.copy_(endpoints(shift))
        graph.replay()
        torch.cuda.synchronize()
        _check_fp8(wrapper, result, reference, mask, top_k)
        if options.get("sort"):
            valid = result >= 0
            assert bool((result[:, 1:] > result[:, :-1])[valid[:, 1:]].all())
    # Replays outside the eager structure or bounds empty every row and set bit 8.
    leading = endpoints(0)
    leading[0, 0] = 10  # the dropped interval [0, e0) becomes non-empty
    gap = endpoints(0)
    gap[0, 3:] += 10  # the joined gap [e2, e3) becomes non-empty
    falling = endpoints(0)
    falling[0, 2:] = falling[0, 2:].flip(-1)  # the band end decreases over the queries
    for invalid_mask in (leading, gap, falling):
        mask.copy_(invalid_mask)
        graph.replay()
        torch.cuda.synchronize()
        assert wrapper.error.item() == 8
        assert wrapper.active_shape.tolist() == [0, 0]
        assert bool((result == -1).all())
    mask.copy_(endpoints(0))
    graph.replay()
    torch.cuda.synchronize()
    _check_fp8(wrapper, result, reference, mask, top_k)
    assert wrapper.active_shape.tolist() == [rows, 1]


def test_interval_mask_rejections():
    _blackwell()
    rows, keys = 64, 8192
    wrapper = _wrapper(512, keys, rows, "relu_strict", torch.float32, qkv_dtype="fp8")
    with pytest.raises(ValueError, match="merge by score"):
        wrapper.plan_mask(_same(rows, 1000, 2000, 5000))
    with pytest.raises(ValueError, match="odd F"):
        wrapper.plan_mask(torch.zeros((1, 2, rows), dtype=torch.int32, device="cuda"))
    with pytest.raises(ValueError, match="nondecreasing per query"):
        wrapper.plan_mask(_same(rows, 3000, 2000, 5000))
    with pytest.raises(ValueError, match="lie in"):
        wrapper.plan_mask(_same(rows, keys + 1))
    falling = (8000 - torch.arange(rows, device="cuda")).to(torch.int32)
    with pytest.raises(ValueError, match="nondecreasing over the queries"):
        wrapper.plan_mask(falling[None, None, :].contiguous())
    # A rejected mask plan leaves no plan behind.
    q = torch.zeros((rows, HEADS, 128), device="cuda").to(torch.float8_e4m3fn)
    weights = torch.ones((rows, HEADS), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((keys, 128), device="cuda").to(torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="plan must be called"):
        wrapper.run(q, weights, k, k_scale=torch.ones(keys, device="cuda"))
    assert wrapper.active_shape.tolist() == [0, 0]


def test_only_last_accepted_mask_structure_owns_buffers():
    """Changing the structure releases old storage. Rejected masks retain none."""
    _blackwell()
    import weakref

    rows, keys = 64, 8192
    wrapper = _wrapper(
        512,
        keys,
        rows,
        "relu_strict",
        torch.float32,
        return_topk_scores=True,
        sort=True,
    )
    plan = wrapper._capacity_plan
    wrapper.plan_mask(_same(rows, 2048, 4096, keys))
    first = weakref.ref(plan._mask.ids)
    wrapper.plan_mask(_same(rows, 1024, 2048, 3072, 4096, keys))
    assert first() is None
    assert len(plan._masks) == 1
    accepted = weakref.ref(plan._mask.ids)

    # This F=1 structure passes the host checks and fails the on-device check.
    falling = keys - torch.arange(rows, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="nondecreasing over the queries"):
        wrapper.plan_mask(falling[None])
    assert wrapper.active_shape.tolist() == [0, 0]
    assert len(plan._masks) == 1
    assert accepted() is not None
    wrapper.clear_pools()
    assert not plan._masks and accepted() is None


def test_replay_uses_captured_scores_and_lengths_after_replanning():
    """Alternate captured row counts and plan types on the same wrapper."""
    _blackwell()
    cap, keys, top_k = 128, 8192, 512
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(cap, keys)
    wrapper = _wrapper(
        top_k,
        keys,
        cap,
        "relu_strict",
        torch.float32,
        return_topk_scores=True,
        return_valid_lengths=True,
        sort=True,
    )

    def run(rows):
        return wrapper.run(
            q[:rows], weights[:rows], k, k_scale=k_scale, q_scale=q_scale[:rows]
        )

    qo = torch.tensor([0, cap], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    run(cap)
    assert wrapper.active_shape.tolist() == [cap, 1]
    masks = [_same(64, 0, 128, 300), _same(cap, 0, 1024, 2048)]
    captured = []
    for mask in masks:
        rows = mask.shape[-1]
        wrapper.plan_mask(mask)
        run(rows)
        assert wrapper.active_shape.tolist() == [rows, 1]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            wrapper.plan_mask(mask)
            result = run(rows)
        captured.append((graph, result, _visible(mask, keys)))

    # An eager causal call switches the current host plan and its output pointers.
    wrapper.plan(qo, kv)
    run(cap)
    for index in (0, 1, 0):
        graph, result, visible = captured[index]
        ids, logits, lengths = result
        ids.fill_(-9)
        logits.fill_(float("nan"))
        lengths.fill_(-7)
        graph.replay()
        _check(wrapper, result, scores[: visible.shape[0]], visible, top_k, sort=True)

    # Evicting a captured selection would leave dangling pointers on replay.
    with pytest.raises(RuntimeError, match="clear_pools"):
        wrapper.plan_mask(_same(cap, keys))
    graph.replay()
    _check(wrapper, result, scores[:64], visible, top_k, sort=True)
    del captured, graph, result, ids, logits, lengths
    wrapper.clear_pools()
    wrapper.plan_mask(_same(cap, keys))
    _check(
        wrapper,
        run(cap),
        scores,
        torch.ones_like(scores, dtype=torch.bool),
        top_k,
        sort=True,
    )


def test_multi_band_cuda_graph_workspace_sharing_and_causal_switch():
    """Multi-band masks share workspace across bands/layers, replay under capture, protect outputs and switch back to causal plan."""
    _blackwell()
    cap, rows, keys, top_k = 64, 32, 16384, 512
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(cap, keys)
    k2 = k.flip(0).contiguous()
    k_scale2 = k_scale.flip(0).contiguous()
    scores2 = scores.flip(1).contiguous()
    wrapper = _wrapper(
        top_k,
        keys,
        cap,
        "relu_strict",
        torch.float32,
        return_topk_scores=True,
        return_valid_lengths=True,
        sort=True,
    )
    mask = _same(rows, 2000, 5000, 9000, 12000, keys)
    wrapper.plan_mask(mask)
    wrapper.prepare_pool(k, k_scale=k_scale)
    wrapper.prepare_pool(k2, k_scale=k_scale2)
    sel = wrapper._capacity_plan._mask
    eng1, eng2 = (
        sel.engines[wrapper._capacity_plan._pool_key(k, k_scale)],
        sel.engines[wrapper._capacity_plan._pool_key(k2, k_scale2)],
    )
    # All bands and all layer bindings share one candidate arena.
    arena_ptr = eng1[0]._candidate_arena.data_ptr()
    assert all(e._candidate_arena.data_ptr() == arena_ptr for e in (*eng1, *eng2))
    # Caller-supplied out works on both pools.
    out_buf = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
    got2 = wrapper.run(
        q[:rows],
        weights[:rows],
        k2,
        k_scale=k_scale2,
        q_scale=q_scale[:rows],
        out=out_buf,
    )
    torch.cuda.synchronize()
    assert got2[0] is out_buf
    _check(wrapper, got2, scores2[:rows], _visible(mask, keys), top_k, sort=True)
    # Out overlapping mask logits must be rejected.
    with pytest.raises(ValueError, match="overlap"):
        wrapper.run(
            q[:rows],
            weights[:rows],
            k,
            k_scale=k_scale,
            q_scale=q_scale[:rows],
            out=got2[1].view(torch.int32),
        )
    # Replay a shifted mask, an invalid mask (bit 8), then a valid one.
    wrapper.run(q[:rows], weights[:rows], k, k_scale=k_scale, q_scale=q_scale[:rows])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan_mask(mask)
        replayed = wrapper.run(
            q[:rows], weights[:rows], k, k_scale=k_scale, q_scale=q_scale[:rows]
        )
    for endpoints in ((2000, 5000, 9000, 12000, keys), (1500, 4500, 8500, 11500, keys)):
        mask.copy_(_same(rows, *endpoints))
        graph.replay()
        torch.cuda.synchronize()
        _check(wrapper, replayed, scores[:rows], _visible(mask, keys), top_k, sort=True)
    mask.copy_(_same(rows, 5000, 2000, 9000, 12000, keys))
    graph.replay()
    torch.cuda.synchronize()
    assert wrapper.error.item() == 8
    ids, logits, lengths = replayed
    assert (ids == -1).all() and logits.isneginf().all() and (lengths == 0).all()
    assert wrapper.active_shape.tolist() == [0, 0]
    # Switching back to causal plan clears error bit 8 and produces exact causal results.
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv, num_query_rows=rows)
    causal = wrapper.run(
        q[:rows], weights[:rows], k, k_scale=k_scale, q_scale=q_scale[:rows]
    )
    torch.cuda.synchronize()
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    vis_causal = torch.arange(keys, device="cuda")[None, :] < ends[:, None]
    _check(wrapper, causal, scores[:rows], vis_causal, top_k, sort=True)


def test_multi_band_merge_preserves_posinf_and_finite_min_over_neginf():
    """Multi-band FP32 merge must rank +inf above FLT_MAX and -FLT_MAX above real -inf/NaN above padding."""
    _blackwell()
    from flashinfer.experimental.attn_scores.masked_prefill import _MaskedSelection

    rows, keys, top_k = 4, 4096, 512
    wrapper = _wrapper(
        top_k,
        keys,
        rows,
        "relu_strict",
        torch.float32,
        return_topk_scores=True,
        return_valid_lengths=True,
        sort=True,
    )
    sel = _MaskedSelection(wrapper._capacity_plan, 3, ((0, 0), (1, 1)))
    sel.rows = rows
    flt_max = torch.finfo(torch.float32).max
    flt_min = torch.finfo(torch.float32).min

    class _Stub:
        def __init__(self, out, vals, lens):
            self.output, self.output_values, self.output_lengths = out, vals, lens

        def run(self):
            pass

    # Band 0: 511 keys at FLT_MAX + 1 key at +inf (index 511).
    # Band 1: 511 keys at FLT_MAX + 1 key at -inf (real key 2511).
    # Top 512 must include index 511 (+inf); verify +inf is not clamped to FLT_MAX and dropped.
    ids0 = (
        torch.arange(top_k, dtype=torch.int32, device="cuda")[None]
        .expand(rows, -1)
        .contiguous()
    )
    vals0 = torch.full((rows, top_k), flt_max, dtype=torch.float32, device="cuda")
    vals0[:, -1] = float("inf")
    ids1 = (
        (2000 + torch.arange(top_k, dtype=torch.int32, device="cuda"))[None]
        .expand(rows, -1)
        .contiguous()
    )
    vals1 = torch.full((rows, top_k), flt_max, dtype=torch.float32, device="cuda")
    vals1[:, -1] = float("-inf")
    lens = torch.full((rows,), top_k, dtype=torch.int32, device="cuda")
    sel.engine = [_Stub(ids0, vals0, lens), _Stub(ids1, vals1, lens)]
    res = sel.run(None)
    torch.cuda.synchronize()
    assert bool((res == 511).any(1).all()), "+inf key must strictly beat FLT_MAX"
    # Second check: 511 keys at -FLT_MAX + 1 key at -FLT_MAX (idx 2511) vs 512 real -inf keys.
    vals0.fill_(float("-inf"))
    vals1.fill_(flt_min)
    res2 = sel.run(None)
    torch.cuda.synchronize()
    assert torch.equal(res2, ids1), (
        "finite -FLT_MAX keys must strictly beat real -inf keys"
    )


def test_single_band_mask_replay_numerics_and_rejected_error_reset():
    """relu_fast mask runs validate live weights on replay and rejected eager plan_mask leaves error clean."""
    _blackwell()
    rows, keys, top_k = 64, 8192, 512
    q, k, weights, reference = _fp8_inputs(rows, keys)
    weights = weights.float()
    k_scale = torch.ones(keys, device="cuda")
    from flashinfer import FP8MQATopKWrapper

    wrapper = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=HEADS,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        num_keys=keys,
        device="cuda",
        qkv_dtype="fp8",
        math_mode="relu_fast",
        logits_dtype=torch.float32,
        weights_dtype=torch.float32,
    )
    # Rejected eager plan_mask (falling band end) must not leak error bit 8 to a subsequent plan().
    falling = (8000 - torch.arange(rows, device="cuda")).to(torch.int32)
    with pytest.raises(ValueError, match="nondecreasing over the queries"):
        wrapper.plan_mask(falling[None, None, :].contiguous())
    assert wrapper.error.item() == 0

    mask = _same(rows, 0, 1000, 6000, 6000, 6000)
    wrapper.plan_mask(mask)
    wrapper.prepare_pool(k, k_scale=k_scale)
    good = wrapper.run(q, weights, k, k_scale=k_scale).clone()
    torch.cuda.synchronize()
    assert wrapper.repair_error.item() == 0
    _check_fp8(wrapper, good, reference, mask, top_k)

    bad_weights = weights.clone()
    bad_weights[0, 0] = 2.0**-126  # violates relu_fast lower bound
    failed = wrapper.run(q, bad_weights, k, k_scale=k_scale).clone()
    torch.cuda.synchronize()
    assert wrapper.repair_error.item() & 16
    assert bool((failed == -1).all())
    # A subsequent valid layer in the same step still sees the original mask bounds.
    recovered = wrapper.run(q, weights, k, k_scale=k_scale).clone()
    torch.cuda.synchronize()
    _check_fp8(wrapper, recovered, reference, mask, top_k)

    # prepare_pool must raise inside capture even for an already-prepared pool.
    graph = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError, match="outside CUDA graph capture"),
        torch.cuda.graph(graph),
    ):
        wrapper.prepare_pool(k, k_scale=k_scale)
