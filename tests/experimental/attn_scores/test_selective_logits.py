# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Scores, valid lengths and index order published by the selective TopK engine itself."""

import pytest
import torch

HEADS = 64


def _blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("selective MQA TopK requires an SM100-family GPU")
    pytest.importorskip("cutlass")


def _wrapper(top_k, keys, rows, math_mode, logits_dtype, **options):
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
        qkv_dtype="mxfp8",
        math_mode=math_mode,
        logits_dtype=logits_dtype,
        weights_dtype=torch.bfloat16,
        return_topk_scores=True,
        return_valid_lengths=True,
        **options,
    )


def _exact_inputs(rows, keys):
    """Operands whose scores are exact in FP32 and BF16; 32 score levels tie heavily."""
    torch.manual_seed(613)
    q = torch.zeros((rows, HEADS, 128), device="cuda")
    q[:, :, (0, 32, 64, 96)] = 1
    key_values = (torch.arange(keys, device="cuda") % 16 + 1) / 16
    k = torch.zeros((keys, 128), device="cuda")
    k[:, (0, 32, 64, 96)] = key_values[:, None]
    weights = torch.ones((rows, HEADS), device="cuda", dtype=torch.bfloat16)
    k_scale = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
    k_scale[::2] = 128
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


def _ends(kv_len, live, rows):
    """Visible keys per supplied row: the causal prefix for live rows, none for the rest."""
    ends = torch.zeros(rows, device="cuda", dtype=torch.int64)
    ends[:live] = kv_len - live + torch.arange(1, live + 1, device="cuda")
    return ends


def _check(wrapper, result, reference, ends, top_k, ordered=False, logits=True):
    """reference: scores [rows, keys] in the ranking dtype, exact."""
    rows, keys = reference.shape
    lengths = ends.clamp(max=top_k)
    if logits:
        indices, scores, counts = result
        assert counts.shape == (rows,) and counts.dtype == torch.int32
        assert torch.equal(counts.long(), lengths)
    else:
        indices = result
    assert indices.shape == (rows, top_k)
    valid = torch.arange(top_k, device="cuda")[None, :] < lengths[:, None]
    assert bool((indices[~valid] == -1).all())
    assert bool(((indices >= 0) & (indices < ends[:, None]))[valid].all())
    by_index = indices.masked_fill(~valid, -1).sort(1, descending=True).values
    assert not bool(
        ((by_index[:, 1:] == by_index[:, :-1]) & (by_index[:, 1:] >= 0)).any()
    )
    if ordered:
        # Ascending within the valid prefix; the -1 padding follows it.
        assert bool((indices[:, 1:] > indices[:, :-1])[valid[:, 1:]].all())
    hidden = torch.arange(keys, device="cuda")[None, :] >= ends[:, None]
    reference = reference.masked_fill(hidden, -torch.inf)
    picked = reference.gather(1, indices.clamp_min(0).long())
    if logits:
        assert scores.shape == (rows, top_k) and scores.dtype == reference.dtype
        assert bool(scores[~valid].isneginf().all())
        # Every score is the score of the index in its slot.
        assert torch.equal(scores[valid], picked[valid])
    # The selected scores are the top_k scores of the row.
    got = picked.float().masked_fill(~valid, -torch.inf).sort(1, descending=True).values
    assert torch.equal(got, reference.float().topk(top_k, dim=1).values)
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0


@pytest.mark.parametrize(
    "math_mode,logits_dtype,top_k,keys,kv_len,live",
    [
        ("relu_strict", torch.float32, 512, 4096, 4096, 64),
        ("native_bf16", torch.bfloat16, 512, 4096, 4096, 64),
        ("relu_strict", torch.float32, 2048, 16384, 16384, 64),
        # (score16, index16) candidate records
        ("native_bf16", torch.bfloat16, 2048, 16384, 16384, 64),
        # wide records with prepared key scales
        ("native_bf16", torch.bfloat16, 2048, 131072, 131072, 64),
        ("relu_strict", torch.float32, 2048, 131072, 100000, 64),
        ("relu_strict", torch.float32, 4096, 16384, 16384, 64),
        ("relu_strict", torch.float32, 8192, 32768, 32768, 64),
        ("native_bf16", torch.bfloat16, 8192, 65536, 65536, 64),
        ("native_fp16", torch.float16, 2048, 16384, 16384, 64),
        ("native_fp16", torch.float16, 2048, 4096, 1500, 64),
        # Short rows: every visible key is selected; the recovery stage scores them.
        ("relu_strict", torch.float32, 2048, 4096, 1500, 64),
        ("native_bf16", torch.bfloat16, 2048, 4096, 1500, 64),
        # Rows on both sides of top_k within one query pair, and inactive rows.
        ("relu_strict", torch.float32, 2048, 8192, 2068, 64),
        ("native_bf16", torch.bfloat16, 2048, 8192, 2068, 64),
        ("native_bf16", torch.bfloat16, 512, 4096, 530, 50),
        ("relu_strict", torch.float32, 512, 4096, 40, 40),
    ],
)
@pytest.mark.parametrize("ordered", [False, True])
def test_logits_and_lengths_against_oracle(
    math_mode, logits_dtype, top_k, keys, kv_len, live, ordered
):
    _blackwell()
    rows = 64
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(rows, keys)
    reference = scores.to(logits_dtype)
    assert torch.equal(reference.float(), scores), "fixture scores must be exact"
    # The paired FP32 head sum rides along with the ordered FP32 cases.
    paired = ordered and math_mode == "relu_strict"
    wrapper = _wrapper(
        top_k, keys, rows, math_mode, logits_dtype, sort=ordered, paired_head_sum=paired
    )
    qo = torch.tensor([0, live], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, kv_len], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    result = wrapper.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)
    torch.cuda.synchronize()
    _check(wrapper, result, reference, _ends(kv_len, live, rows), top_k, ordered)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = wrapper.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)
    ids, logits, lengths = replayed
    ids.fill_(-9)
    logits.fill_(123.0)
    lengths.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    _check(wrapper, replayed, reference, _ends(kv_len, live, rows), top_k, ordered)

    # A new step reaches the captured layer through the plan's device bounds.
    shorter = max(live, kv_len - 37)
    wrapper.plan(qo, torch.tensor([0, shorter], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    _check(wrapper, replayed, reference, _ends(shorter, live, rows), top_k, ordered)


@pytest.mark.parametrize(
    "heads,encoding,top_k,keys,kv_len,live",
    [
        (64, "mxfp8", 2048, 16384, 16384, 64),
        (64, "mxfp8", 8192, 32768, 32768, 64),
        (64, "mxfp8", 512, 4096, 530, 50),
        (64, "fp8", 512, 4096, 4096, 64),
        # dense route
        (64, "fp8", 4096, 8192, 8192, 64),
        (64, "fp8", 2048, 262144, 262144, 64),
        # large key count and largest top_k through OutputSort
        (64, "fp8", 2048, 524288, 524288, 64),
        (64, "fp8", 16384, 65536, 65536, 64),
        (32, "fp8", 2048, 16384, 16384, 64),
        (4, "fp8", 512, 4096, 300, 64),
    ],
)
def test_ordered_indices_without_logits(heads, encoding, top_k, keys, kv_len, live):
    """Ordering is a stage of its own: it applies to every route, with or without scores."""
    _blackwell()
    from flashinfer import FP8MQATopKWrapper

    rows = 64
    key_values = (torch.arange(keys, device="cuda") % 16 + 1) / 16
    if encoding == "mxfp8":
        q, k, weights, q_scale, k_scale, scores = _exact_inputs(rows, keys)
        options = dict(q_scale=q_scale)
    else:
        q = torch.zeros((rows, heads, 128), device="cuda")
        q[:, :, 0] = 1
        k = torch.zeros((keys, 128), device="cuda")
        k[:, 0] = key_values
        q, k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
        weights = torch.ones((rows, heads), device="cuda")
        k_scale = torch.ones(keys, device="cuda")
        scores = (heads * key_values)[None, :].expand(rows, keys).contiguous()
        options = {}
    wrapper = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=heads,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        num_keys=keys,
        device="cuda",
        qkv_dtype=encoding,
        weights_dtype=weights.dtype,
        sort=True,
    )
    qo = torch.tensor([0, live], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, kv_len], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    indices = wrapper.run(q, weights, k, k_scale=k_scale, **options)
    torch.cuda.synchronize()
    _check(
        wrapper,
        indices,
        scores,
        _ends(kv_len, live, rows),
        top_k,
        ordered=True,
        logits=False,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = wrapper.run(q, weights, k, k_scale=k_scale, **options)
    replayed.fill_(-9)
    graph.replay()
    torch.cuda.synchronize()
    _check(
        wrapper,
        replayed,
        scores,
        _ends(kv_len, live, rows),
        top_k,
        ordered=True,
        logits=False,
    )


@pytest.mark.parametrize(
    "math_mode,logits_dtype,top_k,keys",
    [
        ("relu_strict", torch.float32, 2048, 16384),
        ("native_bf16", torch.bfloat16, 2048, 16384),
        ("relu_strict", torch.float32, 8192, 32768),
    ],
)
@pytest.mark.parametrize("ordered", [False, True])
def test_logits_match_dense_scores_on_random_inputs(
    math_mode, logits_dtype, top_k, keys, ordered
):
    """Unstructured operands: scores agree with an independent dense computation."""
    _blackwell()
    rows = 64
    torch.manual_seed(79)
    q = (torch.randn((rows, HEADS, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    k = (torch.randn((keys, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    weights = (torch.randn((rows, HEADS), device="cuda") * 0.2).to(torch.bfloat16)
    k_scale = torch.randint(126, 129, (keys, 4), device="cuda", dtype=torch.uint8)
    q_scale = torch.randint(
        126, 129, (rows, HEADS, 4), device="cuda", dtype=torch.uint8
    )
    wrapper = _wrapper(top_k, keys, rows, math_mode, logits_dtype, sort=ordered)
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    indices, scores, lengths = wrapper.run(
        q, weights, k, k_scale=k_scale, q_scale=q_scale
    )
    torch.cuda.synchronize()
    logits = scores.float()
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0
    assert bool((lengths == top_k).all())
    by_index = indices.sort(1).values
    assert bool((by_index[:, 1:] > by_index[:, :-1]).all()), "indices must be distinct"
    if ordered:
        assert torch.equal(indices, by_index)

    q64 = q.float().double() * torch.exp2(q_scale.double() - 127).repeat_interleave(
        32, 2
    )
    k64 = k.float().double() * torch.exp2(k_scale.double() - 127).repeat_interleave(
        32, 1
    )
    dots = torch.einsum("qhd,kd->qhk", q64, k64).relu_()
    if math_mode == "native_bf16":
        # Rounded FMA chains over heads h % 4, then (c0 + c2) + (c1 + c3).
        bf16 = torch.bfloat16
        dots = dots.float().to(bf16).double()
        chains = [torch.zeros_like(dots[:, 0]) for _ in range(4)]
        for head in range(HEADS):
            term = dots[:, head] * weights[:, head, None].double()
            chains[head % 4] = (chains[head % 4] + term).to(bf16).double()
        left = (chains[0] + chains[2]).to(bf16).double()
        right = (chains[1] + chains[3]).to(bf16).double()
        dense = (left + right).to(bf16).float()
    else:
        dense = (dots * weights.double()[:, :, None]).sum(1).float()
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    dense.masked_fill_(
        torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
    )
    picked = dense.gather(1, indices.long())
    # FP32 head sums differ from the float64 reference in the last bits; a BF16
    # dot can round to the neighbouring value where FP32 accumulation differs.
    scale = (dots * weights.double()[:, :, None]).abs().amax((1, 2)).float()[:, None]
    tolerance = scale * (2.0**-6 if math_mode == "native_bf16" else 2.0**-18)
    assert bool(((logits - picked).abs() <= tolerance).all())
    if math_mode == "native_bf16":
        assert float((logits == picked).float().mean()) > 0.999
    # The selected scores reach the dense top_k cutoff.
    cutoff = dense.topk(top_k, dim=1).values[:, -1:]
    assert bool((logits >= cutoff - tolerance).all())


def test_raw_score_output_rejects_index_only_sort():
    _blackwell()
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    q, k, weights, q_scale, k_scale, _ = _exact_inputs(64, 4096)
    starts = torch.zeros(64, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="ordered=True"):
        ThrowawayTopK(
            q,
            k,
            weights,
            starts,
            starts + 4096,
            k_scale=k_scale,
            q_scale=q_scale,
            top_k=512,
            values=True,
            sort=True,
        )


def test_large_scores_and_paired_head_sum_reject_unsupported_configurations():
    _blackwell()
    from flashinfer import FP8MQATopKWrapper

    common = dict(
        backend="cutedsl",
        max_context_length=16384,
        max_chunk_size=64,
        max_batch_size=1,
        device="cuda",
    )
    for heads, encoding in ((64, "fp8"), (32, "mxfp8")):
        with pytest.raises(ValueError, match="H64 MXFP8"):
            FP8MQATopKWrapper(
                num_heads=heads,
                qkv_dtype=encoding,
                top_k=4096,
                return_topk_scores=True,
                **common,
            )
    with pytest.raises(ValueError, match="paired_head_sum"):
        FP8MQATopKWrapper(num_heads=64, qkv_dtype="fp8", paired_head_sum=True, **common)
    with pytest.raises(ValueError, match="paired_head_sum"):
        FP8MQATopKWrapper(
            num_heads=64,
            qkv_dtype="mxfp8",
            math_mode="native_bf16",
            logits_dtype=torch.bfloat16,
            paired_head_sum=True,
            **common,
        )


@pytest.mark.parametrize("paired", [False, True])
def test_paired_head_sum_matches_its_reduction_order(paired):
    """Unstructured operands: FP32 scores equal a float32 reduction in the chosen order."""
    _blackwell()
    rows, keys, top_k = 64, 16384, 2048
    torch.manual_seed(91)
    q = (torch.randn((rows, HEADS, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    k = (torch.randn((keys, 128), device="cuda") * 0.1).to(torch.float8_e4m3fn)
    weights = (torch.randn((rows, HEADS), device="cuda") * 0.2).to(torch.bfloat16)
    k_scale = torch.full((keys, 4), 127, device="cuda", dtype=torch.uint8)
    q_scale = torch.full((rows, HEADS, 4), 127, device="cuda", dtype=torch.uint8)
    wrapper = _wrapper(
        top_k,
        keys,
        rows,
        "relu_strict",
        torch.float32,
        sort=True,
        paired_head_sum=paired,
    )
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    indices, logits, lengths = wrapper.run(
        q, weights, k, k_scale=k_scale, q_scale=q_scale
    )
    torch.cuda.synchronize()
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0
    # Unit block scales keep every E4M3 product and the 128-term dot exact in
    # float64; rounding it to FP32 is the dot the kernel accumulates when the
    # FP32 accumulation is exact as well, which holds for most keys.
    dots = (
        torch.einsum("qhd,kd->qhk", q.float().double(), k.float().double())
        .relu_()
        .float()
    )
    w = weights.float()
    chains = [torch.zeros_like(dots[:, 0]) for _ in range(4)]
    for head in range(HEADS):
        chains[head % 4] = torch.addcmul(
            chains[head % 4].double(), dots[:, head].double(), w[:, head, None].double()
        ).float()
    if paired:
        dense = (chains[0] + chains[2]) + (chains[1] + chains[3])
    else:
        dense = chains[0] + chains[1] + chains[2] + chains[3]
    other = (
        (chains[0] + chains[1] + chains[2] + chains[3])
        if paired
        else ((chains[0] + chains[2]) + (chains[1] + chains[3]))
    )
    picked, swapped = dense.gather(1, indices.long()), other.gather(1, indices.long())
    # The matching order reproduces more scores bit for bit than the other one.
    assert float((logits == picked).float().mean()) > float(
        (logits == swapped).float().mean()
    )
    assert float((logits == picked).float().mean()) > 0.9
    # Every slot holds the score of its own index, in ascending index order,
    # and the selection reaches the dense cutoff.
    tolerance = float((dots.abs().amax() * w.abs().amax())) * 2.0**-18
    assert bool(((logits - picked).abs() <= tolerance).all())
    assert bool((indices[:, 1:] > indices[:, :-1]).all())
    assert bool((lengths == top_k).all())
    ends = keys - rows + torch.arange(1, rows + 1, device="cuda")
    dense.masked_fill_(
        torch.arange(keys, device="cuda")[None, :] >= ends[:, None], -torch.inf
    )
    assert bool((indices < ends[:, None]).all())
    assert bool((logits >= dense.topk(top_k, dim=1).values[:, -1:] - tolerance).all())


def test_ordered_follows_supplied_rows_pools_and_out():
    """The ordering stage covers exactly the supplied rows, on every K binding."""
    _blackwell()
    capacity, top_k, keys, kv_len = 128, 512, 4096, 4096
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(capacity, keys)
    reference = scores.to(torch.bfloat16)
    wrapper = _wrapper(top_k, keys, capacity, "native_bf16", torch.bfloat16, sort=True)
    kv = torch.tensor([0, kv_len], dtype=torch.int32, device="cuda")

    def step(rows, key_pool, scale_pool, **options):
        qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
        wrapper.plan(qo, kv, num_query_rows=rows)
        result = wrapper.run(
            q[:rows],
            weights[:rows],
            key_pool,
            k_scale=scale_pool,
            q_scale=q_scale[:rows],
            **options,
        )
        torch.cuda.synchronize()
        _check(
            wrapper,
            result,
            reference[:rows],
            _ends(kv_len, rows, rows),
            top_k,
            ordered=True,
        )
        return result[0]

    step(64, k, k_scale)
    # A second K binding copies the engine whose ordering stage is already sliced.
    k2, k_scale2 = k.clone(), k_scale.clone()
    wrapper.prepare_pool(k2, k_scale=k_scale2)
    step(64, k2, k_scale2)
    step(32, k2, k_scale2)
    step(capacity, k, k_scale)
    step(32, k, k_scale)
    out = torch.full((32, top_k), -5, dtype=torch.int32, device="cuda")
    assert step(32, k, k_scale, out=out) is out
    # A zero-row step still launches.
    assert step(0, k, k_scale).numel() == 0
    step(64, k, k_scale)


@pytest.mark.parametrize("top_k,keys", [(2048, 524288), (16384, 65536)])
def test_order_topk_max_bitmap_and_large_k(top_k, keys):
    """K5 OrderTopK handles the maximum 16384-word bitmap (524288 keys) and top_k=16384."""
    _blackwell()
    rows = 16
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(rows, keys)
    wrapper = _wrapper(top_k, keys, rows, "relu_strict", torch.float32, sort=True)
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    result = wrapper.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)
    torch.cuda.synchronize()
    _check(wrapper, result, scores, _ends(keys, rows, rows), top_k, ordered=True)


@pytest.mark.parametrize("sort", [False, True])
def test_large_query_wave_scores_avoid_shared_block_fp8(sort):
    """m >= 4 * sms with FP32 weights must use a selector that publishes scores."""
    _blackwell()
    from flashinfer import FP8MQATopKWrapper

    sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    rows = ((4 * sms + 63) // 64) * 64
    keys, top_k = 65536, 2048
    q, k, weights_bf16, q_scale, k_scale, scores = _exact_inputs(rows, keys)
    weights = weights_bf16.float()
    wrapper = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=HEADS,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        num_keys=keys,
        device="cuda",
        qkv_dtype="mxfp8",
        math_mode="native_bf16",
        logits_dtype=torch.bfloat16,
        weights_dtype=torch.float32,
        return_topk_scores=True,
        return_valid_lengths=True,
        sort=sort,
    )
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    result = wrapper.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)
    torch.cuda.synchronize()
    _check(
        wrapper,
        result,
        scores.to(torch.bfloat16),
        _ends(keys, rows, rows),
        top_k,
        ordered=sort,
    )


def test_large_query_wave_dsv4_paired_head_sum(monkeypatch):
    """m >= 4 * sms on DS-V4-Flash MXFP8 with paired_head_sum must stay on fp4_safe_filter."""
    _blackwell()
    import inspect

    from flashinfer import FP8MQATopKWrapper
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import (
        api,
        fp4_safe_filter,
    )

    # Observe the actual K2 specialization even if a previous test warmed both caches.
    kernel = fp4_safe_filter.FP4PrefillMQALogitsKernel
    init = kernel.__init__
    filters = []

    def record(instance, *args, **kwargs):
        init(instance, *args, **kwargs)
        filters.append((type(instance), instance.flex_reduction))

    monkeypatch.setattr(api, "compile_filter", inspect.unwrap(api.compile_filter))
    monkeypatch.setattr(kernel, "__init__", record)

    sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    rows = ((4 * sms + 63) // 64) * 64
    phys_keys, top_k, ratio = 16384, 512, 4
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(rows, phys_keys)
    wrapper = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=HEADS,
        top_k=top_k,
        max_context_length=phys_keys * ratio,
        max_chunk_size=rows,
        max_batch_size=1,
        num_keys=phys_keys,
        device="cuda",
        compression_ratio=ratio,
        qkv_dtype="mxfp8",
        math_mode="relu_strict",
        logits_dtype=torch.float32,
        weights_dtype=torch.bfloat16,
        model_config="DS-V4-Flash",
        paired_head_sum=True,
    )
    qo = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, phys_keys * ratio], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    wrapper.prepare_pool(k, k_scale=k_scale)
    assert filters == [(kernel, True)]
    indices = wrapper.run(q, weights, k, k_scale=k_scale, q_scale=q_scale)
    torch.cuda.synchronize()
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0
    assert indices.shape == (rows, top_k) and bool((indices >= 0).all())


@pytest.mark.parametrize("sort", [False, True])
def test_packed_requests_return_scores(sort):
    """Packed multi-request plans localize indices while keeping logits and lengths aligned."""
    _blackwell()
    from flashinfer import FP8MQATopKWrapper

    rows_per = (32, 32)
    lens_per = (4096, 4096)
    total_q, total_k, top_k = sum(rows_per), sum(lens_per), 512
    q, k, weights, q_scale, k_scale, scores = _exact_inputs(total_q, total_k)
    # Both slices were identical. Keep exact powers of two but make an incorrect
    # request offset in either the key pool or its scale pool observable.
    second = slice(lens_per[0], None)
    k[second] = (k[second].float() * 0.5).to(k.dtype)
    k_scale[second] += 2
    scores[:, second] *= 2
    wrapper = FP8MQATopKWrapper(
        backend="cutedsl",
        num_heads=HEADS,
        top_k=top_k,
        max_context_length=max(lens_per),
        max_chunk_size=total_q,
        max_batch_size=2,
        num_keys=total_k,
        device="cuda",
        qkv_dtype="mxfp8",
        math_mode="relu_strict",
        logits_dtype=torch.float32,
        weights_dtype=torch.bfloat16,
        return_topk_scores=True,
        return_valid_lengths=True,
        sort=sort,
    )
    qo = torch.tensor([0, rows_per[0], total_q], dtype=torch.int32, device="cuda")
    kv = torch.tensor([0, lens_per[0], total_k], dtype=torch.int32, device="cuda")
    wrapper.plan(qo, kv)
    indices, logits, lengths = wrapper.run(
        q, weights, k, k_scale=k_scale, q_scale=q_scale
    )
    torch.cuda.synchronize()
    assert wrapper.error.item() == 0 and wrapper.repair_error.item() == 0
    for req in range(2):
        r0, r1 = int(qo[req]), int(qo[req + 1])
        k0, k1 = int(kv[req]), int(kv[req + 1])
        sub_ends = _ends(k1 - k0, r1 - r0, r1 - r0)
        sub_idx = indices[r0:r1]
        sub_ref = scores[r0:r1, k0:k1]
        sub_log = logits[r0:r1]
        sub_len = lengths[r0:r1]
        assert torch.equal(sub_len.long(), sub_ends.clamp(max=top_k))
        assert bool(((sub_idx >= 0) & (sub_idx < sub_ends[:, None])).all())
        if sort:
            assert bool((sub_idx[:, 1:] > sub_idx[:, :-1]).all())
        assert torch.equal(sub_log, sub_ref.gather(1, sub_idx.long()))
        got = sub_log.sort(1, descending=True).values
        hidden = torch.arange(k1 - k0, device="cuda")[None, :] >= sub_ends[:, None]
        ref_top = sub_ref.masked_fill(hidden, -torch.inf).topk(top_k, dim=1).values
        assert torch.equal(got, ref_top)
