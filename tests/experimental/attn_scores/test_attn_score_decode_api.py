# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""FP8PagedMQATopKWrapper behaviour, observed only through its public results.

The tests follow the documented paged contract: a fused [pages, page_size, 1, 132]
pool, compressed per-request lengths, a logical-to-physical page table, and
row t of request b seeing max(0, length - next_n + t + 1) keys. Results are
compared with an FP32 reference that reads keys back from the same pool.
"""

import gc
import subprocess
import sys
import weakref
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from tests.experimental.attn_scores.attn_score_reference import (
    check_decode,
    decode_case,
    fp8,
    head_split_decode_case,
    reference_scores,
    requires_sm100f,
)

# NOTE: Keep this test file lean. Add a test or parameter combination only when it
# covers a meaningful failure that existing cases would miss. Use the simplest setup and
# assertion that expose the failure. Keep temporary repros, diagnostic checks, and
# exploratory sweeps local.

pytestmark = requires_sm100f
TEST_KEYS = 16384


def separate_metadata(enabled):
    """Scope a wrapper's construction to K2 without the inline balanced scan.

    Its chain then runs METADATA and BALANCE as their own kernels, once per step.
    """
    if not enabled:
        return nullcontext()
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        use_tactic,
    )

    return use_tactic(AttnScoreTactic(inline_balanced=False))


def banked_publication():
    """Pair banked publication with the pipeline sampler."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        use_tactic,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    return use_tactic(
        AttnScoreTactic(_global_pooled=False),
        sampler=SamplerTactic(implementation="pipeline"),
    )


def make_wrapper(case, *, heads, max_keys, top_k=512, max_batch=None, **kwargs):
    from flashinfer import FP8PagedMQATopKWrapper

    batch = case.seq_lens.numel()
    return FP8PagedMQATopKWrapper(
        num_heads=heads,
        max_context_length=max_keys,
        max_chunk_size=(max_batch or batch) * case.next_n,
        max_batch_size=max_batch or batch,
        device="cuda",
        page_size=case.page_size,
        top_k=top_k,
        **kwargs,
    )


def run_eager(wrapper, case, **kwargs):
    wrapper.plan(case.seq_lens, case.block_table, next_n=case.next_n)
    indices = wrapper.run(case.q, case.weights, case.pool, **kwargs)
    torch.cuda.synchronize()
    return indices


# Lengths mix empty requests, requests shorter than top_k, a ragged middle and a
# full-capacity request, so one call covers padding, short and sampled rows.
def ragged_lengths(batch, max_keys, seed):
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, max_keys + 1, (batch,), generator=generator).tolist()
    lengths[0] = 0
    lengths[-1] = max_keys
    if batch > 2:
        lengths[1] = 300
    return lengths


@pytest.mark.parametrize("heads", [4, 8, 32, 64])
@pytest.mark.parametrize("next_n", [1, 5])
def test_l0_shapes_match_reference(heads, next_n):
    """The L0 decode cells: B128, 32K keys, Q1 and Q5 (MTP=4)."""
    max_keys = 32768
    case = decode_case(
        ragged_lengths(128, max_keys, seed=heads),
        next_n,
        heads,
        page_size=64,
        max_keys=max_keys,
        seed=heads + next_n,
    )
    indices = run_eager(make_wrapper(case, heads=heads, max_keys=max_keys), case)
    check_decode(indices, case, 512)


@pytest.mark.parametrize(
    ("page_size", "batch", "max_keys"),
    [
        (32, 8, TEST_KEYS),
        (64, 8, TEST_KEYS),
        (128, 8, TEST_KEYS),
        (64, 33, TEST_KEYS),
        (64, 1, 131072),
    ],
)
def test_page_sizes_and_batches_match_reference(page_size, batch, max_keys):
    case = decode_case(
        ragged_lengths(batch, max_keys, seed=batch),
        1,
        8,
        page_size=page_size,
        max_keys=max_keys,
        seed=page_size + batch,
    )
    check_decode(
        run_eager(make_wrapper(case, heads=8, max_keys=max_keys), case), case, 512
    )


def test_million_key_decode_then_short_replay():
    keys = 1 << 20
    case = decode_case([keys], 1, 4, page_size=64, max_keys=keys)
    wrapper = make_wrapper(case, heads=4, max_keys=keys)
    check_decode(run_eager(wrapper, case), case, 512)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = wrapper.run(case.q, case.weights, case.pool)
    case.seq_lens.fill_(3073)
    indices.fill_(-1)
    graph.replay()
    check_decode(indices, case, 512)


def test_decode_sampling_and_bank_limits():
    from flashinfer import ThrowawayTopKSpec

    case = decode_case([8192], 1, 8, page_size=64, max_keys=8192)

    def wrapper(**limits):
        return make_wrapper(
            case, heads=8, max_keys=8192, spec=ThrowawayTopKSpec(**limits)
        )

    with pytest.raises(ValueError, match="max_samples"):
        wrapper(max_samples=256)
    with pytest.raises(ValueError, match="max_candidates"):
        wrapper(max_candidates=512)
    with banked_publication(), pytest.raises(ValueError, match="max_num_banks"):
        run_eager(wrapper(max_samples=512, max_num_banks=1), case)


def test_capped_samples_on_l0_shape_match_reference():
    """A sample cap below the plane sized from the context capacity still runs."""
    from flashinfer import ThrowawayTopKSpec

    max_keys = 32768
    case = decode_case(
        ragged_lengths(128, max_keys, seed=4), 1, 4, page_size=64, max_keys=max_keys
    )
    wrapper = make_wrapper(
        case, heads=4, max_keys=max_keys, spec=ThrowawayTopKSpec(max_samples=512)
    )
    check_decode(run_eager(wrapper, case), case, 512)


def test_fast_relu_sampler_mask_matches_reference():
    from flashinfer.experimental.attn_scores.prims_ts import use_tactic
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_tactics import (
        SamplerTactic,
    )

    max_keys = 32768
    case = decode_case([max_keys], 1, 32, page_size=64, max_keys=max_keys, seed=17)
    sampler = SamplerTactic(
        cta_shards=16,
        implementation="max_ctas",
        mode="parallel",
        row_aligned=True,
        relu_alu_count=2,
        relu_alu_period=8,
    )
    with use_tactic(sampler=sampler):
        wrapper = make_wrapper(case, heads=32, max_keys=max_keys, math_mode="relu_fast")
        indices = run_eager(wrapper, case)
    check_decode(indices, case, 512)


@pytest.mark.parametrize(("top_k", "next_n"), [(1024, 1), (2048, 2), (512, 8)])
def test_topk_and_query_rows_match_reference(top_k, next_n):
    case = decode_case(
        ragged_lengths(8, TEST_KEYS, seed=top_k),
        next_n,
        8,
        page_size=64,
        max_keys=TEST_KEYS,
        seed=top_k + next_n,
    )
    wrapper = make_wrapper(case, heads=8, max_keys=TEST_KEYS, top_k=top_k)
    check_decode(run_eager(wrapper, case), case, top_k)


@pytest.mark.parametrize(
    ("top_k", "next_n", "page_size"), [(512, 1, 64), (2048, 2, 32)]
)
def test_strict_math_selects_reference_keys(top_k, next_n, page_size):
    case = decode_case(
        ragged_lengths(8, TEST_KEYS, 3),
        next_n,
        8,
        page_size=page_size,
        max_keys=TEST_KEYS,
    )
    wrapper = make_wrapper(
        case, heads=8, max_keys=TEST_KEYS, math_mode="relu_strict", top_k=top_k
    )
    check_decode(run_eager(wrapper, case), case, top_k)
    if next_n > 1:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            indices = wrapper.run(case.q, case.weights, case.pool)
        case.seq_lens.copy_(case.seq_lens.flip(0))
        graph.replay()
        torch.cuda.synchronize()
        check_decode(indices, case, top_k)


def test_replan_replaces_lengths_for_multi_tile_decode():
    # Two query tiles per request and a pool larger than L2 select raster order.
    batch, next_n, heads = 64, 5, 64
    case = decode_case([8192] * batch, next_n, heads, page_size=64, max_keys=TEST_KEYS)
    wrapper = make_wrapper(case, heads=heads, max_keys=TEST_KEYS)
    out = torch.full((batch * next_n, 512), 2048, dtype=torch.int32, device="cuda")
    first = replace(case, seq_lens=out.flatten()[:batch])
    run_eager(wrapper, first)

    # After an eager replan the previous lengths are free for the caller to reuse.
    assert run_eager(wrapper, case, out=out) is out
    check_decode(out, case, 512)


def test_query_and_page_pool_can_share_the_same_base_address():
    case = decode_case([8192], 1, 8, page_size=64, max_keys=8192)
    wrapper = make_wrapper(case, heads=8, max_keys=8192)
    query = case.pool.flatten()[: case.q.numel()].view(case.q.dtype).view_as(case.q)
    shared = replace(case, q=query)
    check_decode(run_eager(wrapper, shared), shared, 512)
    # Rebinding separates the query and pool while retaining both layouts.
    independent = replace(case, pool=case.pool.clone())
    check_decode(run_eager(wrapper, independent), independent, 512)


def test_out_argument_is_filled_and_returned():
    max_keys = 8192
    case = decode_case([5000, 100, 8192], 1, 8, page_size=64, max_keys=max_keys)
    wrapper = make_wrapper(case, heads=8, max_keys=max_keys)
    out = torch.full((3, 512), 7, dtype=torch.int32, device="cuda")
    returned = run_eager(wrapper, case, out=out)
    assert returned is out
    check_decode(out, case, 512)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        returned = wrapper.run(case.q, case.weights, case.pool, out=out)
    assert returned is out
    case.seq_lens.copy_(torch.tensor([511, 512, 513], dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    check_decode(out, case, 512)


def test_out_overlapping_workspace_scores_is_rejected():
    max_keys = 8192
    case = decode_case([5000, 100, 8192], 1, 8, page_size=64, max_keys=max_keys)
    wrapper = make_wrapper(case, heads=8, max_keys=max_keys, return_topk_scores=True)
    indices, scores = run_eager(wrapper, case)
    check_decode(indices, case, 512)
    check_returned_scores(indices, scores, case)
    with pytest.raises(ValueError, match="overlap"):
        wrapper.run(case.q, case.weights, case.pool, out=scores.view(torch.int32))
    returned, returned_scores = wrapper.run(
        case.q, case.weights, case.pool, out=indices
    )
    torch.cuda.synchronize()
    assert returned is indices
    check_decode(returned, case, 512)
    check_returned_scores(returned, returned_scores, case)


def test_negative_weights_rejected_before_launch():
    case = decode_case([5000], 1, 8, page_size=64, max_keys=8192)
    wrapper = make_wrapper(case, heads=8, max_keys=8192)
    wrapper.plan(case.seq_lens, case.block_table)
    # The imaginary part of a conjugate is a lazy negative view.
    storage = torch.empty_like(case.weights, dtype=torch.complex64)
    weights = storage.conj().imag.as_strided(
        case.weights.shape, case.weights.stride(), 0
    )
    weights.copy_(case.weights)
    assert weights.is_contiguous() and weights.is_neg()
    with pytest.raises(ValueError, match="weights must not be a negative view"):
        wrapper.run(case.q, weights, case.pool)
    check_decode(wrapper.run(case.q, case.weights, case.pool), case, 512)


def test_out_view_as_returns_caller_tensor():
    max_keys = 8192
    case = decode_case([5000, 100, 8192], 1, 8, page_size=64, max_keys=max_keys)
    wrapper = make_wrapper(case, heads=8, max_keys=max_keys)
    out = torch.full((3, 512), 7, dtype=torch.int32, device="cuda")
    first = run_eager(wrapper, case, out=out)
    assert first is out
    check_decode(first, case, 512)
    with pytest.raises(ValueError, match="negative view"):
        wrapper.run(case.q, case.weights, case.pool, out=torch._neg_view(out))
    alias = out.view_as(out)
    alias.fill_(-3)
    second = wrapper.run(case.q, case.weights, case.pool, out=alias)
    torch.cuda.synchronize()
    assert second is alias
    check_decode(second, case, 512)


def test_contiguous_singleton_stride_out_matches_reference():
    max_keys = 8192
    case = decode_case([5000], 1, 8, page_size=64, max_keys=max_keys)
    wrapper = make_wrapper(case, heads=8, max_keys=max_keys)
    run_eager(wrapper, case)
    backing = torch.full((1, 1024), -7, dtype=torch.int32, device="cuda")
    out = backing[:, :512]
    assert out.is_contiguous() and out.stride() == (1024, 1)
    returned = wrapper.run(case.q, case.weights, case.pool, out=out)
    torch.cuda.synchronize()
    assert returned is out
    check_decode(out, case, 512)
    assert torch.all(backing[:, 512:] == -7)


def check_returned_scores(indices, scores, case):
    """Check scores at the selected logical IDs, including short rows."""
    assert scores.dtype == torch.float32 and scores.shape == indices.shape
    reference = torch.full(indices.shape, -torch.inf)
    ids = indices.cpu().long()
    for request, length in enumerate(case.seq_lens.tolist()):
        if length:
            rows = slice(request * case.next_n, (request + 1) * case.next_n)
            keys, scales = case.request_keys(request, length)
            logits = reference_scores(
                case.q[request], case.weights[request], keys, scales
            )
            chosen = ids[rows]
            selected = logits.gather(1, chosen.clamp_min(0))
            reference[rows] = selected.masked_fill(
                (chosen < 0) | selected.isnan(), -torch.inf
            )
    torch.testing.assert_close(scores.cpu(), reference, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize(("pooled", "next_n"), [(True, 1), (False, 5)])
def test_deterministic_decode_prefers_smaller_indices(pooled, next_n):
    """Exercise pooled and banked tie rescue with request-local logical IDs."""
    keys, page_size = 8192, 64
    case = decode_case([keys, keys], next_n, 8, page_size=page_size, max_keys=keys)
    case.q.copy_(torch.ones_like(case.q, dtype=torch.float32).to(case.q.dtype))
    case.weights.fill_(1)
    pages = case.pool.view(case.pool.shape[0], -1)
    packed_keys = pages[:, : page_size * 128]
    one, two = torch.tensor([1, 2], dtype=case.q.dtype).view(torch.uint8).tolist()
    packed_keys.fill_(one)
    pages[:, page_size * 128 :].view(torch.float32).fill_(1)
    # Logical page 15 of request 1 scores higher. The remaining winners
    # must come from the low end of a tie that covers the rest of the row.
    packed_keys[case.block_table[1, 15].long()] = two
    with nullcontext() if pooled else banked_publication():
        wrapper = make_wrapper(
            case,
            heads=8,
            max_keys=keys,
            deterministic=True,
            sort=pooled,
            return_topk_scores=True,
        )
    indices, scores = run_eager(wrapper, case)
    small = torch.arange(512, dtype=indices.dtype, device=indices.device)
    high = small[:page_size] + 15 * page_size
    expected = torch.cat((small[:-page_size], high))
    ordered = indices if pooled else indices.sort(dim=1).values
    assert torch.equal(ordered[:next_n], small.expand(next_n, -1))
    assert torch.equal(ordered[next_n:], expected.expand(next_n, -1))
    check_returned_scores(indices, scores, case)


@pytest.mark.parametrize(
    ("banked", "math_mode"), [(False, "relu_fast"), (True, "relu_strict")]
)
def test_sorted_decode_scores_follow_rebound_inputs_on_replay(banked, math_mode):
    """Sorted output keeps scores paired across template rebind and graph replay."""
    keys, page_size = 8192, 64
    case = decode_case([keys, 300, 17], 5, 8, page_size=page_size, max_keys=keys)
    with banked_publication() if banked else nullcontext():
        wrapper = make_wrapper(
            case,
            heads=8,
            max_keys=keys,
            math_mode=math_mode,
            sort=True,
            return_topk_scores=True,
        )
    run_eager(wrapper, case)
    rebound = replace(
        case,
        q=case.q.clone(),
        weights=case.weights.clone(),
        pool=case.pool.clone(),
        block_table=case.block_table.clone(),
        seq_lens=case.seq_lens.clone(),
    )
    rebound.weights[2].mul_(2)
    rebound.block_table[2].copy_(rebound.block_table[2].roll(1))
    out = torch.empty((15, 512), device="cuda", dtype=torch.int32)
    run_eager(wrapper, rebound, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices, scores = wrapper.run(rebound.q, rebound.weights, rebound.pool, out=out)
    assert indices is out
    assert wrapper.sort and wrapper.return_topk_scores and not wrapper.deterministic
    for lengths in ([keys, 300, 17], [23, keys, 0]):
        rebound.seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        # A NaN in a short request must still return its index.
        page = rebound.block_table[0 if lengths[0] < 512 else 2, 0]
        rebound.pool.view(-1, page_size * 132)[page.long(), 0] = 0x7F
        graph.replay()
        torch.cuda.synchronize()
        check_decode(indices, rebound, 512)
        ordered = indices.masked_fill(indices < 0, keys)
        assert torch.equal(ordered, ordered.sort(dim=1).values)
        check_returned_scores(indices, scores, rebound)


@pytest.mark.parametrize("empty", [False, True], ids=["ragged", "empty-requests"])
def test_graph_replay_tracks_lengths_pages_and_queries(empty):
    """One capture serves later steps with new lengths, page tables and queries."""
    if empty:
        max_keys = 131072
        initial = [max_keys, 16384, 1, 4096, 0, 8192, 513, 1024] * 4
        case = decode_case(initial, 4, 64, page_size=64, max_keys=max_keys, seed=0)
        wrapper = make_wrapper(case, heads=64, max_keys=max_keys)
        # Requests move between empty and the full capacity across replays.
        replay_lengths = [[0, 1, 8192, max_keys, 0, 511, 16384, 32768] * 4]
    else:
        case = decode_case(
            ragged_lengths(8, TEST_KEYS, 7), 5, 8, page_size=64, max_keys=TEST_KEYS
        )
        wrapper = make_wrapper(case, heads=8, max_keys=TEST_KEYS)
        replay_lengths = [ragged_lengths(8, TEST_KEYS, 20 + step) for step in range(3)]
    run_eager(wrapper, case)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = wrapper.run(case.q, case.weights, case.pool)

    generator = torch.Generator().manual_seed(8)
    for lengths in replay_lengths:
        case.seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        if not empty:
            shuffled = case.block_table.flatten()[
                torch.randperm(case.block_table.numel(), generator=generator)
            ]
            case.block_table.copy_(shuffled.reshape(case.block_table.shape))
            case.q.copy_(fp8(case.q.shape, generator))
            case.weights.copy_(torch.rand(case.weights.shape, generator=generator))
        graph.replay()
        torch.cuda.synchronize()
        check_decode(indices, case, 512)


def test_independent_wrappers_replay_independent_graphs():
    """Two graphs of one shape on separate wrappers keep their own outputs."""
    cases = [
        decode_case(
            ragged_lengths(8, TEST_KEYS, s),
            1,
            8,
            page_size=64,
            max_keys=TEST_KEYS,
            seed=s,
        )
        for s in (1, 2)
    ]
    wrappers = [make_wrapper(case, heads=8, max_keys=TEST_KEYS) for case in cases]
    graphs, outputs = [], []
    for case, wrapper in zip(cases, wrappers, strict=True):
        run_eager(wrapper, case)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs.append(wrapper.run(case.q, case.weights, case.pool))
        graphs.append(graph)
    for graph in reversed(graphs):
        graph.replay()
    torch.cuda.synchronize()
    for case, out in zip(cases, outputs, strict=True):
        check_decode(out, case, 512)


def test_run_rejects_unprepared_capture():
    keys = 8192
    case = decode_case([keys], 1, 8, page_size=64, max_keys=keys)
    wrapper = make_wrapper(case, heads=8, max_keys=keys)
    wrapper.plan(case.seq_lens, case.block_table)
    graph = torch.cuda.CUDAGraph()
    with (
        torch.cuda.graph(graph),
        pytest.raises(RuntimeError, match="run each input shape once eagerly"),
    ):
        wrapper.run(case.q, case.weights, case.pool)


def test_all_keys_tied_returns_distinct_valid_keys():
    """Identical keys tie for every row and force bounded recovery."""
    case = decode_case([TEST_KEYS] * 8, 1, 8, page_size=64, max_keys=TEST_KEYS)
    pages = case.pool.view(case.pool.shape[0], -1)  # per page: keys, then scales
    keys = pages[:, : 64 * 128].reshape(-1, 64, 128)
    keys.copy_(keys[:1, :1].clone().expand_as(keys))
    ones = torch.ones(pages.shape[0], 64, device="cuda").view(torch.uint8)
    pages[:, 64 * 128 :] = ones.reshape(pages.shape[0], -1)
    check_decode(
        run_eager(make_wrapper(case, heads=8, max_keys=TEST_KEYS), case), case, 512
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (dict(num_heads=12), "head geometry"),
        (dict(num_heads=16), "head geometry"),
        (dict(page_size=48), "page size 32/64/128"),
        (dict(top_k=300), "top_k=512/1024/2048"),
        (dict(strategy="full"), "selective only"),
        (dict(backend="cutedsl"), "backend='primsts' only"),
        (dict(head_dim=64), "head_dim 128"),
        (dict(qkv_dtype="mxfp4"), "FP8 Q/K"),
        (dict(logits_dtype=torch.bfloat16), "FP32 weights and logits"),
        (dict(weights_dtype=torch.bfloat16), "FP32 weights and logits"),
        (dict(model_config="DS-V3.2"), "model_config must match"),
    ],
)
def test_constructor_rejects_unsupported_arguments(change, match):
    from flashinfer import FP8PagedMQATopKWrapper

    args = dict(
        num_heads=8,
        max_context_length=8192,
        max_chunk_size=8,
        max_batch_size=8,
        device="cuda",
    )
    with pytest.raises(ValueError, match=match):
        FP8PagedMQATopKWrapper(**{**args, **change})


def test_constructor_accepts_prefill_keywords():
    from flashinfer import FP8PagedMQATopKWrapper

    wrapper = FP8PagedMQATopKWrapper(
        max_context_length=8192,
        max_chunk_size=8,
        max_batch_size=8,
        device="cuda",
        strategy="selective",
        backend="primsts",
        num_heads=32,
        head_dim=128,
        top_k=512,
        math_mode="relu_strict",
        compression_ratio=4,
        qkv_dtype="fp8",
        logits_dtype=torch.float32,
        weights_dtype=torch.float32,
        model_config="GLM-5.3-Flash",
    )
    assert wrapper.strategy == "selective"
    assert wrapper.resolved_backend == "primsts"
    assert wrapper.compression_ratio == 4
    assert wrapper.math_mode == "relu_strict"


@pytest.mark.parametrize(
    ("capacity", "message"),
    [
        ({"max_batch_size": 257}, "at most 256 requests"),
        ({"max_context_length": 1048577 * 4}, "1048576 compressed keys"),
    ],
)
def test_decode_constructor_enforces_the_serving_envelope(capacity, message):
    from flashinfer import FP8PagedMQATopKWrapper

    options = dict(
        num_heads=8,
        max_context_length=1048576 * 4,
        compression_ratio=4,
        max_batch_size=256,
        max_chunk_size=2048,
        device="cuda:0",
    )
    with pytest.raises(ValueError, match=message):
        FP8PagedMQATopKWrapper(**(options | capacity))


# A fresh process, so no earlier construction has already warned.
UNTUNED_WARNING_PROBE = """
import warnings
from flashinfer import FP8PagedMQATopKWrapper

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for _ in range(2):
        FP8PagedMQATopKWrapper(
            num_heads=8,
            max_context_length=8192,
            max_batch_size=1,
            max_chunk_size=1,
            device="cuda:0",
        )
print(sum("tuned only for B200/B300" in str(w.message) for w in caught))
"""


def test_decode_warns_once_on_an_untuned_architecture():
    """B200 and B300 construct silently; other SM100-family GPUs warn once."""
    untuned = torch.cuda.get_device_capability(0) not in ((10, 0), (10, 3))
    result = subprocess.run(
        [sys.executable, "-c", UNTUNED_WARNING_PROBE],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stdout.split()[-1] == str(int(untuned)), result.stdout


def test_plan_rejects_capacity_violations():
    max_keys = 8192
    case = decode_case([100] * 4, 2, 8, page_size=64, max_keys=max_keys)
    wrapper = make_wrapper(case, heads=8, max_keys=max_keys, max_batch=4)
    capacity = "query or page-table capacity"
    with pytest.raises(ValueError, match=capacity):
        wrapper.plan(case.seq_lens, case.block_table[:, :1].contiguous(), next_n=2)
    with pytest.raises(ValueError, match=capacity):
        wrapper.plan(
            case.seq_lens, case.block_table, next_n=3
        )  # 4 x 3 > max_chunk_size


@pytest.mark.parametrize("next_n", [1, 5])
def test_decode_replay_stress(next_n):
    """Hundreds of replays with new lengths, page tables and queries stay exact.
    Long loops catch lifetime races (ring reuse, barrier release) that short ones miss."""
    max_keys, batch = 8192, 4
    case = decode_case([8192, 4000, 300, 0], next_n, 8, page_size=64, max_keys=max_keys)
    from flashinfer import FP8PagedMQATopKWrapper

    wrapper = FP8PagedMQATopKWrapper(
        num_heads=8,
        max_context_length=max_keys,
        max_chunk_size=batch * next_n,
        max_batch_size=batch,
        device="cuda",
        page_size=64,
    )
    wrapper.plan(case.seq_lens, case.block_table, next_n=next_n)
    wrapper.run(case.q, case.weights, case.pool)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = wrapper.run(case.q, case.weights, case.pool)

    generator = torch.Generator().manual_seed(next_n)
    for _ in range(200):
        lengths = torch.randint(0, max_keys + 1, (batch,), generator=generator)
        case.seq_lens.copy_(lengths.to(torch.int32))
        order = torch.randperm(case.block_table.numel(), generator=generator)
        case.block_table.copy_(
            case.block_table.flatten()[order.cuda()].reshape(case.block_table.shape)
        )
        case.q.copy_(fp8(case.q.shape, generator))
        graph.replay()
        torch.cuda.synchronize()
        check_decode(indices, case, 512)


def layer_cases(count, lengths, next_n):
    """The indexer layers of one step: their own Q, weights and KV pool, shared
    lengths and page table."""
    cases = [
        decode_case(
            lengths, next_n, 8, page_size=64, max_keys=TEST_KEYS, seed=70 + layer
        )
        for layer in range(count)
    ]
    first = cases[0]
    for case in cases[1:]:
        case.seq_lens, case.block_table = first.seq_lens, first.block_table
    return cases


@pytest.mark.parametrize(
    "next_n, separate", [(1, False), (5, False), (1, True), (5, True)]
)
def test_one_graph_runs_every_layer_after_one_eager_layer(next_n, separate):
    """After one eager layer, one capture runs layers with KV pools it never saw."""
    layers = layer_cases(4, ragged_lengths(8, TEST_KEYS, 71), next_n)
    first = layers[0]
    with separate_metadata(separate):
        wrapper = make_wrapper(first, heads=8, max_keys=TEST_KEYS)
    wrapper.plan(first.seq_lens, first.block_table, next_n=next_n)
    wrapper.run(first.q, first.weights, first.pool)
    torch.cuda.synchronize()
    outs = [torch.empty((8 * next_n, 512), dtype=torch.int32, device="cuda")]
    outs += [torch.empty_like(outs[0]) for _ in layers[1:]]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for case, out in zip(layers, outs, strict=True):
            wrapper.run(case.q, case.weights, case.pool, out=out)

    generator = torch.Generator().manual_seed(72)
    for step in range(3):
        lengths = ragged_lengths(8, TEST_KEYS, 73 + step)
        first.seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        for case in layers:
            case.q.copy_(fp8(case.q.shape, generator))
        graph.replay()
        torch.cuda.synchronize()
        for case, out in zip(layers, outs, strict=True):
            check_decode(out, case, 512)


def test_storage_does_not_grow_with_layers_or_steps():
    """New KV pools, fresh Q/weights and fresh length tensors allocate nothing."""
    layers = layer_cases(4, ragged_lengths(8, TEST_KEYS, 74), 1)
    first = layers[0]
    wrapper = make_wrapper(first, heads=8, max_keys=TEST_KEYS)

    def call(case):
        q, weights = case.q.clone(), case.weights.clone()
        # Earlier tests' cyclic garbage must not free memory mid-call.
        gc.collect()
        before = torch.cuda.memory_allocated()
        indices = wrapper.run(q, weights, case.pool)
        torch.cuda.synchronize()
        return indices, torch.cuda.memory_allocated() - before

    # The first step prepares the wrapper's storage.
    wrapper.plan(first.seq_lens, first.block_table)
    call(first)
    for step in range(3):
        seq_lens = torch.tensor(
            ragged_lengths(8, TEST_KEYS, 75 + step), dtype=torch.int32, device="cuda"
        )
        wrapper.plan(seq_lens, first.block_table)
        for case in layers:
            case.seq_lens = seq_lens
            indices, grown = call(case)
            assert grown == 0, f"run allocated {grown} bytes"
            check_decode(indices, case, 512)


def test_eager_run_releases_caller_tensors_and_memory():
    """Eager bindings must not retain caller tensors or their CUDA storage."""
    max_keys = 8192
    case = decode_case([5000, 100, 8192], 1, 8, page_size=64, max_keys=max_keys)
    wrapper = make_wrapper(case, heads=8, max_keys=max_keys)
    # First eager call prepares the template; its caller tensors must also die.
    first_q = case.q.clone()
    first_w = case.weights.clone()
    first_pool = case.pool.clone()
    first_out = torch.empty((3, 512), dtype=torch.int32, device="cuda")
    first_refs = [weakref.ref(t) for t in (first_q, first_w, first_pool, first_out)]
    wrapper.plan(case.seq_lens, case.block_table)
    returned = wrapper.run(first_q, first_w, first_pool, out=first_out)
    torch.cuda.synchronize()
    assert returned is first_out
    check_decode(first_out, case, 512)
    del returned, first_q, first_w, first_pool, first_out
    gc.collect()
    assert all(ref() is None for ref in first_refs)

    # Once template scratch is allocated, subsequent eager calls return to baseline.
    baseline = torch.cuda.memory_allocated()
    for _ in range(3):
        q = case.q.clone()
        weights = case.weights.clone()
        pool = case.pool.clone()
        out = torch.empty((3, 512), dtype=torch.int32, device="cuda")
        refs = [weakref.ref(t) for t in (q, weights, pool, out)]
        returned = wrapper.run(q, weights, pool, out=out)
        torch.cuda.synchronize()
        assert returned is out
        check_decode(out, case, 512)
        del returned, q, weights, pool, out
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert torch.cuda.memory_allocated() == baseline


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("batch, next_n", [(1, 1), (8, 5), (128, 1)])
def test_step_bounds_serve_every_layer(batch, next_n, separate):
    """The step's request bounds are published in its first layer only.

    K1 publishes them inline, or separate METADATA and BALANCE kernels run
    once per step. After one plan, every layer, and the first again after the
    others, matches the reference. The next plan publishes lengths refilled in
    place.
    """
    layers = layer_cases(3, ragged_lengths(batch, TEST_KEYS, 81), next_n)
    first = layers[0]
    with separate_metadata(separate):
        wrapper = make_wrapper(first, heads=8, max_keys=TEST_KEYS)
    for step in range(2):
        lengths = ragged_lengths(batch, TEST_KEYS, 82 + step)
        first.seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        wrapper.plan(first.seq_lens, first.block_table, next_n=next_n)
        for case in (*layers, first):
            check_decode(wrapper.run(case.q, case.weights, case.pool), case, 512)


def test_eager_layers_after_a_replay_publish_their_own_bounds():
    """Replaying another step's graph rewrites the bounds an eager step published.

    Requests A and B have the same shapes, so their layers share scratch. B's
    later eager layer must still read B's lengths after A's graph replays.
    """
    (short,) = layer_cases(1, [256], 1)
    wrapper = make_wrapper(short, heads=8, max_keys=TEST_KEYS)
    wrapper.plan(short.seq_lens, short.block_table)
    wrapper.run(short.q, short.weights, short.pool)
    out = torch.empty((1, 512), dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(short.q, short.weights, short.pool, out=out)
    first, second = layer_cases(2, [1024], 1)
    wrapper.plan(first.seq_lens, first.block_table)
    check_decode(wrapper.run(first.q, first.weights, first.pool), first, 512)
    graph.replay()
    check_decode(out, short, 512)
    check_decode(wrapper.run(second.q, second.weights, second.pool), second, 512)


@pytest.mark.parametrize("separate", [False, True])
def test_one_graph_per_input_shape_until_clear_pools(separate):
    """Bindings of one shape share scratch, so they share its one caller graph.

    A second graph of that shape is rejected; after the first graph is
    discarded, ``clear_pools`` and an eager run allow a recapture.
    A capture that aborts after its run also owns the workspace, so its retry
    is rejected the same way. The recapture publishes the step bounds again,
    with separate METADATA/BALANCE or inline K1 bounds, so its replay follows
    lengths changed in place.
    """
    layers = layer_cases(2, ragged_lengths(8, TEST_KEYS, 91), 1)
    first, second = layers
    with separate_metadata(separate):
        wrapper = make_wrapper(first, heads=8, max_keys=TEST_KEYS)
    wrapper.plan(first.seq_lens, first.block_table)
    wrapper.run(first.q, first.weights, first.pool)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(first.q, first.weights, first.pool)
    other = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError, match="one input shape serves one caller graph"),
        torch.cuda.graph(other),
    ):
        wrapper.run(second.q, second.weights, second.pool)

    del graph, other
    wrapper.clear_pools()
    wrapper.run(second.q, second.weights, second.pool)
    torch.cuda.synchronize()
    aborted, retry = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with pytest.raises(ValueError, match="caller abort"), torch.cuda.graph(aborted):
        wrapper.run(second.q, second.weights, second.pool)
        raise ValueError("caller abort")
    with (
        pytest.raises(RuntimeError, match="one input shape serves one caller graph"),
        torch.cuda.graph(retry),
    ):
        wrapper.run(second.q, second.weights, second.pool)

    del aborted, retry
    wrapper.clear_pools()
    wrapper.run(second.q, second.weights, second.pool)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = wrapper.run(second.q, second.weights, second.pool)
    lengths = ragged_lengths(8, TEST_KEYS, 92)
    second.seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    check_decode(indices, second, 512)


def test_one_wrapper_serves_a_graph_per_batch_shape():
    """The documented decode flow, with one caller graph per batch shape.

    One wrapper sized for 8 requests plans once per step and runs once per
    layer. Each batch shape runs one step eagerly, then captures its layers in
    its own graph. Later steps rewrite lengths and queries in place and replay
    both graphs; every layer of each matches the reference.
    """
    shapes = {
        batch: layer_cases(3, ragged_lengths(batch, TEST_KEYS, 95 + batch), 1)
        for batch in (8, 3)
    }
    wrapper = make_wrapper(shapes[8][0], heads=8, max_keys=TEST_KEYS)
    graphs = {}
    for batch, layers in shapes.items():
        first = layers[0]
        wrapper.plan(first.seq_lens, first.block_table)
        for case in layers:
            check_decode(wrapper.run(case.q, case.weights, case.pool), case, 512)
        outs = [torch.empty((batch, 512), dtype=torch.int32, device="cuda")]
        outs += [torch.empty_like(outs[0]) for _ in layers[1:]]
        wrapper.plan(first.seq_lens, first.block_table)
        graphs[batch] = (torch.cuda.CUDAGraph(), outs)
        # Retire unreachable recovery workspaces before their finalizers can
        # synchronize the device during capture.
        gc.collect()
        with torch.cuda.graph(graphs[batch][0]):
            for case, out in zip(layers, outs, strict=True):
                wrapper.run(case.q, case.weights, case.pool, out=out)

    generator = torch.Generator().manual_seed(96)
    for step in range(2):
        for batch, layers in shapes.items():
            lengths = ragged_lengths(batch, TEST_KEYS, 97 + step + batch)
            layers[0].seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
            for case in layers:
                case.q.copy_(fp8(case.q.shape, generator))
            graphs[batch][0].replay()
        torch.cuda.synchronize()
        for batch, layers in shapes.items():
            for case, out in zip(layers, graphs[batch][1], strict=True):
                check_decode(out, case, 512)


def test_collecting_another_recovery_workspace_during_capture():
    """Cyclic GC can retire an unused wrapper while an unrelated graph captures."""
    (case,) = layer_cases(1, ragged_lengths(8, TEST_KEYS, 95), 1)
    # Plan and build the captured wrapper eagerly: new shapes cannot be planned
    # during capture, and workspace construction drains the retirement queue.
    wrapper = make_wrapper(case, heads=8, max_keys=TEST_KEYS)
    check_decode(run_eager(wrapper, case), case, 512)
    baseline = torch.cuda.memory_allocated(case.q.device)
    # Run the doomed wrapper once so it owns a recovery workspace and finalizer.
    retired = make_wrapper(case, heads=8, max_keys=TEST_KEYS)
    check_decode(run_eager(retired, case), case, 512)
    reference = weakref.ref(retired)
    # Release unrelated CUDA graphs before isolating the retirement cycle.
    gc.collect()
    # Stop automatic cyclic GC so collection happens only where the test says.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    graph = torch.cuda.CUDAGraph()
    try:
        # A self-referencing list keeps its refcount above zero, so dropping
        # the names leaves `retired` for the cycle collector to free.
        cycle = [retired]
        cycle.append(cycle)
        del retired, cycle
        with torch.cuda.graph(graph):
            # The finalizer runs mid-capture; it must not call CUDA.
            gc.collect()
            assert reference() is None
            indices = wrapper.run(case.q, case.weights, case.pool)
        graph.replay()
        torch.cuda.synchronize()
        check_decode(indices, case, 512)
        del indices
    finally:
        # Discard the graph before clear_pools, which drains the retired scratch.
        del graph
        try:
            wrapper.clear_pools()
        finally:
            if gc_was_enabled:
                gc.enable()
    # Rebuild the live wrapper's eager scratch. Memory then returns to the
    # baseline, so nothing of the collected wrapper outlives an eager boundary.
    check_decode(run_eager(wrapper, case), case, 512)
    assert torch.cuda.memory_allocated(case.q.device) <= baseline


def test_uniform_query_weight_runtime_scalar_multiplier():
    """Paged sampled and short rows must both keep the captured scalar."""
    case = decode_case([515, 8192], 5, 8, page_size=64, max_keys=8192)
    wrapper = make_wrapper(
        case, heads=8, max_keys=8192, uniform_query_weight=True, return_topk_scores=True
    )
    wrapper.plan(case.seq_lens, case.block_table, next_n=case.next_n)

    def check(result, weight):
        indices, scores = result
        case.weights.fill_(weight)
        check_decode(indices, case, 512)
        check_returned_scores(indices, scores, case)

    check(wrapper.run(case.q, kv_fused=case.pool), 1.0)
    check(wrapper.run(case.q, 0.25, case.pool), 0.25)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = wrapper.run(case.q, 0.25, case.pool)
    check(wrapper.run(case.q, 0.0, case.pool), 0.0)
    case.seq_lens.zero_()
    graph.replay()
    check(captured, 0.25)
    case.seq_lens.copy_(torch.tensor([8192, 300], dtype=torch.int32))
    graph.replay()
    check(captured, 0.25)
    with pytest.raises(ValueError, match="uniform_query_weight=True"):
        wrapper.run(case.q, case.weights, case.pool)
    with pytest.raises(ValueError, match="finite"):
        wrapper.run(case.q, 1e100, case.pool)


@pytest.mark.parametrize("uniform_query_weight", [None, False])
def test_qwen38_paged_decode_auto_enables_uniform_query_weight(uniform_query_weight):
    """Qwen auto-enables uniform weights when omitted; explicit False keeps [B, next_n, H] tensors."""
    case = decode_case([4096], 1, 4, page_size=64, max_keys=4096, seed=42)
    options = dict(heads=4, max_keys=4 * 4096, compression_ratio=4)
    wrapper = make_wrapper(
        case,
        **options,
        model_config="Qwen3.8-Flash-Next",
        uniform_query_weight=uniform_query_weight,
        return_topk_scores=uniform_query_weight is False,
    )
    wrapper.plan(case.seq_lens, case.block_table, next_n=1)
    if uniform_query_weight is None:
        assert wrapper.uniform_query_weight is True
        case.weights.fill_(1)
        check_decode(wrapper.run(case.q, kv_fused=case.pool), case, 512)
        return

    assert wrapper.uniform_query_weight is False
    indices, scores = wrapper.run(case.q, case.weights, case.pool)
    check_decode(indices, case, 512)
    check_returned_scores(indices, scores, case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed_ids, replayed_scores = wrapper.run(case.q, case.weights, case.pool)
    case.weights.neg_()
    graph.replay()
    torch.cuda.synchronize()
    check_decode(replayed_ids, case, 512)
    check_returned_scores(replayed_ids, replayed_scores, case)
    with pytest.raises(ValueError, match="weights must be contiguous"):
        wrapper.run(case.q, None, case.pool)
    with pytest.raises(
        ValueError, match="scalar weights require uniform_query_weight=True"
    ):
        wrapper.run(case.q, 1.0, case.pool)


@pytest.mark.parametrize(
    ("heads", "top_k"), [(8, 512), (4, 1024), (32, 1024), (8, 2048), (64, 2048)]
)
def test_scaled_fp16_paged_decode(heads, top_k):
    """Each query row's own head weights pick its winners, eager and replayed."""
    # With next_n=5 the second request starts at odd row 5.
    next_n = 5
    case = head_split_decode_case(
        2, next_n, heads, keys=8192, page_size=32, top_k=top_k
    )
    wrapper = make_wrapper(
        case,
        heads=heads,
        max_keys=8192,
        top_k=top_k,
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        weights_dtype=torch.float16,
        logits_dtype=torch.float16,
    )
    # Even rows weight head 0, odd rows head 1, so a row read from its
    # neighbour's weights selects the other key range.
    odd = (torch.arange(2 * next_n, device="cuda") % 2).view(2, next_n)

    def set_weights(flip):
        side = odd ^ flip
        case.weights[..., 0] = torch.where(side == 0, 1 / 128, 1 / 1024)
        case.weights[..., 1] = torch.where(side == 1, 1 / 128, 1 / 1024)
        winners = torch.arange(top_k, device="cuda", dtype=torch.int32)
        return winners + top_k * (side[..., None] + 1).to(torch.int32)

    expected = set_weights(0)
    wrapper.plan(case.seq_lens, case.block_table, next_n=next_n)
    with pytest.raises(ValueError, match="torch.float16"):
        wrapper.run(case.q, case.weights.float(), case.pool)
    actual = wrapper.run(case.q, case.weights, case.pool)
    assert torch.equal(actual.view(2, next_n, top_k).sort().values, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(case.seq_lens, case.block_table, next_n=next_n)
        indices = wrapper.run(case.q, case.weights, case.pool)
    indices.fill_(-2)
    expected = set_weights(1)
    graph.replay()
    assert torch.equal(indices.view(2, next_n, top_k).sort().values, expected)


@pytest.mark.parametrize("bg", [0.5, 0.0], ids=["k1_nonzero_bg", "k4_overflow_bg"])
def test_scaled_fp16_pipeline_sampler_odd_rows(bg):
    """H4 FP16 pipeline K1 and K4 align odd query rows and read each row's weights.

    >128K next_n=1 B=2 defaults to the pipeline decode sampler on sm100f.
    """
    top_k, page = 512, 64
    keys = 131072 + page
    case = head_split_decode_case(
        2, 1, 4, keys=keys, page_size=page, top_k=top_k, bg=bg
    )
    # Row 0's weights are 8x larger than row 1's and select the opposite head.
    case.weights[0, 0, 0] = 1 / 32
    case.weights[1, 0, 1] = 1 / 256
    wrapper = make_wrapper(
        case,
        heads=4,
        max_keys=keys,
        top_k=top_k,
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        weights_dtype=torch.float16,
        logits_dtype=torch.float16,
    )
    winners = torch.arange(top_k, device="cuda", dtype=torch.int32)
    indices = run_eager(wrapper, case).view(2, top_k).sort().values
    assert torch.equal(indices[0], winners + top_k)
    assert torch.equal(indices[1], winners + 2 * top_k)
    if bg:
        thresholds = wrapper._last_workspace._reset[2][:2]
        assert thresholds[0] > 4 * thresholds[1] > 0


def _qwen_decode_clear_values(table, pages):
    return None, torch.arange(4096, 4608, device="cuda", dtype=torch.int32).expand(
        32, -1
    )


def _qwen_decode_tie_values(table, pages):
    # Leave 511 clear winners. The last key beats 64 others by 1/64
    # in FP32, but all 65 dots round to 95.25 in the FP16 filter.
    table[:, 71] = 3
    table[:, 72] = 4
    keys = pages[:, : 64 * 128].view(torch.float8_e4m3fn).view(5, 64, 128)
    keys[3, :63].fill_(1)
    keys[3, 63, :127].fill_(0.75)
    keys[4, :, :127].fill_(0.75)
    keys[4, 63, 127].fill_(1 / 64)
    winners = (
        torch.arange(4096, 4608, device="cuda", dtype=torch.int32)
        .expand(32, -1)
        .clone()
    )
    winners[:, -1] = 73 * 64 - 1
    return 128**-0.5, winners


@pytest.mark.parametrize(
    "value_gen",
    [_qwen_decode_clear_values, _qwen_decode_tie_values],
    ids=["clear_winners", "fp16_tie_cutoff"],
)
def test_native_fp16_paged_decode(value_gen, monkeypatch, tmp_path):
    from flashinfer import FP8PagedMQATopKWrapper

    build_log = tmp_path / "builds.jsonl"
    monkeypatch.setenv("FLASHINFER_JIT_BUILD_LOG", str(build_log))

    wrapper = FP8PagedMQATopKWrapper(
        max_context_length=4 * 131072,
        max_chunk_size=32,
        max_batch_size=32,
        device="cuda",
        num_heads=4,
        compression_ratio=4,
        page_size=64,
        model_config="Qwen3.8-Flash-Next",
        acc_dtype=torch.float16,
        weights_dtype=torch.float16,
        logits_dtype=torch.float16,
    )
    assert wrapper.math_mode == "native_fp16"
    lengths = torch.full((32,), 131072, dtype=torch.int32, device="cuda")
    table = torch.zeros((32, 2048), dtype=torch.int32, device="cuda")
    # Give the sampler a middle band so the zero tail doesn't force recovery.
    table[:, :64] = 2
    table[:, 64:72] = 1
    pool = torch.zeros((5, 64, 1, 132), dtype=torch.uint8, device="cuda")
    pages = pool.view(5, -1)
    pages[:, 64 * 128 :].view(torch.float32).fill_(1)
    pages[1, : 64 * 128].view(torch.float8_e4m3fn).fill_(1)
    pages[2, : 64 * 128].view(torch.float8_e4m3fn).fill_(0.5)
    q = (
        torch.eye(4, device="cuda")
        .repeat(8, 1)
        .view(32, 1, 4, 1)
        .expand(-1, -1, -1, 128)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    weight, expected = value_gen(table, pages)
    wrapper.plan(lengths, table, next_n=1)
    indices = (
        wrapper.run(q, kv_fused=pool)
        if weight is None
        else wrapper.run(q, weight, pool)
    )
    assert torch.equal(indices.sort().values, expected)

    if value_gen is _qwen_decode_clear_values:
        # A second batch size, page-table width, and scalar weight must reuse
        # the already-compiled boundary-aware pooled K3 binary.
        before_len = len(build_log.read_text()) if build_log.exists() else 0
        wrapper_small = FP8PagedMQATopKWrapper(
            max_context_length=4 * 65536,
            max_chunk_size=2,
            max_batch_size=2,
            device="cuda",
            num_heads=4,
            compression_ratio=4,
            page_size=64,
            model_config="Qwen3.8-Flash-Next",
            acc_dtype=torch.float16,
            weights_dtype=torch.float16,
            logits_dtype=torch.float16,
        )
        wrapper_small.plan(
            lengths[:2].clamp_max(65536), table[:2, :1024].contiguous(), next_n=1
        )
        indices_small = wrapper_small.run(q[:2].contiguous(), 0.5, pool)
        assert torch.equal(indices_small.sort().values, expected[:2])
        new_builds = (
            build_log.read_text()[before_len:].splitlines()
            if build_log.exists()
            else []
        )
        assert not any("pooled_selector" in line for line in new_builds), new_builds


def test_non_shortlisted_fp16_paged_decode_planner_fallback(monkeypatch):
    """Non-shortlisted SM10x targets serve FP16 paged decode via the planner twin."""
    from flashinfer.experimental.attn_scores.prims_ts import attn_score_shortlists
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        use_tactic,
    )

    monkeypatch.setattr(attn_score_shortlists, "shortlist", lambda *a, **kw: ())
    next_n, top_k = 5, 512
    case = head_split_decode_case(2, next_n, 8, keys=8192, page_size=32, top_k=top_k)
    wrapper = make_wrapper(
        case,
        heads=8,
        max_keys=8192,
        top_k=top_k,
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        weights_dtype=torch.float16,
        logits_dtype=torch.float16,
    )
    odd = (torch.arange(2 * next_n, device="cuda") % 2).view(2, next_n)

    def set_weights(flip):
        side = odd ^ flip
        case.weights[..., 0] = torch.where(side == 0, 1 / 128, 1 / 1024)
        case.weights[..., 1] = torch.where(side == 1, 1 / 128, 1 / 1024)
        winners = torch.arange(top_k, device="cuda", dtype=torch.int32)
        return winners + top_k * (side[..., None] + 1).to(torch.int32)

    expected = set_weights(0)
    wrapper.plan(case.seq_lens, case.block_table, next_n=next_n)
    actual = wrapper.run(case.q, case.weights, case.pool)
    assert torch.equal(actual.view(2, next_n, top_k).sort().values, expected)
    assert list(wrapper._impl._tactic_plans.values()) == [None]
    assert wrapper._last_workspace.candidate_plan.kernel.cfg.math_mode == "native_fp16"

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(case.seq_lens, case.block_table, next_n=next_n)
        indices = wrapper.run(case.q, case.weights, case.pool)
    indices.fill_(-2)
    expected = set_weights(1)
    graph.replay()
    assert torch.equal(indices.view(2, next_n, top_k).sort().values, expected)

    with (
        use_tactic(AttnScoreTactic(tile_kv=128)),
        pytest.raises(ValueError, match="without tactic overrides"),
    ):
        wrapper.run(case.q, case.weights, case.pool)
