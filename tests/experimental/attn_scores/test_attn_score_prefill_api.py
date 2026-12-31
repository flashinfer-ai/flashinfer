# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""FP8MQATopKWrapper behaviour, observed only through its public results.

Each test drives the documented call sequence (construct, plan, run;
optionally capture and replay) and checks the returned indices against an
FP32 reference, the error bits, or the resolved backend.
"""

import subprocess
import sys
import weakref
from dataclasses import replace

import pytest
import torch

from tests.experimental.attn_scores.attn_score_reference import (
    assert_topk_rows,
    check_prefill,
    fp8,
    prefill_case,
    reference_scores,
    requires_cutedsl_topk,
    requires_sm100f,
)

# NOTE: Keep this test file lean. Add a test or parameter combination only when it
# covers a meaningful failure that existing cases would miss. Use the simplest setup and
# assertion that expose the failure. Keep temporary repros, diagnostic checks, and
# exploratory sweeps local.

pytestmark = requires_sm100f


def both_backends(*shape):
    return (
        pytest.param(*shape, "cutedsl", marks=requires_cutedsl_topk),
        pytest.param(*shape, "primsts"),
    )


BACKENDS = both_backends()
PREFILL_ROWS = 256
PREFILL_TOKENS = 32768
PREFILL_RATIO = 4


def serving_case(seed):
    return prefill_case(
        PREFILL_ROWS, PREFILL_TOKENS, 4, seed=seed, compression_ratio=PREFILL_RATIO
    )


def make_wrapper(backend, case, *, top_k=512, **kwargs):
    from flashinfer import FP8MQATopKWrapper

    if kwargs.get("acc_dtype") == torch.float16:
        kwargs.setdefault("weights_dtype", torch.float16)
    return FP8MQATopKWrapper(
        num_heads=case.q.shape[1],
        top_k=top_k,
        max_context_length=int(case.kv_indptr[-1]),
        max_chunk_size=case.rows,
        max_batch_size=1,
        device="cuda",
        backend=backend,
        compression_ratio=case.compression_ratio,
        **kwargs,
    )


def run_eager(wrapper, case, **plan_options):
    wrapper.plan(
        case.qo_indptr, case.kv_indptr, num_query_rows=case.rows, **plan_options
    )
    indices = wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    torch.cuda.synchronize()
    return indices


def capture_prefill(wrapper, case):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
        indices = wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    return graph, indices


def check_result(wrapper, indices, case, top_k=512, *, live_tokens=None):
    assert wrapper.error.item() == wrapper.repair_error.item() == 0, (
        f"live KV {live_tokens}"
    )
    check_prefill(indices, case, top_k, live_tokens=live_tokens)


# Use the same reference inputs on both backends for their shared geometries.
@pytest.mark.parametrize(
    ("heads", "rows", "tokens", "top_k", "ratio", "backend"),
    [
        # H4 eager is checked before graph replay. H8 requires PrimsTS.
        (8, PREFILL_ROWS, PREFILL_TOKENS, 512, PREFILL_RATIO, "primsts"),
        *both_backends(32, PREFILL_ROWS, PREFILL_TOKENS, 512, PREFILL_RATIO),
        *both_backends(64, PREFILL_ROWS, PREFILL_TOKENS, 512, PREFILL_RATIO),
        (8, 128, 16384, 1024, 1, "primsts"),
        (32, 128, 16384, 2048, 1, "primsts"),
        # The query span covers a short key domain (keys <= 4 x TopK).
        (8, 2048, 2048, 512, 1, "primsts"),
    ],
)
def test_eager_matches_reference(backend, heads, rows, tokens, top_k, ratio):
    case = prefill_case(rows, tokens, heads, seed=heads + rows, compression_ratio=ratio)
    wrapper = make_wrapper(backend, case, top_k=top_k)
    indices = run_eager(wrapper, case)
    assert wrapper.resolved_backend == backend
    check_result(wrapper, indices, case, top_k)


def test_throwaway_topk_spec():
    from flashinfer import ThrowawayTopKSpec

    case = serving_case(17)
    for invalid in (
        dict(max_candidates=256),
        dict(max_candidates=513),
        dict(sample_rank_sigma=-1.0),
        dict(max_samples=127),
        dict(max_samples=8193),
        dict(max_num_banks=0),
    ):
        with pytest.raises(ValueError, match=next(iter(invalid))):
            make_wrapper("primsts", case, spec=ThrowawayTopKSpec(**invalid))

    with pytest.raises(ValueError, match="max_num_banks"):
        limited = make_wrapper(
            "primsts", case, deterministic=True, spec=ThrowawayTopKSpec(max_num_banks=3)
        )
        run_eager(limited, case)
    single = make_wrapper("primsts", case, spec=ThrowawayTopKSpec(max_num_banks=4))
    check_result(single, run_eager(single, case), case)

    spec = ThrowawayTopKSpec(
        max_samples=4096, sample_rank_sigma=6.0, max_candidates=8192
    )
    wrapper = make_wrapper("primsts", case, spec=spec)
    check_result(wrapper, run_eager(wrapper, case), case)
    graph, indices = capture_prefill(wrapper, case)
    indices.fill_(-1)
    graph.replay()
    check_result(wrapper, indices, case)


def test_fast_relu_mask_matches_mask_off_on_edge_inputs():
    """Compare public TopK output bits on NaN and subnormal-half inputs."""
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    top_k, rows = 512, 32
    case = prefill_case(rows, top_k + rows - 1, 8, seed=7)
    q_bits, k_bits = case.q.view(torch.uint8), case.keys.view(torch.uint8)
    # One E4M3FN NaN key, seen only by the last row. That row sees more than
    # TopK keys, so the NaN score reaches publication in every head, including
    # the masked heads. A NaN query would tie the whole row instead.
    nan_key = top_k + rows - 2
    # The finite edge row sees 512 positive scores and one zero score.
    q_bits[1, 0].zero_()
    q_bits[1, 0, 0] = 0x38  # E4M3FN 1.0.
    k_bits[:, 0] = 0x38
    k_bits[top_k, 0] = 0
    k_bits[nan_key, 1] = 0x7F
    case.weights[1].zero_()
    tiny = torch.finfo(torch.float32).tiny

    def run_cases():
        wrapper = make_wrapper("primsts", case, top_k=top_k, math_mode="relu_fast")
        case.weights[1, 0] = 2 * tiny
        accepted = run_eager(wrapper, case).sort(dim=-1).values
        assert wrapper.resolved_backend == "primsts"
        assert wrapper.error.item() == wrapper.repair_error.item() == 0

        # Fast mode requires nonzero weights whose halves stay normal.
        case.weights[1, 0] = tiny
        rejected = run_eager(wrapper, case).clone()
        assert wrapper.error.item() == 0
        assert wrapper.repair_error.item() == 16
        return accepted, rejected

    with use_tactic(AttnScoreTactic(relu_alu_count=2, relu_alu_period=8)):
        masked, masked_rejected = run_cases()
    with use_tactic(AttnScoreTactic(relu_alu_count=0, relu_alu_period=0)):
        unmasked, unmasked_rejected = run_cases()

    # Row 0 sees exactly TopK keys and row 1 drops its one zero score.
    expected = torch.arange(top_k, dtype=torch.int32, device=masked.device)
    assert torch.equal(masked[:2], expected.expand(2, -1))
    assert not torch.any(masked[-1] == nan_key)
    assert torch.equal(masked, unmasked)
    assert torch.all(masked_rejected == -1)
    assert torch.equal(masked_rejected, unmasked_rejected)


@pytest.mark.parametrize(
    ("heads", "compressed_keys", "period", "slot_period"),
    [(4, 262144, 4, 2), (8, 32768, 8, 0), (32, 32768, 16, 0), (64, 32768, 32, 0)],
)
def test_mixed_relu_returns_topk_scores(heads, compressed_keys, period, slot_period):
    """Check selected keys and their FP32 scores with the mixed drain forced."""
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    rows, top_k, ratio = 384, 512, 4
    tokens = compressed_keys * ratio
    case = prefill_case(rows, tokens, heads, seed=heads, compression_ratio=ratio)
    tactic = AttnScoreTactic(
        relu_alu_count=2, relu_alu_period=period, relu_alu_slot_period=slot_period
    )
    with use_tactic(tactic):
        wrapper = make_wrapper(
            "primsts", case, math_mode="relu_fast", return_topk_scores=True
        )
        indices, scores = run_eager(wrapper, case)
    assert wrapper.error.item() == wrapper.repair_error.item() == 0
    assert scores.shape == indices.shape and scores.dtype == torch.float32

    selected_rows = [0, rows // 2, rows - 1]
    expected = reference_scores(
        case.q.float()[selected_rows],
        case.weights[selected_rows],
        case.keys,
        case.key_scales,
    )
    selected = indices[selected_rows].cpu()
    assert_topk_rows(selected, expected, case.visible(tokens)[selected_rows], top_k)
    torch.testing.assert_close(
        scores[selected_rows].cpu(),
        expected.gather(1, selected.long()),
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize(
    ("heads", "top_k", "math_mode"), [(4, 512, "relu_fast"), (64, 2048, "relu_strict")]
)
def test_million_key_prefill_matches_reference(heads, top_k, math_mode):
    """Prefill serves the same 1,048,576 compressed keys as paged decode."""
    rows, ratio = 384, 4
    tokens = (1 << 20) * ratio
    case = prefill_case(rows, tokens, heads, seed=heads, compression_ratio=ratio)
    wrapper = make_wrapper(
        "primsts", case, top_k=top_k, math_mode=math_mode, return_topk_scores=True
    )
    indices, scores = run_eager(wrapper, case)
    assert wrapper.resolved_backend == "primsts"
    assert wrapper.error.item() == wrapper.repair_error.item() == 0

    selected_rows = [0, rows // 2, rows - 1]
    expected = reference_scores(
        case.q.float()[selected_rows],
        case.weights[selected_rows],
        case.keys,
        case.key_scales,
    )
    selected = indices[selected_rows].cpu()
    assert_topk_rows(selected, expected, case.visible(tokens)[selected_rows], top_k)
    torch.testing.assert_close(
        scores[selected_rows].cpu(),
        expected.gather(1, selected.long()),
        rtol=1e-4,
        atol=1e-4,
    )

    over = replace(case, kv_indptr=case.kv_indptr + ratio)
    with pytest.raises(ValueError, match="1048576 compressed keys"):
        make_wrapper("primsts", over, top_k=top_k, math_mode=math_mode)


@pytest.mark.parametrize("backend", BACKENDS)
def test_strict_math_selects_reference_keys(backend):
    case = serving_case(seed=5)
    wrapper = make_wrapper(backend, case, math_mode="relu_strict")
    check_result(wrapper, run_eager(wrapper, case), case)


def test_pooled_plan_serves_a_shorter_supplied_extent():
    """A pooled candidate plan prepared at capacity also serves fewer supplied rows."""
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        use_tactic,
    )

    case = serving_case(seed=7)
    rows = case.rows // 2
    # The last rows of the same request keep their causal key ends.
    short = replace(
        case,
        q=case.q[-rows:],
        weights=case.weights[-rows:],
        qo_indptr=case.qo_indptr.new_tensor([0, rows]),
    )
    with use_tactic(AttnScoreTactic(store_warpgroup=True)):
        wrapper = make_wrapper("primsts", case)
        check_result(wrapper, run_eager(wrapper, case), case)
        check_result(wrapper, run_eager(wrapper, short), short)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("deterministic", [False, True])
def test_sorted_indices_and_scores_survive_tuning_and_replay(
    backend, deterministic, tmp_path
):
    """Sorted indices and their scores hold after tuning picks a plan and on replay."""
    from flashinfer.autotuner import autotune

    case = serving_case(seed=13)
    wrapper = make_wrapper(
        backend,
        case,
        sort=True,
        deterministic=deterministic,
        return_topk_scores=True,
    )
    assert wrapper.resolved_backend == backend
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    graph, (indices, scores) = capture_prefill(wrapper, case)
    graph.replay()
    torch.cuda.synchronize()
    check_result(wrapper, indices, case)
    assert torch.equal(indices, indices.sort(dim=-1).values)
    expected = reference_scores(case.q, case.weights, case.keys, case.key_scales)
    torch.testing.assert_close(
        scores.float().cpu(),
        expected.gather(1, indices.long().cpu()),
        rtol=1e-4,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    ("heads", "top_k"), [(4, 512), (8, 512), (32, 2048), (64, 1024)]
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_deterministic_ties_keep_the_smallest_indices(backend, heads, top_k):
    """Exact score ties at the cutoff resolve to the smallest key indices."""
    if backend == "cutedsl" and heads == 8:
        pytest.skip("the eight-head geometry is only supported by PrimsTS")
    from flashinfer import FP8MQATopKWrapper

    rows, keys = 64, 16384
    q = torch.ones(rows, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.full((rows, heads), 128**-0.5, device="cuda")
    values = torch.zeros(keys, device="cuda")
    # TopK + 1 equal keys straddle the cutoff behind one larger key.
    ties = 3 * torch.arange(top_k + 1, device="cuda")
    values[ties] = 1
    values[keys - 128] = 2
    key = values[:, None].expand(keys, 128).to(q.dtype).contiguous()
    scales = torch.ones(keys, device="cuda")
    wrapper = FP8MQATopKWrapper(
        num_heads=heads,
        top_k=top_k,
        max_context_length=keys,
        max_chunk_size=rows,
        max_batch_size=1,
        device="cuda",
        backend=backend,
        deterministic=True,
    )
    assert wrapper.resolved_backend == backend
    qo = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    kv = torch.tensor([0, keys], device="cuda", dtype=torch.int32)
    wrapper.plan(qo, kv)

    def check(expected):
        assert wrapper.error.item() == wrapper.repair_error.item() == 0
        expected = expected.sort().values.int().expand(rows, -1)
        assert torch.equal(indices.sort(dim=-1).values, expected)

    indices = wrapper.run(q, weights, key, k_scale=scales)
    check(torch.cat((ties[: top_k - 1], ties.new_tensor([keys - 128]))))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = wrapper.run(q, weights, key, k_scale=scales)
    # TopK - 1 larger keys and three cutoff ties: only the first tie is kept.
    higher = 3 * torch.arange(top_k - 1, device="cuda") + 1
    cutoff_ties = higher.new_tensor([2, 17, 3 * top_k + 7])
    values.zero_()
    values[higher] = 2
    values[cutoff_ties] = 1
    key.copy_(values[:, None].expand_as(key).to(key.dtype))
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        check(torch.cat((higher, cutoff_ties[:1])))


@pytest.mark.parametrize(
    "heads, math_mode, model",
    [
        *(
            (heads, mode, None)
            for heads in (32, 64)
            for mode in ("relu_fast", "relu_strict")
        ),
        (4, "relu_fast", "Qwen3.8-Flash-Next"),
    ],
)
def test_packed_requests_match_each_reference(heads, math_mode, model):
    """Each packed request selects request-local keys, eagerly and on replay."""
    from flashinfer import FP8MQATopKWrapper

    ratio = 4
    # Ragged Q tiles straddle requests, and the last KV window starts deep in the pool.
    cases = [
        prefill_case(rows, tokens, heads, seed=40 + i, compression_ratio=ratio)
        for i, (rows, tokens) in enumerate(
            ((37, 32764), (219, 32768), (8, 32764), (64, 32768))
        )
    ]
    q, weights, keys, scales = (
        torch.cat([getattr(case, name) for case in cases])
        for name in ("q", "weights", "keys", "key_scales")
    )
    if model:
        weights = None
        for case in cases:
            case.weights.fill_(1)
    rows = torch.tensor([0] + [case.rows for case in cases]).cumsum(0)
    tokens = torch.tensor([0] + [int(case.kv_indptr[-1]) for case in cases]).cumsum(0)
    qo, kv = (t.to(device="cuda", dtype=torch.int32) for t in (rows, tokens))
    num_rows = int(rows[-1])
    wrapper = FP8MQATopKWrapper(
        num_heads=heads,
        top_k=512,
        max_context_length=32768,
        # H4 prefill chunks are 64-row multiples; H32/H64 divide 64.
        max_chunk_size=-(-num_rows // 64) * 64,
        max_batch_size=4,
        device="cuda",
        backend="primsts",
        model_config=model,
        compression_ratio=ratio,
        math_mode=math_mode,
    )
    assert wrapper.resolved_backend == "primsts"

    def check(indices):
        assert wrapper.error.item() == wrapper.repair_error.item() == 0
        for case, begin, end in zip(cases, rows[:-1], rows[1:], strict=True):
            check_prefill(indices[begin:end], case, 512)

    wrapper.plan(qo, kv, num_query_rows=num_rows)
    check(wrapper.run(q, weights, keys, k_scale=scales))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(qo, kv, num_query_rows=num_rows)
        indices = wrapper.run(q, weights, keys, k_scale=scales)
    graph.replay()
    torch.cuda.synchronize()
    check(indices)


@pytest.mark.parametrize("backend", BACKENDS)
def test_capture_requires_an_eager_run_for_each_key_binding(backend):
    case = serving_case(seed=13)
    wrapper = make_wrapper(backend, case)
    check_result(wrapper, run_eager(wrapper, case), case)
    new_pool = replace(case, keys=case.keys.clone())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with pytest.raises(
            RuntimeError, match="run each K binding once eagerly before capture"
        ):
            wrapper.run(
                new_pool.q, new_pool.weights, new_pool.keys, k_scale=new_pool.key_scales
            )
        wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)

    check_result(wrapper, run_eager(wrapper, new_pool), new_pool)
    graph, indices = capture_prefill(wrapper, new_pool)
    graph.replay()
    check_result(wrapper, indices, new_pool)


@pytest.mark.parametrize("backend", BACKENDS)
def test_prefill_out_reuse_eager_and_replay(backend):
    first, second = serving_case(seed=71), serving_case(seed=72)
    wrapper = make_wrapper(backend, first, math_mode="relu_fast")
    for rows in (first.rows, first.rows // 2):
        qo = first.qo_indptr.clone()
        qo[-1] = rows

        def plan():
            wrapper.plan(qo, first.kv_indptr, num_query_rows=rows)

        def run(layer, out=None):
            return wrapper.run(
                layer.q[:rows],
                layer.weights[:rows],
                layer.keys,
                k_scale=layer.key_scales,
                out=out,
            )

        def check(actual, expected):
            torch.testing.assert_close(actual.sort().values, expected)

        plan()
        expected = []
        for layer in (first, second):
            if rows == first.rows:
                # A new binding must warm with the supplied weights, not stale staging.
                wrapper.input_buffers()["weights"].fill_(float("nan"))
            expected.append(run(layer).sort().values)
            assert wrapper.error.item() == wrapper.repair_error.item() == 0

        out_a, out_b = (torch.empty_like(result) for result in expected)
        assert run(first, out_a) is out_a
        check(out_a, expected[0])
        assert run(second, out_b) is out_b
        out_a.fill_(-7)
        assert run(first, out_a) is out_a
        check(out_a, expected[0])
        check(out_b, expected[1])

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan()
            run(first, out_a)
            saved_first = out_a.clone()
            run(second, out_b)
            out_a.fill_(-7)
            run(first, out_a)
        out_a.fill_(-7)
        out_b.fill_(-7)
        graph.replay()
        check(saved_first, expected[0])
        check(out_b, expected[1])
        check(out_a, expected[0])
        assert wrapper.error.item() == wrapper.repair_error.item() == 0


def test_prefill_copies_to_misaligned_out():
    top_k = 512
    case = prefill_case(64, 4096, 4, seed=73)
    wrapper = make_wrapper("primsts", case, top_k=top_k, math_mode="relu_fast")
    shared = run_eager(wrapper, case)
    shared.fill_(-7)

    storage = torch.full((case.rows * top_k + 2,), -7, dtype=torch.int32, device="cuda")
    out = storage[1:-1].view(case.rows, top_k)
    assert out.is_contiguous() and out.data_ptr() % 16 == 4
    result = wrapper.run(
        case.q, case.weights, case.keys, k_scale=case.key_scales, out=out
    )
    assert result is out
    # The copy uses the shared result, which the stages repopulate.
    assert torch.equal(out, shared)
    check_result(wrapper, out, case, top_k)
    assert storage[0].item() == storage[-1].item() == -7


def test_prefill_returns_scores_for_direct_out():
    top_k = 512
    case = prefill_case(64, 4096, 4, seed=74)
    wrapper = make_wrapper(
        "primsts", case, top_k=top_k, math_mode="relu_fast", return_topk_scores=True
    )
    shared, _ = run_eager(wrapper, case)
    shared.fill_(-1)

    out = torch.empty_like(shared)
    assert out.is_contiguous() and out.data_ptr() % 16 == 0
    indices, scores = wrapper.run(
        case.q, case.weights, case.keys, k_scale=case.key_scales, out=out
    )
    assert indices is out
    assert (shared == -1).all()
    assert wrapper.error.item() == wrapper.repair_error.item() == 0

    oracle = reference_scores(case.q, case.weights, case.keys, case.key_scales)
    assert_topk_rows(indices, oracle, case.visible(int(case.kv_indptr[-1])), top_k)
    torch.testing.assert_close(
        scores.cpu(), oracle.gather(1, indices.cpu().long()), rtol=1e-5, atol=1e-5
    )
    # The wrapper keeps no reference to a direct out after the run.
    released = weakref.ref(out)
    del out, indices
    assert released() is None

    # A separate negative destination needs a logical copy; self-aliasing cannot use one.
    negative = torch._neg_view(torch.empty_like(shared))
    kv = case.keys, case.key_scales
    result, _ = wrapper.run_scaled(case.q, kv, case.weights, out=negative)
    assert result is negative
    check_result(wrapper, result, case)
    with pytest.raises(ValueError, match="negative view"):
        wrapper.run_scaled(case.q, kv, case.weights, out=torch._neg_view(shared))


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_prefix_views_use_logical_values(backend):
    case = serving_case(seed=13)
    wrapper = make_wrapper(backend, case)
    logical = replace(case, kv_indptr=torch._neg_view(-case.kv_indptr))
    check_result(wrapper, run_eager(wrapper, logical), case)
    out = torch._neg_view(
        torch.empty((case.rows, 512), device="cuda", dtype=torch.int32)
    )
    indices = wrapper.run(
        case.q, case.weights, case.keys, k_scale=case.key_scales, out=out
    )
    torch.cuda.synchronize()
    assert indices is out
    check_result(wrapper, indices, case)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("prefix", ["qo_indptr", "kv_indptr"])
def test_negative_staging_alias_rejected_before_copy(backend, prefix):
    case = serving_case(seed=13)
    wrapper = make_wrapper(backend, case)
    staged = wrapper.input_buffers()
    # A rejected KV alias must leave the earlier Q destination untouched.
    staged["qo_indptr"].zero_()
    staged["kv_indptr"].zero_()
    staged[prefix].copy_(-getattr(case, prefix))
    before = {name: staged[name].clone() for name in ("qo_indptr", "kv_indptr")}
    step = replace(case, **{prefix: torch._neg_view(staged[prefix])})
    with pytest.raises(ValueError, match="negative"):
        wrapper.plan(step.qo_indptr, step.kv_indptr, num_query_rows=case.rows)
    for name, expected in before.items():
        assert torch.equal(staged[name], expected)


def test_output_rejects_current_prefix_after_replan():
    case = serving_case(seed=13)
    wrapper = make_wrapper("primsts", case)
    run_eager(wrapper, case)
    out = torch.empty((case.rows, 512), device="cuda", dtype=torch.int32)
    prefix = out[0, : case.kv_indptr.numel()]
    prefix.copy_(case.kv_indptr)
    wrapper.plan(case.qo_indptr, prefix, num_query_rows=case.rows)
    with pytest.raises(ValueError, match="overlap"):
        wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales, out=out)


@pytest.mark.parametrize("backend", BACKENDS)
def test_staged_query_prefix_pairs_with_caller_kv_prefix(backend):
    """A plan may pass the wrapper's staged Q prefix with the caller's KV prefix."""
    case = serving_case(seed=13)
    wrapper = make_wrapper(backend, case)
    staged = wrapper.input_buffers()
    staged["qo_indptr"].copy_(case.qo_indptr)
    # A different staged KV prefix exposes a refresh that reads it instead.
    staged["kv_indptr"].copy_(case.kv_indptr // 4)
    mixed = replace(case, qo_indptr=staged["qo_indptr"])
    check_result(wrapper, run_eager(wrapper, mixed), case)
    graph, indices = capture_prefill(wrapper, mixed)
    live = PREFILL_TOKENS // 2
    case.kv_indptr[-1] = live
    graph.replay()
    check_result(wrapper, indices, case, live_tokens=live)


@pytest.mark.parametrize("backend", BACKENDS)
def test_deprecated_prepare_pool_binds_before_plan_and_capture(backend):
    """A pool bound before plan() is captured without an eager run."""
    case = serving_case(seed=17)
    wrapper = make_wrapper(backend, case)
    with pytest.warns(DeprecationWarning, match="prepare_pool"):
        wrapper.prepare_pool(case.keys, k_scale=case.key_scales)
    graph, indices = capture_prefill(wrapper, case)
    graph.replay()
    check_result(wrapper, indices, case)


@pytest.mark.parametrize("backend", BACKENDS)
def test_preparing_short_pool_preserves_current_step(backend):
    case = serving_case(seed=17)
    wrapper = make_wrapper(backend, case)
    check_result(wrapper, run_eager(wrapper, case), case)
    short = case.keys.shape[0] // 2
    with pytest.warns(DeprecationWarning, match="prepare_pool"):
        wrapper.prepare_pool(case.keys[:short], k_scale=case.key_scales[:short])

    # Continue the same step with the original pool, without planning again.
    indices = wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    check_result(wrapper, indices, case)


@pytest.mark.parametrize("backend", BACKENDS)
def test_graph_replay_tracks_inputs_and_lengths(backend):
    """A captured plan+run follows in-place changes to Q, weights and KV length."""
    case = serving_case(seed=11)
    wrapper = make_wrapper(backend, case)
    eager = run_eager(wrapper, case)
    assert wrapper.resolved_backend == backend
    check_result(wrapper, eager, case)
    graph, indices = capture_prefill(wrapper, case)

    generator = torch.Generator().manual_seed(12)
    # The middle replay has rows on both sides of the TopK count.
    for live in (
        PREFILL_TOKENS // 2,
        512 * PREFILL_RATIO + PREFILL_ROWS // 2,
        PREFILL_ROWS,
    ):
        case.q.copy_(fp8(case.q.shape, generator))
        case.weights.copy_(torch.rand(case.weights.shape, generator=generator))
        case.key_scales.copy_(
            torch.rand(case.key_scales.shape, generator=generator) + 0.5
        )
        case.kv_indptr[-1] = live
        graph.replay()
        torch.cuda.synchronize()
        check_result(wrapper, indices, case, live_tokens=live)

    case.qo_indptr[-1] = 0
    case.kv_indptr[-1] = 0
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(indices == -1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_first_step_plan_refreshes_before_first_run(backend):
    """A fresh wrapper snapshots planned prefixes in plan(), matching a warmed wrapper."""
    case = serving_case(seed=23)
    wrapper = make_wrapper(backend, case)
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    case.kv_indptr[-1] = PREFILL_TOKENS // 2
    indices = wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    torch.cuda.synchronize()
    check_result(wrapper, indices, case, live_tokens=PREFILL_TOKENS)


def test_distinct_k_layouts_warn_once_without_num_keys():
    """With num_keys=None, caching more than four distinct K layouts warns once."""
    import warnings

    case = prefill_case(64, 4096, 8, seed=29)
    wrapper = make_wrapper("primsts", case)
    case.kv_indptr[-1] = 1024
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        for rows in (4096, 3840, 3584, 3328):
            wrapper.run(
                case.q,
                case.weights,
                case.keys[:rows].clone(),
                k_scale=case.key_scales[:rows].clone(),
            )
    assert not [w for w in caught if "distinct K/scale layouts" in str(w.message)]

    with pytest.warns(UserWarning, match="distinct K/scale layouts"):
        wrapper.run(
            case.q,
            case.weights,
            case.keys[:3072].clone(),
            k_scale=case.key_scales[:3072].clone(),
        )

    with warnings.catch_warnings(record=True) as later:
        warnings.simplefilter("always", UserWarning)
        wrapper.run(
            case.q,
            case.weights,
            case.keys[:2816].clone(),
            k_scale=case.key_scales[:2816].clone(),
        )
    assert not [w for w in later if "distinct K/scale layouts" in str(w.message)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_all_keys_tied_returns_distinct_valid_keys(backend):
    """Identical keys tie at the cutoff for every row and force bounded recovery."""
    case = serving_case(seed=31)
    case.keys.copy_(case.keys[:1].clone().expand_as(case.keys))
    case.key_scales.fill_(1.0)
    wrapper = make_wrapper(backend, case)
    check_result(wrapper, run_eager(wrapper, case), case)


@pytest.mark.parametrize(
    ("mode", "dtype", "backend"),
    [
        *both_backends("relu_fast", torch.float32),
        ("native_fp16", torch.float16, "primsts"),
    ],
)
def test_over_capacity_step_sets_bit_4_and_publishes_no_rows(backend, mode, dtype):
    """K with fewer rows than the live compressed length fails closed."""
    case = serving_case(seed=41)
    case = replace(case, weights=case.weights.to(dtype))
    wrapper = make_wrapper(
        backend, case, math_mode=mode, acc_dtype=dtype, logits_dtype=dtype
    )
    short = replace(
        case, keys=case.keys[:1024].clone(), key_scales=case.key_scales[:1024].clone()
    )
    indices = run_eager(wrapper, short)
    assert wrapper.resolved_backend == backend
    assert wrapper.error.item() & 4
    assert torch.all(indices.cpu() == -1)
    if mode != "relu_fast":
        assert wrapper.active_shape.tolist() == [0, 0]
    graph, indices = capture_prefill(wrapper, short)
    for live in (1024, 1025, 1024):
        short.kv_indptr[-1] = live * short.compression_ratio
        indices.fill_(-43)
        graph.replay()
        if live > len(short.keys):
            assert wrapper.error.item() & 4
            if mode != "relu_fast":
                assert wrapper.active_shape.tolist() == [0, 0]
            assert torch.all(indices.cpu() == -1)
        else:
            assert wrapper.error.item() == 0
            assert wrapper.active_shape.tolist() == [short.rows, 1]
            assert ((indices >= 0) & (indices < live)).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_host_hint_violation_sets_bit_2(backend):
    case = serving_case(seed=51)
    wrapper = make_wrapper(backend, case)
    run_eager(
        wrapper,
        case,
        host_length_hints=(
            torch.tensor([0, case.rows]),
            torch.tensor([PREFILL_TOKENS // 2]),
        ),
    )
    assert wrapper.error.item() & 2


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (dict(num_heads=12), None),
        (dict(top_k=300), None),
        (dict(max_context_length=0), None),
        (
            dict(
                top_k=1024,
                math_mode="native_fp16",
                acc_dtype=torch.float16,
                weights_dtype=torch.float16,
                logits_dtype=torch.float16,
            ),
            r"H8 \(top_k=512 or 2048\).*top_k=1024",
        ),
    ],
)
def test_constructor_rejects_unsupported_arguments(bad, match):
    from flashinfer import FP8MQATopKWrapper

    args = dict(
        num_heads=8,
        top_k=512,
        max_context_length=4096,
        max_chunk_size=64,
        max_batch_size=1,
        device="cuda",
        backend="primsts",
    )
    with pytest.raises((ValueError, TypeError), match=match):
        FP8MQATopKWrapper(**{**args, **bad})


def test_prefill_replay_stress():
    case = prefill_case(64, 4096, 64, seed=9)
    wrapper = make_wrapper("primsts", case)
    run_eager(wrapper, case)
    graph, indices = capture_prefill(wrapper, case)

    generator = torch.Generator().manual_seed(10)
    for _ in range(100):
        # The continuous KV prefix includes all query tokens.
        live = int(torch.randint(case.rows, 4097, (1,), generator=generator))
        case.kv_indptr[-1] = live
        case.q.copy_(fp8(case.q.shape, generator))
        graph.replay()
        torch.cuda.synchronize()
        check_result(wrapper, indices, case, live_tokens=live)


def test_balanced_clipped_piece_recovery():
    """A blocked device wait cannot be interrupted by a Python alarm."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.experimental.attn_scores.test_attn_score_prefill_api "
            "import balanced_replay_probe; balanced_replay_probe()",
        ],
        check=True,
        timeout=600,
    )


def balanced_replay_probe():
    from flashinfer import ThrowawayTopKSpec
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    case = prefill_case(8192, 32768, 4, compression_ratio=4)
    case.q.fill_(1)
    case.keys.fill_(1)
    case.weights.fill_(1)
    keys = torch.arange(len(case.keys), device="cuda")
    # Concentrate the high scores in one writer. On the short replay row
    # 5375 sees 2112 keys: 544 hits in one piece, more than its bank holds.
    case.key_scales.fill_(1)
    case.key_scales[keys % 128 < 32] = 2
    case.key_scales[(keys >= 4096) & (keys % 128 < 32)] = 3
    with use_tactic(AttnScoreTactic(sched_mode="balanced", tile_q=128)):
        wrapper = make_wrapper(
            "primsts",
            case,
            math_mode="relu_fast",
            deterministic=True,
            sort=True,
            return_topk_scores=True,
            spec=ThrowawayTopKSpec(
                max_samples=1024,
                sample_rank_sigma=0.25,
                max_candidates=512,
                max_num_banks=16,
            ),
        )

        run_eager(wrapper, case)
        graph, (indices, scores) = capture_prefill(wrapper, case)

    # The short replay clips the trailing piece of a two-tile CTA to
    # zero KV stages while its next query tile still has work.
    for live in (8192, 2816, 8192):
        tokens = live * case.compression_ratio
        case.kv_indptr[-1] = tokens
        indices.fill_(-1)
        scores.fill_(float("nan"))
        graph.replay()
        status = wrapper.error.item(), wrapper.repair_error.item()
        assert status == (0, 0), (live, status)
        # Four unit-weight heads of 128 ones give exact scores. Break
        # ties by lower key ID before sorting the selected IDs for output.
        visible = case.visible(tokens).to(keys.device)
        ref = 512 * case.key_scales[:live]
        masked = ref.masked_fill(keys[:live] >= visible[:, None], -torch.inf)
        ranked = masked.argsort(descending=True, stable=True)
        expected = ranked[:, :512].sort().values
        assert torch.equal(indices, expected.int()), live
        assert torch.equal(scores, ref[expected]), live


def _adjacent_cutoff_values(case):
    # In FP32 these scales tie only when scale and weight round together;
    # the FP16 drain also ties them, so both modes must keep key 2044.
    case.q.fill_(1)
    case.keys.fill_(3)
    case.key_scales.fill_(0.25)
    case.key_scales[::4] = 0.75 + 3 * 2**-24
    case.key_scales[:2044:4] = torch.linspace(1, 2, 511, device="cuda")
    case.key_scales[2044] = 0.75 + 2 * 2**-24
    return case


def _weighted_cutoff_values(case):
    # The equal FP32 sums 13+1 and 14 differ by one ULP in the FP16 drain.
    case.q.zero_()
    case.q[:, 0, 0] = 1
    case.q[:, 1, 1] = 1
    case.keys.zero_()
    case.keys[:511, 0] = 16
    case.keys[511, 0] = 13
    case.keys[511, 1] = 1
    case.keys[512:, 0] = 14
    case.key_scales.fill_(1)
    return case


@pytest.mark.parametrize(
    "rows, scorer",
    [
        (8192, dict(tmem_ld_width=32, tmem_ld_wait="chunk", num_q_stages=2)),
        (8192, dict(relu_alu_count=2, relu_alu_period=8)),
        (8192, dict(stage_unroll=2)),
        # More query tiles than CTAs: a CTA runs three or more pieces.
        (8192, dict(tile_q=32, num_umma_stages=2, tmem_ld_wait="chunk")),
        (
            8192,
            dict(
                tile_q=32,
                tile_kv=128,
                num_q_stages=2,
                num_kv_stages=4,
                num_umma_stages=2,
                stage_unroll=4,
                tmem_ld_wait="chunk",
                tmem_ld_width=16,
                relu_alu_count=2,
                relu_alu_period=8,
                raster_q_streams=1,
                raster_direct_publish=True,
                raster_wide_tma=True,
                raster_parts=2,
            ),
        ),
        (2048, dict(tile_q=16, tile_kv=256, num_umma_stages=2, tmem_ld_width=32)),
    ],
    ids=[
        "tmem_ld",
        "alu_relu",
        "unroll",
        "tile_q32_umma2",
        "wide_direct_2part",
        "tile_q16_kv256",
    ],
)
def test_balanced_scorer_layouts_match_reference(rows, scorer):
    """Balanced prefill runs stored scorer kernels unchanged."""
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    case = prefill_case(rows, 131072, 8, seed=5, compression_ratio=4)
    tactic = AttnScoreTactic(sched_mode="balanced", **scorer)
    with use_tactic(tactic):
        wrapper = make_wrapper("primsts", case, math_mode="relu_fast")
        indices = run_eager(wrapper, case)
    check_result(wrapper, indices, case)


def test_balanced_direct_publish_short_replay_graph():
    """1-stream direct-publish 2-part balanced replay handles live-bound clipping."""
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    case = prefill_case(8192, 32768, 8, seed=7, compression_ratio=1)
    tactic = AttnScoreTactic(
        sched_mode="balanced",
        tile_q=32,
        tile_kv=128,
        num_q_stages=2,
        num_kv_stages=4,
        num_umma_stages=2,
        stage_unroll=4,
        tmem_ld_wait="chunk",
        tmem_ld_width=16,
        relu_alu_count=2,
        relu_alu_period=8,
        raster_q_streams=1,
        raster_direct_publish=True,
        raster_wide_tma=True,
        raster_parts=2,
    )
    with use_tactic(tactic):
        wrapper = make_wrapper("primsts", case, top_k=512, math_mode="relu_fast")
        run_eager(wrapper, case)
        graph, indices = capture_prefill(wrapper, case)

    for live in (32768, 10240, 32768):
        case.kv_indptr[-1] = live
        indices.fill_(-1)
        graph.replay()
        check_result(wrapper, indices, case, top_k=512, live_tokens=live)


def test_wide_proposal_masks_stale_tail_elements():
    """Wide standalone proposal ignores stale scores past a non-multiple-of-4 live draw count."""
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        attn_score_arch,
    )
    from flashinfer.experimental.attn_scores.prims_ts.sample.attn_score_sample_max_ctas_kernel import (
        WideReferenceProposal,
    )

    arch = attn_score_arch(torch.cuda.get_device_capability())
    kernel = WideReferenceProposal(top_k=512, threads=256, plane_width=2048)
    kernel.sample_limit = 2048
    starts = torch.zeros(1, dtype=torch.int32, device="cuda")
    # 3 keys -> 2 live draws (not a multiple of 4).
    ends = torch.tensor([3], dtype=torch.int32, device="cuda")
    clean_vals = torch.full(
        (1, 2048), float("-inf"), dtype=torch.float32, device="cuda"
    )
    clean_vals[0, 0] = 1.25
    clean_vals[0, 1] = 2.50

    stale_vals = clean_vals.clone()
    stale_vals[0, 2] = 9999.0
    stale_vals[0, 3] = 8888.0

    upper_init = torch.zeros((1, 260), dtype=torch.float32, device="cuda")
    thr_init = torch.zeros(1, dtype=torch.float32, device="cuda")
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        kernel,
        from_dlpack(starts, assumed_align=16),
        from_dlpack(ends, assumed_align=16),
        from_dlpack(clean_vals, assumed_align=16),
        from_dlpack(upper_init, assumed_align=16),
        from_dlpack(thr_init, assumed_align=16),
        None,
        stream,
        options=f"--gpu-arch {arch.name}",
    )

    def run_once(vals):
        upper = torch.zeros((1, 260), dtype=torch.float32, device="cuda")
        thresholds = torch.zeros(1, dtype=torch.float32, device="cuda")
        compiled(
            from_dlpack(starts, assumed_align=16),
            from_dlpack(ends, assumed_align=16),
            from_dlpack(vals, assumed_align=16),
            from_dlpack(upper, assumed_align=16),
            from_dlpack(thresholds, assumed_align=16),
            None,
            stream,
        )
        torch.cuda.synchronize()
        return thresholds.clone(), upper.clone()

    t_clean, u_clean = run_once(clean_vals)
    t_stale, u_stale = run_once(stale_vals)
    assert torch.equal(t_stale.view(torch.int32), t_clean.view(torch.int32))
    assert torch.equal(u_stale.view(torch.int32), u_clean.view(torch.int32))


def test_deterministic_h32_explicit_balanced_raster():
    """Deterministic H=32 explicit balanced raster uses raster offsets without hitting det_cross."""
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    case = prefill_case(256, 8192, 32, seed=11)
    tactic = AttnScoreTactic(
        sched_mode="balanced",
        tile_q=8,
        tile_kv=128,
        num_q_stages=2,
        num_kv_stages=4,
        num_umma_stages=2,
        stage_unroll=2,
        tmem_ld_wait="stage",
        tmem_ld_width=32,
        raster_q_streams=1,
        raster_direct_publish=True,
        raster_wide_tma=True,
        raster_parts=2,
    )
    with use_tactic(tactic):
        wrapper = make_wrapper(
            "primsts",
            case,
            math_mode="relu_fast",
            deterministic=True,
            sort=True,
        )
        indices = run_eager(wrapper, case)
    assert wrapper.error.item() == wrapper.repair_error.item() == 0
    check_result(wrapper, indices, case, top_k=512)


@pytest.mark.parametrize(
    ("math_mode", "value_gen", "arms"),
    [
        (
            "relu_fast",
            _adjacent_cutoff_values,
            (
                ("grid_stride", 16384),
                ("grid_stride", 512),
                ("balanced", 16384),
                ("balanced", 512),
                (
                    dict(
                        sched_mode="balanced",
                        tmem_ld_width=32,
                        tmem_ld_wait="chunk",
                        num_q_stages=2,
                    ),
                    16384,
                ),
                (
                    dict(
                        sched_mode="balanced",
                        tmem_ld_width=32,
                        tmem_ld_wait="chunk",
                        num_q_stages=2,
                    ),
                    512,
                ),
            ),
        ),
        (
            "native_fp16",
            _adjacent_cutoff_values,
            (
                ("grid_stride", 16384),
                ("grid_stride", 512),
                ("balanced", 16384),
                ("balanced", 512),
            ),
        ),
        (
            "native_fp16",
            _weighted_cutoff_values,
            (("grid_stride", 16384), ("balanced", 512)),
        ),
    ],
    ids=["relu_fast-adjacent", "native_fp16-adjacent", "native_fp16-weighted"],
)
def test_uniform_cutoff_is_schedule_independent(math_mode, value_gen, arms):
    """A one-ULP cutoff difference at rank 512 must match across K2 and recovery."""
    from flashinfer import ThrowawayTopKSpec
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    case = prefill_case(8192, 32768, 4, compression_ratio=4, value_gen=value_gen)
    weight = 128**-0.5
    if value_gen is _adjacent_cutoff_values:
        ids = torch.arange(0, 2048, 4, dtype=torch.int32, device="cuda")
    else:
        ids = torch.arange(512, dtype=torch.int32, device="cuda")
        ids[-1] = 512

    fp16 = math_mode == "native_fp16"
    dtype = torch.float16 if fp16 else torch.float32
    ref_fp32 = None if fp16 else 1536 * (case.key_scales[ids] * weight)
    first_bits = None
    for arm, capacity in arms:
        tactic = (
            AttnScoreTactic(sched_mode=arm)
            if isinstance(arm, str)
            else AttnScoreTactic(**arm)
        )
        schedule = tactic.sched_mode
        with use_tactic(tactic):
            wrapper = make_wrapper(
                "primsts",
                case,
                math_mode=math_mode,
                acc_dtype=dtype,
                logits_dtype=dtype,
                uniform_query_weight=True,
                deterministic=True,
                sort=True,
                return_topk_scores=True,
                spec=ThrowawayTopKSpec(max_candidates=capacity),
            )
            indices, actual = run_eager(wrapper, replace(case, weights=weight))
        assert wrapper.error.item() == wrapper.repair_error.item() == 0
        assert torch.equal(indices, ids.expand_as(indices)), (schedule, capacity)
        if fp16:
            assert actual.dtype == torch.float16
            bits = actual.view(torch.int16)
            if first_bits is None:
                first_bits = bits.clone()
                expected = reference_scores(
                    case.q[:1],
                    case.weights[:1].fill_(weight),
                    case.keys,
                    case.key_scales,
                )[0, ids.cpu().long()]
                torch.testing.assert_close(
                    actual[0].cpu().float(), expected, rtol=1e-2, atol=1e-2
                )
            else:
                assert torch.equal(bits, first_bits), (schedule, capacity)
        else:
            assert torch.equal(actual, ref_fp32.expand_as(actual)), (schedule, capacity)


def test_uniform_query_weight_runtime_scalar_multiplier():
    """Replay keeps the captured scalar even after a different eager call."""
    case = prefill_case(64, 4096, 32)
    wrapper = make_wrapper(
        "primsts",
        case,
        uniform_query_weight=True,
        return_topk_scores=True,
        math_mode="relu_strict",
    )
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    kv = case.keys, case.key_scales

    def check(result, weight):
        indices, scores = result
        assert wrapper.error.item() == wrapper.repair_error.item() == 0
        ref = reference_scores(case.q, case.weights.fill_(weight), *kv)
        assert_topk_rows(indices, ref, case.visible(int(case.kv_indptr[-1])), 512)
        ids = indices.cpu().long()
        expected = ref.gather(1, ids.clamp_min(0)).masked_fill_(ids < 0, -torch.inf)
        torch.testing.assert_close(scores.cpu(), expected, rtol=1e-4, atol=1e-4)

    check(wrapper.run(case.q, k=case.keys, k_scale=case.key_scales), 1.0)
    check(wrapper.run_scaled(case.q, kv, 0.25), 0.25)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
        captured = wrapper.run_scaled(case.q, kv, 0.25)
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    # All keys tie at zero, forcing bounded recovery.
    check(wrapper.run_scaled(case.q, kv, 0.0), 0.0)
    # Rows on either side of the cutoff exercise sampled and short-row scoring.
    case.kv_indptr[-1] = 544
    graph.replay()
    check(captured, 0.25)
    with pytest.raises(ValueError, match="uniform_query_weight=True"):
        wrapper.run_scaled(case.q, kv, case.weights)
    with pytest.raises(ValueError, match="finite"):
        wrapper.run_scaled(case.q, kv, float("nan"))
    with pytest.raises(TypeError, match="uniform query weight"):
        wrapper.run_scaled(case.q, kv, True)


@pytest.mark.parametrize("uniform_query_weight", [None, False])
def test_qwen38_primsts_auto_enables_uniform_query_weight(uniform_query_weight):
    """Qwen auto-enables uniform weights when omitted; explicit False keeps [Q, H] tensors."""
    case = serving_case(seed=38)
    wrapper = make_wrapper(
        "primsts",
        case,
        model_config="Qwen3.8-Flash-Next",
        uniform_query_weight=uniform_query_weight,
        return_topk_scores=True,
    )
    visible = case.visible(int(case.kv_indptr[-1]))

    def check(result, ref_weights):
        indices, scores = result
        ref = reference_scores(case.q, ref_weights, case.keys, case.key_scales)
        assert_topk_rows(indices, ref, visible, 512)
        torch.testing.assert_close(
            scores.cpu(), ref.gather(1, indices.cpu().long()), rtol=1e-4, atol=1e-4
        )

    if uniform_query_weight is None:
        assert wrapper.uniform_query_weight is True
        wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
        check(
            wrapper.run(case.q, k=case.keys, k_scale=case.key_scales),
            case.weights.fill_(1),
        )
        with pytest.raises(ValueError, match="uniform_query_weight=True"):
            wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
        return

    assert wrapper.uniform_query_weight is False
    staged = wrapper.input_buffers()
    assert tuple(staged["weights"].shape) == (case.rows, 4)
    gen = torch.Generator().manual_seed(40)
    w1 = torch.randn(case.weights.shape, generator=gen).cuda().to(case.weights.dtype)
    w2 = torch.randn(case.weights.shape, generator=gen).cuda().to(case.weights.dtype)
    staged["q"].copy_(case.q)
    staged["weights"].copy_(w1)
    staged["qo_indptr"].copy_(case.qo_indptr)
    staged["kv_indptr"].copy_(case.kv_indptr)
    wrapper.plan(staged["qo_indptr"], staged["kv_indptr"], num_query_rows=case.rows)
    check(
        wrapper.run(staged["q"], staged["weights"], case.keys, k_scale=case.key_scales),
        w1,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(staged["qo_indptr"], staged["kv_indptr"], num_query_rows=case.rows)
        replayed = wrapper.run(
            staged["q"], staged["weights"], case.keys, k_scale=case.key_scales
        )
    staged["weights"].copy_(w2)
    graph.replay()
    torch.cuda.synchronize()
    check(replayed, w2)
    with pytest.raises(
        ValueError, match="scalar weights require uniform_query_weight=True"
    ):
        wrapper.run(staged["q"], 1.0, case.keys, k_scale=case.key_scales)


@pytest.mark.parametrize("heads", [4, 8])
def test_prefill_raster_arena_allocated_lazily_on_bind(heads):
    """Offered raster does not inflate wrapper memory until a raster tactic binds."""
    import gc
    from flashinfer.experimental.attn_scores.prims_ts import AttnScoreTactic, use_tactic

    case = prefill_case(8192, 32768, heads, seed=41, compression_ratio=1)
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()

    wrapper = make_wrapper("primsts", case, top_k=512, math_mode="relu_fast")
    check_result(wrapper, run_eager(wrapper, case), case, top_k=512)
    torch.cuda.synchronize()
    unbound_mib = (torch.cuda.memory_allocated() - before) / (1 << 20)
    # Incumbent 8192x32K H4/H8 wrapper holds ~415 MiB (was ~1056 MiB with eager raster).
    assert unbound_mib < 520.0, f"H{heads} unbound footprint {unbound_mib:.1f} MiB"
    wrapper.clear_pools()
    del wrapper

    # Explicit balanced raster binds, replays in a CUDA graph, and shares scratch across layers.
    with use_tactic(AttnScoreTactic(sched_mode="balanced")):
        raster_wrapper = make_wrapper("primsts", case, top_k=512, math_mode="relu_fast")
        check_result(raster_wrapper, run_eager(raster_wrapper, case), case, top_k=512)
        graph, replayed = capture_prefill(raster_wrapper, case)
        graph.replay()
        torch.cuda.synchronize()
        check_result(raster_wrapper, replayed, case, top_k=512)

        keys2, scales2 = case.keys.clone(), case.key_scales.clone()
        torch.cuda.synchronize()
        before_layer2 = torch.cuda.memory_allocated()
        raster_wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
        indices2 = raster_wrapper.run(case.q, case.weights, keys2, k_scale=scales2)
        torch.cuda.synchronize()
        layer2_delta_mib = (torch.cuda.memory_allocated() - before_layer2) / (1 << 20)
        assert layer2_delta_mib < 64.0, f"layer 2 grew by {layer2_delta_mib:.1f} MiB"
        check_result(raster_wrapper, indices2, case, top_k=512)
        raster_wrapper.clear_pools()
    del raster_wrapper, keys2, scales2
    gc.collect()
    torch.cuda.synchronize()


def _qwen_unit_scale_values(case):
    case.key_scales.fill_(1)
    return replace(case, weights=128**-0.5)


def _full_range_fp16_values(case):
    q = case.q.float()
    case.q.copy_((q * (448.0 / q.abs().amax(-1, keepdim=True))).to(case.q.dtype))
    case.weights.sub_(0.5).mul_(0.01)
    return replace(case, weights=case.weights.half())


def _banded_unit_scale_values(case, *, weight, inject_nan=False):
    # Positive q with three key bands (negative -> ReLU 0, straddling, larger positive).
    case.key_scales.fill_(1)
    case.q.copy_(case.q.float().abs().clamp(min=0.5, max=1.0).to(case.q.dtype))
    k_pos = case.keys.float().abs()
    case.keys[:256].copy_(torch.full_like(k_pos[:256], -1.0).to(case.keys.dtype))
    case.keys[256:1024].copy_(
        (0.125 + 0.25 * (k_pos[256:1024] % 1.0)).to(case.keys.dtype)
    )
    case.keys[1024:].copy_((1.0 + 0.5 * (k_pos[1024:] % 1.0)).to(case.keys.dtype))
    if inject_nan:
        case.keys[:600].view(torch.uint8).fill_(0x7F)
    return replace(case, weights=weight)


def _neg_weight_zero_relu_values(case):
    return _banded_unit_scale_values(case, weight=-(128**-0.5))


def _nan_keys_values(case):
    return _banded_unit_scale_values(case, weight=128**-0.5, inject_nan=True)


def _exact_sum_fp16_values(case, *, unit_scale):
    exact_q = torch.ones_like(case.q, dtype=torch.float32).to(case.q.dtype)
    exact_k = torch.full_like(case.keys, 0.25, dtype=torch.float32)
    exact_k[:512] = (torch.arange(512, device="cuda")[:, None] % 4 + 2).float() * 0.25
    exact_ks = torch.full_like(case.key_scales, 1.0 if unit_scale else 0.5)
    if not unit_scale:
        exact_ks[:512] = 1.0
    exact_w = (
        128**-0.5
        if unit_scale
        else torch.full_like(case.weights, 0.015625, dtype=torch.float16)
    )
    return replace(
        case,
        q=exact_q,
        keys=exact_k.to(case.keys.dtype),
        key_scales=exact_ks,
        weights=exact_w,
    )


def _large_random_unit_values(case):
    case.key_scales.fill_(1)
    case.q.copy_((case.q.float() * 4.0).clamp(-32.0, 32.0).to(case.q.dtype))
    case.keys.copy_((case.keys.float() * 4.0).clamp(-32.0, 32.0).to(case.keys.dtype))
    return replace(case, weights=128**-0.5)


def _large_random_rescaled_values(case):
    case = _full_range_fp16_values(case)
    return replace(case, weights=(case.weights.float() * 2.0).half())


@requires_cutedsl_topk
@pytest.mark.parametrize(
    "value_gen",
    [_neg_weight_zero_relu_values, _nan_keys_values],
    ids=["negative_weight", "nan_keys"],
)
def test_native_fp16_packed_mask_negative_weight_and_nan(value_gen):
    """Packed admission mask matches CuTeDSL for negative weights, -0, and NaN."""
    case = prefill_case(
        8192, 4 * 131072, 4, seed=7, compression_ratio=4, value_gen=value_gen
    )
    shared = dict(
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        logits_dtype=torch.float16,
        return_topk_scores=True,
    )
    primsts = make_wrapper("primsts", case, model_config="Qwen3.8-Flash-Next", **shared)
    cutedsl = make_wrapper("cutedsl", case, **shared)
    assert primsts.resolved_backend == "primsts"
    assert cutedsl.resolved_backend == "cutedsl"

    weight = case.weights
    ref_w = torch.full((case.rows, 4), weight, device="cuda", dtype=torch.float16)
    got_ids_all, got_scores_all = run_eager(primsts, case)
    ref_ids_all, ref_scores_all = run_eager(cutedsl, replace(case, weights=ref_w))
    assert primsts.error.item() == primsts.repair_error.item() == 0

    rows = slice(0, 128, 16)
    ref_keys = case.keys.clone()
    if value_gen is _nan_keys_values:
        ref_keys[:600].zero_()
    scores = reference_scores(case.q[rows], ref_w[rows], ref_keys, case.key_scales)
    ends = case.visible(int(case.kv_indptr[-1]))[rows]
    min_key = 600 if value_gen is _nan_keys_values else 0
    for got_ids, got_vals, ref_ids, ref_vals, values, end in zip(
        got_ids_all[rows].cpu().long(),
        got_scores_all[rows].cpu().view(torch.uint16),
        ref_ids_all[rows].cpu().long(),
        ref_scores_all[rows].cpu().view(torch.uint16),
        scores,
        ends,
        strict=True,
    ):
        assert (
            got_ids.unique().numel() == 512
            and min_key <= got_ids.min() <= got_ids.max() < end
        )
        if value_gen is _nan_keys_values:
            assert (ref_ids >= 600).all()
        else:
            # All 256 zero-ReLU keys must be admitted with exact +0.0 bits (0x0000),
            # matching CuTeDSL instead of emitting -0.0 (0x8000) under negative weight.
            zero_mask = got_ids < 256
            assert zero_mask.sum().item() == 256
            assert (got_vals[zero_mask] == 0).all()
            assert (ref_vals[ref_ids < 256] == 0).all()
        ref_cut = values[ref_ids].min()
        if value_gen is _neg_weight_zero_relu_values:
            assert ref_cut < 0.0
        assert (values[got_ids] >= ref_cut).float().mean() >= 0.99


@pytest.mark.parametrize(
    ("route", "value_gen", "max_ulp", "min_shared"),
    [
        ("unit_scale", lambda c: _exact_sum_fp16_values(c, unit_scale=True), 0, 512),
        ("unit_scale", _large_random_unit_values, 4, 500),
        ("rescaled", lambda c: _exact_sum_fp16_values(c, unit_scale=False), 0, 512),
        ("rescaled", _large_random_rescaled_values, 8, 500),
    ],
    ids=[
        "unit_scale-exact",
        "unit_scale-random",
        "rescaled-exact",
        "rescaled-random",
    ],
)
def test_native_fp16_mirror_scores_match_k2_bits(route, value_gen, max_ulp, min_shared):
    """Returned scores (mma.sync m16n8k32) match K2 tcgen05 bit-for-bit on exact sums
    and stay within hardware K=32 MMA rounding bounds on large random K=128 dots."""
    from flashinfer import ThrowawayTopKSpec

    if route == "unit_scale":
        case = prefill_case(
            256, 32768, 4, seed=11, compression_ratio=4, value_gen=value_gen
        )
        extra = dict(model_config="Qwen3.8-Flash-Next")
    else:
        case = prefill_case(256, 8192, 32, seed=13, value_gen=value_gen)
        extra = {}

    shared = dict(
        top_k=512,
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        logits_dtype=torch.float16,
        sort=True,
        return_topk_scores=True,
        spec=ThrowawayTopKSpec(max_candidates=16384),
        **extra,
    )
    # Non-deterministic emits K2 tcgen05 candidate bits directly; deterministic
    # recomputes returned scores through the mma.sync m16n8k32 mirror kernel.
    k2_wrapper = make_wrapper("primsts", case, deterministic=False, **shared)
    mirror_wrapper = make_wrapper("primsts", case, deterministic=True, **shared)
    k2_ids, k2_scores = run_eager(k2_wrapper, case)
    mirror_ids, mirror_scores = run_eager(mirror_wrapper, case)
    assert k2_wrapper.error.item() == k2_wrapper.repair_error.item() == 0
    assert mirror_wrapper.error.item() == mirror_wrapper.repair_error.item() == 0
    rows = slice(0, 256, 16)
    for ids_a, bits_a, ids_b, bits_b in zip(
        k2_ids[rows].cpu().tolist(),
        k2_scores[rows].cpu().view(torch.uint16).tolist(),
        mirror_ids[rows].cpu().tolist(),
        mirror_scores[rows].cpu().view(torch.uint16).tolist(),
        strict=True,
    ):
        by_id_a = dict(zip(ids_a, bits_a, strict=True))
        by_id_b = dict(zip(ids_b, bits_b, strict=True))
        shared_ids = {k for k in by_id_a.keys() & by_id_b.keys() if k >= 0}
        assert len(shared_ids) >= min_shared
        mismatches = [
            (k, hex(by_id_a[k]), hex(by_id_b[k]))
            for k in sorted(shared_ids)
            if abs(by_id_a[k] - by_id_b[k]) > max_ulp
        ]
        assert not mismatches, mismatches[:8]


@pytest.mark.parametrize(
    ("heads", "backend", "keys", "top_k", "model_config", "value_gen", "tactic_fields"),
    [
        (4, "auto", 16384, 2048, None, _full_range_fp16_values, None),
        (
            4,
            "primsts",
            4 * 131072,
            512,
            "Qwen3.8-Flash-Next",
            _qwen_unit_scale_values,
            None,
        ),
        (
            8,
            "primsts",
            16384,
            512,
            None,
            _full_range_fp16_values,
            dict(
                sched_mode="balanced",
                tile_q=8,
                num_umma_stages=2,
                raster_q_streams=1,
                raster_direct_publish=True,
                raster_wide_tma=True,
                raster_parts=2,
                skip_popc=True,
            ),
        ),
        (
            4,
            "primsts",
            4 * 32768,
            512,
            "Qwen3.8-Flash-Next",
            _qwen_unit_scale_values,
            dict(
                sched_mode="balanced",
                tile_q=128,
                raster_q_streams=2,
                raster_direct_publish=False,
            ),
        ),
        (32, "primsts", 16384, 2048, None, _full_range_fp16_values, None),
        (32, "primsts", 8192, 512, None, _full_range_fp16_values, None),
        (8, "primsts", 8192, 512, None, _full_range_fp16_values, None),
        (8, "primsts", 16384, 2048, None, _full_range_fp16_values, None),
        (64, "primsts", 16384, 2048, None, _full_range_fp16_values, None),
    ],
)
def test_native_fp16_rescaled_prefill(
    monkeypatch, heads, backend, keys, top_k, model_config, value_gen, tactic_fields
):
    from contextlib import nullcontext

    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        TacticRejected,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_tactics import (
        AttnScoreTactic,
        use_tactic,
    )

    monkeypatch.setenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", "1")
    qwen = model_config == "Qwen3.8-Flash-Next"
    rows_n = (
        8192 if qwen else (2048 if tactic_fields else (1024 if top_k == 512 else 256))
    )
    case = prefill_case(
        rows_n,
        keys,
        heads,
        seed=0 if qwen else 1,
        compression_ratio=4 if qwen else 1,
        value_gen=value_gen,
    )
    ref_weights = (
        torch.full((case.rows, heads), case.weights, device="cuda", dtype=torch.float32)
        if not isinstance(case.weights, torch.Tensor)
        else case.weights
    )
    rows = slice(0, 128, 32) if qwen else slice(None, None, 17)
    wrapper_opts = dict(
        top_k=top_k,
        model_config=model_config,
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        logits_dtype=torch.float16,
    )
    if tactic_fields and qwen:
        # Packed FP16 raster must reject <32 queries/math-WG and 1 Q stream on live wrappers.
        for bad, match in (
            (dict(tile_q=16), "32 queries per math warpgroup"),
            (dict(tile_q=32), "32 queries per math warpgroup"),
            (dict(tile_q=64), "32 queries per math warpgroup"),
            (dict(raster_q_streams=1), "MMA N exceeds 256 columns|two Q streams"),
        ):
            with (
                use_tactic(AttnScoreTactic(**{**tactic_fields, **bad})),
                pytest.raises(TacticRejected, match=match),
            ):
                bad_wrapper = make_wrapper(backend, case, **wrapper_opts)
                run_eager(bad_wrapper, case)
    ctx = (
        use_tactic(AttnScoreTactic(**tactic_fields)) if tactic_fields else nullcontext()
    )
    with ctx:
        wrapper = make_wrapper(backend, case, **wrapper_opts)
        assert wrapper.resolved_backend == "primsts"
        first = run_eager(wrapper, case).clone()
        outputs = [first]
        if not qwen and not tactic_fields:
            graph, indices = capture_prefill(wrapper, case)
            indices.fill_(-2)
            graph.replay()
            outputs.append(indices)
    assert wrapper.error.item() == wrapper.repair_error.item() == 0
    scores = reference_scores(
        case.q[rows], ref_weights[rows], case.keys, case.key_scales
    )
    visible = case.visible(int(case.kv_indptr[-1]))[rows]
    for output in outputs:
        for ids, values, end in zip(
            output[rows].cpu().long(), scores, visible, strict=True
        ):
            assert ids.unique().numel() == top_k and 0 <= ids.min() <= ids.max() < end
            cutoff = values[:end].topk(top_k).values[-1]
            assert (values[ids] >= cutoff).float().mean() >= 0.99
