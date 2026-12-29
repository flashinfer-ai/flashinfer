# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Check autotuned public wrappers against the FP32 reference."""

import pytest
import torch

from tests.experimental.attn_scores.attn_score_reference import (
    check_decode,
    check_prefill,
    decode_case,
    prefill_case,
    requires_sm100f,
)

# NOTE: Keep this test file lean. Add a test or parameter combination only when it
# covers a meaningful failure that existing cases would miss. Use the simplest setup and
# assertion that expose the failure. Keep temporary repros, diagnostic checks, and
# exploratory sweeps local.

pytestmark = requires_sm100f
DECODE_KEYS = 16384
DECODE_LENGTHS = [DECODE_KEYS, 5000, 300, 0, 12000, 16000, 1, 8192]
PREFILL_KEYS = 32768
PREFILL_RATIO = 4


def decode_wrapper(case, heads, max_keys, **kwargs):
    from flashinfer import FP8PagedMQATopKWrapper

    batch = case.seq_lens.numel()
    return FP8PagedMQATopKWrapper(
        num_heads=heads,
        max_context_length=max_keys,
        max_chunk_size=batch * case.next_n,
        max_batch_size=batch,
        device="cuda",
        page_size=case.page_size,
        **kwargs,
    )


def prefill_wrapper(case, **kwargs):
    from flashinfer import FP8MQATopKWrapper

    return FP8MQATopKWrapper(
        num_heads=case.q.shape[1],
        max_context_length=int(case.kv_indptr[-1]),
        max_chunk_size=case.rows,
        max_batch_size=1,
        device="cuda",
        backend="primsts",
        compression_ratio=case.compression_ratio,
        **kwargs,
    )


def test_tuned_decode_is_correct_eager_and_replayed(tmp_path):
    """Tune before capture, then the tuned choice serves eager calls and replays."""
    from flashinfer.autotuner import autotune

    case = decode_case(DECODE_LENGTHS, 1, 8, page_size=64, max_keys=DECODE_KEYS, seed=1)
    wrapper = decode_wrapper(case, 8, DECODE_KEYS)
    wrapper.plan(case.seq_lens, case.block_table, next_n=1)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        indices = wrapper.run(case.q, case.weights, case.pool)
    torch.cuda.synchronize()
    check_decode(indices, case, 512)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = wrapper.run(case.q, case.weights, case.pool)
    case.seq_lens.copy_(torch.tensor(DECODE_LENGTHS[::-1], dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    check_decode(replayed, case, 512)


def test_tuned_fp16_decode_tiles_starting_at_odd_rows(tmp_path):
    """H4 FP16 tuning profiles one-wave tiles that start at an odd query row.

    B1 next_n=2 at 16K keys exercises tile_q=1 only while the shortlist offers
    it; its second tile reads row 1's head weights. Each row's weights pick a
    different key range.
    """
    from flashinfer import FP8PagedMQATopKWrapper
    from flashinfer.autotuner import autotune

    keys, top_k, page = DECODE_KEYS, 512, 64
    wrapper = FP8PagedMQATopKWrapper(
        num_heads=4,
        max_context_length=keys,
        max_chunk_size=2,
        max_batch_size=1,
        device="cuda",
        page_size=page,
        top_k=top_k,
        acc_dtype=torch.float16,
        weights_dtype=torch.float16,
        logits_dtype=torch.float16,
    )
    # Keys [top_k, 2 * top_k) match head 0 and keys [2 * top_k, 3 * top_k) head 1.
    pages_k = top_k // page
    table = torch.zeros((1, keys // page), device="cuda", dtype=torch.int32)
    table[0, pages_k : 2 * pages_k] = 1
    table[0, 2 * pages_k : 3 * pages_k] = 2
    pool = torch.zeros((3, page, 1, 132), device="cuda", dtype=torch.uint8)
    pages = pool.view(3, -1)
    values = pages[:, : page * 128].view(torch.float8_e4m3fn).view(3, page, 128)
    values[1, :, :64].fill_(2)
    values[2, :, 64:].fill_(2)
    pages[:, page * 128 :].view(torch.float32).fill_(1)
    q = torch.zeros((1, 2, 4, 128), device="cuda")
    q[:, :, 0, :64] = 448
    q[:, :, 1, 64:] = 448
    q = q.to(torch.float8_e4m3fn)
    weights = torch.zeros((1, 2, 4), device="cuda", dtype=torch.float16)
    weights[0, 0, :2] = torch.tensor([1 / 128, 1 / 1024])
    weights[0, 1, :2] = torch.tensor([1 / 1024, 1 / 128])
    lengths = torch.full((1,), keys, device="cuda", dtype=torch.int32)
    wrapper.plan(lengths, table, next_n=2)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        wrapper.run(q, weights, pool)
    indices = wrapper.run(q, weights, pool).view(2, top_k).sort().values
    winners = torch.arange(top_k, device="cuda", dtype=torch.int32)
    assert torch.equal(indices[0], winners + top_k)
    assert torch.equal(indices[1], winners + 2 * top_k)


def test_tuned_prefill_is_correct_eager_and_replayed(tmp_path):
    from flashinfer.autotuner import autotune

    case = prefill_case(
        256, PREFILL_KEYS * PREFILL_RATIO, 64, seed=3, compression_ratio=PREFILL_RATIO
    )
    wrapper = prefill_wrapper(case)
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    out = torch.empty((case.rows, 512), device="cuda", dtype=torch.int32)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        indices = wrapper.run(
            case.q, case.weights, case.keys, k_scale=case.key_scales, out=out
        )
    torch.cuda.synchronize()
    assert wrapper.error.item() == wrapper.repair_error.item() == 0
    check_prefill(indices, case, 512)

    # Warmed eager call and a rebound K pool of the same layout reuse the tuned choice.
    eager = wrapper.run(
        case.q, case.weights, case.keys, k_scale=case.key_scales, out=out
    )
    torch.cuda.synchronize()
    check_prefill(eager, case, 512)

    rebound = wrapper.run(
        case.q,
        case.weights,
        case.keys.clone(),
        k_scale=case.key_scales.clone(),
        out=out,
    )
    torch.cuda.synchronize()
    check_prefill(rebound, case, 512)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
        replayed = wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    case.kv_indptr[-1] = 20000
    graph.replay()
    torch.cuda.synchronize()
    check_prefill(replayed, case, 512, live_tokens=20000)


def test_tune_after_uniform_weight_change(tmp_path):
    """A zero first call must not freeze the scalar used by later calls."""
    from flashinfer.autotuner import autotune

    case = prefill_case(256, 8192, 8)
    wrapper = prefill_wrapper(case, uniform_query_weight=True, return_topk_scores=True)
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        indices, scores = wrapper.run(case.q, 0.0, case.keys, k_scale=case.key_scales)
        assert not scores.count_nonzero()
        case.weights.zero_()
        check_prefill(indices, case, 512)
        indices, _ = wrapper.run(case.q, -1.0, case.keys, k_scale=case.key_scales)
    case.weights.fill_(-1.0)
    check_prefill(indices, case, 512)


def test_tuned_decode_zero_then_nonzero(tmp_path):
    from flashinfer.autotuner import autotune

    case = decode_case([DECODE_KEYS] * 8, 1, 8, page_size=64, max_keys=DECODE_KEYS)
    wrapper = decode_wrapper(
        case, 8, DECODE_KEYS, uniform_query_weight=True, return_topk_scores=True
    )
    wrapper.plan(case.seq_lens, case.block_table, next_n=1)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        indices, scores = wrapper.run(case.q, 0.0, case.pool)
        assert not scores.count_nonzero()
        case.weights.zero_()
        check_decode(indices, case, 512)
        indices, _ = wrapper.run(case.q, 0.25, case.pool)
    case.weights.fill_(0.25)
    check_decode(indices, case, 512)


def test_decode_tuning_pool_limit_and_retry(tmp_path):
    """A sparse live pool can fit while a full-capacity profiling pool cannot."""
    from contextlib import nullcontext

    from flashinfer.autotuner import AutoTuner, autotune
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        attn_score_arch,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
        shortlist,
        use_probe_table,
    )

    batch, keys, page = 256, 1 << 20, 64
    case = decode_case([1024] * batch, 1, 8, page_size=page, max_keys=1024)
    table = torch.zeros(batch, keys // page, dtype=torch.int32, device="cuda")
    table[:, : case.block_table.shape[1]] = case.block_table
    wrapper = decode_wrapper(case, 8, keys)
    wrapper.plan(case.seq_lens, table, next_n=1)
    needed = batch * keys * 132
    AutoTuner.get().clear_cache()

    # Non-shortlisted SM100-family devices fall back to the single planner route
    # unless a probe table provides multiple decode tactics to profile.
    device = case.pool.device
    props = torch.cuda.get_device_properties(device)
    arch = attn_score_arch(torch.cuda.get_device_capability(device))
    key = serving_key(
        arch.name,
        8,
        128,
        keys,
        rows=batch,
        sms=props.multi_processor_count,
        top_k=512,
        math_mode="relu_fast",
        next_n=1,
    )
    probe_offers = (
        {"route": "sampled", "k2_candidate": {"tile_kv": 128}},
        {"route": "sampled", "k2_candidate": {"tile_kv": 128}, "inline_meta": False},
    )
    need_probe = len(shortlist(key)) < 2

    def probe_ctx():
        return use_probe_table({key: probe_offers}) if need_probe else nullcontext()

    original = torch.cuda.get_per_process_memory_fraction()
    _, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    # Keep the allocator limit strictly below needed even on high-memory GPUs.
    fraction = min(original, 0.05, max(1e-4, (allocated + 0.5 * needed) / total))
    try:
        # Bound the real allocator instead of consuming the device's free memory.
        torch.cuda.set_per_process_memory_fraction(fraction)
        error = rf"{needed} bytes.*batch={batch}.*max_keys={keys}"
        with (
            probe_ctx(),
            autotune(True, cache=str(tmp_path / "tune.json")),
            pytest.raises(RuntimeError, match=error),
        ):
            wrapper.run(case.q, case.weights, case.pool)
    finally:
        torch.cuda.set_per_process_memory_fraction(original)

    small = decode_case([1024], 1, 8, page_size=page, max_keys=keys)
    wrapper.plan(small.seq_lens, small.block_table, next_n=1)
    with probe_ctx(), autotune(True, cache=str(tmp_path / "retry.json")):
        result = wrapper.run(small.q, small.weights, small.pool)
    check_decode(result, small, 512)
