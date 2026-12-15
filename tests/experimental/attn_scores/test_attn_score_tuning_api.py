# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Check autotuned public wrappers against the FP32 reference."""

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


def decode_wrapper(case, heads, max_keys):
    from flashinfer import FP8PagedMQATopKWrapper

    batch = case.seq_lens.numel()
    return FP8PagedMQATopKWrapper(
        num_heads=heads,
        max_context_length=max_keys,
        max_chunk_size=batch * case.next_n,
        max_batch_size=batch,
        device="cuda",
        page_size=case.page_size,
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


def test_tuned_prefill_is_correct_eager_and_replayed(tmp_path):
    from flashinfer.autotuner import autotune

    case = prefill_case(
        256, PREFILL_KEYS * PREFILL_RATIO, 64, seed=3, compression_ratio=PREFILL_RATIO
    )
    wrapper = prefill_wrapper(case)
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        indices = wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    torch.cuda.synchronize()
    assert wrapper.error.item() == wrapper.repair_error.item() == 0
    check_prefill(indices, case, 512)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
        replayed = wrapper.run(case.q, case.weights, case.keys, k_scale=case.key_scales)
    case.kv_indptr[-1] = 20000
    graph.replay()
    torch.cuda.synchronize()
    check_prefill(replayed, case, 512, live_tokens=20000)


def test_tune_after_uniform_weight_change(tmp_path):
    """Tuning a previously used wrapper must score with the new multiplier."""
    from flashinfer.autotuner import autotune

    case = prefill_case(256, 8192, 8)
    wrapper = prefill_wrapper(case, uniform_query_weight=True)
    wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
    wrapper.run(case.q, 0.25, case.keys, k_scale=case.key_scales)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        indices = wrapper.run(case.q, -1.0, case.keys, k_scale=case.key_scales)
    case.weights.fill_(-1.0)
    check_prefill(indices, case, 512)
