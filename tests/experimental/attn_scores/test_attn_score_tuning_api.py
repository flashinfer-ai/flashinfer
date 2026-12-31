# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Autotuning and packaged tactics, judged by the public results they produce.

Tuning may pick any packaged offer, so each offer in the selected serving bands
must return correct indices. Each forced run supplies one offer to the normal
wrapper binder and checks the public result. A K1 x K2 pairing that no offer
stores reaches the standard autotuner, which keeps it when it measures fastest.
"""

import torch

from tests.experimental.attn_scores.attn_score_reference import (
    check_decode,
    check_prefill,
    decode_case,
    prefill_case,
    requires_packaged_shortlist,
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


def prefill_wrapper(case):
    from flashinfer import FP8MQATopKWrapper

    return FP8MQATopKWrapper(
        num_heads=case.q.shape[1],
        max_context_length=int(case.kv_indptr[-1]),
        max_chunk_size=case.rows,
        max_batch_size=1,
        device="cuda",
        backend="primsts",
        compression_ratio=case.compression_ratio,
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


@requires_packaged_shortlist
def test_autotune_picks_a_faster_unstored_pairing(tmp_path, monkeypatch):
    """Autotune crosses K1 and K2 blocks, and keeps a pairing no offer stores.

    Measured times are mocked so the choice is deterministic; kernels still run.
    Which pairings bind depends on the band, so any served pairing that no
    stored offer lists may win.
    """
    from flashinfer.autotuner import AutoTuner, autotune
    from flashinfer.experimental.attn_scores.prims_ts import (
        attn_score_shortlists as shortlists,
    )

    stored = {
        shortlists.offer_key(tactic)
        for tactics in shortlists._shortlists().values()
        for tactic in tactics
    }

    def offered(runner, tactic):
        return runner.tactic_keys[tactic][1] not in stored

    def measure(self, runner, inputs, tactic, *args, **kwargs):
        return 1.0 if offered(runner, tactic) else 2.0

    selections = []
    choose_one = AutoTuner.choose_one

    def spy(self, name, runners, *args, **kwargs):
        runner, tactic = choose_one(self, name, runners, *args, **kwargs)
        selections.append(offered(runners[0], tactic))
        return runner, tactic

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", measure)
    monkeypatch.setattr(AutoTuner, "choose_one", spy)
    # An earlier test may have tuned this geometry; start from an empty winner cache.
    AutoTuner.get().clear_cache()
    case = decode_case(DECODE_LENGTHS, 1, 8, page_size=64, max_keys=DECODE_KEYS, seed=2)
    wrapper = decode_wrapper(case, 8, DECODE_KEYS)
    wrapper.plan(case.seq_lens, case.block_table, next_n=1)
    with autotune(True, cache=str(tmp_path / "tune.json")):
        indices = wrapper.run(case.q, case.weights, case.pool)
    torch.cuda.synchronize()
    assert selections == [True], "an unstored pairing must reach autotune and win"
    check_decode(indices, case, 512)


def test_warmed_prefill_reselects_on_cache_load_and_override(tmp_path):
    """A warmed wrapper reselects on tactic_overrides, cache load, and clear_cache."""
    from contextlib import nullcontext
    import json

    from flashinfer.autotuner import AutoTuner, autotune
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
        attn_score_arch,
    )
    from flashinfer.experimental.attn_scores.prims_ts.attn_score_shortlists import (
        serving_key,
        shortlist,
        use_probe_table,
    )

    tuner = AutoTuner.get()
    tuner.clear_cache()
    case = prefill_case(
        256, PREFILL_KEYS * PREFILL_RATIO, 64, seed=5, compression_ratio=PREFILL_RATIO
    )
    # Non-shortlisted SM100-family GPUs fall back to the single planner route
    # unless a probe table supplies two distinct prefill K2 tactics.
    device = case.q.device
    props = torch.cuda.get_device_properties(device)
    arch = attn_score_arch(torch.cuda.get_device_capability(device))
    band_key = serving_key(
        arch.name,
        64,
        128,
        PREFILL_KEYS,
        rows=case.rows,
        sms=props.multi_processor_count,
        top_k=512,
        math_mode="relu_fast",
    )
    probe_offers = (
        {"route": "auto", "k2_candidate": {"tile_kv": 128, "tmem_ld_wait": "eager"}},
        {"route": "auto", "k2_candidate": {"tile_kv": 128, "tmem_ld_wait": "chunk"}},
    )
    probe_ctx = (
        use_probe_table({band_key: probe_offers})
        if len(shortlist(band_key)) < 2
        else nullcontext()
    )

    with probe_ctx:
        wrapper = prefill_wrapper(case)
        wrapper.plan(case.qo_indptr, case.kv_indptr, num_query_rows=case.rows)
        out = torch.empty((case.rows, 512), device="cuda", dtype=torch.int32)
        args = (case.q, case.weights, case.keys)

        def run_kernels():
            check_prefill(
                wrapper.run(*args, k_scale=case.key_scales, out=out), case, 512
            )
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                indices = wrapper.run(*args, k_scale=case.key_scales, out=out)
                torch.cuda.synchronize()
            check_prefill(indices, case, 512)
            return frozenset(
                e.key
                for e in prof.key_averages()
                if e.device_type == torch.profiler.DeviceType.CUDA
            )

        default_kernels = run_kernels()
        assert default_kernels

        override = {
            "overrides": [
                {
                    "op": "prims_ts_prefill_chain",
                    "runner": "PrimsTsAttnScoreRunner",
                    "tactic": 1,
                }
            ]
        }
        with autotune(False, tactic_overrides=override):
            alt_kernels = run_kernels()
        assert alt_kernels and alt_kernels != default_kernels
        assert run_kernels() == default_kernels

        cache_path = tmp_path / "prefill_alt.json"
        with autotune(True, cache=str(cache_path)):
            wrapper.run(*args, k_scale=case.key_scales)
        payload = json.loads(cache_path.read_text())
        for key, value in payload.items():
            if key != "_metadata" and isinstance(value, list) and len(value) >= 2:
                value[1] = 1
        cache_path.write_text(json.dumps(payload))

        tuner.clear_cache()
        assert run_kernels() == default_kernels
        with autotune(False, cache=str(cache_path)):
            assert run_kernels() == alt_kernels
        tuner.clear_cache()
        assert tuner.load_configs(str(cache_path))
        assert run_kernels() == alt_kernels
        tuner.clear_cache()
