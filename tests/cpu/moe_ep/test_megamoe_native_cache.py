# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Old tuning files may contain BI and ordinary winners for the same shape."""

import json

import pytest

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("host_only_cuda")]


@pytest.mark.parametrize("arch", ["sm100", "sm107"])
def test_old_bi_records_never_supply_native_nvfp4_knobs(arch):
    if arch == "sm100":
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
            knob_cache,
            default_knobs,
        )
    else:
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            knob_cache,
            default_knobs,
        )

    key = dict(
        dtype="nvfp4",
        world_size=1,
        hidden=512,
        intermediate=512,
        num_experts=4,
        topk=2,
        max_tokens=128,
        device="test",
    )
    record = knob_cache.make_record(default_knobs(128), **key)
    assert knob_cache.lookup_record(entries=[record], **key) is not None
    ordinary = dict(record, batch_invariant=False, batch_invariant_version=None)
    assert knob_cache.lookup_record(entries=[ordinary], **key) is not None
    for stale in (
        dict(record, batch_invariant=True),
        dict(record, batch_invariant_version=1),
        dict(record, batch_invariant_fingerprint="legacy"),
    ):
        assert knob_cache.lookup_record(entries=[stale], **key) is None


def test_old_bi_problem_never_matches_blackwell_native_cache(tmp_path, monkeypatch):
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        Sm100BlockScaledMoeConfig,
        knob_cache,
        tuning,
    )

    config = Sm100BlockScaledMoeConfig(
        rank=0,
        world_size=1,
        num_total_experts=4,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=512,
        intermediate=256,
        quant_kind="nvfp4",
    )
    path = tmp_path / "knobs.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    knobs = tuning.sm100_standard_candidates(config)[0]
    record = knob_cache.make_record(
        knobs, config, live_tokens=16, p50_us=1.0, device="test"
    )
    for flag in (False, True):
        record["problem"]["batch_invariant"] = flag
        path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=[record])))
        assert bool(knob_cache._entries(config, device="test")) is not flag
