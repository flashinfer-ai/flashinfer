# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host checks for the NVFP4 MegaMoE shims, caches and input staging."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest
import torch

from flashinfer.moe_ep.backends.mega.kernel.sm100.common.nvfp4_batch_invariant import (
    NVFP4_BATCH_INVARIANT_VERSION,
    nvfp4_batch_invariant_default_knobs,
    nvfp4_batch_invariant_fingerprint,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("host_only_cuda")]


def test_legacy_full_fc1_width_must_describe_specified_intermediate():
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.nvfp4 import (
        MegaMoENvfp4Config,
    )

    with pytest.raises(ValueError, match="post-activation intermediate"):
        MegaMoENvfp4Config(
            rank=0,
            world_size=1,
            num_tokens_per_rank=16,
            num_topk=3,
            num_total_experts=4,
            hidden=384,
            intermediate=192,
            batch_invariant=True,
            **nvfp4_batch_invariant_default_knobs("legacy"),
        )


def test_legacy_cache_isolates_arithmetic_and_rejects_corrupted_plan(
    tmp_path, monkeypatch
):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import knob_cache

    path = tmp_path / "knobs.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    key = dict(
        dtype="nvfp4",
        world_size=1,
        hidden=256,
        intermediate=512,
        num_experts=4,
        topk=2,
        max_tokens=16,
        batch_invariant=True,
        apply_routing_weights_before_fc2=True,
    )
    knobs = nvfp4_batch_invariant_default_knobs("legacy")
    knob_cache.record_knobs(knobs, **key)
    assert knob_cache.lookup_knobs(**key) == knobs
    assert knob_cache.lookup_knobs(**{**key, "batch_invariant": False}) is None
    assert knob_cache.lookup_knobs(**{**key, "input_norm_const": 2.0}) is None
    valid = json.loads(path.read_text())
    for field, value in (
        ("batch_invariant_fingerprint", "wrong-receipt"),
        ("batch_invariant_version", NVFP4_BATCH_INVARIANT_VERSION - 1),
        ("knobs", {**valid["entries"][0]["knobs"], "in_kernel_fc2_reduce": True}),
        ("knobs", {**valid["entries"][0]["knobs"], "flag_batch": 4}),
    ):
        broken = deepcopy(valid)
        broken["entries"][0][field] = value
        path.write_text(json.dumps(broken))
        assert knob_cache.lookup_knobs(**key) is None


def _native_config(arch):
    if arch == "sm_107":
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            Sm107BlockScaledMoeConfig as Config,
        )
    else:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            Sm100BlockScaledMoeConfig as Config,
        )
    return Config(
        num_total_experts=4,
        max_tokens_per_rank=16,
        num_topk=2,
        hidden=256,
        intermediate=256,
        rank=0,
        world_size=1,
        quant_kind="nvfp4",
        batch_invariant=True,
        **nvfp4_batch_invariant_default_knobs("standard", arch=arch),
    )


@pytest.mark.parametrize("arch", ["sm_100", "sm_107"])
def test_native_requires_real_expert_scalar_inputs(arch):
    cfg = _native_config(arch)
    for name in ("has_fc1_alpha", "has_fc2_alpha", "has_fc1_norm_const"):
        with pytest.raises(ValueError, match=name):
            replace(cfg, **{name: False})


def test_blackwell_next_cache_contains_policy_and_receipt(tmp_path, monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        knob_cache,
        tuning,
    )

    cfg = _native_config("sm_100")
    key = knob_cache._key(cfg, device="test")
    assert key["problem"]["batch_invariant_version"] == NVFP4_BATCH_INVARIANT_VERSION
    assert key["problem"][
        "batch_invariant_fingerprint"
    ] == nvfp4_batch_invariant_fingerprint(cfg, arch="sm_100")
    assert key != knob_cache._key(replace(cfg, batch_invariant=False), device="test")
    candidates = tuning.sm100_standard_candidates(cfg)
    assert candidates
    for knobs in candidates:
        assert (
            nvfp4_batch_invariant_fingerprint(replace(cfg, **knobs), arch="sm_100")
            == key["problem"]["batch_invariant_fingerprint"]
        )
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

    path = tmp_path / "next-knobs.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    record = knob_cache.make_record(
        candidates[0], cfg, live_tokens=16, p50_us=1.0, device="test"
    )
    path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=[record])))
    entries = knob_cache._entries(cfg, device="test")
    assert len(entries) == 1
    assert knob_cache._decode(entries[0], cfg) == candidates[0]
    for name, bad_value in (
        ("batch_invariant_fingerprint", "wrong"),
        ("batch_invariant_version", 0),
    ):
        bad = deepcopy(record)
        bad["problem"][name] = bad_value
        path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=[bad])))
        assert knob_cache._entries(cfg, device="test") == []
    bad = deepcopy(record)
    bad["knobs"]["mma_tiler_mnk"] = [256, 256, 128]
    assert knob_cache._decode(bad, cfg) is None
    bad = deepcopy(record)
    bad["knobs"]["epi_flag_batches"] = [1, 1]
    assert knob_cache._decode(bad, cfg) is None


def test_rubin_cache_isolates_receipt_and_rejects_bad_cached_geometry():
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    knobs = nvfp4_batch_invariant_default_knobs("standard", arch="sm_107")
    key = dict(
        dtype="nvfp4",
        world_size=1,
        hidden=256,
        intermediate=256,
        num_experts=4,
        topk=2,
        max_tokens=16,
        batch_invariant=True,
    )
    record = knob_cache.make_record(knobs, **key)
    assert knob_cache.lookup_knobs(entries=[record], **key) == knobs
    for field, value in (
        ("batch_invariant_fingerprint", None),
        ("batch_invariant_version", NVFP4_BATCH_INVARIANT_VERSION - 1),
        ("knobs", {**record["knobs"], "mma_tiler_mnk": [256, 256, 256]}),
        ("knobs", {**record["knobs"], "token_in_flag_batch": 4}),
    ):
        bad = {**record, field: value}
        assert knob_cache.lookup_knobs(entries=[bad], **key) is None
    assert (
        knob_cache.lookup_knobs(entries=[record], **{**key, "batch_invariant": False})
        is None
    )


def test_rubin_bi_staging_uses_logical_sf_view_of_padded_native_workspace(monkeypatch):
    """Exercise the host path using CPU storage with CUDA metadata, without a GPU."""
    from flashinfer.moe_ep.backends.mega.kernel.sm107.nvfp4_nvfp4_bf16_cutedsl import (
        staging,
    )
    from flashinfer.moe_ep.backends.mega.kernel import quant_stage

    class CudaMetadataTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    tokens, capacity, hidden, top_k = 257, 320, 384, 3
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16).as_subclass(
        CudaMetadataTensor
    )
    ids = torch.zeros((tokens, top_k), dtype=torch.int64).as_subclass(
        CudaMetadataTensor
    )
    weights = torch.zeros((tokens, top_k), dtype=torch.float32).as_subclass(
        CudaMetadataTensor
    )
    out_x = torch.empty((capacity, hidden // 2), dtype=torch.uint8)
    out_sf = torch.empty((capacity, 128), dtype=torch.float8_e4m3fn)
    out_ids = torch.empty((capacity, top_k), dtype=torch.int32)
    out_weights = torch.empty((capacity, top_k), dtype=torch.float32)
    calls = []
    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "0")
    monkeypatch.setenv("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "0")
    monkeypatch.setattr(
        quant_stage,
        "fused_quant_stage",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(quant_stage, "note_staged_tokens", lambda *args: None)
    assert (
        staging.stage_mega_moe_inputs(
            x,
            weights,
            ids,
            out_x,
            out_sf,
            out_ids,
            out_weights,
            input_norm_const=1.7,
            batch_invariant=True,
        )
        == tokens
    )
    assert len(calls) == 1
    logical_sf = calls[0][0][4]
    assert logical_sf.shape == (capacity, hidden // 16)
    assert logical_sf.stride() == out_sf.stride()
    assert logical_sf.data_ptr() == out_sf.data_ptr()
    assert calls[0][1]["batch_invariant"] is True
    with pytest.raises(ValueError, match="aligned contiguous"):
        staging.stage_mega_moe_inputs(
            x[:, ::2],
            weights,
            ids,
            out_x,
            out_sf,
            out_ids,
            out_weights,
            batch_invariant=True,
        )
    assert len(calls) == 1
