# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host checks for the MXFP8 MegaMoE shims, caches and input staging."""

from copy import deepcopy
from dataclasses import replace
import importlib
import json

import pytest
import torch

from flashinfer.moe_ep.backends.mega.kernel.sm100.common.mxfp8_batch_invariant import (
    MXFP8_BATCH_INVARIANT_VERSION,
    mxfp8_batch_invariant_default_knobs,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("host_only_cuda")]
KINDS = ("mxfp8_e4m3", "mxfp8_e5m2")


def _native_config(provider, kind, arch="sm_100"):
    if arch == "sm_107":
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            Sm107BlockScaledMoeConfig as Config,
        )
    else:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
            Sm100BlockScaledMoeConfig,
            Sm100GenphaseMoeConfig,
        )

        Config = (
            Sm100BlockScaledMoeConfig
            if provider == "standard"
            else Sm100GenphaseMoeConfig
        )
    return Config(
        num_total_experts=4,
        max_tokens_per_rank=17,
        num_topk=3,
        hidden=384,
        intermediate=384,
        rank=0,
        world_size=1,
        quant_kind=kind,
        kernel_variant="inference" if provider == "standard" else "genphase",
        batch_invariant=True,
        has_fc1_alpha=False,
        has_fc2_alpha=False,
        has_fc1_norm_const=False,
        **mxfp8_batch_invariant_default_knobs(provider, quant_kind=kind),
    )


@pytest.mark.parametrize("arch", ["sm_100", "sm_107"])
@pytest.mark.parametrize("provider", ["standard", "genphase"])
def test_native_metadata_cannot_add_scalar_multiplications(provider, arch):
    cfg = _native_config(provider, "mxfp8_e4m3", arch)
    with pytest.raises(ValueError):
        replace(cfg, has_fc1_alpha=True)
    with pytest.raises(ValueError):
        replace(cfg, input_norm_const=2.0)


@pytest.mark.parametrize("kind", KINDS)
def test_historical_legacy_cache_does_not_match_sources_kernel(
    kind, tmp_path, monkeypatch
):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import knob_cache

    path = tmp_path / "cache.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    monkeypatch.setattr(knob_cache, "_current_device_name", lambda: "test")
    key = dict(
        dtype=kind,
        world_size=1,
        hidden=384,
        intermediate=384,
        num_experts=4,
        topk=3,
        max_tokens=17,
        batch_invariant=True,
        apply_routing_weights_before_fc2=True,
    )
    knobs = mxfp8_batch_invariant_default_knobs("legacy", quant_kind=kind)
    knob_cache.record_knobs(knobs, **key)
    assert knob_cache.lookup_knobs(**key) == knobs
    original = json.loads(path.read_text())
    entry = original["entries"][0]
    assert entry["batch_invariant_version"] == MXFP8_BATCH_INVARIANT_VERSION
    for field, value in (
        ("batch_invariant_fingerprint", None),
        ("batch_invariant_version", 0),
        ("knobs", {**entry["knobs"], "flag_batch": 8}),
    ):
        broken = deepcopy(original)
        broken["entries"][0][field] = value
        path.write_text(json.dumps(broken))
        assert knob_cache.lookup_knobs(**key) is None
    path.write_text(json.dumps(original))
    assert knob_cache.lookup_knobs(**{**key, "batch_invariant": False}) is None
    assert (
        knob_cache.lookup_knobs(**{**key, "dtype": KINDS[1 - KINDS.index(kind)]})
        is None
    )
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        knob_cache as sources_cache,
    )

    assert sources_cache._entries(_native_config("standard", kind), device="test") == []


@pytest.mark.parametrize("provider", ("standard", "genphase"))
@pytest.mark.parametrize("kind", KINDS)
def test_blackwell_cache_isolates_kind_receipt_and_policy(
    provider, kind, tmp_path, monkeypatch
):
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        knob_cache,
        tuning,
    )

    cfg = _native_config(provider, kind)
    knobs = {k: getattr(cfg, k) for k in tuning.knob_keys(cfg)}
    record = knob_cache.make_record(knobs, cfg, live_tokens=17, p50_us=1, device="test")
    path = tmp_path / "cache.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=[record])))
    assert len(knob_cache._entries(cfg, device="test")) == 1
    assert knob_cache._entries(replace(cfg, batch_invariant=False), device="test") == []
    for field, value in (
        ("batch_invariant_fingerprint", "wrong"),
        ("batch_invariant_version", 0),
    ):
        broken = deepcopy(record)
        broken["problem"][field] = value
        path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=[broken])))
        assert knob_cache._entries(cfg, device="test") == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("variant", ("inference", "genphase"))
def test_rubin_cache_roundtrip_and_fail_closed(kind, variant):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    knobs = mxfp8_batch_invariant_default_knobs(
        "genphase" if variant == "genphase" else "standard", quant_kind=kind
    )
    key = dict(
        dtype=kind,
        kernel_variant=variant,
        world_size=1,
        hidden=384,
        intermediate=384,
        num_experts=4,
        topk=3,
        max_tokens=17,
        batch_invariant=True,
    )
    record = knob_cache.make_record(knobs, **key)
    assert knob_cache.lookup_knobs(entries=[record], **key) == knobs
    for field, value in (
        ("batch_invariant_fingerprint", None),
        ("batch_invariant_version", 0),
        ("knobs", {**record["knobs"], "token_in_flag_batch": 4}),
        (
            "knobs",
            {
                **record["knobs"],
                "schedule_policy": ["phase_interleave", None],
                "work_id_mode": "grid_stride",
            },
        ),
    ):
        assert (
            knob_cache.lookup_knobs(entries=[{**record, field: value}], **key) is None
        )
    assert (
        knob_cache.lookup_knobs(entries=[record], **{**key, "batch_invariant": False})
        is None
    )


@pytest.mark.parametrize("arch", ("sm100", "sm107"))
@pytest.mark.parametrize("kind", KINDS)
def test_input_stage_pins_floor_scales_and_format_without_fallback(
    arch, kind, monkeypatch
):
    staging = importlib.import_module(
        f"flashinfer.moe_ep.backends.mega.kernel.{arch}.mxfp8_mxfp8_bf16_cutedsl.staging"
    )
    from flashinfer.moe_ep.backends.mega.kernel import quant_stage

    class CudaMetadataTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    live, capacity, hidden = 17, 20, 384
    x = torch.zeros((live, hidden), dtype=torch.bfloat16).as_subclass(
        CudaMetadataTensor
    )
    ids = torch.zeros((live, 3), dtype=torch.int64).as_subclass(CudaMetadataTensor)
    scores = torch.zeros((live, 3), dtype=torch.float32).as_subclass(CudaMetadataTensor)
    out = torch.empty((capacity, hidden), dtype=torch.uint8)
    sf = torch.empty((capacity, 128), dtype=torch.uint8)
    out_ids = torch.empty((capacity, 3), dtype=torch.int32)
    out_scores = torch.empty((capacity, 3), dtype=torch.float32)
    calls = []
    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "0")
    monkeypatch.setattr(
        quant_stage,
        "fused_quant_stage",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(quant_stage, "note_staged_tokens", lambda *args: None)
    staging.stage_mega_moe_inputs(
        x, scores, ids, out, sf, out_ids, out_scores, kind=kind, batch_invariant=True
    )
    assert len(calls) == 1
    assert calls[0][0][4].shape == (capacity, hidden // 32)
    assert calls[0][0][4].stride() == sf.stride()
    assert calls[0][1]["batch_invariant"] is True
    assert calls[0][1]["mxfp8_normal_scales"] is True
    assert calls[0][1]["batch_invariant_quant_kind"] == kind
    with pytest.raises(ValueError, match="contiguous|alignment|aligned"):
        staging.stage_mega_moe_inputs(
            x[:, ::2],
            scores,
            ids,
            out,
            sf,
            out_ids,
            out_scores,
            kind=kind,
            batch_invariant=True,
        )
    assert len(calls) == 1
