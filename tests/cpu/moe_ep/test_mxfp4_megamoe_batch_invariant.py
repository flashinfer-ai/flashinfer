# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Host checks for the MXFP4 MegaMoE shims, caches and input staging."""

from copy import deepcopy
from dataclasses import replace
import importlib
import json

import pytest
import torch

from flashinfer.moe_ep.backends.mega.kernel.sm100.common.mxfp4_batch_invariant import (
    MXFP4_BATCH_INVARIANT_VERSION,
    mxfp4_batch_invariant_default_knobs,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("host_only_cuda")]


@pytest.mark.parametrize("provider", ["standard", "genphase"])
def test_blackwell_cache_separates_policy_and_receipt(provider, tmp_path, monkeypatch):
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        Sm100BlockScaledMoeConfig,
        Sm100GenphaseMoeConfig,
        knob_cache,
        tuning,
    )

    config = (
        Sm100BlockScaledMoeConfig if provider == "standard" else Sm100GenphaseMoeConfig
    )
    cfg = config(
        num_total_experts=4,
        max_tokens_per_rank=17,
        num_topk=3,
        hidden=384,
        intermediate=256,
        rank=0,
        world_size=1,
        quant_kind="mxfp4_mxfp8",
        batch_invariant=True,
        has_fc1_alpha=False,
        has_fc2_alpha=False,
        has_fc1_norm_const=False,
        **mxfp4_batch_invariant_default_knobs(provider),
    )
    knobs = {k: getattr(cfg, k) for k in tuning.knob_keys(cfg)}
    record = knob_cache.make_record(knobs, cfg, live_tokens=17, p50_us=1, device="test")
    assert record["problem"]["batch_invariant_version"] == MXFP4_BATCH_INVARIANT_VERSION
    path = tmp_path / "cache.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=[record])))
    assert len(knob_cache._entries(cfg, device="test")) == 1
    assert knob_cache._entries(replace(cfg, batch_invariant=False), device="test") == []
    for key, value in (
        ("batch_invariant_fingerprint", "wrong"),
        ("batch_invariant_version", 0),
    ):
        broken = deepcopy(record)
        broken["problem"][key] = value
        path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=[broken])))
        assert knob_cache._entries(cfg, device="test") == []
    broken = deepcopy(record)
    broken["knobs"]["mma_tiler_mnk"] = [256, 64, 128]
    assert knob_cache._decode(broken, cfg) is None


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp4_mxfp8"])
@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_rubin_cache_roundtrip_and_fail_closed(kind, variant):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import knob_cache

    implementation = "standard" if variant == "inference" else variant
    knobs = mxfp4_batch_invariant_default_knobs(
        implementation, quant_kind=kind, arch="sm_107"
    )
    key = dict(
        dtype=kind,
        kernel_variant=variant,
        world_size=1,
        hidden=384,
        intermediate=256,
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
        ("knobs", {**record["knobs"], "reduce_topk_in_kernel": True}),
        ("knobs", {**record["knobs"], "token_in_flag_batch": 4}),
    ):
        assert (
            knob_cache.lookup_knobs(entries=[{**record, field: value}], **key) is None
        )
    assert (
        knob_cache.lookup_knobs(entries=[record], **{**key, "batch_invariant": False})
        is None
    )


@pytest.mark.parametrize(
    "arch,kind",
    [("sm100", "mxfp4_mxfp8"), ("sm107", "mxfp4"), ("sm107", "mxfp4_mxfp8")],
)
def test_fixed_fused_staging_with_padded_sf_and_no_stride_fallback(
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
    out = torch.empty(
        (capacity, hidden // 2 if kind == "mxfp4" else hidden), dtype=torch.uint8
    )
    sf = torch.empty((capacity, 128), dtype=torch.uint8)
    out_ids = torch.empty((capacity, 3), dtype=torch.int32)
    out_scores = torch.empty((capacity, 3), dtype=torch.float32)
    calls = []
    monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "0")
    monkeypatch.setenv("FLASHINFER_SM107_MEGA_CHECK_ROUTES", "0")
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
