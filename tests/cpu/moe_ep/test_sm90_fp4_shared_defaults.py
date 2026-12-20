# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Host contracts for the per-bucket defaults shared by NVFP4, MXFP4 and INT4."""

from __future__ import annotations

import importlib

import pytest


pytestmark = pytest.mark.cpu_only
_SHIM = "flashinfer.moe_ep.shims.sm90.cutedsl_megamoe"
_EP8 = dict(hidden=7168, intermediate=3072, num_experts=384, world_size=8, num_topk=6)
_EP4 = dict(hidden=2560, intermediate=640, num_experts=512, world_size=4, num_topk=10)
# (shape, max_tokens) -> expected (tile, folded), None for "no override".
_EXPECTED = [
    (_EP8, 64, None),
    (_EP8, 65, ((256, 32, 128), False)),
    (_EP8, 128, ((256, 32, 128), False)),
    (_EP8, 129, None),
    (_EP4, 1, ((256, 16, 128), False)),
    (_EP4, 128, ((256, 16, 128), False)),
    (_EP4, 256, None),
    (_EP4, 257, ((256, 64, 128), True)),
    (_EP4, 512, ((256, 64, 128), True)),
    (_EP4, 1024, None),
    (dict(_EP4, world_size=8), 128, None),
    (dict(_EP8, num_topk=8), 128, None),
]


def _h_block(shape):
    mxfp4 = importlib.import_module(_SHIM + ".hopper_mxfp4")
    return mxfp4.default_fp4_fc2_act_scale_k(shape["num_experts"], shape["num_topk"])


@pytest.mark.parametrize("shape,tokens,expected", _EXPECTED)
def test_shared_default_buckets(shape, tokens, expected):
    opt = importlib.import_module(_SHIM + ".mxfp4_optimization")
    tactic = opt.hopper_fp4_shared_default_tactic(
        tokens, **shape, fc2_act_scale_k=_h_block(shape)
    )
    if expected is None:
        assert tactic is None
        return
    tile, folded = expected
    assert tuple(tactic["mma_tiler_mnk"]) == tile
    assert tactic["fold_producer_warps"] is folded
    assert not tactic["pingpong"]


def test_shared_defaults_are_in_every_candidate_domain():
    # The overrides only reorder the untuned choice; the tuning domains (and
    # so the cache identities) must already contain them.
    opt = importlib.import_module(_SHIM + ".mxfp4_optimization")
    nv = importlib.import_module(_SHIM + ".nvfp4_tuner")
    int4 = importlib.import_module(_SHIM + ".int4_tuner")
    for shape, tokens, expected in _EXPECTED:
        if expected is None:
            continue
        h = _h_block(shape)
        tactic = opt.hopper_fp4_shared_default_tactic(
            tokens, **shape, fc2_act_scale_k=h
        )
        domain = {k: v for k, v in shape.items() if k != "num_topk"}
        assert tactic in opt.hopper_mxfp4_candidates(tokens, **domain)
        assert nv.normalize_hopper_nvfp4_tactic(tactic) in nv.hopper_nvfp4_candidates(
            tokens, **domain
        )
        assert tactic in int4.hopper_int4_candidates(
            tokens, **domain, fc2_act_scale_k=h
        )


@pytest.mark.parametrize("fmt", ["mx", "nv", "int4"])
def test_resolvers_take_shared_default_without_cache(fmt, monkeypatch):
    opt = importlib.import_module(_SHIM + ".mxfp4_optimization")
    tuner = importlib.import_module(_SHIM + ".mxfp4_tuner")
    knob_cache = importlib.import_module(_SHIM + ".knob_cache")
    monkeypatch.setattr(tuner, "require_hopper_mxfp4_fused_tuning_device", lambda: None)
    monkeypatch.setattr(knob_cache, "lookup_knobs", lambda **_: None)
    module, resolver = {
        "mx": ("hopper_mxfp4", "resolve_hopper_mxfp4_knobs"),
        "nv": ("hopper_nvfp4", "resolve_hopper_nvfp4_knobs"),
        "int4": ("hopper_int4", "resolve_hopper_int4_knobs"),
    }[fmt]
    resolve = getattr(importlib.import_module(f"{_SHIM}.{module}"), resolver)
    for shape, tokens, expected in _EXPECTED:
        kwargs = dict(
            world_size=shape["world_size"],
            hidden=shape["hidden"],
            intermediate=shape["intermediate"],
            num_total_experts=shape["num_experts"],
            num_topk=shape["num_topk"],
            num_max_tokens=tokens,
            gate_up_clamp=10.0,
        )
        tactic = resolve(None, **kwargs)
        shared = opt.hopper_fp4_shared_default_tactic(
            tokens, **shape, fc2_act_scale_k=_h_block(shape)
        )
        if expected is None:
            assert shared is None
            continue
        core = {k: tactic[k] for k in shared}
        assert core == shared, (fmt, shape, tokens)
