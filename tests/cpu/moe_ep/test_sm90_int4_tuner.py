# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Host contracts for the INT4 candidate domain, cache and tuning lifecycle."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest


pytestmark = pytest.mark.cpu_only
_SHIM = "flashinfer.moe_ep.shims.sm90.cutedsl_megamoe"
_SHAPE = dict(hidden=3072, intermediate=1024, num_experts=256, world_size=2)


@pytest.mark.parametrize(
    "check", ["candidates", "cache", "clamp", "empty_launch", "auto_lifecycle"]
)
def test_int4_tuning_contract(check, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, pytest; "
            "from tests.cpu.moe_ep import test_sm90_int4_tuner as t; "
            "getattr(t, '_check_' + sys.argv[1])(pytest.MonkeyPatch(), sys.argv[2])",
            check,
            str(tmp_path / "knobs.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_candidates(monkeypatch, cache_path):
    tuner = importlib.import_module(_SHIM + ".int4_tuner")
    frontend = importlib.import_module(_SHIM + ".hopper_int4")
    for hidden, intermediate in ((3072, 1024), (384, 384)):
        shape = dict(_SHAPE, hidden=hidden, intermediate=intermediate)
        candidates = tuner.hopper_int4_candidates(2048, **shape)
        assert candidates
        keys = [json.dumps(c, sort_keys=True) for c in candidates]
        assert len(keys) == len(set(keys))
        tile_ks = {c["mma_tiler_mnk"][2] for c in candidates}
        assert tile_ks == ({128, 256} if hidden == 3072 else {128})
        for candidate in candidates:
            # The actual launch config is an independent consumer of the tuner.
            config = frontend.MegaMoEHopperInt4Config(
                rank=0,
                world_size=shape["world_size"],
                num_tokens_per_rank=2048,
                num_topk=8,
                num_total_experts=shape["num_experts"],
                hidden=hidden,
                intermediate=intermediate,
                **candidate,
            )
            assert config.fc1_ready_mode == "tile" and not config.fc2_tail_n8
        for unsupported in (
            {"fc1_ready_mode": "k256"},
            {"fc2_tail_n8": True},
        ):
            with pytest.raises(ValueError):
                tuner.normalize_hopper_int4_tactic({**candidates[0], **unsupported})


def _check_cache(monkeypatch, cache_path):
    tuner = importlib.import_module(_SHIM + ".int4_tuner")
    cache = importlib.import_module(_SHIM + ".knob_cache")
    int4 = importlib.import_module(_SHIM + ".hopper_int4")
    mxfp4 = importlib.import_module(_SHIM + ".hopper_mxfp4")
    nvfp4 = importlib.import_module(_SHIM + ".hopper_nvfp4")
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", cache_path)
    provenance = tuner.hopper_int4_cache_provenance_sha256(max_tokens=2048, **_SHAPE)
    key = dict(
        _SHAPE,
        dtype=int4._INT4_TUNING_DTYPE_ID,
        fp8_scale_mode="mxfp4_hybrid",
        topk=8,
        max_tokens=2048,
        live_tokens=2048,
        device="test-h200",
        compute_capability=(9, 0),
        sm_count=132,
        gate_up_clamp=10.0,
        routing_profile="block_permutation_v1",
        tuning_provenance_sha256=provenance,
    )
    winner = tuner.hopper_int4_candidates(2048, **_SHAPE)[-1]
    for dtype in (
        mxfp4._MXFP4_TUNING_DTYPE_ID,
        nvfp4._NVFP4_TUNING_DTYPE_ID,
        "sm90_w_int4_signed_k128_bf16_xor_reglut_linear_m64_a_fp8_hybrid_fused_v1",
    ):
        assert cache.record_knobs(winner, **{**key, "dtype": dtype}) is not None
    assert cache.lookup_knobs(**key) is None
    assert cache.record_knobs(winner, **key) is not None
    assert cache.lookup_knobs(**key) == winner
    for changed in (
        {"tuning_provenance_sha256": "0" * 64},
        {"tuning_provenance_sha256": None},
        {"sm_count": 114},
        {"topk": 4},
    ):
        assert cache.lookup_knobs(**{**key, **changed}) is None

    frontend = int4.MegaMoEHopperInt4Frontend(
        int4.MegaMoEHopperInt4Config(
            rank=0,
            world_size=2,
            num_tokens_per_rank=2048,
            num_topk=8,
            num_total_experts=256,
            hidden=3072,
            intermediate=1024,
            **winner,
        )
    )
    frontend.apply_knobs(winner)
    compile_key = frontend._mega_compile_key()
    frontend.apply_knobs({**winner, "fc2_row_store": False})
    assert frontend._mega_compile_key() != compile_key
    frontend.apply_knobs(winner)
    assert frontend._mega_compile_key() == compile_key


def _check_clamp(monkeypatch, cache_path):
    frontend = importlib.import_module(_SHIM + ".hopper_int4")
    allocate = mock.Mock()
    monkeypatch.setattr(frontend, "_allocate_fp4_symm_buffer", allocate)
    problem = dict(
        num_total_experts=4,
        num_max_tokens=16,
        num_topk=2,
        hidden=128,
        intermediate=128,
        rank=0,
        world_size=1,
        mma_tiler_mnk=(256, 64, 128),
    )
    for resolve in (
        frontend._resolve_hopper_int4_mega_moe_config,
        frontend.get_symm_buffer_for_hopper_int4_mega_moe,
    ):
        for kwargs, expected in (
            ({}, 10.0),
            ({"gate_up_clamp": None}, None),
            ({"gate_up_clamp": 6.0}, 6.0),
            ({"activation_clamp": 6.0}, 6.0),
            ({"gate_up_clamp": None, "activation_clamp": 6.0}, 6.0),
            ({"gate_up_clamp": 6.0, "activation_clamp": 6.0}, 6.0),
        ):
            allocate.reset_mock()
            result = resolve(**problem, **kwargs)
            config = allocate.call_args.args[0] if allocate.called else result
            assert config.gate_up_clamp == expected
        with pytest.raises(ValueError, match="disagree"):
            resolve(**problem, gate_up_clamp=10.0, activation_clamp=6.0)


def _check_empty_launch(monkeypatch, cache_path):
    import torch

    module = importlib.import_module(_SHIM + ".hopper_int4")
    config = module.MegaMoEHopperInt4Config(
        rank=0,
        world_size=2,
        num_tokens_per_rank=16,
        num_topk=2,
        num_total_experts=4,
        hidden=128,
        intermediate=128,
        in_kernel_fc2_reduce=True,
    )
    frontend = module.MegaMoEHopperInt4Frontend(config)
    output = torch.empty(16, 128, dtype=torch.bfloat16)
    workspace = SimpleNamespace(
        _destroyed=False,
        num_max_tokens=16,
        hidden=128,
        output_activation=output,
        _frontend=frontend,
    )
    inputs = object()
    monkeypatch.setattr(module, "_build_int4_inputs", lambda *args: inputs)
    run = mock.Mock(return_value=output)
    monkeypatch.setattr(frontend, "run", run)
    for y in (None, output[:0]):
        run.reset_mock()
        result = module.hopper_int4_mega_moe(y, None, None, workspace, num_tokens=0)
        run.assert_called_once_with(inputs, num_tokens=None, sync=False)
        if y is None:
            assert result.shape == (0, 128)
        else:
            assert result is None


def _check_auto_lifecycle(monkeypatch, cache_path):
    import torch

    from flashinfer.moe_ep import (
        BootstrapConfig,
        Sm90_Fp8_Int4_Bf16_PullCutedsl_MegaMoeConfig,
    )
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    with pytest.warns(UserWarning, match="COLLECTIVE"):
        backend = create_mega_kernel(
            Sm90_Fp8_Int4_Bf16_PullCutedsl_MegaMoeConfig(
                intermediate_size=128, top_k=2, knobs="auto"
            )
        )
    backend.bind_ep_bootstrap(
        BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    )
    pkg = importlib.import_module(_SHIM)
    winner = {"mma_tiler_mnk": (256, 32, 128), "group_hint": 132}
    tune = mock.Mock(side_effect=[RuntimeError("sweep failed"), winner])
    launch = mock.Mock()
    monkeypatch.setattr(pkg, "autotune_hopper_int4_mega_moe", tune)
    monkeypatch.setattr(pkg, "hopper_int4_mega_moe", launch)
    workspace = mock.Mock()
    output = torch.empty(2, 128, dtype=torch.bfloat16)
    weights = (object(), object())
    with pytest.raises(ValueError, match="output"):
        backend.compute(workspace, weights, output=None)
    tune.assert_not_called()
    with pytest.raises(RuntimeError, match="sweep failed"):
        backend.compute(workspace, weights, output=output)
    assert backend._autotune_pending
    launch.assert_not_called()
    assert backend.compute(workspace, weights, output=output) is output
    assert not backend._autotune_pending
    assert backend.get_tuned_knobs() == winner
    assert backend.compute(workspace, weights, output=output) is output
    assert tune.call_count == 2 and launch.call_count == 2
    assert tune.call_args.kwargs["num_tokens"] == 2


def test_int4_offline_tuner_dispatch(monkeypatch):
    from flashinfer.moe_ep import tune

    run = mock.Mock(return_value=17)
    load = mock.Mock(return_value=SimpleNamespace(run_tuning=run))
    monkeypatch.setattr(tune, "importlib", SimpleNamespace(import_module=load))
    argv = [
        "--dtype",
        "sm90_int4",
        "--hidden",
        "3072",
        "--intermediate",
        "1024",
        "--num-experts",
        "256",
        "--topk",
        "8",
        "--max-tokens",
        "128",
        "512",
    ]
    assert tune.main(argv) == 17
    load.assert_called_once_with(
        ".backends.mega.kernel.sm90.fp8_int4_bf16_pull_cutedsl.tuner",
        "flashinfer.moe_ep",
    )
    args = run.call_args.args[0]
    assert args.fp8_scale_mode == "mxfp4_hybrid"
    assert args.gate_up_clamp == 10.0
    assert args.max_tokens == [128, 512]
    assert tune.main([*argv, "--live-tokens", "64"]) == 2
    run.assert_called_once()


def test_int4_fc2_activation_scale_block():
    tuner = importlib.import_module(_SHIM + ".int4_tuner")
    frontend = importlib.import_module(_SHIM + ".hopper_int4")
    mxfp4 = importlib.import_module(_SHIM + ".hopper_mxfp4")
    # 1x128 only keeps M=256 cooperative schedules, under their own cache identity.
    h64 = tuner.hopper_int4_candidates(2048, **_SHAPE)
    h128 = tuner.hopper_int4_candidates(2048, **_SHAPE, fc2_act_scale_k=128)
    assert h128 and set(map(json.dumps, h128)) <= set(map(json.dumps, h64))
    assert all(c["mma_tiler_mnk"][0] == 256 and not c["pingpong"] for c in h128)
    assert tuner.hopper_int4_cache_provenance_sha256(
        max_tokens=2048, **_SHAPE
    ) == tuner.int4_candidate_sha256(h64)
    assert tuner.hopper_int4_cache_provenance_sha256(
        max_tokens=2048, **_SHAPE, fc2_act_scale_k=128
    ) != tuner.int4_candidate_sha256(h128)
    # Same per-shape default as MXFP4 / NVFP4; an M128 tile cannot form 1x128.
    assert mxfp4.default_fp4_fc2_act_scale_k(384, 6) == 128
    common = dict(
        rank=0,
        world_size=2,
        num_tokens_per_rank=64,
        num_topk=4,
        num_total_experts=8,
        hidden=384,
        intermediate=384,
    )
    frontend.MegaMoEHopperInt4Config(**common, fc2_act_scale_k=128)
    with pytest.raises(ValueError, match="fc2_act_scale_k=128"):
        frontend.MegaMoEHopperInt4Config(
            **common, fc2_act_scale_k=128, mma_tiler_mnk=(128, 32, 128)
        )
