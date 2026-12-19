# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the experimental SM120 TP MoE API."""

from copy import deepcopy
from dataclasses import is_dataclass
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from flashinfer.experimental.sm12x_moe_tp import Sm12xMoETpConfig, Sm12xMoETpLayer
from flashinfer.experimental.sm12x_moe_tp.config import (
    _canonical_weights,
    _validate_plan,
)
from flashinfer.fused_moe import MoEWeightPack, ReLU2, SiTU, SwiGLU


def _config(**kwargs):
    return Sm12xMoETpConfig(
        **(
            dict(
                num_experts=4,
                hidden_size=256,
                local_intermediate_size=128,
                top_k=2,
                max_total_tokens=16,
            )
            | kwargs
        )
    )


def _plan():
    return {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": [8, 64], "gather": True},
        "fc2": {"bm": 16, "release_columns": 1024},
    }


def _weights(config):
    experts, hidden, inter = (
        config.num_experts,
        config.hidden_size,
        config.local_intermediate_size,
    )
    rows = inter * (2 if config.activation.is_gated else 1)
    return dict(
        w1=torch.zeros((experts, rows, hidden // 2), dtype=torch.uint8),
        w2=torch.zeros((experts, hidden, inter // 2), dtype=torch.uint8),
        w1_scale=torch.full((experts, rows, hidden // 16), 0x38, dtype=torch.uint8),
        w2_scale=torch.full((experts, hidden, inter // 16), 0x40, dtype=torch.uint8),
        w1_global_scale=torch.arange(1, experts + 1, dtype=torch.float32),
        w2_global_scale=torch.arange(2, experts + 2, dtype=torch.float32),
    )


def test_public_types_and_deepcopy():
    plan = _plan()
    cfg = _config(plan=plan)
    assert isinstance(Sm12xMoETpLayer, type) and is_dataclass(cfg)
    assert cfg.is_experimental and Sm12xMoETpLayer.is_experimental
    plan["fc2"]["bm"] = 8
    assert cfg.plan["fc2"]["bm"] == 16
    validated = _validate_plan(cfg.plan, cfg)
    validated["fc1"]["tile"][0] = 32
    assert cfg.plan["fc1"]["tile"][0] == 8
    assert json.loads(json.dumps(cfg.plan)) == cfg.plan


def test_experimental_warning_once_without_cuda():
    code = "\n".join(
        (
            "import warnings",
            "import torch",
            "from flashinfer.api_logging import ExperimentalWarning",
            "from flashinfer.experimental.sm12x_moe_tp import Sm12xMoETpConfig",
            "assert not torch.cuda.is_initialized()",
            "with warnings.catch_warnings(record=True) as seen:",
            "    warnings.simplefilter('always', ExperimentalWarning)",
            "    for _ in range(2):",
            "        Sm12xMoETpConfig(4, 256, 128, 2, 8)",
            "    assert sum(isinstance(w.message, ExperimentalWarning) for w in seen) == 1",
            "assert not torch.cuda.is_initialized()",
        )
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=90)


@pytest.mark.parametrize(
    "override",
    [
        dict(num_experts=0),
        dict(hidden_size=129),
        dict(local_intermediate_size=0),
        dict(top_k=5),
        dict(max_total_tokens=True),
        dict(enable_pdl=1),
        dict(output_layout="unknown"),
    ],
)
def test_invalid_config(override):
    with pytest.raises((TypeError, ValueError)):
        _config(**override)


@pytest.mark.parametrize(
    "section,key,value",
    [
        (None, "version", True),
        (None, "kind", "other"),
        ("fc1", "tile", [16, 64]),
        ("fc1", "gather", 1),
        ("fc2", "bm", 32),
        ("fc2", "release_columns", 128),
    ],
)
def test_invalid_plan(section, key, value):
    plan = _plan()
    (plan if section is None else plan[section])[key] = value
    with pytest.raises((TypeError, ValueError)):
        _config(plan=plan)


def test_relu2_rejects_gated_fc1_decode_tile():
    with pytest.raises(ValueError, match="ReLU2 FC1"):
        _config(activation=ReLU2(), plan=_plan())


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(
            num_experts=3000000,
            hidden_size=128,
            local_intermediate_size=128,
            top_k=1,
            max_total_tokens=1,
        ),
        dict(
            hidden_size=128,
            local_intermediate_size=128,
            top_k=1,
            max_total_tokens=2**25,
        ),
        dict(
            hidden_size=128,
            local_intermediate_size=2**26,
            top_k=1,
            max_total_tokens=128,
        ),
    ],
)
def test_capacity_rejects_32bit_tensor_overflow(kwargs):
    with pytest.raises(ValueError, match="32-bit"):
        _config(**kwargs)


@pytest.mark.parametrize("tokens", [2**24, 20000000])
def test_capacity_allows_a_large_single_band_domain(tokens):
    assert (
        _config(
            hidden_size=128,
            local_intermediate_size=128,
            top_k=1,
            max_total_tokens=tokens,
        ).max_total_tokens
        == tokens
    )


@pytest.mark.parametrize("kwargs", [dict(input_layout="sharded")])
def test_deferred_modes_rejected_before_cuda(kwargs):
    with pytest.raises(NotImplementedError):
        Sm12xMoETpLayer(None, _config(**kwargs), {})


@pytest.mark.parametrize("activation", [SwiGLU(limit=10.0), SiTU(), ReLU2()])
def test_weight_views_preserve_storage(activation):
    cfg = _config(activation=activation)
    weights = _weights(cfg)
    actual = _canonical_weights(weights, cfg, torch.device("cpu"))
    for key in weights:
        assert actual[key].data_ptr() == weights[key].data_ptr()
    assert actual["w1_scale"].dtype == torch.float8_e4m3fn
    assert torch.equal(actual["w1_scale"].view(torch.uint8), weights["w1_scale"])
    wrong = deepcopy(weights)
    wrong["w1_global_scale"] = torch.ones((4, 2))
    with pytest.raises(ValueError):
        _canonical_weights(wrong, cfg, torch.device("cpu"))


@pytest.mark.parametrize(
    "activation",
    [
        SwiGLU(alpha=SwiGLU().alpha + 1),
        SwiGLU(beta=SwiGLU().beta + 1),
        SiTU(linear_scale=None),
        SiTU(clamp_limit=1.0),
    ],
)
def test_activation_parameters_rejected_on_cpu(activation):
    with pytest.raises(NotImplementedError, match="SM12x NVFP4"):
        _config(activation=activation)


@pytest.mark.parametrize("view_name", ["sm12x_nvfp4", "cutile_nvfp4"])
def test_weight_pack_registered_view(view_name):
    cfg = _config()
    weights = _weights(cfg)
    pack = MoEWeightPack()
    pack.prepare_for(view_name, weights)
    assert pack.get_view(view_name) is weights
    actual = _canonical_weights(pack, cfg, torch.device("cpu"))
    for name in weights:
        assert actual[name].data_ptr() == weights[name].data_ptr()
    assert torch.equal(actual["w1_scale"].view(torch.uint8), weights["w1_scale"])


def test_weight_pack_prefers_native_view():
    cfg = _config()
    native, alternate = _weights(cfg), _weights(cfg)
    pack = MoEWeightPack()
    pack.prepare_for("cutile_nvfp4", alternate)
    pack.prepare_for("sm12x_nvfp4", native)
    actual = _canonical_weights(pack, cfg, torch.device("cpu"))
    assert actual["w1"].data_ptr() == native["w1"].data_ptr()


@pytest.mark.parametrize("other_view", [False, True])
def test_weight_pack_missing_view(other_view):
    pack = MoEWeightPack()
    if other_view:
        pack.prepare_for("other", _weights(_config()))
    with pytest.raises(ValueError, match="needs a prepared"):
        _canonical_weights(pack, _config(), torch.device("cpu"))


@pytest.mark.parametrize("weights", [None, []])
def test_invalid_weight_container(weights):
    with pytest.raises(TypeError, match="prepared tensor dict or MoEWeightPack"):
        _canonical_weights(weights, _config(), torch.device("cpu"))


@pytest.mark.parametrize("view", [None, []])
def test_invalid_registered_weight_view(view):
    pack = MoEWeightPack()
    pack.prepare_for("sm12x_nvfp4", view)
    with pytest.raises(TypeError, match="native view must be a dict"):
        _canonical_weights(pack, _config(), torch.device("cpu"))


@pytest.mark.parametrize("failure_stage", ["winner_warmup", "publish"])
def test_tuner_rolls_back_commit_failures(monkeypatch, failure_stage):
    from flashinfer.experimental.sm12x_moe_tp import tuner

    tokens = 3
    previous = _plan()
    layer = SimpleNamespace(
        _fixed_plan=None,
        _plans={tokens: deepcopy(previous)},
        config=_config(),
        _default_plan=lambda _: deepcopy(previous),
        _plan_key=lambda _: "key",
        _joint=lambda *args, **kwargs: None,
    )
    warmed, published = [], []

    def warmup(count, plan, with_shared):
        assert count == tokens and not with_shared
        warmed.append(deepcopy(plan))
        layer._plans[count] = deepcopy(plan)
        if failure_stage == "winner_warmup" and len(warmed) == 7:
            raise RuntimeError("injected winner warmup failure")

    def publish(key, record):
        published.append((key, record))
        raise RuntimeError("injected publish failure")

    layer._warmup_plan = warmup
    context = SimpleNamespace(
        lookup=lambda _: None,
        force_tune=True,
        tuning_enabled=True,
        skipped=False,
        tuning_buckets=None,
        round_up=False,
        cuda_graph_profile_replays=20,
        measurement_policy=None,
        publish=publish,
    )
    protocol = tuner._TpTuningProtocol(
        layer, (torch.empty(tokens, 256),), None, None, 0, 1
    )
    monkeypatch.setattr(protocol, "_agree", lambda value: [value, value])
    monkeypatch.setattr(protocol, "_capture", lambda: (None, None, None))
    monkeypatch.setattr(protocol, "_measure", lambda *args: 1.0)
    with pytest.raises(RuntimeError, match="injected"):
        protocol.run(context)
    assert len(warmed) == 7
    assert len(published) == (failure_stage == "publish")
    assert layer._plans[tokens] == previous
