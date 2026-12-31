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


def test_detect_tp4_switch_pairs_pure():
    from flashinfer.comm.pcie_ipc_collectives._topology import PcieIpcTopologyEvidence
    from flashinfer.experimental.sm12x_moe_tp.kernels.fc2_tp_fusion import (
        _detect_tp4_switch_pairs,
    )

    uuids = [f"GPU-{i}" for i in range(4)]

    def _ev(rank, ancestors, *, host="h0", hb=2, err=None, pair_err=None):
        return PcieIpcTopologyEvidence(
            rank=rank,
            hostname=host,
            device_index=rank,
            device_uuid=uuids[rank],
            hostbridge_level=hb,
            peer_ancestors=ancestors,
            pair_errors=pair_err or {},
            probe_error=err,
        )

    std = [
        _ev(0, {"GPU-1": 1, "GPU-2": 3, "GPU-3": 3}),
        _ev(1, {"GPU-0": 1, "GPU-2": 3, "GPU-3": 3}),
        _ev(2, {"GPU-0": 3, "GPU-1": 3, "GPU-3": 1}),
        _ev(3, {"GPU-0": 3, "GPU-1": 3, "GPU-2": 1}),
    ]
    assert _detect_tp4_switch_pairs(std) == (0, 1, 2, 3)

    perm = [
        _ev(0, {"GPU-1": 3, "GPU-2": 1, "GPU-3": 3}),
        _ev(1, {"GPU-0": 3, "GPU-2": 3, "GPU-3": 1}),
        _ev(2, {"GPU-0": 1, "GPU-1": 3, "GPU-3": 3}),
        _ev(3, {"GPU-0": 3, "GPU-1": 1, "GPU-2": 3}),
    ]
    assert _detect_tp4_switch_pairs(perm) == (0, 2, 1, 3)

    one_three = [
        _ev(0, {"GPU-1": 3, "GPU-2": 3, "GPU-3": 3}),
        _ev(1, {"GPU-0": 3, "GPU-2": 1, "GPU-3": 1}),
        _ev(2, {"GPU-0": 3, "GPU-1": 1, "GPU-3": 1}),
        _ev(3, {"GPU-0": 3, "GPU-1": 1, "GPU-2": 1}),
    ]
    assert _detect_tp4_switch_pairs(one_three) is None
    assert _detect_tp4_switch_pairs(std[:3]) is None
    cross_host = [std[0], std[1], std[2], _ev(3, std[3].peer_ancestors, host="h1")]
    assert _detect_tp4_switch_pairs(cross_host) is None
    empty_host = [std[0], std[1], std[2], _ev(3, std[3].peer_ancestors, host="")]
    assert _detect_tp4_switch_pairs(empty_host) is None
    with_err = [std[0], std[1], std[2], _ev(3, std[3].peer_ancestors, err="nvml fail")]
    assert _detect_tp4_switch_pairs(with_err) is None


def test_detect_tp8_islands_and_tactic_pure():
    from flashinfer.comm.pcie_ipc_collectives._topology import PcieIpcTopologyEvidence
    from flashinfer.experimental.sm12x_moe_tp.config import Sm12xMoETpConfig
    from flashinfer.experimental.sm12x_moe_tp.kernels.comm import (
        CuteDslSm120PcieAllReduceTp8Flat,
        CuteDslSm120PcieAllReduceTp8Hier,
        CuteDslSm120PcieReduceScatterTp8Flat,
        CuteDslSm120PcieReduceScatterTp8Hier,
        TpCollective,
        make_pcie_tp_comm,
        pcie_tp_comm_regime_key,
    )
    from flashinfer.experimental.sm12x_moe_tp.kernels.fc2_tp_fusion import (
        _detect_tp8_islands,
        _select_fc2_tactic,
    )

    uuids = [f"GPU-{i}" for i in range(8)]

    def _ev(rank, islands, *, host="h0", err=None):
        anc = {}
        my_isl = 0 if rank in islands[0] else 1
        for p in range(8):
            if p == rank:
                continue
            p_isl = 0 if p in islands[0] else 1
            if p_isl != my_isl:
                anc[uuids[p]] = 4  # SYS
            elif (rank ^ 1) == p:
                anc[uuids[p]] = 1  # PXB
            else:
                anc[uuids[p]] = 3  # NODE
        return PcieIpcTopologyEvidence(
            rank=rank,
            hostname=host,
            device_index=rank,
            device_uuid=uuids[rank],
            hostbridge_level=2,
            peer_ancestors=anc,
            pair_errors={},
            probe_error=err,
        )

    std = [_ev(r, ((0, 1, 2, 3), (4, 5, 6, 7))) for r in range(8)]
    assert _detect_tp8_islands(std) == (0, 1, 2, 3, 4, 5, 6, 7)

    perm = [_ev(r, ((0, 2, 4, 6), (1, 3, 5, 7))) for r in range(8)]
    assert _detect_tp8_islands(perm) == (0, 2, 4, 6, 1, 3, 5, 7)

    assert _detect_tp8_islands(std[:7]) is None
    assert (
        _detect_tp8_islands(
            std[:-1] + [_ev(7, ((0, 1, 2, 3), (4, 5, 6, 7)), host="h1")]
        )
        is None
    )
    assert (
        _detect_tp8_islands(
            std[:-1] + [_ev(7, ((0, 1, 2, 3), (4, 5, 6, 7)), err="nvml fail")]
        )
        is None
    )
    single_sw = [
        PcieIpcTopologyEvidence(
            rank=r,
            hostname="h0",
            device_index=r,
            device_uuid=uuids[r],
            hostbridge_level=2,
            peer_ancestors={
                uuids[p]: (0 if (r // 4) == (p // 4) else 1) for p in range(8) if p != r
            },
            pair_errors={},
            probe_error=None,
        )
        for r in range(8)
    ]
    assert _detect_tp8_islands(single_sw) is None

    assert isinstance(
        make_pcie_tp_comm(
            110, 2048, 8, collective=TpCollective.REDUCE_SCATTER, hierarchical=True
        ),
        CuteDslSm120PcieReduceScatterTp8Hier,
    )
    rs_small = make_pcie_tp_comm(
        110,
        2048,
        8,
        collective=TpCollective.REDUCE_SCATTER,
        hierarchical=True,
        band_bytes=64 * 1024,
    )
    rs_mid = make_pcie_tp_comm(
        110,
        2048,
        8,
        collective=TpCollective.REDUCE_SCATTER,
        hierarchical=True,
        band_bytes=64 * 1024 + 1,
    )
    assert rs_small.barrier_sc is False
    assert rs_mid.barrier_sc is True
    assert rs_small.cache_key != rs_mid.cache_key
    assert pcie_tp_comm_regime_key(
        8,
        collective=TpCollective.REDUCE_SCATTER,
        hierarchical=True,
        band_bytes=64 * 1024,
    ) == (True, "nofence")
    assert pcie_tp_comm_regime_key(
        8,
        collective=TpCollective.REDUCE_SCATTER,
        hierarchical=True,
        band_bytes=1024 * 1024,
    ) == (True, "sc")
    assert isinstance(
        make_pcie_tp_comm(
            110, 2048, 8, collective=TpCollective.REDUCE_SCATTER, hierarchical=False
        ),
        CuteDslSm120PcieReduceScatterTp8Flat,
    )
    assert isinstance(
        make_pcie_tp_comm(
            110, 2048, 8, collective=TpCollective.ALL_REDUCE, hierarchical=True
        ),
        CuteDslSm120PcieAllReduceTp8Hier,
    )
    ar_small = make_pcie_tp_comm(
        110,
        2048,
        8,
        collective=TpCollective.ALL_REDUCE,
        hierarchical=True,
        band_bytes=32 * 1024,
    )
    ar_mid = make_pcie_tp_comm(
        110,
        2048,
        8,
        collective=TpCollective.ALL_REDUCE,
        hierarchical=True,
        band_bytes=128 * 1024,
    )
    ar_large = make_pcie_tp_comm(
        110,
        2048,
        8,
        collective=TpCollective.ALL_REDUCE,
        hierarchical=True,
        band_bytes=1024 * 1024,
    )
    assert (ar_small.max_ctas, ar_small.barrier_sc, ar_small.ring_sync) == (
        16,
        False,
        False,
    )
    assert (ar_mid.max_ctas, ar_mid.barrier_sc, ar_mid.ring_sync) == (16, True, False)
    assert (ar_large.max_ctas, ar_large.barrier_sc, ar_large.ring_sync) == (
        8,
        True,
        True,
    )
    assert len({ar_small.cache_key, ar_mid.cache_key, ar_large.cache_key}) == 3
    assert (
        make_pcie_tp_comm(
            110,
            2048,
            8,
            collective=TpCollective.ALL_REDUCE,
            hierarchical=True,
            band_bytes=64 * 1024,
        ).barrier_sc
        is False
    )
    assert (
        make_pcie_tp_comm(
            110,
            2048,
            8,
            collective=TpCollective.ALL_REDUCE,
            hierarchical=True,
            band_bytes=64 * 1024 + 1,
        ).barrier_sc
        is True
    )
    assert (
        make_pcie_tp_comm(
            110,
            2048,
            8,
            collective=TpCollective.ALL_REDUCE,
            hierarchical=True,
            band_bytes=1024 * 1024 - 1,
        ).ring_sync
        is False
    )
    for bad_bytes in (0, -16, False, True):
        with pytest.raises(AssertionError):
            make_pcie_tp_comm(
                110,
                2048,
                8,
                collective=TpCollective.ALL_REDUCE,
                hierarchical=True,
                band_bytes=bad_bytes,
            )
    assert isinstance(
        make_pcie_tp_comm(
            110, 2048, 8, collective=TpCollective.ALL_REDUCE, hierarchical=False
        ),
        CuteDslSm120PcieAllReduceTp8Flat,
    )

    cfg = Sm12xMoETpConfig(288, 4096, 256, 8, 128)
    for t in (8, 16, 32, 64, 128):
        _, w = _select_fc2_tactic(t, cfg, 110, world_size=8)
        assert w == 2048


def test_ce_ring_plan_validation_cpu():
    from flashinfer.experimental.sm12x_moe_tp.config import (
        _validate_plan,
        is_ce_ring_plan,
        supports_colband_ce,
    )

    for layout in ("sharded", "replicated"):
        cfg = Sm12xMoETpConfig(
            num_experts=8,
            hidden_size=4096,
            local_intermediate_size=256,
            top_k=2,
            max_total_tokens=4096,
            output_layout=layout,
        )
        for num_bands in (1, 2, 4):
            assert supports_colband_ce(4096, num_bands)
            plan = _validate_plan(
                {
                    "version": 1,
                    "kind": "tp",
                    "fc1": {"tile": [128, 128], "gather": False},
                    "fc2": {"bm": 128, "release_columns": 4096 // num_bands},
                },
                cfg,
            )
            assert is_ce_ring_plan(plan)

    cfg_bad_hidden = Sm12xMoETpConfig(
        num_experts=8,
        hidden_size=3072,
        local_intermediate_size=256,
        top_k=2,
        max_total_tokens=4096,
        output_layout="sharded",
    )
    assert not supports_colband_ce(3072, 4)
    with pytest.raises(ValueError, match="power-of-2 16B packs"):
        _validate_plan(
            {
                "version": 1,
                "kind": "tp",
                "fc1": {"tile": [128, 128], "gather": False},
                "fc2": {"bm": 128, "release_columns": 3072 // 4},
            },
            cfg_bad_hidden,
        )

    sm_push_plan = {
        "version": 1,
        "kind": "tp",
        "fc1": {"tile": [8, 64], "gather": True},
        "fc2": {"bm": 16, "release_columns": 1024},
    }
    assert not is_ce_ring_plan(_validate_plan(sm_push_plan, cfg))
