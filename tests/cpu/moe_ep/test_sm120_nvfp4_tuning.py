"""CPU unit tests for SM120 NVFP4 CuTeDSL offline tuning, knob_cache, and shim precedence."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from flashinfer.moe_ep import tune
from flashinfer.moe_ep.backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cutedsl import (
    knob_cache,
    tuner,
)

pytestmark = pytest.mark.cpu_only

_GEOMETRY = [
    "--hidden",
    "4096",
    "--intermediate",
    "512",
    "--num-experts",
    "512",
    "--topk",
    "10",
    "--max-tokens",
    "16",
    "512",
]


def test_nvfp4_knob_cache_round_trip_and_isolation(tmp_path, monkeypatch) -> None:
    cache_file = tmp_path / "moe_ep_knob_cache.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(cache_file))

    topo_ep8 = knob_cache.topology_key(
        world_size=8,
        same_numa_peers=3,
        cross_numa_peers=4,
        num_sms=110,
    )
    topo_ep4 = knob_cache.topology_key(
        world_size=4,
        same_numa_peers=3,
        cross_numa_peers=0,
        num_sms=110,
    )
    base = dict(
        device="RTX PRO 5000",
        variant="default",
        world_size=8,
        hidden=4096,
        intermediate=512,
        num_experts=512,
        topk=10,
        topology=topo_ep8,
    )

    # Seed an entry from another backend to confirm atomic upsert preserves it.
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

    cache_file.write_text(
        json.dumps(
            {
                "version": KNOB_CACHE_VERSION,
                "entries": [
                    {
                        "dtype": "sm120_mxfp4_mxfp8_cake",
                        "device": "RTX PRO 5000",
                        "max_tokens": 512,
                        "knobs": {"table_name": "all_gin"},
                    }
                ],
            }
        )
    )

    decode_knobs = {
        "k1_tile": (64, 16, 128),
        "k2_tile": (64, 32, 128),
        "k1_stages": 3,
        "k1_sms": 80,
        "k2_sms": 30,
    }
    prefill_knobs = {
        "k1_tile": (64, 128, 128),
        "k2_tile": (64, 128, 128),
        "k1_stages": 2,
        "k1_sms": 72,
        "k2_sms": 38,
    }
    assert knob_cache.record_knobs(decode_knobs, max_tokens=16, p50_us=120.5, **base)
    assert knob_cache.record_knobs(prefill_knobs, max_tokens=512, p50_us=880.0, **base)

    # Other backend's entry preserved.
    raw = json.loads(cache_file.read_text())
    dtypes = [e["dtype"] for e in raw["entries"]]
    assert "sm120_mxfp4_mxfp8_cake" in dtypes
    assert dtypes.count(knob_cache.DTYPE) == 2

    # Exact match normalizes list -> tuple for k1_tile / k2_tile.
    assert knob_cache.lookup_knobs(max_tokens=16, **base) == decode_knobs
    assert knob_cache.lookup_knobs(max_tokens=512, **base) == prefill_knobs

    # Nearest-in-regime fallback: T=64 (decode) hits T=16; T=2048 (prefill) hits T=512.
    assert knob_cache.lookup_knobs(max_tokens=64, **base) == decode_knobs
    assert knob_cache.lookup_knobs(max_tokens=2048, **base) == prefill_knobs

    # Topology / geometry / device isolation.
    assert (
        knob_cache.lookup_knobs(max_tokens=16, **{**base, "topology": topo_ep4}) is None
    )
    assert (
        knob_cache.lookup_knobs(max_tokens=16, **{**base, "device": "RTX 6000D"})
        is None
    )
    assert knob_cache.lookup_knobs(max_tokens=16, **{**base, "hidden": 5120}) is None

    # Disable switch returns None.
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "0")
    assert knob_cache.lookup_knobs(max_tokens=16, **base) is None


def test_nvfp4_knob_cache_regime_isolation(tmp_path, monkeypatch) -> None:
    cache_file = tmp_path / "regime_cache.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(cache_file))
    key = dict(
        device="RTX PRO 5000",
        variant="default",
        world_size=4,
        hidden=4096,
        intermediate=512,
        num_experts=256,
        topk=8,
        topology="ep4_same3_cross0_sms110_8_8",
    )
    # Only a prefill anchor is recorded: decode bucket must NOT inherit prefill tiles.
    knob_cache.record_knobs({"k1_tile": (64, 128, 128)}, max_tokens=1024, **key)
    assert knob_cache.lookup_knobs(max_tokens=2048, **key) == {
        "k1_tile": (64, 128, 128)
    }
    assert knob_cache.lookup_knobs(max_tokens=16, **key) is None
    assert knob_cache.lookup_knobs(max_tokens=256, **key) is None


def test_nvfp4_shim_precedence_explicit_over_cache() -> None:
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl import (
        MegaMoESm120Nvfp4Config,
        bootstrap_paths,
    )
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl.runtime import (
        MegaMoESm120Nvfp4Frontend,
        MegaMoESm120Nvfp4Workspace,
    )

    bootstrap_paths()
    cfg = MegaMoESm120Nvfp4Config(
        rank=0,
        world_size=1,
        max_tokens_per_rank=64,
        num_topk=6,
        num_total_experts=64,
        hidden=1024,
        intermediate=1024,
        knobs={"k1_stages": 2},
    )
    ws = MegaMoESm120Nvfp4Workspace(
        config=cfg,
        x=torch.empty(0),
        x_scale=torch.empty(0),
        topk_ids=torch.empty(0),
        topk_weights=torch.empty(0),
        output=torch.empty(0),
        fc1_alpha=torch.empty(0),
        fc2_alpha=torch.empty(0),
        fc1_norm_const=torch.empty(0),
        _topology=SimpleNamespace(same_numa_peer_count=0, cross_numa_peer_count=0),
        _cached_knobs={
            64: {
                "k1_tile": (64, 32, 128),
                "k1_stages": 3,
                "weight_prefetch_ahead": 4,
                "stale_nonexistent_knob": 999,
            }
        },
    )
    fe = MegaMoESm120Nvfp4Frontend(ws, compile_bucket=64)
    with pytest.warns(RuntimeWarning, match="stale_nonexistent_knob"):
        ov = fe._heuristic_overrides()
    # Explicit config.knobs wins over cached knobs; other cached knobs still apply.
    assert ov.k1_stages == 2
    assert ov.k1_tile == (64, 32, 128)
    assert ov.weight_prefetch_ahead == 4

    # Unknown EXPLICIT knobs still raise ValueError.
    cfg_bad = MegaMoESm120Nvfp4Config(
        rank=0,
        world_size=1,
        max_tokens_per_rank=64,
        num_topk=6,
        num_total_experts=64,
        hidden=1024,
        intermediate=1024,
        knobs={"not_a_real_knob": 1},
    )
    ws_bad = MegaMoESm120Nvfp4Workspace(
        config=cfg_bad,
        x=torch.empty(0),
        x_scale=torch.empty(0),
        topk_ids=torch.empty(0),
        topk_weights=torch.empty(0),
        output=torch.empty(0),
        fc1_alpha=torch.empty(0),
        fc2_alpha=torch.empty(0),
        fc1_norm_const=torch.empty(0),
        _topology=SimpleNamespace(same_numa_peer_count=0, cross_numa_peer_count=0),
    )
    with pytest.raises(ValueError, match="not_a_real_knob"):
        MegaMoESm120Nvfp4Frontend(ws_bad, compile_bucket=64)._heuristic_overrides()


def test_nvfp4_tuner_candidates_and_routing_cpu() -> None:
    cands = tuner.candidate_configs(
        tokens=16,
        world_size=8,
        n_cross=4,
        experts_per_rank=64,
        num_sms=110,
    )
    assert cands[0] == ("default", {})
    assert len(cands) >= 4
    cands_cap = tuner.candidate_configs(
        tokens=16,
        world_size=8,
        n_cross=4,
        experts_per_rank=64,
        num_sms=110,
        max_candidates=2,
    )
    assert len(cands_cap) == 2

    bal = tuner.make_routing_ids(
        32, 64, 6, route="balanced", rank=0, seed=0, device="cpu"
    )
    pl = tuner.make_routing_ids(
        32, 64, 6, route="power_law", rank=0, seed=0, device="cpu"
    )
    assert bal.shape == (32, 6) and bal.dtype == torch.int32
    assert pl.shape == (32, 6) and pl.dtype == torch.int32
    assert int(bal.min()) >= 0 and int(bal.max()) < 64
    assert int(pl.min()) >= 0 and int(pl.max()) < 64
    # No duplicate experts within a token row for power_law.
    for row in pl.tolist():
        assert len(set(row)) == 6


def test_nvfp4_tune_cli_dispatch_and_validation(monkeypatch) -> None:
    calls: list[tuple[str, object]] = []
    original = tune.importlib.import_module

    def fake_load(name, package=None):
        if name.endswith(".nvfp4_nvfp4_bf16_cutedsl.tuner"):
            calls.append((name, package))
            return SimpleNamespace(run_tuning=lambda args: 23)
        return original(name, package)

    monkeypatch.setattr(tune.importlib, "import_module", fake_load)

    assert tune.main([*_GEOMETRY, "--dtype", "sm120_nvfp4_nvfp4_cutedsl"]) == 23
    assert (
        tune.main(
            [*_GEOMETRY, "--arch", "sm120", "--dtype", "sm120_nvfp4_nvfp4_cutedsl"]
        )
        == 23
    )
    assert len(calls) == 2

    for bad_opts in (
        ["--dtype", "sm120_nvfp4_nvfp4_cutedsl", "--arch", "sm100"],
        ["--dtype", "sm120_nvfp4_nvfp4_cutedsl", "--implementation", "legacy"],
        ["--dtype", "sm120_nvfp4_nvfp4_cutedsl", "--shared-expert"],
        ["--dtype", "sm120_nvfp4_nvfp4_cutedsl", "--kernel-variant", "genphase"],
        ["--dtype", "sm120_nvfp4_nvfp4_cutedsl", "--max-candidates", "0"],
        ["--dtype", "sm120_nvfp4_nvfp4_cutedsl", "--timed-iters", "0"],
    ):
        assert tune.main([*_GEOMETRY, *bad_opts]) == 2


def test_nvfp4_tuner_prefill_includes_m128_and_rlc_candidates() -> None:
    cands = tuner.candidate_configs(
        tokens=1024,
        world_size=8,
        n_cross=4,
        experts_per_rank=16,
        num_sms=110,
    )
    names = [name for name, _ in cands]
    assert names[0] == "default"
    assert any("m128" in name for name in names), names
    assert any(knobs.get("rank_local_combine") is True for _, knobs in cands), cands
