"""Blackwell managed tuning, cache replay and workspace state."""

import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer import autotune_v2
from flashinfer.autotuner import AutoTuner
from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2_reload
from flashinfer.moe_ep import BootstrapConfig, FinalizeMode, FleetParams
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION
from flashinfer.moe_ep.core.tuning_state import AutoTuningState
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
    Sm100BlockScaledMoeConfig,
    Sm100GenphaseMoeConfig,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
    autotune as native,
    correctness,
    knob_cache,
    tuning,
    tuning_protocol,
)
from flashinfer.moe_ep.backends.mega.kernel.sm100 import automatic


class Workspace(SimpleNamespace):
    _build_kernel = staticmethod(lambda cfg: None)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [0, 1, 512, 8192])
@pytest.mark.parametrize("sample_size", [1, 64])
def test_reference_row_sampling_under_model_default_dtype(
    monkeypatch, dtype, num_tokens, sample_size
):
    config = SimpleNamespace(
        rank=0,
        world_size=1,
        experts_per_rank=1,
        quant_kind="nvfp4",
        combine_dtype="bf16",
        batch_invariant=False,
        gate_up_clamp=None,
        apply_routing_weights_before_fc2=False,
        situ_beta=None,
        situ_linear_beta=None,
    )
    row_ids = torch.arange(num_tokens, dtype=torch.int64)
    x = torch.stack((row_ids % 256, row_ids // 256), dim=1).to(torch.uint8)
    workspace = SimpleNamespace(
        config=config,
        x=x,
        x_sf=torch.zeros((num_tokens, 1), dtype=torch.uint8),
        topk_idx=torch.zeros((num_tokens, 1), dtype=torch.int32),
        topk_weights=torch.ones((num_tokens, 1), dtype=torch.float32),
    )
    weights = (torch.zeros((1, 1, 1)), torch.zeros((1, 1, 1)))
    monkeypatch.setattr(
        correctness,
        "compute_megamoe_reference_block_scaled",
        lambda inputs, *args, **kwargs: inputs.float(),
    )
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        indices, expected = correctness.sampled_reference(
            workspace, weights, weights, num_tokens, sample_size=sample_size
        )
    finally:
        torch.set_default_dtype(original)
    assert indices.dtype == torch.int64
    assert len(indices) == min(num_tokens, sample_size)
    if num_tokens:
        assert int(indices[0]) == 0
        assert int(indices[-1]) == (num_tokens - 1 if len(indices) > 1 else 0)
        assert bool((indices[1:] > indices[:-1]).all())
        if len(indices) > 1:
            # Each index rounds its ideal position down by less than one row.
            steps = len(indices) - 1
            for sample, row in enumerate(indices.tolist()):
                assert row * steps <= sample * (num_tokens - 1) < (row + 1) * steps
    torch.testing.assert_close(expected, x[indices].bfloat16())


@pytest.fixture(params=["standard", "genphase"])
def state(request, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(knob_cache, "device_identity", lambda: "test-device")
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "managed"))
    path = tmp_path / "knobs.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    tuner = AutoTuner.get()
    tuner._managed_cache = None
    tuner._managed_stores.clear()
    tuner.clear_cache()
    tuner.reset_statistics()
    cls = (
        Sm100GenphaseMoeConfig
        if request.param == "genphase"
        else Sm100BlockScaledMoeConfig
    )
    cfg = cls(
        num_total_experts=8,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=512,
        intermediate=256,
        rank=0,
        world_size=1,
    )
    candidates = (
        tuning.sm100_genphase_candidates(cfg, sm_count=148, live_tokens=4)
        if request.param == "genphase"
        else tuning.sm100_standard_candidates(cfg)
    )
    knobs = candidates[0]
    workspace = Workspace(
        config=cfg,
        staged_tokens=lambda: 4,
        install_tuned_knobs=Mock(),
        _tuning_state=AutoTuningState(),
    )
    sweep = Mock(return_value=(knobs, 1.0, 1))
    monkeypatch.setattr(native, "_sweep_sm100_mega_moe", sweep)

    def run(**kwargs):
        return native.autotune_sm100_block_scaled_mega_moe(
            None,
            None,
            None,
            workspace,
            candidates=[knobs],
            **{"force_tune": False, "install_winner": True, **kwargs},
        )

    yield SimpleNamespace(
        workspace=workspace,
        knobs=knobs,
        other_knobs=candidates[-1],
        sweep=sweep,
        run=run,
        tuner=tuner,
        path=path,
        root=tmp_path / "managed",
    )
    tuner.clear_cache()
    tuner._managed_cache = None
    tuner._managed_stores.clear()


def test_deferred_search_and_fresh_store_replay_writes_native_file(state):
    other = {"backend_revision": "unrelated"}
    state.path.write_text(
        json.dumps({"version": KNOB_CACHE_VERSION, "entries": [other]})
    )
    with autotune_v2(mode="replay"):
        assert state.run() is None
    state.sweep.assert_not_called()
    with autotune_v2():
        assert state.run() == state.knobs
    state.sweep.assert_called_once()
    contents = json.loads(state.path.read_text())
    assert other in contents["entries"]
    records = list(state.root.glob("v2/*/entries/*.json"))
    assert records
    winner = next(e for e in contents["entries"] if e != other)
    newer = {**winner, "p50_us": 0.5}
    assert knob_cache.write_record(newer)
    with autotune_v2(mode="replay"):
        assert state.run() == state.knobs
    assert newer in json.loads(state.path.read_text())["entries"]
    state.path.unlink()
    state.tuner.clear_cache()
    state.tuner._managed_cache = None
    state.tuner._managed_stores.clear()
    with autotune_v2(mode="replay"):
        assert state.run() == state.knobs
    entry = json.loads(state.path.read_text())["entries"][0]
    assert entry == next(e for e in contents["entries"] if e != other)
    state.sweep.assert_called_once()


def test_native_import_requires_matching_capacity_and_configuration(state):
    cfg = state.workspace.config
    knob_cache.record_knobs(state.knobs, cfg, live_tokens=4, p50_us=1.0)
    with autotune_v2(mode="replay"):
        assert state.run() == state.knobs
    with autotune_v2(mode="replay"):
        assert state.run(num_tokens=5) == state.knobs
    assert state.tuner.get_protocol_records(tuning_protocol.NAMESPACE)
    assert not list(state.root.glob("v2/*/entries/*.json"))
    for changes, count in [
        ({"max_tokens_per_rank": 256}, 4),
        ({"gate_up_clamp": 7.0}, 4),
        ({"max_sm_count": 16}, 4),
    ]:
        state.workspace.config = dataclasses.replace(cfg, **changes)
        with autotune_v2(mode="replay"):
            assert state.run(num_tokens=count) is None
    state.sweep.assert_not_called()


def test_replay_uses_saved_profile_without_satisfying_exact_tuning(state):
    cfg = state.workspace.config
    with autotune_v2():
        assert state.run(num_tokens=96) == state.knobs

    anchor = knob_cache._read(str(state.path))["entries"][0]
    assert knob_cache.write_record({**anchor, "p50_us": 3.0})

    with autotune_v2(mode="replay"):
        assert state.run(num_tokens=65) == state.knobs
    assert [e["live_tokens"] for e in knob_cache._read(str(state.path))["entries"]] == [
        96
    ]

    exact = state.other_knobs
    assert exact != state.knobs
    assert knob_cache.record_knobs(exact, cfg, live_tokens=65, p50_us=2.0)
    with autotune_v2(mode="replay"):
        assert state.run(num_tokens=65) == exact
    state.sweep.assert_called_once()

    with autotune_v2():
        assert state.run(num_tokens=97) == state.knobs
    assert state.sweep.call_count == 2
    entries = knob_cache._read(str(state.path))["entries"]
    assert {e["live_tokens"]: e["p50_us"] for e in entries} == {
        65: 2.0,
        96: 3.0,
        97: 1.0,
    }


@pytest.mark.parametrize("store", ["managed", "file"])
@pytest.mark.parametrize("complete_forward", [False, True])
def test_capacity_replay_preserves_workload_and_requires_fresh_tuning(
    state, store, complete_forward
):
    capacity = state.workspace.config.max_tokens_per_rank
    extra = (
        dict(make_trial=Mock(), execution_contract={"quantize_input": True})
        if complete_forward
        else {}
    )
    with autotune_v2():
        assert state.run(num_tokens=capacity, **extra) == state.knobs
    original = knob_cache._read(str(state.path))["entries"][0]
    if store == "managed":
        state.path.unlink()
    root = state.root if store == "managed" else state.root / "fresh-store"
    state.workspace.config = dataclasses.replace(
        state.workspace.config, max_tokens_per_rank=2 * capacity
    )
    with autotune_v2(mode="replay", cache_root=root):
        assert state.run(num_tokens=4, **extra) == state.knobs
    state.sweep.assert_called_once()
    assert knob_cache._read(str(state.path))["entries"] == [original]
    records = state.tuner.get_protocol_records(tuning_protocol.NAMESPACE).values()
    assert all(r["problem"]["max_tokens_per_rank"] == capacity for r in records)

    with autotune_v2(cache_root=root):
        assert state.run(num_tokens=4, **extra) == state.knobs
    assert state.sweep.call_count == 2
    assert {
        (e["problem"]["max_tokens_per_rank"], e["live_tokens"])
        for e in knob_cache._read(str(state.path))["entries"]
    } == {(capacity, capacity), (2 * capacity, 4)}


def test_file_replay_prefers_valid_exact_capacity_then_full_capacity_buckets(state):
    cfg = state.workspace.config
    for capacity, knobs in ((64, state.knobs), (256, state.other_knobs)):
        assert knob_cache.record_knobs(
            knobs,
            dataclasses.replace(cfg, max_tokens_per_rank=capacity),
            live_tokens=capacity,
            p50_us=1.0,
        )

    def lookup():
        return knob_cache.lookup_knobs(cfg, live_tokens=4, allow_replay_fallback=True)

    assert lookup() == state.other_knobs
    assert knob_cache.lookup_knobs(cfg, live_tokens=4) is None
    assert knob_cache.record_knobs(state.knobs, cfg, live_tokens=8, p50_us=2.0)
    assert lookup() == state.knobs

    entries = knob_cache._read(str(state.path))["entries"]
    entries[-1]["knobs"] = {}
    state.path.write_text(json.dumps(dict(version=KNOB_CACHE_VERSION, entries=entries)))
    assert lookup() == state.other_knobs
    assert (
        knob_cache.lookup_knobs(
            dataclasses.replace(cfg, max_tokens_per_rank=512),
            live_tokens=4,
            allow_replay_fallback=True,
        )
        == state.other_knobs
    )


def test_capacity_replay_rejects_knobs_invalid_for_target_workspace(state, monkeypatch):
    cfg = state.workspace.config
    assert knob_cache.record_knobs(
        state.knobs, cfg, live_tokens=cfg.max_tokens_per_rank, p50_us=1.0
    )
    state.workspace.config = dataclasses.replace(cfg, max_tokens_per_rank=256)

    def reject_target(config):
        assert config.max_tokens_per_rank == 256
        raise ValueError("unsupported target geometry")

    monkeypatch.setattr(Workspace, "_build_kernel", staticmethod(reject_target))
    with autotune_v2(mode="replay"):
        assert state.run() is None
    state.sweep.assert_not_called()


def test_automatic_preparation_retry_keeps_complete_forward_inputs(state, monkeypatch):
    from flashinfer.moe_ep.backends.mega.kernel.sm100 import forward_tuning

    inputs = SimpleNamespace(), True
    state.workspace._tuning_inputs = inputs
    execution = SimpleNamespace(
        output=None,
        prepare_trial_output=Mock(side_effect=[MemoryError("trial output"), None]),
        make_trial=Mock(),
        contract=lambda: {"quantize_input": True},
    )
    monkeypatch.setattr(forward_tuning, "ForwardExecution", lambda *a, **kw: execution)
    backend = SimpleNamespace(
        _config=SimpleNamespace(knobs="auto", enable_in_kernel_fc2_reduce=False),
        ep_world_size=1,
        _genphase_constraints=lambda: None,
    )
    with autotune_v2(persistent_cache=False):
        with pytest.raises(native.PreparationFailed, match="trial output"):
            automatic.prepare_auto_configuration(
                backend, state.workspace, (None, None), None, 4
            )
        assert state.workspace._tuning_inputs is inputs
        automatic.prepare_auto_configuration(
            backend, state.workspace, (None, None), None, 4
        )
    assert state.sweep.call_args.kwargs["make_trial"] is execution.make_trial
    assert state.workspace._tuning_inputs is None


@pytest.mark.parametrize("state", ["standard"], indirect=True)
def test_ikr_permission_requires_expanded_search(state):
    with autotune_v2():
        assert state.run() == state.knobs

        protocol = tuning_protocol.BlackwellTuningProtocol(
            None, None, None, state.workspace, allow_nondeterministic=True
        )
        assert (
            state.tuner.choose_with_protocol(tuning_protocol.NAMESPACE, protocol)
            == state.knobs
        )
        assert any(
            knobs["reduce_topk_in_kernel"]
            for knobs in state.sweep.call_args.kwargs["candidates"]
        )

        assert state.run() == state.knobs
        assert state.run(allow_nondeterministic=True) == state.knobs

    assert state.sweep.call_count == 2
    narrow, expanded = json.loads(state.path.read_text())["entries"]
    assert not knob_cache.allows_nondeterministic(narrow)
    assert knob_cache.allows_nondeterministic(expanded)
    assert narrow["knobs"] == expanded["knobs"]

    # A managed replay can fill a missing profile without replacing a newer one.
    assert knob_cache.write_record({**expanded, "p50_us": 2.0})
    assert knob_cache.write_record(expanded, overwrite=False)
    assert json.loads(state.path.read_text())["entries"][-1]["p50_us"] == 2.0


def test_complete_forward_replay_preserves_kernel_only_record(state):
    knob_cache.record_knobs(
        state.knobs, state.workspace.config, live_tokens=4, p50_us=1.0
    )
    forward = dict(make_trial=Mock(), execution_contract={"quantize_input": True})
    with autotune_v2(mode="replay"):
        assert state.run(**forward) == state.knobs
    with autotune_v2(mode="replay"):
        assert state.run(num_tokens=3, **forward) == state.knobs
    state.sweep.assert_not_called()
    assert [e["live_tokens"] for e in knob_cache._read(str(state.path))["entries"]] == [
        4
    ]
    with autotune_v2():
        assert state.run(**forward) == state.knobs
    state.sweep.assert_called_once()
    entries = json.loads(state.path.read_text())["entries"]
    assert {entry.get("timing_boundary", "kernel") for entry in entries} == {
        "kernel",
        "complete_forward",
    }
    with autotune_v2(mode="replay"):
        assert state.run(**forward) == state.knobs
    state.sweep.assert_called_once()

    assert knob_cache.record_knobs(
        state.other_knobs, state.workspace.config, live_tokens=3, p50_us=2.0
    )
    with autotune_v2(mode="replay"):
        assert state.run(num_tokens=2, **forward) == state.other_knobs
    with autotune_v2(mode="replay"):
        assert state.run(num_tokens=5, **forward) == state.knobs
    assert knob_cache.record_knobs(
        state.other_knobs, state.workspace.config, live_tokens=6, p50_us=2.0
    )
    with autotune_v2(mode="replay"):
        assert state.run(num_tokens=5, **forward) == state.other_knobs
    state.sweep.assert_called_once()


def test_memory_partition_skip_and_forced_offline_search(state):
    knob_cache.record_knobs(
        state.knobs, state.workspace.config, live_tokens=4, p50_us=1.0
    )
    before = state.path.read_bytes()
    with autotune_v2(mode="replay", persistent_cache=False):
        assert state.run() is None
    with autotune_v2(persistent_cache=False):
        assert state.run() == state.knobs
    assert state.path.read_bytes() == before
    assert not list(state.root.glob("v2/*/entries/*.json"))
    with autotune_v2(mode="replay", persistent_cache=False):
        assert state.run() == state.knobs
    with autotune_v2(skip_ops={tuning_protocol.NAMESPACE}):
        assert state.run() is None
        assert state.run(force_tune=True, install_winner=False) == state.knobs
    assert state.sweep.call_count == 2
    # Offline search leaves the caller's workspace and compiled winner untouched.
    assert state.workspace.install_tuned_knobs.call_count == 2
    assert not list(state.root.glob("v2/*/entries/*.json"))
    with autotune_v2():
        state.run(force_tune=True, install_winner=False)
    assert list(state.root.glob("v2/*/entries/*.json"))


@pytest.mark.parametrize("options", [{"round_up": True}, {"tuning_buckets": (64, 128)}])
def test_unsupported_bucket_controls_fail_before_launch(state, options):
    with (
        autotune_v2(**options),
        pytest.raises(NotImplementedError, match="tuning_buckets"),
    ):
        state.run()
    state.sweep.assert_not_called()
    state.workspace.install_tuned_knobs.assert_not_called()


def test_measurement_defaults_and_explicit_policy(state):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.measurement import (
        measurement_settings,
    )

    with autotune_v2(persistent_cache=False):
        context = state.tuner.protocol_context(tuning_protocol.NAMESPACE)
        assert measurement_settings(context) == {
            "timer": "native_events",
            "cold_l2": False,
            "cuda_graph_profile_replays": 1,
            "calls_per_sample": 8,
            "warmup_iters": 8,
        }
        state.run()
    with autotune_v2(
        persistent_cache=False,
        measurement_policy=MeasurementPolicy(execution_mode="eager", cold_l2=True),
    ):
        context = state.tuner.protocol_context(tuning_protocol.NAMESPACE)
        settings = measurement_settings(context)
        assert settings["cuda_graph_profile_replays"] is None
        assert settings["cold_l2"] and "calls_per_sample" not in settings
        state.run()
    assert state.sweep.call_count == 2


def test_captured_explicit_handle_and_default_replacement(state):
    state.workspace._tuning_state.graph_captured = True
    context = None
    with autotune_v2():
        context = automatic.tuning_context()
        backend = SimpleNamespace(
            _config=SimpleNamespace(knobs="auto"), ep_world_size=1
        )
        assert automatic.coordinate_workspace_replacement(backend, state.workspace)
        with pytest.raises(RuntimeError, match="captured workspace"):
            state.run()
    state.workspace._tuning_state.record_selection(
        state.knobs,
        context.cache_identity,
        automatic.tuning_identity(context, state.workspace),
    )
    with autotune_v2():
        assert not automatic.coordinate_workspace_replacement(backend, state.workspace)
        autotune_v2_reload()
        assert automatic.coordinate_workspace_replacement(backend, state.workspace)
    state.sweep.assert_not_called()


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8_e4m3", "mxfp8_e5m2"])
def test_standard_grid_is_complete_unique_and_fixed_numerics(kind):
    cfg = Sm100BlockScaledMoeConfig(
        num_total_experts=8,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=512,
        intermediate=256,
        rank=0,
        world_size=1,
        quant_kind=kind,
        activation="situ",
        situ_beta=7.0,
    )
    if kind == "nvfp4":
        # The legacy heuristic starts at K256, which cannot be paired with N256.
        cfg = dataclasses.replace(cfg, mma_tiler_mnk=(256, 128, 256))
    candidates = tuning.sm100_standard_candidates(cfg, allow_nondeterministic=True)
    assert len({json.dumps(c, sort_keys=True) for c in candidates}) == len(candidates)
    assert {c["mma_tiler_mnk"][1] for c in candidates} == (
        {64, 128, 256} if kind == "nvfp4" else {128, 256}
    )
    assert {c["reduce_topk_in_kernel"] for c in candidates} == {False, True}
    assert {c["fc2_use_bulk"] for c in candidates} == {False, True}
    for knobs in candidates:
        assert set(knobs) == set(tuning.STANDARD_KNOB_KEYS)
        changed = dataclasses.replace(cfg, **knobs)
        assert (
            changed.activation == cfg.activation and changed.situ_beta == cfg.situ_beta
        )
    for changes in (
        {"use_custom_finalize": True},
        {"use_persistent_finalize_kernel": True},
        {"apply_routing_weights_before_fc2": False},
        {"combine_dtype": "mxfp8"},
    ):
        assert not any(
            c["reduce_topk_in_kernel"]
            for c in tuning.sm100_standard_candidates(
                dataclasses.replace(cfg, **changes), allow_nondeterministic=True
            )
        )


def test_genphase_grid_retains_geometries_hints_and_constraints():
    """Keep each admitted geometry and scheduling hint under knob constraints."""
    cfg = Sm100GenphaseMoeConfig(
        num_total_experts=8,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=512,
        intermediate=256,
        rank=0,
        world_size=1,
    )
    candidates = tuning.sm100_genphase_candidates(cfg, sm_count=148, live_tokens=4)
    assert len(candidates) == 12
    for tile, cluster in cfg.admitted_geometries:
        hints = {
            c["schedule_policy"][1]
            for c in candidates
            if c["mma_tiler_mnk"] == tile and c["cluster_shape_mn"] == cluster
        }
        assert hints == {
            None,
            2 * (148 // cluster[0]),
            4 * (148 // cluster[0]),
            8 * (148 // cluster[0]),
        }
    constraints = {"mma_tiler_mnk": (256, 64, 128), "schedule_policy": ("grouped", 3)}
    constrained = tuning.sm100_genphase_candidates(
        cfg, sm_count=148, constraints=constraints
    )
    assert len(constrained) == 2
    assert all(all(c[k] == v for k, v in constraints.items()) for c in constrained)


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8_e4m3", "mxfp8_e5m2"])
@pytest.mark.parametrize("finalize_mode", ["DEFAULT", "NONE"])
def test_standard_getter_knobs_install_into_fixed_workspace_config(kind, finalize_mode):
    from flashinfer import moe_ep

    cls = (
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        if kind == "nvfp4"
        else moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig
    )
    options = {} if kind == "nvfp4" else {"kind": kind}
    cfg = cls(
        256,
        2,
        kernel_name=f"sm100_{'nvfp4_nvfp4' if kind == 'nvfp4' else 'mxfp8_mxfp8'}_bf16_cutedsl",
        knobs="auto",
        finalize_mode=moe_ep.FinalizeMode[finalize_mode],
        **options,
    )
    backend = create_mega_kernel(cfg)
    backend.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=1))
    fleet = FleetParams(num_experts=8, max_tokens_per_rank=128, token_hidden_size=512)
    initial = backend._workspace_config(fleet)
    knobs = tuning.sm100_standard_candidates(initial)[-1]
    fixed = create_mega_kernel(dataclasses.replace(cfg, knobs=knobs))
    fixed.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=1))
    assert fixed._workspace_config(fleet) == dataclasses.replace(initial, **knobs)


def test_standard_fixed_workspace_profiles(monkeypatch, tmp_path):
    from flashinfer.moe_ep import Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(knob_cache, "device_identity", lambda: "test-device")
    fleet = FleetParams(num_experts=8, max_tokens_per_rank=128, token_hidden_size=512)
    cfg = Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(256, 2)

    def backend(knobs, **kwargs):
        result = create_mega_kernel(dataclasses.replace(cfg, knobs=knobs, **kwargs))
        result.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=1))
        return result

    automatic = backend("auto")
    base = automatic._workspace_config(fleet)
    candidates = tuning.sm100_standard_candidates(base)
    full, decode = candidates[1], candidates[-1]
    reduced = {**decode, "reduce_topk_in_kernel": True}
    for live, knobs in ((128, full), (16, decode), (4, reduced)):
        assert knob_cache.record_knobs(knobs, base, live_tokens=live, p50_us=1.0)

    fixed = backend("cache")
    profile = dataclasses.replace(fleet, tuning_live_tokens=16)
    assert fixed.supports_live_token_tuning
    assert fixed.live_token_buckets(fleet) == [16, 128]
    assert fixed._workspace_config(fleet) == dataclasses.replace(base, **full)
    selected = fixed._workspace_config(profile)
    assert selected == dataclasses.replace(base, **decode)
    assert selected.max_tokens_per_rank == 128
    assert (
        fixed._workspace_config(dataclasses.replace(fleet, tuning_live_tokens=4))
        == selected
    )
    assert fixed._workspace_config(
        dataclasses.replace(fleet, tuning_live_tokens=17)
    ) == dataclasses.replace(base, **full)
    larger_fleet = dataclasses.replace(
        fleet, max_tokens_per_rank=256, tuning_live_tokens=17
    )
    assert fixed._workspace_config(larger_fleet) == dataclasses.replace(
        fixed._standard_base_config(larger_fleet), **full
    )
    assert backend(full)._workspace_config(profile) == dataclasses.replace(base, **full)
    assert automatic._workspace_config(profile) == base
    assert automatic.live_token_buckets(fleet) == []
    defaults = backend(None)
    assert defaults._workspace_config(profile) == base
    assert defaults.live_token_buckets(fleet) == []

    persistent = backend(
        "cache",
        finalize_mode=FinalizeMode.PERSISTENT,
        num_valid_tokens_tensor=torch.tensor([16], dtype=torch.int32),
        enable_in_kernel_fc2_reduce=True,
    )
    assert persistent.live_token_buckets(fleet) == [4]
    assert persistent._workspace_config(profile).reduce_topk_in_kernel

    # An existing selection stays paired with its workspace pool key.
    assert knob_cache.record_knobs(full, base, live_tokens=16, p50_us=0.9)
    assert fixed._workspace_config(profile) is selected
    assert backend("cache")._workspace_config(profile) == dataclasses.replace(
        base, **full
    )


@pytest.mark.parametrize("live_tokens", [None, 16])
def test_standard_cached_workspace_agrees_before_pool_lookup(
    monkeypatch, tmp_path, live_tokens
):
    from flashinfer.moe_ep import Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
    from flashinfer.moe_ep.core.kernel import workspace_pool
    from flashinfer.moe_ep.core.validation.common import MoEEpConfigError

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(knob_cache, "device_identity", lambda: "test-device")
    group = object()
    fleet = FleetParams(8, 128, 512, tuning_live_tokens=live_tokens)
    cfg = Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        256, 2, knobs="cache", enable_in_kernel_fc2_reduce=True
    )

    def bind(rank):
        backend = create_mega_kernel(cfg)
        backend.bind_ep_bootstrap(BootstrapConfig(2, rank, process_group=group))
        return backend

    left, right = bind(0), bind(1)
    base = left._standard_base_config(fleet)
    knobs = {key: getattr(base, key) for key in tuning.STANDARD_KNOB_KEYS}
    bucket = fleet.max_tokens_per_rank if live_tokens is None else live_tokens
    assert base.reduce_topk_in_kernel
    assert knob_cache.record_knobs(knobs, base, live_tokens=bucket, p50_us=1.0)
    first = left._workspace_config(fleet)
    knobs["reduce_topk_in_kernel"] = False
    assert knob_cache.record_knobs(knobs, base, live_tokens=bucket, p50_us=1.0)
    second = right._workspace_config(fleet)
    assert first.reduce_topk_in_kernel and not second.reduce_topk_in_kernel

    peer = "cache", dataclasses.replace(second, rank=0)

    def gather(reports, report, *, group):
        assert group is left.ep_comm_group
        reports[:] = [report, (None, peer)]

    collective = Mock(side_effect=gather)
    pool = Mock(return_value=object())
    monkeypatch.setattr(torch.distributed, "all_gather_object", collective)
    monkeypatch.setattr(workspace_pool, "acquire_workspace", pool)
    with pytest.raises(MoEEpConfigError, match="configuration differs across EP ranks"):
        left.prepare_workspace(left._ep_bootstrap, fleet)
    collective.assert_called_once()
    pool.assert_not_called()

    collective.reset_mock()
    assert right.prepare_workspace(right._ep_bootstrap, fleet) is pool.return_value
    collective.assert_called_once()
    pool.assert_called_once()
    assert second in pool.call_args.args[0]


def test_genphase_auto_ignores_fixed_profile_count(monkeypatch, tmp_path):
    from flashinfer import moe_ep
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources as pkg

    cfg = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        256, 3, kernel_variant="genphase", knobs="auto"
    )
    backend = create_mega_kernel(cfg)
    backend.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=1))
    fleet = FleetParams(num_experts=8, max_tokens_per_rank=128, token_hidden_size=512)
    resolve = Mock(wraps=pkg.resolve_genphase_knobs)
    monkeypatch.setattr(pkg, "resolve_genphase_knobs", resolve)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    initial = backend._genphase_config(fleet)
    assert (
        backend._genphase_config(dataclasses.replace(fleet, tuning_live_tokens=16))
        == initial
    )
    assert resolve.call_count == 1
    assert resolve.call_args.kwargs["live_tokens"] is None
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    monkeypatch.setattr(knob_cache, "device_identity", lambda: "test-device")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(
            major=10, minor=0, name="test-device", multi_processor_count=148
        ),
    )
    fixed = create_mega_kernel(dataclasses.replace(cfg, knobs="cache"))
    fixed.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=1))
    base = fixed._genphase_base_config(fleet)
    candidates = tuning.sm100_genphase_candidates(base, sm_count=148)
    lower, upper = candidates[-2:]
    assert knob_cache.record_knobs(lower, base, live_tokens=64, p50_us=1.0)
    assert knob_cache.record_knobs(upper, base, live_tokens=96, p50_us=1.0)
    for live, knobs in [(64, lower), (65, upper), (97, upper), (None, upper)]:
        assert fixed._genphase_config(
            dataclasses.replace(fleet, tuning_live_tokens=live)
        ) == dataclasses.replace(base, **knobs)
    read = Mock(side_effect=AssertionError("fixed defaults must not read the cache"))
    monkeypatch.setattr(knob_cache, "_read", read)
    for overrides in (None, {"schedule_policy": ("grouped", 333)}):
        defaults = create_mega_kernel(
            dataclasses.replace(cfg, knobs=overrides, schedule_policy=("grouped", 333))
        )
        defaults.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=1))
        assert defaults._genphase_config(fleet).schedule_policy == ("grouped", 333)
        assert defaults.live_token_buckets(fleet) == []
    read.assert_not_called()


def _check_sampled_reference_agreement(cfg, group):
    from flashinfer.moe_ep import Sm100SharedExpertConfig

    workspace = Workspace(
        config=cfg,
        x=torch.full((2, 1), cfg.rank + 1, dtype=torch.uint8),
        x_sf=torch.ones((2, 1), dtype=torch.uint8),
        topk_idx=torch.zeros((2, 1), dtype=torch.int32),
        topk_weights=torch.ones((2, 1)),
    )
    weights = (torch.zeros((1, 1, 1)), torch.zeros((1, 1, 1)))

    def sample():
        return correctness.sampled_reference(
            workspace, weights, weights, 2, process_group=group, sample_size=2
        )

    def reference(inputs, *args, **kwargs):
        # Fail on just one peer, after the first source has reduced successfully.
        if cfg.rank == 0 and inputs[0, 0].item() == 2:
            raise KeyError("missing user")
        return inputs.float()

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("MEGA_NO_DIST", raising=False)
        with patch.context() as staging:
            if cfg.rank == 1:
                staging.delattr(workspace, "topk_weights")
            with pytest.raises(
                RuntimeError, match="staging.*1: AttributeError.*topk_weights"
            ):
                sample()

        patch.setattr(correctness, "compute_megamoe_reference_block_scaled", reference)
        reduce = Mock(wraps=torch.distributed.reduce)
        patch.setattr(torch.distributed, "reduce", reduce)
        with pytest.raises(
            RuntimeError,
            match="source EP rank 1 failed on EP ranks: 0: KeyError.*missing user",
        ):
            sample()
        reduce.assert_called_once()

        # The subgroup must still be usable after both ranks report the failure.
        patch.setattr(
            correctness,
            "compute_megamoe_reference_block_scaled",
            lambda x, *a, **k: x.float(),
        )
        _, expected = sample()
        torch.testing.assert_close(expected, workspace.x.bfloat16() * cfg.world_size)

        workspace.config = dataclasses.replace(
            cfg, shared_expert=Sm100SharedExpertConfig(128)
        )

        def shared(*args):
            if cfg.rank == 1:
                raise ValueError("shared expert failed")
            return torch.zeros_like(expected)

        patch.setattr(correctness, "_sampled_shared_reference", shared)
        with pytest.raises(
            RuntimeError, match="output.*1: ValueError.*shared expert failed"
        ):
            sample()


def _subgroup_worker(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "current_device", lambda: 0)
        patch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _: SimpleNamespace(multi_processor_count=148),
        )
        patch.setattr(knob_cache, "device_identity", lambda: "test-device")
        patch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=3,
            timeout=timedelta(seconds=30),
        )
        group = dist.new_group([1, 2], timeout=timedelta(seconds=30))
        try:
            if rank:
                cfg = Sm100GenphaseMoeConfig(
                    num_total_experts=8,
                    max_tokens_per_rank=128,
                    num_topk=2,
                    hidden=512,
                    intermediate=256,
                    rank=rank - 1,
                    world_size=2,
                )
                _check_sampled_reference_agreement(cfg, group)
                candidates = tuning.sm100_genphase_candidates(
                    cfg, sm_count=148, live_tokens=8
                )
                workspace = Workspace(
                    config=cfg,
                    staged_tokens=lambda: rank * 4,
                    install_tuned_knobs=Mock(),
                    _tuning_state=AutoTuningState(),
                )
                backend = SimpleNamespace(
                    _config=SimpleNamespace(
                        knobs="auto", enable_in_kernel_fc2_reduce=False
                    ),
                    _genphase_constraints=lambda: {},
                    ep_world_size=2,
                    ep_comm_group=group,
                )
                tuner = AutoTuner.get()
                with autotune_v2(mode="replay", persistent_cache=False):
                    tuner.clear_cache()
                    # Each rank has a different winner. Both must install the same one.
                    record = knob_cache.make_record(
                        candidates[rank], cfg, live_tokens=8, p50_us=1.0
                    )
                    tuner.publish_protocol_record(
                        tuning_protocol.NAMESPACE, "rank-local", record, persist=False
                    )
                    automatic.prepare_auto_configuration(
                        backend, workspace, (None, None), None, rank * 4
                    )
                    assert automatic.get_tuned_knobs(workspace) == candidates[2]
                    # A settled rank must still participate in its peer's invalidation.
                    if rank == 1:
                        tuner.clear_cache()
                    automatic.prepare_auto_configuration(
                        backend, workspace, (None, None), None, rank * 4
                    )
                    assert workspace.install_tuned_knobs.call_count == 2
                    workspace._tuning_state.graph_captured = True
                    if rank == 2:
                        tuner.clear_cache()
                    assert automatic.coordinate_workspace_replacement(
                        backend, workspace
                    )

                workspace._tuning_state = AutoTuningState()
                protocol = tuning_protocol.BlackwellTuningProtocol(
                    None,
                    None,
                    None,
                    workspace,
                    candidates=candidates,
                    process_group=group,
                    install_winner=True,
                )
                with (
                    autotune_v2(
                        mode="tune" if rank == 1 else "replay", persistent_cache=False
                    ),
                    pytest.raises(ValueError, match="controls"),
                ):
                    tuner.choose_with_protocol(tuning_protocol.NAMESPACE, protocol)

                def prepare():
                    if rank == 1:
                        raise ValueError("candidate preparation failed")

                with pytest.raises(RuntimeError, match="candidate preparation failed"):
                    native._prepare_collectively(prepare, 2, group)

                from flashinfer.moe_ep import (
                    Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
                )
                from flashinfer.moe_ep.core.kernel import workspace_pool
                from flashinfer.moe_ep.core.validation.common import MoEEpConfigError

                bootstrap = BootstrapConfig(
                    world_size=2, rank=rank - 1, process_group=group
                )
                fleet = FleetParams(8, 128, 512)
                config = Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(256, 2)
                standard = create_mega_kernel(
                    dataclasses.replace(config, knobs=None if rank == 1 else {})
                )
                standard.bind_ep_bootstrap(bootstrap)
                geometry = dataclasses.replace(
                    standard._workspace_config(fleet), rank=0
                )
                geometries = [None, None]
                dist.all_gather_object(geometries, geometry, group=group)
                assert geometries == [geometry, geometry]
                pool = Mock()
                patch.setattr(workspace_pool, "acquire_workspace", pool)
                with pytest.raises(MoEEpConfigError, match="differs across EP ranks"):
                    standard.prepare_workspace(bootstrap, fleet)
                pool.assert_not_called()
            dist.barrier()
        finally:
            dist.destroy_process_group()


def test_ep_subgroup_agreement_and_preparation_failure(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(
        _subgroup_worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=3,
        join=True,
    )


@pytest.mark.parametrize("limited", [False, True])
def test_cli_forces_search_and_persists_by_default(state, limited, monkeypatch):
    from flashinfer.moe_ep import tune
    from flashinfer.moe_ep.backends.mega.kernel.sm100 import next_tuning

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        next_tuning,
        "tune_one",
        lambda *a: state.run(force_tune=True, install_winner=False, warmup_iters=3),
    )
    options = [
        "--arch",
        "sm100",
        "--implementation",
        "next",
        "--dtype",
        "mxfp8_e4m3",
        "--hidden",
        "512",
        "--intermediate",
        "256",
        "--num-experts",
        "8",
        "--topk",
        "2",
        "--max-tokens",
        "128",
    ]
    if state.workspace.config.kernel_variant == "genphase":
        options.extend(["--kernel-variant", "genphase"])
    if limited:
        options.extend(["--max-candidates", "1"])
    for _ in range(2):
        assert tune.main(options) == 0
        assert state.path.is_file() is not limited
        assert bool(list(state.root.glob("v2/*/entries/*.json"))) is not limited
    assert state.sweep.call_count == 2
    state.workspace.install_tuned_knobs.assert_not_called()


def test_cli_measurement_reuses_online_warmup_defaults(state):
    with autotune_v2():
        state.run(force_tune=True, install_winner=False, warmup_iters=3, timed_iters=10)
        assert state.run() == state.knobs
    state.sweep.assert_called_once()


def test_native_cold_policy_has_one_call_per_flush(state):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.measurement import (
        measurement_settings,
    )

    with autotune_v2(
        persistent_cache=False, measurement_policy=MeasurementPolicy(cold_l2=True)
    ):
        settings = measurement_settings(automatic.tuning_context())
        assert settings["calls_per_sample"] == 1
        assert settings["cold_l2"] and settings["cuda_graph_profile_replays"] == 1


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp8"])
def test_standard_n64_preserves_cache_contract(kind):
    cfg = Sm100BlockScaledMoeConfig(
        num_total_experts=8,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=512,
        intermediate=256,
        rank=0,
        world_size=1,
        quant_kind=kind,
    )
    candidates = tuning.sm100_standard_candidates(cfg)
    small = [k for k in candidates if k["mma_tiler_mnk"][1] == 64]
    key = knob_cache._key(cfg, device="test")
    if kind in ("nvfp4", "mxfp4_mxfp8"):
        assert small
        assert key["backend_revision"] == "sm100-standard-auto-v1"
        assert key["problem"]["token_padding_block"] == 64
        for knobs in small:
            assert knobs["fc2_tma_stages"] == (1 if knobs["fc2_use_bulk"] else None)
            changed = dataclasses.replace(cfg, **knobs)
            assert knob_cache._key(changed, device="test") == key
    else:
        assert not small
        assert key["backend_revision"] == "sm100-standard-auto-v1"
        assert key["problem"]["token_padding_block"] == 64
        assert all("token_padding_block" not in knobs for knobs in candidates)
