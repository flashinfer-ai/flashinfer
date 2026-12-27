"""Rubin cache compatibility and deferred automatic tuning without a GPU."""

import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer import autotune, autotune_v2
from flashinfer.autotuner import AutoTuner
from flashinfer.moe_ep import BootstrapConfig, FleetParams, MoEEpTensors
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
    autotune as native,
    block_scaled,
    correctness,
    knob_cache,
    tuning_protocol,
)
from tests.moe_ep.test_sm107_block_scaled_config import _BACKENDS
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe.tuning_state import AutoTuningState


def test_reference_rows_under_bfloat16_default(monkeypatch):
    rows = 1536
    linspace = torch.linspace

    def cpu_linspace(*args, **kwargs):
        kwargs["device"] = "cpu"
        return linspace(*args, **kwargs)

    monkeypatch.setattr(torch, "linspace", cpu_linspace)
    monkeypatch.setattr(
        correctness,
        "compute_megamoe_reference_sm107_block_scaled",
        lambda x, *args, **kwargs: x.float(),
    )
    config = block_scaled.Sm107BlockScaledMoeConfig(
        num_total_experts=4,
        max_tokens_per_rank=rows,
        num_topk=2,
        hidden=128,
        intermediate=64,
        rank=0,
        world_size=1,
    )
    workspace = SimpleNamespace(
        config=config,
        x=torch.ones((rows, 128), dtype=torch.uint8),
        x_sf=torch.ones((rows, 4), dtype=torch.uint8),
        topk_idx=torch.zeros((rows, 2), dtype=torch.int32),
        topk_weights=torch.ones((rows, 2), dtype=torch.float32),
    )
    weights = (torch.empty((1, 1, 1)), torch.empty((1, 1, 1)))
    reference = linspace(0, rows - 1, 64, dtype=torch.float32).long()
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        indices, expected = correctness.sampled_reference(
            workspace, weights, weights, rows
        )
    finally:
        torch.set_default_dtype(original)
    torch.testing.assert_close(indices, reference)
    torch.testing.assert_close(expected, workspace.x[reference].bfloat16())


def _stage_for_auto(workspace, num_tokens=4):
    tensors = MoEEpTensors(
        torch.empty(num_tokens, workspace.config.hidden),
        torch.empty(num_tokens, workspace.config.num_topk, dtype=torch.int32),
        torch.empty(num_tokens, workspace.config.num_topk),
    )
    workspace._tuning_inputs = (tensors, True)
    return tensors


@pytest.mark.parametrize(
    "requested,caller_output,direct",
    [
        (47, False, False),
        (47, True, False),
        (0, False, False),
        (129, True, True),
        (132, True, True),
    ],
)
def test_shared_decode_consumes_staged_rows(
    requested, caller_output, direct, monkeypatch
):
    monkeypatch.setattr(block_scaled, "_expected_weight_shapes", lambda _: (None,) * 4)
    monkeypatch.setattr(block_scaled, "_validate_weight_leg", lambda *args: None)
    staged = 129
    allocated = torch.full((256, 128), -1, dtype=torch.bfloat16)
    y = torch.full_like(allocated, -1) if caller_output else None

    def launch(*weights, output, num_tokens):
        assert num_tokens == staged
        assert (output is not None) == direct
        if direct:
            assert output.data_ptr() == y.data_ptr()
        (allocated if output is None else output)[:num_tokens].fill_(1)

    workspace = SimpleNamespace(
        config=SimpleNamespace(
            hidden=128,
            max_tokens_per_rank=256,
            reduce_topk_in_kernel=False,
            shared_expert=True,
        ),
        device=allocated.device,
        output_activation=allocated,
        launch=launch,
        staged_tokens=lambda: staged,
        output_alignment=16,
        _bounds_shared_rows=True,
    )
    output = block_scaled.sm107_block_scaled_mega_moe(
        y, None, None, workspace, num_tokens=requested
    )
    if caller_output:
        assert output is None
        assert y[requested:].eq(-1).all()
        output = y[:requested]
    assert output.shape == (requested, 128)
    assert output[:staged].eq(1).all()
    assert output[staged:].eq(0).all()


def test_tuned_shared_staging_extends_without_overwriting_live_rows():
    workspace = object.__new__(block_scaled.Sm107BlockScaledSymmBuffer)
    workspace.shared_x = torch.full((512, 4), 7, dtype=torch.uint8)
    workspace.shared_x_sf_linear = torch.full((512, 4), 7, dtype=torch.uint8)
    workspace.shared_x_sf = torch.full((512 * 4,), 7, dtype=torch.uint8)
    workspace._shared_staged_rows = 64
    workspace.kernel = SimpleNamespace(
        supports_shared_execution_rows=True, cta_tile_n=256
    )

    workspace._extend_shared_staging(47)
    assert workspace._shared_staged_rows == 256
    for data in (workspace.shared_x, workspace.shared_x_sf_linear):
        assert data[:64].eq(7).all() and data[64:256].eq(0).all()
        assert data[256:].eq(7).all()
    blocked = workspace.shared_x_sf
    assert blocked[: 128 * 4].eq(7).all()
    assert blocked[128 * 4 : 256 * 4].eq(0).all()
    assert blocked[256 * 4 :].eq(7).all()

    workspace.kernel.supports_shared_execution_rows = False
    workspace._extend_shared_staging(47)
    assert workspace._shared_staged_rows == 512
    assert all(
        data[64:].eq(0).all()
        for data in (workspace.shared_x, workspace.shared_x_sf_linear)
    )
    assert blocked[128 * 4 :].eq(0).all()


@pytest.mark.parametrize("config_cls,backend_cls,name", _BACKENDS)
def test_auto_initial_config_does_not_depend_on_rank_local_cache(
    config_cls, backend_cls, name, monkeypatch, tmp_path
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    backend = create_mega_kernel(config_cls(256, 3, knobs="auto"))
    backend.bind_ep_bootstrap(BootstrapConfig(rank=0, world_size=2))
    fleet = FleetParams(num_experts=8, max_tokens_per_rank=128, token_hidden_size=384)
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    initial = backend._resolved_config(fleet)
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "managed"))
    knobs = {"fc2_use_bulk": False, "fc2_tma_stages": None}
    knob_cache.record_knobs(knobs, **backend._tuning_key(fleet))
    assert knob_cache.lookup_knobs(**backend._tuning_key(fleet)) == knobs
    assert backend._resolved_config(fleet) == initial
    assert backend._workspace_pool_key(fleet) is None


@pytest.mark.parametrize("config_cls", [config_cls for config_cls, _, _ in _BACKENDS])
def test_batch_invariant_selected_config_round_trips(config_cls):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.automatic import (
        ep_selected_config,
    )

    backend = create_mega_kernel(config_cls(256, 3, batch_invariant=True))
    bootstrap = BootstrapConfig(rank=0, world_size=2)
    backend.bind_ep_bootstrap(bootstrap)
    fleet = FleetParams(num_experts=8, max_tokens_per_rank=128, token_hidden_size=384)
    config = backend._resolved_config(fleet)
    selected = ep_selected_config(backend, SimpleNamespace(config=config))

    restored = create_mega_kernel(selected)
    restored.bind_ep_bootstrap(bootstrap)
    assert restored._resolved_config(fleet) == config


@pytest.fixture
def state(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "managed"))
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(tmp_path / "knobs.json"))
    monkeypatch.setattr(
        block_scaled.Sm107BlockScaledSymmBuffer, "_build_kernel", lambda cfg: None
    )
    tuner = AutoTuner.get()
    tuner._managed_cache = None
    tuner._managed_stores.clear()
    tuner.clear_cache()
    tuner.reset_statistics()
    cfg = block_scaled.Sm107BlockScaledMoeConfig(
        num_total_experts=4,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=128,
        intermediate=64,
        rank=0,
        world_size=1,
    )
    workspace = SimpleNamespace(
        config=cfg,
        staged_tokens=lambda: 4,
        install_tuned_knobs=Mock(),
        _tuning_state=AutoTuningState(),
    )
    sweep = Mock(return_value=({"fc2_use_bulk": False}, 1.0, 1))
    monkeypatch.setattr(native, "_sweep_sm107_block_scaled_mega_moe", sweep)

    def run(**kwargs):
        return native.autotune_sm107_block_scaled_mega_moe(
            None,
            None,
            None,
            workspace,
            candidates=[{"fc2_use_bulk": False}],
            install_winner=True,
            force_tune=False,
            **kwargs,
        )

    yield SimpleNamespace(
        workspace=workspace,
        sweep=sweep,
        run=run,
        tuner=tuner,
        path=tmp_path / "knobs.json",
    )
    tuner.clear_cache()
    tuner._managed_cache = None
    tuner._managed_stores.clear()


@pytest.mark.parametrize("routing_before_fc2", [False, True])
def test_deferred_search_persistence_and_shared_hit_file_output(
    state, tmp_path, routing_before_fc2
):
    state.workspace.config = dataclasses.replace(
        state.workspace.config, apply_routing_weights_before_fc2=routing_before_fc2
    )
    other = {"backend_revision": "other-backend", "knobs": {}, "max_tokens": 64}
    contents = json.dumps({"version": KNOB_CACHE_VERSION, "entries": [other]})
    state.path.write_text(contents)
    assert state.run() is None
    state.sweep.assert_not_called()
    with autotune(True, skip_ops={tuning_protocol.NAMESPACE}):
        assert state.run() is None
    state.sweep.assert_not_called()
    with autotune_v2():
        assert state.run() == {"fc2_use_bulk": False}
        assert list((tmp_path / "managed").glob("v2/*/entries/*.json"))
    state.sweep.assert_called_once()
    state.workspace.install_tuned_knobs.assert_called_once()
    cache = json.loads(state.path.read_text())
    assert cache["version"] == KNOB_CACHE_VERSION
    assert other in cache["entries"]
    record = next(e for e in cache["entries"] if e != other)
    assert record["apply_routing_weights_before_fc2"] is routing_before_fc2
    assert "apply_topk_at_fc1" not in record
    state.path.write_text(contents)
    state.tuner.clear_cache()
    state.tuner._managed_cache = None
    state.tuner._managed_stores.clear()
    with autotune_v2(mode="replay"):
        assert state.run() == {"fc2_use_bulk": False}
    assert json.loads(state.path.read_text()) == cache
    state.sweep.assert_called_once()
    assert state.workspace.install_tuned_knobs.call_count == 2


@pytest.mark.parametrize(
    "controls", [{"tuning_buckets": (64, 256)}, {"round_up": True}]
)
@pytest.mark.parametrize("mode", ["tune", "replay"])
def test_bucket_overrides_are_rejected_before_selection(state, controls, mode):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.automatic import tuning_context

    with autotune_v2(mode=mode, **controls):
        for select in (state.run, tuning_context):
            with pytest.raises(
                NotImplementedError, match="tuning_buckets and round_up"
            ):
                select()
    state.sweep.assert_not_called()
    state.workspace.install_tuned_knobs.assert_not_called()
    assert not state.path.exists()
    with autotune_v2(skip_ops={tuning_protocol.NAMESPACE}, **controls):
        assert state.run() is None
        assert tuning_context().skipped


def test_native_record_keeps_installation_fingerprint(state, monkeypatch):
    from flashinfer.jit import cute_dsl_core

    def fingerprint(*, for_autotune=False):
        return "portable" if for_autotune else "installed"

    monkeypatch.setattr(cute_dsl_core, "_get_cute_dsl_version", fingerprint)
    contract = tuning_protocol.tuning_contract(state.workspace.config, None)
    assert contract["environment"]["cutlass_dsl_version"] == "installed"


def test_record_fallback_and_numerical_contract_are_shared(state):
    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    query = protocol._query(4)
    entries = []
    for capacity in (64, 256):
        entry = knob_cache.make_record(
            {"fc2_use_bulk": capacity == 256},
            **{**query, "max_tokens": capacity, "live_tokens": capacity},
        )
        entries.append(entry)
    for i, entry in enumerate(entries):
        state.tuner.publish_protocol_record(
            tuning_protocol.NAMESPACE, str(i), entry, persist=False
        )
    assert state.run() == {"fc2_use_bulk": True}
    state.sweep.assert_not_called()
    state.workspace.config = dataclasses.replace(
        state.workspace.config, apply_routing_weights_before_fc2=False
    )
    with autotune_v2(mode="replay"):
        assert state.run() is None
    state.workspace.config = dataclasses.replace(
        state.workspace.config, apply_routing_weights_before_fc2=True
    )
    # Identical geometry with a different activation must not reuse a record.
    state.workspace.config = dataclasses.replace(
        state.workspace.config, activation="situ", situ_beta=1.0, situ_linear_beta=1.0
    )
    with autotune(False):
        assert state.run() is None
    state.workspace.config = dataclasses.replace(
        state.workspace.config,
        activation="swiglu",
        situ_beta=None,
        situ_linear_beta=None,
        max_sm_count=16,
    )
    # Records carrying a different implementation/resource contract are rejected.
    entry = {**entries[0], "protocol_contract": {"different": True}}
    state.tuner.clear_cache()
    state.tuner.publish_protocol_record(
        tuning_protocol.NAMESPACE, "entry", entry, persist=False
    )
    state.path.unlink()
    with autotune(False):
        assert state.run() is None

    # An incompatible bucket must not hide a compatible larger file bucket.
    knob_cache.write_record(entry)
    knob_cache.write_record(entries[1])
    with autotune(False):
        assert state.run() == {"fc2_use_bulk": True}


@pytest.mark.parametrize("routing_before_fc2", [False, True])
def test_native_cache_keyword_aliases(state, routing_before_fc2):
    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    query = {
        **protocol._query(4),
        "apply_routing_weights_before_fc2": routing_before_fc2,
    }
    legacy_query = dict(query)
    legacy_query["apply_topk_at_fc1"] = legacy_query.pop(
        "apply_routing_weights_before_fc2"
    )
    knobs = {"fc2_use_bulk": False}
    with pytest.warns(DeprecationWarning, match="apply_topk_at_fc1"):
        knob_cache.record_knobs(knobs, **legacy_query)
    assert knob_cache.lookup_knobs(**query) == knobs
    with pytest.warns(DeprecationWarning, match="apply_topk_at_fc1"):
        assert knob_cache.lookup_knobs(**legacy_query) == knobs
    cache = json.loads(state.path.read_text())
    assert cache["version"] == KNOB_CACHE_VERSION
    assert cache["entries"][0]["apply_routing_weights_before_fc2"] is routing_before_fc2
    assert "apply_topk_at_fc1" not in cache["entries"][0]


@pytest.mark.parametrize("change", ["backend_revision", "environment", "resources"])
def test_cache_compatibility_after_runtime_change(state, monkeypatch, change):
    with autotune_v2():
        assert state.run() == {"fc2_use_bulk": False}
    if change == "backend_revision":
        monkeypatch.setattr(knob_cache, "BACKEND_REVISION", "new-revision")
    elif change == "environment":
        monkeypatch.setattr(
            "flashinfer.jit.cute_dsl_core._get_cute_dsl_version",
            lambda *, for_autotune=False: "new-version",
        )
    else:
        state.workspace.config = dataclasses.replace(
            state.workspace.config, max_sm_count=16
        )
    with autotune_v2(mode="replay"):
        assert state.run() is None
    state.sweep.assert_called_once()
    with autotune_v2():
        assert state.run() == {"fc2_use_bulk": False}
    assert state.sweep.call_count == 2


def test_native_import_and_explicit_search(state):
    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    knob_cache.record_knobs({"fc2_use_bulk": True}, **protocol._query(4))
    with autotune(False):
        assert state.run() == {"fc2_use_bulk": True}
    state.sweep.assert_not_called()
    assert state.tuner.get_protocol_records(tuning_protocol.NAMESPACE)
    # A search that leaves the source workspace unchanged can run after capture.
    state.workspace._tuning_state.graph_captured = True
    for _ in range(2):
        assert native.autotune_sm107_block_scaled_mega_moe(
            None, None, None, state.workspace, candidates=[{"fc2_use_bulk": False}]
        ) == {"fc2_use_bulk": False}
    assert state.sweep.call_count == 2
    # Only the online import installs a winner; offline searches leave it alone.
    state.workspace.install_tuned_knobs.assert_called_once()


def test_pending_capture_freezes_workspace(state, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert state.run() is None
    state.workspace.install_tuned_knobs.assert_not_called()
    with autotune(True), pytest.raises(RuntimeError, match="before CUDA graph capture"):
        state.run()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with autotune(True), pytest.raises(RuntimeError, match="captured workspace"):
        state.run()
    state.sweep.assert_not_called()


@pytest.mark.parametrize("replays", [None, 3])
def test_native_timing_replays_captured_candidates(state, replays):
    with autotune(True, cuda_graph_profile_replays=replays):
        state.run()
    assert state.sweep.call_args.kwargs["measurement"] == {
        "cuda_graph_profile_replays": replays or 1,
        "calls_per_sample": 8,
        "warmup_iters": 8,
        "cold_l2": False,
        "timer": "native_events",
    }


def test_explicit_search_preserves_attached_measurement_policy(state):
    from flashinfer.autotune_cache import MeasurementPolicy

    policy = MeasurementPolicy(execution_mode="cuda_graph", cold_l2=True)
    with autotune_v2(measurement_policy=policy):
        state.run()
    store = state.tuner._managed_cache
    assert native.autotune_sm107_block_scaled_mega_moe(
        None, None, None, state.workspace, candidates=[{"fc2_use_bulk": False}]
    ) == {"fc2_use_bulk": False}
    assert state.tuner._managed_cache is store
    assert state.sweep.call_count == 2
    measurement = state.sweep.call_args.kwargs["measurement"]
    assert measurement["cold_l2"] is True
    assert measurement["cuda_graph_profile_replays"] == 1
    with autotune_v2(mode="replay", measurement_policy=policy):
        assert state.run() == {"fc2_use_bulk": False}
    assert state.sweep.call_count == 2


def test_foreign_records_are_filtered_before_kernel_validation(state, monkeypatch):
    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    query = protocol._query(4)
    matching = knob_cache.make_record(
        {"fc2_use_bulk": False}, **{**query, "max_tokens": 256, "live_tokens": 256}
    )
    foreign = {**matching, "hidden": query["hidden"] * 2}
    build = Mock()
    monkeypatch.setattr(block_scaled.Sm107BlockScaledSymmBuffer, "_build_kernel", build)
    with autotune_v2(mode="replay", persistent_cache=False):
        for key, record in (("foreign", foreign), ("matching", matching)):
            state.tuner.publish_protocol_record(
                tuning_protocol.NAMESPACE, key, record, persist=False
            )
        assert state.run() == {"fc2_use_bulk": False}
    build.assert_called_once()


@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_execution_storage_allocation_preserves_staged_state(
    state, monkeypatch, variant
):
    from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import comm

    workspace = object.__new__(block_scaled.Sm107BlockScaledSymmBuffer)
    workspace.config = dataclasses.replace(
        state.workspace.config,
        reduce_topk_in_kernel=True,
        kernel_variant=variant,
        cluster_shape_mn=(4, 1),
        fallback_cluster_shape_mn=None,
        fc2_use_bulk=True,
    )
    workspace.device = torch.device("cpu")
    workspace.kernel = SimpleNamespace(
        _device_workspace=SimpleNamespace(total_bytes=lambda kind: 128),
        separate_tmp_buffer=variant == "inference",
        get_tmp_buffer_bytes=Mock(return_value=512),
    )
    workspace._routing_checks = {"routing": object()}
    workspace.note_staged_tokens(4)
    scalar = torch.tensor([2.0])
    workspace.bind_scalars({"fc1_alpha": scalar})
    storage = Mock()
    storage.data_ptr.return_value = 128
    storage.device = workspace.device
    scratch = Mock()
    scratch.data_ptr.return_value = 256
    allocate_scratch = Mock(return_value=scratch)
    monkeypatch.setattr(torch, "empty", allocate_scratch)
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: storage)
    monkeypatch.setattr(comm, "sym_empty_bytes", lambda *_: storage)
    monkeypatch.setattr(comm, "zero_sym_view", lambda root, *_: root)
    monkeypatch.setattr(comm, "compute_peer_offsets", lambda *a: (0, [0]))
    workspace._allocate_execution_state()
    assert workspace._scalar_tensor("fc1_alpha") is scalar
    assert workspace._routing_checks
    assert workspace.staged_tokens() == 4
    assert workspace.tmp_workspace is (scratch if variant == "inference" else None)
    if variant == "inference":
        allocate_scratch.assert_called_once_with(
            (512,), dtype=torch.uint8, device=workspace.device
        )
    else:
        allocate_scratch.assert_not_called()
        workspace.kernel.get_tmp_buffer_bytes.assert_not_called()

    monkeypatch.setattr(block_scaled, "_to_cute", lambda value, **kwargs: value)
    monkeypatch.setattr(block_scaled, "_to_cute_ptr", lambda value: value)
    monkeypatch.setattr(block_scaled, "_cu_stream", lambda value: value)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    workspace._peer_mapper = lambda: None
    for name in ("x", "x_sf", "topk_idx", "topk_weights"):
        setattr(workspace, name, storage)
    weights = (storage, storage)
    first = workspace._runtime_kwargs(weights, weights)
    second = workspace._runtime_kwargs(weights, weights)
    if variant == "inference":
        assert first["tmp_buffer"] is second["tmp_buffer"] is scratch
    else:
        assert "tmp_buffer" not in first
        assert "tmp_buffer" not in second
    monkeypatch.setattr(comm, "free_sym_tensor", Mock())
    workspace._release_execution_state()
    assert workspace.tmp_workspace is None


def test_cli_persists_managed_cache_by_default(state, monkeypatch, tmp_path):
    from flashinfer.moe_ep import tune
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import tuning
    from flashinfer.moe_ep.shims.sm107 import cutedsl_megamoe as package

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setattr(package, "require_sm107_dsl", lambda: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def tune_one(*args):
        return native.autotune_sm107_block_scaled_mega_moe(
            None, None, None, state.workspace, candidates=[{"fc2_use_bulk": False}]
        )

    monkeypatch.setattr(tuning, "tune_one", tune_one)
    options = [
        "--arch",
        "sm107",
        "--dtype",
        "nvfp4",
        "--hidden",
        "128",
        "--intermediate",
        "64",
        "--num-experts",
        "4",
        "--topk",
        "2",
        "--max-tokens",
        "128",
    ]
    for _ in range(2):
        assert tune.main(options) == 0
        state.tuner.clear_cache()
        state.tuner._managed_cache = None
        state.tuner._managed_stores.clear()
        with autotune_v2(mode="replay"):
            assert state.tuner.get_protocol_records(tuning_protocol.NAMESPACE)
        assert state.path.is_file()
    assert state.sweep.call_count == 2
    with pytest.raises(SystemExit):
        tune.main(options + ["--autotune-cache", str(tmp_path / "unused.json")])


def test_memory_only_skips_both_disk_caches_and_policy_is_explicit(state, tmp_path):
    from flashinfer.autotune_cache import MeasurementPolicy

    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    knob_cache.record_knobs({"fc2_use_bulk": True}, **protocol._query(4))
    original = state.path.read_bytes()
    with autotune_v2(mode="replay", persistent_cache=False):
        assert state.run() is None
    with autotune_v2(persistent_cache=False):
        assert state.run() == {"fc2_use_bulk": False}
    assert state.path.read_bytes() == original
    assert not (tmp_path / "managed").exists()
    with autotune_v2(measurement_policy=MeasurementPolicy(execution_mode="eager")):
        assert state.run() == {"fc2_use_bulk": False}
    assert state.sweep.call_args.kwargs["measurement"]["timer"] == "events_no_delay"


def test_replay_import_requires_provenance_before_tuning_reuse(state):
    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    knob_cache.record_knobs({"fc2_use_bulk": True}, **protocol._query(4))
    with autotune_v2(mode="replay"):
        assert state.run() == {"fc2_use_bulk": True}
    state.sweep.assert_not_called()
    with autotune_v2():
        assert state.run() == {"fc2_use_bulk": False}
    state.sweep.assert_called_once()
    with autotune_v2():
        assert state.run() == {"fc2_use_bulk": False}
    state.sweep.assert_called_once()


def test_shared_fallback_does_not_hide_exact_file_result_when_tuning(state):
    with autotune_v2():
        assert state.run(num_tokens=1) == {"fc2_use_bulk": False}
    record = next(
        iter(state.tuner.get_protocol_records(tuning_protocol.NAMESPACE).values())
    )
    exact = {**record, "live_tokens": 4, "knobs": {"fc2_use_bulk": True}}
    knob_cache.write_record(exact)
    with autotune_v2():
        assert state.run() == {"fc2_use_bulk": True}
    state.sweep.assert_called_once()


def test_compatibility_file_failure_does_not_break_selection(state, monkeypatch):
    def unavailable(*args):
        raise OSError("cache storage is unavailable")

    monkeypatch.setattr(knob_cache, "_load_entries", unavailable)
    monkeypatch.setattr(knob_cache, "write_record", unavailable)
    with autotune_v2():
        assert state.run() == {"fc2_use_bulk": False}
    state.sweep.assert_called_once()
    with autotune_v2(mode="replay"):
        assert state.run() == {"fc2_use_bulk": False}
    state.sweep.assert_called_once()


@pytest.mark.parametrize("fallback", ["empty_store", "skip_ops"])
def test_automatic_workspace_returns_to_initial_knobs(
    state, monkeypatch, tmp_path, fallback
):
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import automatic
    from flashinfer.moe_ep.shims.sm107 import cutedsl_megamoe as package

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    monkeypatch.setattr(package, "sm107_candidates", lambda *a, **k: [{}])
    backend = SimpleNamespace(
        _kernel_config=SimpleNamespace(knobs="auto", in_kernel_fc2_reduce=False),
        ep_world_size=1,
        ep_comm_group=None,
    )
    workspace = state.workspace
    workspace.config = dataclasses.replace(workspace.config, fc2_use_bulk=True)

    def select():
        _stage_for_auto(workspace)
        automatic.prepare_auto_configuration(backend, workspace, (None, None), None, 4)

    with autotune_v2():
        select()
    assert workspace._tuning_state.winner == {"fc2_use_bulk": False}
    assert automatic.get_tuned_knobs(workspace) == workspace._tuning_state.winner
    options = (
        {"cache_root": str(tmp_path / "empty")}
        if fallback == "empty_store"
        else {"skip_ops": {tuning_protocol.NAMESPACE}}
    )
    with autotune_v2(mode="replay", **options):
        select()
        assert (
            workspace._tuning_state.cache_identity
            == automatic.tuning_context().cache_identity
        )
    assert workspace._tuning_state.winner is None
    with pytest.raises(RuntimeError, match="no completed automatic tuning result"):
        automatic.get_tuned_knobs(workspace)
    assert workspace._tuning_state.tuned_identity is None
    initial = workspace._tuning_state.initial_knobs
    assert initial["fc2_use_bulk"] is True
    workspace.install_tuned_knobs.assert_called_with(initial, None, None)
    with autotune_v2(mode="replay"):
        select()
    assert workspace._tuning_state.winner == {"fc2_use_bulk": False}
    assert automatic.get_tuned_knobs(workspace) == workspace._tuning_state.winner
    state.sweep.assert_called_once()
    if fallback == "skip_ops":
        workspace._tuning_state.graph_captured = True
        with (
            autotune_v2(skip_ops={tuning_protocol.NAMESPACE}),
            pytest.raises(RuntimeError, match="skip_ops requires fallback"),
        ):
            select()


def test_capture_cannot_accept_a_cache_change_without_selection(state, monkeypatch):
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import automatic
    from flashinfer.moe_ep.shims.sm107 import cutedsl_megamoe as package

    monkeypatch.setattr(package, "sm107_candidates", lambda *a, **k: [{}])
    backend = SimpleNamespace(
        _kernel_config=SimpleNamespace(knobs="auto", in_kernel_fc2_reduce=False),
        ep_world_size=1,
        ep_comm_group=None,
    )
    workspace = state.workspace
    _stage_for_auto(workspace)
    automatic.prepare_auto_configuration(backend, workspace, (None, None), None, 4)
    previous = workspace._tuning_state.cache_identity
    state.tuner.clear_cache()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="Warm up Rubin automatic selection"):
        automatic.coordinate_workspace_replacement(backend, workspace)
    # Explicit handles stay pinned and cannot claim a lookup from the new store.
    workspace._tuning_state.graph_captured = True
    _stage_for_auto(workspace)
    automatic.prepare_auto_configuration(backend, workspace, (None, None), None, 4)
    assert workspace._tuning_state.cache_identity == previous
    state.sweep.assert_not_called()


@pytest.mark.parametrize("winner", [None, {"fc2_use_bulk": False}])
def test_fixed_prepared_eager_execution_skips_collective_lookup(
    state, monkeypatch, winner
):
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import automatic
    from flashinfer.autotune_cache import autotune_v2_reload
    from tests.moe_ep.sm107_test_utils import unrelated_autotune_contexts

    backend = SimpleNamespace(
        _kernel_config=SimpleNamespace(knobs="auto"),
        ep_world_size=2,
        ep_comm_group=None,
    )
    workspace = state.workspace
    context = automatic.tuning_context()
    workspace._tuning_state.record_selection(winner, context.cache_identity, None)
    workspace._tuning_state.lookup_scope = (context.scope, context.cache_identity)

    def gather(values, value, **kwargs):
        values[:] = [value, value]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    automatic.prepare_auto_configuration(backend, workspace, (None, None), None, 4)

    def unexpected(*args, **kwargs):
        raise AssertionError("prepared execution must not poll tuning state")

    with monkeypatch.context() as patch:
        patch.setattr(torch.distributed, "all_gather_object", unexpected)
        patch.setattr(automatic, "needs_selection", unexpected)
        patch.setattr(native, "_unique_candidates", unexpected)
        state.tuner.clear_cache()
        with unrelated_autotune_contexts():
            for _ in range(3):
                _stage_for_auto(workspace)
                assert not automatic.coordinate_workspace_replacement(
                    backend, workspace
                )
                automatic.prepare_auto_configuration(
                    backend, workspace, (None, None), None, 4
                )
                assert workspace._tuning_inputs is None
        automatic.prepare_auto_configuration(backend, workspace, (None, None), None, 4)
    autotune_v2_reload()
    assert not automatic.prepared_for_serving(
        workspace._tuning_state, automatic.tuning_context()
    )


@pytest.mark.parametrize("other_thread", [False, True])
def test_prepared_execution_respects_scoped_and_empty_contexts(
    state, monkeypatch, tmp_path, other_thread
):
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import automatic
    from flashinfer.moe_ep.shims.sm107 import cutedsl_megamoe as package

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    monkeypatch.setattr(package, "sm107_candidates", lambda *a, **k: [{}])
    backend = SimpleNamespace(
        _kernel_config=SimpleNamespace(knobs="auto", in_kernel_fc2_reduce=False),
        ep_world_size=1,
        ep_comm_group=None,
    )
    workspace = state.workspace
    state.sweep.side_effect = [
        ({"fc2_use_bulk": False}, 1.0, 1),
        ({"fc2_use_bulk": True}, 1.0, 1),
    ]

    def select():
        _stage_for_auto(workspace)
        automatic.prepare_auto_configuration(backend, workspace, (None, None), None, 4)
        return automatic.get_tuned_knobs(workspace)["fc2_use_bulk"]

    with autotune_v2(cache_root=tmp_path / "ambient"):
        assert select() is False
    assert select() is False
    with autotune_v2(cache_root=tmp_path / "scoped", cache_scope="context"):
        assert select() is True
    assert select() is False

    def attach():
        with autotune_v2(mode="replay", cache_root=tmp_path / "scoped"):
            pass

    if other_thread:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(attach).result()
    else:
        attach()
    assert select() is True
    assert state.sweep.call_count == 2


@pytest.mark.parametrize("change", ["store", "policy"])
def test_replay_winner_invalidates_previous_tuning_identity(
    state, monkeypatch, tmp_path, change
):
    from flashinfer.autotune_cache import MeasurementPolicy
    from flashinfer.moe_ep.backends.mega.kernel.sm107 import automatic
    from flashinfer.moe_ep.shims.sm107 import cutedsl_megamoe as package

    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    monkeypatch.setattr(
        package,
        "sm107_candidates",
        lambda *a, **k: [{"fc2_use_bulk": False}, {"fc2_use_bulk": True}],
    )
    backend = SimpleNamespace(
        _kernel_config=SimpleNamespace(knobs="auto", in_kernel_fc2_reduce=False),
        ep_world_size=1,
        ep_comm_group=None,
    )
    first = state.workspace
    second = SimpleNamespace(
        config=first.config,
        staged_tokens=lambda: 4,
        _tuning_state=AutoTuningState(),
    )
    for workspace in (first, second):

        def install(knobs, *weights, workspace=workspace):
            workspace.config = dataclasses.replace(workspace.config, **knobs)

        workspace.install_tuned_knobs = Mock(side_effect=install)

    def select(workspace):
        _stage_for_auto(workspace)
        automatic.prepare_auto_configuration(backend, workspace, (None, None), None, 4)

    options = (
        {"cache_root": tmp_path / "other"}
        if change == "store"
        else {"measurement_policy": MeasurementPolicy(execution_mode="eager")}
    )
    state.sweep.side_effect = [
        ({"fc2_use_bulk": False}, 1.0, 1),
        ({"fc2_use_bulk": True}, 1.0, 1),
    ]
    with autotune_v2():
        select(first)
    with autotune_v2(**options):
        select(second)
    with autotune_v2(mode="replay", **options):
        select(first)
        assert first.config.fc2_use_bulk is True
    with autotune_v2():
        # A captured workspace would need replacement for this same transition.
        first._tuning_state.graph_captured = True
        assert automatic.coordinate_workspace_replacement(backend, first)
        first._tuning_state.graph_captured = False
        select(first)
        assert first.config.fc2_use_bulk is False
        assert automatic.get_tuned_knobs(first) == {"fc2_use_bulk": False}
        assert not automatic.needs_selection(first, automatic.tuning_context())
    assert state.sweep.call_count == 2


def test_invalid_cached_resources_are_a_miss_before_bucket_selection(
    state, monkeypatch
):
    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    for capacity, bulk in ((128, False), (256, True)):
        record = knob_cache.make_record(
            {"fc2_use_bulk": bulk},
            **{**protocol._query(4), "max_tokens": capacity, "live_tokens": capacity},
        )
        state.tuner.publish_protocol_record(
            tuning_protocol.NAMESPACE, str(capacity), record, persist=False
        )

    def build(config):
        if not config.fc2_use_bulk:
            raise ValueError("configuration exceeds available resources")

    monkeypatch.setattr(block_scaled.Sm107BlockScaledSymmBuffer, "_build_kernel", build)
    assert state.run() == {"fc2_use_bulk": True}
    state.sweep.assert_not_called()


@pytest.mark.parametrize("mode", ["auto", "eager", "cuda_graph"])
@pytest.mark.parametrize("cold", [False, True])
def test_measurement_policy_reuse_is_isolated(state, mode, cold):
    from flashinfer.autotune_cache import MeasurementPolicy

    policy = MeasurementPolicy(execution_mode=mode, cold_l2=cold)
    with autotune_v2(measurement_policy=policy):
        state.run()
        settings = state.sweep.call_args.kwargs["measurement"]
        assert settings["cold_l2"] is cold
        assert settings["cuda_graph_profile_replays"] == (
            None if mode == "eager" else 1
        )
        # Only native timing batches launches in one graph; a flush precedes
        # every launch, so cold L2 keeps one launch per graph.
        assert settings.get("calls_per_sample") == (
            (1 if cold else 8) if mode == "auto" else None
        )
        assert settings.get("warmup_iters") == (8 if mode == "auto" else None)
        assert (
            settings["timer"]
            == {
                "auto": "native_events",
                "eager": "events_no_delay",
                "cuda_graph": "events",
            }[mode]
        )
    with autotune_v2(measurement_policy=policy):
        state.run()
    state.sweep.assert_called_once()
    # A file winner for one policy must not satisfy another policy's replay.
    with autotune_v2(
        mode="replay",
        measurement_policy=MeasurementPolicy(execution_mode=mode, cold_l2=not cold),
    ):
        assert state.run() is None
    state.sweep.assert_called_once()


def _subgroup_worker(rank, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
        patch.setattr(
            block_scaled.Sm107BlockScaledSymmBuffer, "_build_kernel", lambda cfg: None
        )
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=3,
            timeout=timedelta(seconds=30),
        )
        group = dist.new_group([1, 2])
        try:
            if rank != 0:
                cfg = block_scaled.Sm107BlockScaledMoeConfig(
                    num_total_experts=4,
                    max_tokens_per_rank=128,
                    num_topk=2,
                    hidden=128,
                    intermediate=64,
                    rank=rank - 1,
                    world_size=2,
                )
                workspace = SimpleNamespace(
                    config=cfg,
                    staged_tokens=lambda: rank * 4,
                    install_tuned_knobs=Mock(),
                    _tuning_state=AutoTuningState(),
                )
                protocol = tuning_protocol.RubinTuningProtocol(
                    None,
                    None,
                    None,
                    workspace,
                    candidates=[{"fc2_use_bulk": False}],
                    process_group=group,
                    install_winner=True,
                )
                tuner = AutoTuner.get()
                tuner.clear_cache()
                if rank == 1:
                    record = knob_cache.make_record(
                        {"fc2_use_bulk": False}, **protocol._query(16)
                    )
                    tuner.publish_protocol_record(
                        tuning_protocol.NAMESPACE, "winner", record, persist=False
                    )
                with autotune(False):
                    assert tuner.choose_with_protocol(
                        tuning_protocol.NAMESPACE, protocol
                    ) == {"fc2_use_bulk": False}
                workspace.install_tuned_knobs.assert_called_once()

                # Both ranks have a hit, but only collective selection gives
                # them the same closest-capacity winner.
                tuner.clear_cache()
                record = knob_cache.make_record(
                    {"fc2_use_bulk": rank == 2},
                    **{**protocol._query(16), "max_tokens": 128 * rank},
                )
                tuner.publish_protocol_record(
                    tuning_protocol.NAMESPACE, "local-winner", record, persist=False
                )
                with autotune(False):
                    assert tuner.choose_with_protocol(
                        tuning_protocol.NAMESPACE, protocol
                    ) == {"fc2_use_bulk": False}
                assert workspace.install_tuned_knobs.call_count == 2
                with autotune_v2(persistent_cache=False):
                    tuner.clear_cache()
                    context = tuner.protocol_context(tuning_protocol.NAMESPACE)
                    if rank == 1:
                        fallback = knob_cache.make_record(
                            {"fc2_use_bulk": True}, **protocol._query(1)
                        )
                        fallback["profiling_policy"] = (
                            tuning_protocol.measurement_settings(context)
                        )
                        context.publish("fallback", fallback)
                    sweep = Mock(return_value=({"fc2_use_bulk": False}, 1.0, 1))
                    patch.setattr(native, "_sweep_sm107_block_scaled_mega_moe", sweep)
                    assert tuner.choose_with_protocol(
                        tuning_protocol.NAMESPACE, protocol
                    ) == {"fc2_use_bulk": False}
                    sweep.assert_called_once()
                    exact = [
                        r for r in context.records().values() if r["live_tokens"] == 8
                    ]
                    if rank == 1:
                        assert len(exact) == 1
                    else:
                        assert not exact
                    # The writer's EP-wide result satisfies every rank's next call.
                    assert tuner.choose_with_protocol(
                        tuning_protocol.NAMESPACE, protocol
                    ) == {"fc2_use_bulk": False}
                    sweep.assert_called_once()
                with autotune(rank == 1), pytest.raises(ValueError, match="controls"):
                    tuner.choose_with_protocol(tuning_protocol.NAMESPACE, protocol)

                def prepare():
                    if rank == 1:
                        raise ValueError("candidate compilation failed")

                with pytest.raises(RuntimeError, match="candidate compilation failed"):
                    native._prepare_collectively(prepare, 2, group)

                from flashinfer.moe_ep import tune
                from flashinfer.moe_ep.backends.mega.kernel.sm107.tuning import (
                    _collective_candidates,
                )

                with pytest.MonkeyPatch.context() as local:
                    local.setenv(
                        "FLASHINFER_MOE_EP_KNOB_CACHE",
                        f"{rendezvous.removeprefix('file://')}.rank-{rank}.json",
                    )
                    args = tune._parse_args(
                        [
                            "--arch",
                            "sm107",
                            "--dtype",
                            cfg.quant_kind,
                            "--hidden",
                            "128",
                            "--intermediate",
                            "64",
                            "--num-experts",
                            "4",
                            "--topk",
                            "2",
                            "--max-tokens",
                            "128",
                            "--sweep",
                            "schedule",
                        ]
                    )
                    for variant in ("inference", "genphase"):
                        base = {
                            **native.sm107_candidates(
                                cfg.quant_kind, kernel_variant=variant
                            )[0],
                            "epi_flag_batches": (rank, 4),
                        }
                        query = {**protocol._query(128), "kernel_variant": variant}
                        knob_cache.record_knobs(base, **query)
                        choices = _collective_candidates(
                            args,
                            rank - 1,
                            2,
                            128,
                            cfg.quant_kind,
                            variant,
                            process_group=group,
                        )
                        assert choices
                        assert all(k["epi_flag_batches"] == (1, 4) for k in choices)
                        assert knob_cache.lookup_knobs(**query)["epi_flag_batches"] == (
                            rank,
                            4,
                        )
                    args.base_knobs = "{"
                    with pytest.raises(ValueError, match="JSONDecodeError"):
                        _collective_candidates(
                            args,
                            rank - 1,
                            2,
                            128,
                            cfg.quant_kind,
                            "inference",
                            process_group=group,
                        )

                from flashinfer.moe_ep.backends.mega.kernel.sm107 import automatic

                backend = SimpleNamespace(
                    _kernel_config=SimpleNamespace(
                        knobs="auto", in_kernel_fc2_reduce=False
                    ),
                    ep_world_size=2,
                    ep_comm_group=group,
                )
                from flashinfer.moe_ep.shims.sm107 import cutedsl_megamoe as package

                patch.setattr(package, "sm107_candidates", lambda *a, **k: [{}])
                from flashinfer.moe_ep.backends.mega.kernel.sm107.forward_tuning import (
                    ForwardExecution,
                )

                execution = ForwardExecution(
                    backend,
                    _stage_for_auto(workspace, rank * 4),
                    quantize_input=True,
                    output=None,
                )
                full_contract = tuning_protocol.RubinTuningProtocol(
                    None,
                    None,
                    None,
                    workspace,
                    process_group=group,
                    make_trial=execution.make_trial,
                    execution_contract=execution.contract(),
                )._contract()
                for explicit in (False, True):
                    workspace._tuning_state = AutoTuningState()
                    workspace.install_tuned_knobs.reset_mock()
                    with autotune_v2(mode="replay", persistent_cache=False):
                        tuner.clear_cache()

                        def select():
                            if not explicit:
                                assert not automatic.coordinate_workspace_replacement(
                                    backend, workspace
                                )
                            _stage_for_auto(workspace, rank * 4)
                            automatic.prepare_auto_configuration(
                                backend, workspace, (None, None), None, rank * 4
                            )

                        # Both ranks remember a miss. Only one sees a new record.
                        select()
                        select()
                        workspace.install_tuned_knobs.assert_not_called()
                        if rank == 1:
                            tuner.clear_cache()
                            tuner.publish_protocol_record(
                                tuning_protocol.NAMESPACE,
                                "winner",
                                {
                                    **knob_cache.make_record(
                                        {"fc2_use_bulk": False}, **protocol._query(16)
                                    ),
                                    "timing_boundary": "complete_forward",
                                    "protocol_contract": full_contract,
                                },
                                persist=False,
                            )
                        select()
                        assert automatic.get_tuned_knobs(workspace) == {
                            "fc2_use_bulk": False
                        }
                        workspace.install_tuned_knobs.assert_called_once()
                        select()
                        workspace.install_tuned_knobs.assert_called_once()
                        # A settled peer must join selection after local invalidation.
                        if rank == 2:
                            tuner.clear_cache()
                        select()
                        assert workspace.install_tuned_knobs.call_count == 2

                with autotune_v2(mode="replay", persistent_cache=False):
                    workspace._tuning_state.graph_captured = True
                    workspace._tuning_state.winner = {"fc2_use_bulk": False}
                    workspace._tuning_state.cache_identity = (
                        automatic.tuning_context().cache_identity
                    )
                    assert not automatic.coordinate_workspace_replacement(
                        backend, workspace
                    )
                    # The settled peer must still participate after another
                    # rank invalidates its process-local cache.
                    if rank == 1:
                        tuner.clear_cache()
                    assert automatic.coordinate_workspace_replacement(
                        backend, workspace
                    )
            dist.barrier()
        finally:
            dist.destroy_process_group()


def test_ep_subgroup_cache_agreement_and_mode_mismatch(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(
        _subgroup_worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=3,
        join=True,
    )


def test_full_forward_file_record_does_not_replace_kernel_tuning(state):
    protocol = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    knobs = {"fc2_use_bulk": False}
    query = protocol._query(4)
    record = knob_cache.make_record(knobs, **query)
    record["timing_boundary"] = "complete_forward"
    knob_cache.write_record(record)
    assert knob_cache.lookup_knobs(**query) == knobs
    with autotune_v2(mode="replay"):
        assert state.run() is None
    state.sweep.assert_not_called()
    with autotune_v2():
        assert state.run() == knobs
    state.sweep.assert_called_once()


def test_forward_cache_contract_uses_effective_route_check_default(state, monkeypatch):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.forward_tuning import (
        ForwardExecution,
    )

    execution = ForwardExecution(
        SimpleNamespace(_kernel_config=SimpleNamespace()),
        _stage_for_auto(state.workspace, 4),
        quantize_input=True,
        output=None,
    )
    name = "FLASHINFER_SM107_MEGA_CHECK_ROUTES"
    monkeypatch.delenv(name, raising=False)
    default = execution.contract()
    monkeypatch.setenv(name, "0")
    assert execution.contract() == default
    monkeypatch.setenv(name, "1")
    assert execution.contract() != default


@pytest.mark.parametrize(
    "arch,config_attr", [("sm100", "_config"), ("sm107", "_kernel_config")]
)
def test_forward_cache_contract_shares_runtime_input_norm(state, arch, config_attr):
    from importlib import import_module

    module = import_module(
        f"flashinfer.moe_ep.backends.mega.kernel.{arch}.forward_tuning"
    )
    cfg = SimpleNamespace(batch_invariant=False, input_norm_const=1.0)
    execution = module.ForwardExecution(
        SimpleNamespace(**{config_attr: cfg}),
        _stage_for_auto(state.workspace),
        quantize_input=True,
        output=None,
    )
    unit = execution.contract()
    assert unit["input_norm_const"] == 1.0
    cfg.input_norm_const = 1.5
    assert execution.contract() == unit

    cfg.batch_invariant = True
    assert execution.contract()["input_norm_const"] == 1.5
    cfg.input_norm_const = 1.0
    assert execution.contract()["input_norm_const"] == 1.0


def test_full_forward_reuses_tuning_across_input_norms(state):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.forward_tuning import (
        ForwardExecution,
    )

    cfg = dataclasses.replace(state.workspace.config, quant_kind="nvfp4")
    state.workspace.config = cfg
    execution = ForwardExecution(
        SimpleNamespace(_kernel_config=cfg),
        _stage_for_auto(state.workspace),
        quantize_input=True,
        output=None,
    )

    def run():
        return execution.tune(
            None,
            None,
            state.workspace,
            candidates=[{"fc2_use_bulk": False}],
        )

    with autotune_v2():
        assert run() == {"fc2_use_bulk": False}

    state.workspace.config = dataclasses.replace(cfg, input_norm_const=1.5)
    state.workspace._tuning_state = AutoTuningState()
    execution.backend._kernel_config = state.workspace.config
    with autotune_v2(mode="replay"):
        assert run() == {"fc2_use_bulk": False}
    state.sweep.assert_called_once()

    kernel = tuning_protocol.RubinTuningProtocol(None, None, None, state.workspace)
    assert kernel._contract()["config"]["input_norm_const"] == 1.5


def test_forward_cache_contract_preserves_capacity_fallback(state):
    from flashinfer.moe_ep.backends.mega.kernel.sm107.forward_tuning import (
        ForwardExecution,
    )

    backend = SimpleNamespace(_kernel_config=SimpleNamespace())
    state.workspace.staged_tokens = lambda: 128
    execution = ForwardExecution(
        backend, _stage_for_auto(state.workspace, 128), quantize_input=True, output=None
    )

    def run():
        return execution.tune(
            None,
            None,
            state.workspace,
            candidates=[{"fc2_use_bulk": False}],
            install_winner=True,
        )

    # A kernel-only winner must not bypass the full-forward search.
    with autotune_v2():
        state.run()
    with autotune_v2(mode="replay"):
        assert run() is None
    with autotune_v2():
        assert run() == {"fc2_use_bulk": False}
    assert state.sweep.call_count == 2
    assert state.sweep.call_args.kwargs["make_trial"] == execution.make_trial
    record = next(
        r
        for r in state.tuner.get_protocol_records(tuning_protocol.NAMESPACE).values()
        if r.get("timing_boundary") == "complete_forward"
    )
    assert record in json.loads(state.path.read_text())["entries"]

    # A compatible full-forward file record still supports capacity fallback.
    state.tuner.clear_cache()
    state.tuner._managed_cache = None
    state.tuner._managed_stores.clear()
    state.workspace.config = dataclasses.replace(
        state.workspace.config, max_tokens_per_rank=64
    )
    state.workspace.staged_tokens = lambda: 64
    execution.tensors = _stage_for_auto(state.workspace, 64)
    with autotune_v2(mode="replay", cache_root=state.path.parent / "empty"):
        assert run() == {"fc2_use_bulk": False}
    assert state.sweep.call_count == 2

    # Different input staging or output copies require another result.
    execution.quantize_input = False
    with autotune_v2(mode="replay"):
        assert run() is None
    execution.quantize_input = True
    execution.output = torch.empty(4, state.workspace.config.hidden)
    with autotune_v2(mode="replay"):
        assert run() is None
    assert state.sweep.call_count == 2
