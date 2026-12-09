# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Retained native search uses v2 controls and the MegaMoE record format."""

import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer import autotune_v2
from flashinfer.autotuner import AutoTuner
from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2_reload
from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION
from flashinfer.moe_ep.core.tuning_state import AutoTuningState
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import pre_unification as native
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
    autotune,
    knob_cache,
    tuning_protocol as protocol,
)


@pytest.fixture(params=["nvfp4", "bf16", "bf16_mxfp8", "bf16_nvfp4"])
def state(request, monkeypatch, tmp_path):
    from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import (
        MegaMoEBf16Nvfp4Config,
        MegaMoEBf16Nvfp4Frontend,
        bf16_nvfp4_candidates,
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(knob_cache, "_current_device_name", lambda: "test-device")
    path = tmp_path / "knobs.json"
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", str(path))
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "managed"))
    tuner = AutoTuner.get()
    tuner._managed_cache = None
    tuner._managed_stores.clear()
    tuner.clear_cache()
    family = request.param
    cls, candidates, dtype = {
        "nvfp4": (native.MegaMoENvfp4Config, native.nvfp4_candidates, "nvfp4"),
        "bf16": (native.MegaMoEBf16Config, native.bf16_candidates, "bf16"),
        "bf16_mxfp8": (
            native.MegaMoEBf16Mxfp8Config,
            native.bf16_mxfp8_candidates,
            "bf16_mxfp8_e4m3",
        ),
        "bf16_nvfp4": (MegaMoEBf16Nvfp4Config, bf16_nvfp4_candidates, "bf16_nvfp4"),
    }[family]
    config = cls(
        rank=0,
        world_size=1,
        num_tokens_per_rank=128,
        num_topk=2,
        num_total_experts=8,
        hidden=512,
        intermediate=256,
    )
    grid = candidates()
    searches = []

    def sweep(frontend, launch, choices, **kwargs):
        searches.append(kwargs)
        winner = choices[-1]
        frontend.apply_knobs(winner)
        kwargs["on_scores"]([0.000123] * len(choices))
        kwargs["on_winner"](winner, 0.000123)
        return winner

    install = Mock()
    monkeypatch.setattr(autotune, "autotune_knobs", sweep)
    monkeypatch.setattr(autotune, "prepare_tuning_knobs", install)
    native_measure, prepare, prepare_async = Mock(), Mock(), Mock()

    def create(
        capacity=128,
        live=64,
        *,
        workspace=None,
        choices=None,
        force=False,
        warmups=3,
        execution_contract=None,
        allow_nondeterministic=False,
    ):
        cfg = dataclasses.replace(
            config,
            num_tokens_per_rank=capacity,
            enable_in_kernel_fc2_reduce=allow_nondeterministic,
        )
        if workspace is None:
            frontend = SimpleNamespace(config=cfg)
            if family == "bf16_nvfp4":
                frontend._staging_key = (
                    lambda sources: MegaMoEBf16Nvfp4Frontend._staging_key(
                        frontend, sources
                    )
                )
            frontend.apply_knobs = lambda k: setattr(
                frontend, "config", native.with_knobs(frontend.config, k)
            )
            workspace = SimpleNamespace(
                _frontend=frontend,
                _tuning_state=AutoTuningState(),
                x=torch.empty((1, 1)),
            )
        else:
            frontend = workspace._frontend

        def fields():
            return dict(
                dtype=dtype,
                world_size=1,
                hidden=512,
                intermediate=256,
                num_experts=8,
                topk=2,
                max_tokens=capacity,
                combine_dtype="bf16",
                apply_routing_weights_before_fc2=False,
                use_custom_finalize=False,
            )

        args = dict(
            workspace=workspace,
            record_fields=fields,
            num_tokens=live,
            label=family,
            warmup_iters=warmups,
            timed_iters=10,
            prepare_launch=prepare,
            prepare_async=prepare_async,
            valid_knobs=lambda cfg, k: True,
            execution_contract=execution_contract,
        )
        if family == "bf16_nvfp4":
            args["measure_launch"] = native_measure

        def run():
            return protocol.choose_knobs(
                frontend,
                Mock(),
                grid if choices is None else choices,
                force_tune=force,
                **args,
            )

        return workspace, run

    yield SimpleNamespace(
        create=create,
        grid=grid,
        searches=searches,
        install=install,
        path=path,
        root=tmp_path / "managed",
        family=family,
        native_measure=native_measure,
        prepare=prepare,
        prepare_async=prepare_async,
        tuner=tuner,
    )
    tuner.clear_cache()
    tuner._managed_cache = None
    tuner._managed_stores.clear()


def test_deferred_search_and_disk_replay(state):
    workspace, run = state.create()
    with autotune_v2(mode="replay"):
        assert run() is None
    assert not state.searches
    workspace._tuning_state.serving_generation = 123
    with autotune_v2():
        assert run() == state.grid[-1]
    assert workspace._tuning_state.serving_generation is None
    assert len(state.searches) == 1
    assert workspace._tuning_state.winner == state.grid[-1]
    assert state.path.exists()
    exported = json.loads(state.path.read_text())["entries"][0]
    assert exported["live_tokens"] == 64 and exported["max_tokens"] == 128
    with autotune_v2(mode="replay"):
        autotune_v2_reload()
        _, replay = state.create()
        assert replay() == state.grid[-1]
    assert len(state.searches) == 1
    state.install.assert_called_once()


def test_native_measurement_is_preserved(state):
    _, run = state.create(force=True)
    with autotune_v2():
        run()
    call = state.searches[-1]
    assert call["prepare_launch"] is state.prepare
    assert call["warmup_iters"] == 3 and call["timed_iters"] == 10
    assert call["measure_launch"] is (
        state.native_measure if state.family == "bf16_nvfp4" else None
    )
    assert call["process_group"] is None


def test_explicit_measurement_uses_async_launch(state):
    _, run = state.create(force=True)
    with autotune_v2(measurement_policy=MeasurementPolicy(execution_mode="eager")):
        run()
    assert state.searches[-1]["prepare_launch"] is state.prepare_async
    assert callable(state.searches[-1]["measure_launch"])
    assert state.searches[-1]["measure_launch"] is not state.native_measure


def test_live_bucket_replay_does_not_suppress_a_new_search(state):
    with autotune_v2():
        _, one = state.create(live=1)
        one()
    with autotune_v2(mode="replay"):
        _, replay = state.create(live=64)
        assert replay() == state.grid[-1]
    assert len(state.searches) == 1
    with autotune_v2():
        _, new = state.create(live=64)
        new()
    assert len(state.searches) == 2


def test_capacity_fallback_and_original_workload(state):
    with autotune_v2():
        _, run = state.create(live=128)
        run()
    before = state.path.read_bytes()
    with autotune_v2(mode="replay"):
        _, replay = state.create(capacity=256, live=17)
        assert replay() == state.grid[-1]
    assert state.path.read_bytes() == before
    assert len(state.searches) == 1
    with autotune_v2():
        _, fresh = state.create(capacity=256, live=17)
        fresh()
    assert len(state.searches) == 2


def test_memory_only_ignores_both_disk_stores(state):
    with autotune_v2():
        _, run = state.create()
        run()
    before = state.path.read_bytes()
    with autotune_v2(mode="replay", persistent_cache=False):
        _, replay = state.create()
        assert replay() is None
    with autotune_v2(persistent_cache=False):
        _, run = state.create()
        run()
    assert len(state.searches) == 2
    assert state.path.read_bytes() == before


def test_force_search_and_skip_fallback(state):
    workspace, run = state.create()
    with autotune_v2(skip_ops=[protocol.NAMESPACE]):
        assert run() is None
    assert not state.searches
    with autotune_v2(mode="replay", skip_ops=[protocol.NAMESPACE]):
        _, explicit = state.create(force=True)
        assert explicit() == state.grid[-1]
    assert len(state.searches) == 1
    with autotune_v2(skip_ops=[protocol.NAMESPACE]):
        assert run() is None
    assert workspace._tuning_state.winner is None


def test_managed_hit_restores_file_without_overwriting_a_newer_profile(state):
    with autotune_v2():
        _, run = state.create()
        run()
    entry = json.loads(state.path.read_text())["entries"][0]
    state.path.unlink()
    with autotune_v2(mode="replay"):
        _, replay = state.create()
        replay()
    assert json.loads(state.path.read_text())["entries"][0] == entry
    entry["knobs"] = knob_cache._knobs_to_json(state.grid[0])
    entry["tuned_at"] = "later"
    state.path.write_text(
        json.dumps({"version": KNOB_CACHE_VERSION, "entries": [entry]})
    )
    before = state.path.read_bytes()
    with autotune_v2(mode="replay"):
        _, replay = state.create()
        assert replay() == state.grid[-1]
    assert state.path.read_bytes() == before


def test_new_store_miss_restores_fallback(state, tmp_path):
    workspace, run = state.create()
    with autotune_v2():
        run()
    state.path.unlink()
    with autotune_v2(mode="replay", cache_root=str(tmp_path / "other")):
        assert run() is None
        assert workspace._tuning_state.winner is None
    assert len(state.searches) == 1
    assert state.install.call_args.args[1] == workspace._tuning_state.initial_knobs


def test_captured_explicit_workspace_is_not_mutated(state):
    workspace, run = state.create()
    with autotune_v2():
        run()
    workspace._tuning_state.graph_captured = True
    with autotune_v2(), pytest.raises(RuntimeError, match="captured explicit"):
        run()
    with autotune_v2(mode="replay"):
        assert run() is None
    assert len(state.searches) == 1
    state.install.assert_not_called()


def test_auto_allocation_uses_the_same_cache_free_fallback_as_none(state, monkeypatch):
    from flashinfer import moe_ep
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    cls = {
        "nvfp4": moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        "bf16": moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig,
        "bf16_mxfp8": moe_ep.Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        "bf16_nvfp4": moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    }[state.family]
    extra = (
        {"kernel_name": "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"}
        if state.family == "nvfp4"
        else {}
    )
    cfg = cls(intermediate_size=256, top_k=2, **extra)
    bootstrap = moe_ep.BootstrapConfig(rank=0, world_size=2, auto_bootstrap=False)
    fleet = moe_ep.FleetParams(8, 128, 512)
    values = []
    monkeypatch.setattr(
        knob_cache,
        "lookup_knobs",
        Mock(side_effect=AssertionError("allocation read the MegaMoE file")),
    )
    for mode in (None, "auto"):
        backend = create_mega_kernel(dataclasses.replace(cfg, knobs=mode))
        backend.bind_ep_bootstrap(bootstrap)
        knobs = backend._workspace_knobs(fleet)
        assert knobs is not None
        values.append(knobs)
    assert values[0] == values[1]


def test_explicit_graph_capture_rejection_scores_only_that_candidate_as_unusable(
    state, monkeypatch
):
    import math
    from flashinfer.moe_ep.core import tuning_measurement

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        tuning_measurement,
        "measure_samples",
        Mock(
            side_effect=tuning_measurement.CaptureUnsupported("coordinated rejection")
        ),
    )
    _, run = state.create(force=True)
    with autotune_v2(measurement_policy=MeasurementPolicy(execution_mode="cuda_graph")):
        run()
    score = state.searches[-1]["measure_launch"](Mock())
    assert math.isinf(score)


@pytest.mark.parametrize("state", ["bf16_nvfp4"], indirect=True)
def test_w4a16_cache_distinguishes_staging_specializations_and_normalization(state):
    def make(layout, norm=False):
        workspace, run = state.create()
        if layout == "strided":
            x = torch.empty((64, 1024), dtype=torch.bfloat16)[:, ::2]
        elif layout == "unaligned":
            x = torch.empty(64 * 512 + 1, dtype=torch.bfloat16)[1:].view(64, 512)
        else:
            x = torch.empty((64, 512), dtype=torch.bfloat16)
        workspace._staging_inputs = (
            x,
            torch.empty((64, 2), dtype=torch.int32),
            torch.empty((64, 2)),
        )
        workspace._use_fc1_norm_const = norm
        return run

    with autotune_v2():
        for layout, norm in (
            ("contiguous", False),
            ("strided", False),
            ("unaligned", False),
            ("contiguous", True),
        ):
            make(layout, norm)()
        assert len(state.searches) == 4
        assert len(state.tuner.protocol_context(protocol.NAMESPACE).records()) == 4
        make("contiguous")()
        assert len(state.searches) == 4


@pytest.mark.parametrize("state", ["bf16_nvfp4"], indirect=True)
def test_w4a16_replay_can_use_a_staged_record_but_enabled_tuning_measures_staging(
    state,
):
    with autotune_v2():
        _, staged = state.create()
        staged()
    workspace, serving = state.create()
    workspace._staging_inputs = (
        torch.empty((64, 512), dtype=torch.bfloat16),
        torch.empty((64, 2), dtype=torch.int32),
        torch.empty((64, 2)),
    )
    with autotune_v2(mode="replay"):
        assert serving() == state.grid[-1]
    assert len(state.searches) == 1
    with autotune_v2():
        serving()
    assert len(state.searches) == 2


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_exact_profiling_includes_warmups_but_replay_can_reuse_the_winner(state):
    with autotune_v2():
        for warmups in (0, 100, 100):
            _, run = state.create(warmups=warmups)
            run()
    assert len(state.searches) == 2
    with autotune_v2(mode="replay"):
        _, run = state.create(warmups=0)
        assert run() == state.grid[-1]
    assert len(state.searches) == 2


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_strict_and_permissive_file_profiles_coexist(state, tmp_path):
    with autotune_v2():
        for permitted in (False, True):
            _, run = state.create(allow_nondeterministic=permitted)
            run()
    entries = json.loads(state.path.read_text())["entries"]
    assert {e["allow_nondeterministic"] for e in entries} == {False, True}
    for permitted in (False, True):
        with autotune_v2(cache_root=str(tmp_path / str(permitted))):
            _, run = state.create(allow_nondeterministic=permitted)
            assert run() == state.grid[-1]
    assert len(state.searches) == 2


@pytest.mark.parametrize("state", ["bf16_mxfp8"], indirect=True)
def test_output_modes_keep_distinct_managed_and_file_profiles(state):
    with autotune_v2():
        for mode in ("copy", "view", "copy"):
            _, run = state.create(execution_contract={"output": mode})
            assert run() == state.grid[-1]
        entries = state.tuner.protocol_context(protocol.NAMESPACE).records().values()
        assert {e["execution_contract"][0]["output"] for e in entries} == {
            "copy",
            "view",
        }
    assert len(state.searches) == 2
    entries = json.loads(state.path.read_text())["entries"]
    assert {e["execution_contract"][0]["output"] for e in entries} == {"copy", "view"}


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_failed_sweep_invalidates_the_installed_selection(state, monkeypatch):
    workspace, run = state.create(force=True)
    with autotune_v2():
        run()

        def fail(frontend, launch, choices, **kwargs):
            frontend.apply_knobs(choices[0])
            raise RuntimeError("all candidate measurements failed")

        monkeypatch.setattr(autotune, "autotune_knobs", fail)
        with pytest.raises(RuntimeError, match="all candidate measurements"):
            run()
        assert workspace._tuning_state.selection_failed
        assert workspace._tuning_state.winner is None
        assert workspace._tuning_state.tuned_identity is None
        with pytest.raises(RuntimeError, match="invalidated this workspace"):
            run()


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_publication_failure_keeps_a_successfully_installed_selection(
    state, monkeypatch
):
    workspace, run = state.create()
    monkeypatch.setattr(
        knob_cache, "write_record", Mock(side_effect=OSError("file write failed"))
    )
    with autotune_v2(), pytest.raises(RuntimeError, match="result publication"):
        run()
    assert workspace._tuning_state.winner == state.grid[-1]
    assert not workspace._tuning_state.selection_failed


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_store_change_during_selection_does_not_relabel_or_publish_the_winner(
    state, monkeypatch
):
    workspace, run = state.create()
    sweep = autotune.autotune_knobs

    def change_store(*args, **kwargs):
        result = sweep(*args, **kwargs)
        state.tuner._protocol_cache_generation += 1
        return result

    monkeypatch.setattr(autotune, "autotune_knobs", change_store)
    with autotune_v2():
        context = state.tuner.protocol_context(protocol.NAMESPACE)
        before = context.cache_identity
        run()
        assert workspace._tuning_state.cache_identity == before
        assert workspace._tuning_state.tuned_identity[0] == before
        assert workspace._tuning_state.lookup_scope == (context.scope, before)
        assert context.cache_identity != before
        assert not context.records()
    assert not state.path.exists()


def _backend(state, *, world_size=1):
    from flashinfer import moe_ep
    from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel

    config = {
        "nvfp4": moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        "bf16": moe_ep.Sm100_Bf16_Bf16_Bf16_Cutedsl_MegaMoeConfig,
        "bf16_mxfp8": moe_ep.Sm100_Bf16_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        "bf16_nvfp4": moe_ep.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    }[state.family]
    extra = (
        {"kernel_name": "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"}
        if state.family == "nvfp4"
        else {}
    )
    backend = create_mega_kernel(
        config(intermediate_size=256, top_k=2, knobs="auto", **extra)
    )
    backend.bind_ep_bootstrap(
        moe_ep.BootstrapConfig(rank=0, world_size=world_size, auto_bootstrap=False)
    )
    return backend


@pytest.mark.parametrize("state", ["nvfp4", "bf16_nvfp4"], indirect=True)
def test_ep1_does_not_require_distributed_initialization(state, monkeypatch):
    from flashinfer.moe_ep.kernels.flashinfer import bf16_nvfp4

    workspace, _ = state.create()
    backend = _backend(state)
    module, name = (
        (bf16_nvfp4, "autotune_bf16_nvfp4_mega_moe")
        if state.family == "bf16_nvfp4"
        else (native, "autotune_nvfp4_mega_moe")
    )
    tune = Mock()
    monkeypatch.setattr(module, name, tune)
    for group in (None, object()):
        backend._ep_comm_group = group
        backend._run_retained_tuner(workspace, (None, None), None, 64, force_tune=False)
        assert tune.call_args.kwargs["process_group"] is group


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_forced_selection_agrees_on_staging_failure_before_search(state, monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.autotune import (
        PreparationFailed,
    )

    backend = _backend(state, world_size=2)
    backend._ep_comm_group = object()
    workspace, _ = state.create()
    backend.stage_inputs = Mock()
    backend._select_retained_knobs = Mock()

    def peer_failed(statuses, local_status, *, group):
        statuses[:] = [local_status, "ValueError: invalid peer staging input"]

    monkeypatch.setattr(torch.distributed, "all_gather_object", peer_failed)
    with pytest.raises(PreparationFailed, match="invalid peer staging input"):
        backend.ep_force_tune(workspace, SimpleNamespace(num_tokens=64), (), None)
    backend.stage_inputs.assert_called_once()
    backend._select_retained_knobs.assert_not_called()


@pytest.mark.parametrize("state", ["nvfp4", "bf16_nvfp4"], indirect=True)
def test_enabled_selection_tracks_live_counts_and_output_mode(state, monkeypatch):
    backend = _backend(state)
    workspace, _ = state.create()

    def tune(workspace, weights, output, num_tokens, *, force_tune):
        _, run = state.create(
            workspace=workspace,
            live=num_tokens,
            force=force_tune,
            execution_contract={"output": "view" if output is None else "copy"},
        )
        return run()

    monkeypatch.setattr(backend, "_run_retained_tuner", tune)
    output = torch.empty((64, 512), dtype=torch.bfloat16)
    with autotune_v2():
        for tokens in (32, 32, 64):
            backend._select_retained_knobs(workspace, (), output[:tokens], tokens)
        assert len(state.searches) == 2
        backend._select_retained_knobs(workspace, (), None, 64)
        assert len(state.searches) == 3
        workspace._tuning_state.graph_captured = True
        assert not backend.coordinate_workspace_replacement(
            workspace, num_tokens=64, output_mode="view"
        )
        assert backend.coordinate_workspace_replacement(
            workspace, num_tokens=32, output_mode="view"
        )
        assert backend.coordinate_workspace_replacement(
            workspace, num_tokens=64, output_mode="copy"
        )


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_cake_trial_prepares_before_launch_and_copies_after_reduction(
    state, monkeypatch
):
    from flashinfer.jit import cake_megamoe_topk_reduce

    workspace, _ = state.create()
    backend = _backend(state)
    events = []
    partials = torch.empty((64, 2, 512), dtype=torch.bfloat16)
    out = torch.empty((64, 512), dtype=torch.bfloat16)
    reducer = SimpleNamespace(
        run=lambda partials, output, count, stream: (
            events.append(("reduce", stream)),
            out.fill_(7),
        )
    )
    stream = SimpleNamespace(cuda_stream=123)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    load = Mock(return_value=reducer)
    monkeypatch.setattr(
        cake_megamoe_topk_reduce, "get_cake_megamoe_topk_reduce_module", load
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))

    def prepare_thunk(*args):
        bound_stream = stream.cuda_stream
        return (
            (0, 0, 0, bound_stream),
            lambda: events.append(("kernel", bound_stream)),
            out,
        )

    monkeypatch.setattr(backend, "_prepared_thunk_state", prepare_thunk)
    workspace._frontend.custom_finalize_workspace = lambda: (partials, object(), None)
    for copy in (True, False):
        stream.cuda_stream = 123
        output = torch.zeros_like(out) if copy else None
        events.clear()
        launch = backend._prepare_finalized_tuning_launch(
            workspace, (), output, 64, sync=copy
        )
        assert not events
        loads = load.call_count
        for current in (123, 456):
            stream.cuda_stream = current
            events.clear()
            launch()
            assert events == [("kernel", current), ("reduce", current)] + (
                ["sync"] if copy else []
            )
            assert load.call_count == loads
            if copy:
                assert torch.equal(output, out)


@pytest.mark.parametrize("state", ["nvfp4"], indirect=True)
def test_unfinalized_async_trials_follow_the_capture_stream(state, monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import nvfp4

    workspace, _ = state.create()
    workspace._frontend.config = dataclasses.replace(
        workspace._frontend.config, use_custom_finalize=True
    )
    stream = SimpleNamespace(cuda_stream=123)
    bindings = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)

    def make_thunk(*args):
        bound = stream.cuda_stream
        return lambda: bindings.append(bound)

    monkeypatch.setattr(nvfp4, "nvfp4_mega_launch_thunk", make_thunk)

    def select(*args, **kwargs):
        launch = kwargs["prepare_async"]()
        launch()
        stream.cuda_stream = 456
        launch()

    monkeypatch.setattr(protocol, "choose_knobs", select)
    autotune.autotune_nvfp4_mega_moe(
        None, (None, None), (None, None), workspace, num_tokens=64
    )
    assert bindings == [123, 456]
