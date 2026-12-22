"""Workspace selection reuses the native variant cache before allocation."""

import dataclasses
import hashlib
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer import autotune_v2, moe_ep
from flashinfer.autotuner import AutoTuner, TuningResult
from flashinfer.moe_ep.backends.mega.kernel import variant_selection as common
from flashinfer.moe_ep.backends.mega.kernel.sm100 import variant_selection as blackwell
from flashinfer.moe_ep.backends.mega.kernel.sm107 import variant_selection as rubin
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel


@pytest.mark.parametrize(
    "config_type,selection",
    [
        (moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig, blackwell),
        (moe_ep.Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig, rubin),
    ],
)
@pytest.mark.parametrize("kernel_variant", ["auto", "inference"])
@pytest.mark.parametrize("previous", [False, True])
def test_workspace_tuning_reads_existing_variant_record(
    config_type, selection, kernel_variant, previous, monkeypatch, tmp_path
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "tuning"))
    cache_write = Mock(side_effect=AssertionError("compatibility file write"))
    if selection is rubin:
        from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
            block_scaled,
            knob_cache,
        )

        workspace_type = block_scaled.Sm107BlockScaledSymmBuffer
    else:
        from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import knob_cache

        workspace_type = selection._workspace_type("inference")
        monkeypatch.setattr(
            selection._workspace_type("genphase"), "_build_kernel", lambda cfg: None
        )
        monkeypatch.setattr(knob_cache, "device_identity", lambda: "test-device")

    monkeypatch.setattr(knob_cache, "write_record", cache_write)
    monkeypatch.setattr(workspace_type, "_build_kernel", lambda cfg: None)
    config = config_type(256, 2, kernel_variant="inference")
    bootstrap = moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    fleet = moe_ep.FleetParams(
        num_experts=8, max_tokens_per_rank=128, token_hidden_size=512
    )
    tensors = moe_ep.MoEEpTensors(
        torch.zeros((4, 512), dtype=torch.bfloat16),
        torch.zeros((4, 2), dtype=torch.int32),
        torch.ones((4, 2), dtype=torch.float32),
    )
    layer = object.__new__(moe_ep.MoEEpMegaLayer)
    layer._kernel = create_mega_kernel(config)
    layer._kernel.bind_ep_bootstrap(bootstrap)
    layer._bootstrap, layer._fleet_params = bootstrap, fleet
    layer._megakernel_config = config
    layer._mega_config = SimpleNamespace(quantize_input=True)
    layer._destroyed, layer._transformed = False, (object(), object())
    monkeypatch.setattr(type(layer._kernel), "validate_forward", Mock())
    selector = create_mega_kernel(
        dataclasses.replace(config, kernel_variant="auto", knobs="auto")
    )
    selector.bind_ep_bootstrap(bootstrap)
    if selection is rubin:
        ws_config = selector._fallback._resolved_config(fleet)
    else:
        ws_config = selector._fallback._workspace_config(fleet)
    knobs = (
        {name: getattr(ws_config, name) for name in blackwell.knob_keys(ws_config)}
        if selection is blackwell
        else {}
    )
    owner = common.VariantWorkspace(
        fleet, selector._fallback, SimpleNamespace(config=ws_config), tensors=tensors
    )
    original = selector._protocol(
        owner,
        layer._transformed,
        None,
        install_winner=False,
        kernel_variant=kernel_variant,
    )
    allocate = Mock(side_effect=AssertionError("temporary workspace allocation"))
    monkeypatch.setattr(type(selector._fallback), "_allocate_workspace", allocate)

    tuner = AutoTuner.get()
    keys_seen = []

    def lookup(namespace, key):
        keys_seen.append(key)
        return None

    with autotune_v2(mode="replay"):
        with monkeypatch.context() as patch:
            patch.setattr(tuner, "get_protocol_record", lookup)
            assert tuner.choose_with_protocol(selection.NAMESPACE, original) is None
        context = tuner.protocol_context(selection.NAMESPACE)
        if selection is rubin:
            contract = original._contract(
                selector._eligible(fleet, kernel_variant), context
            )

            def key_fn(value):
                return hashlib.sha256(rubin._json(value).encode()).hexdigest()

        else:
            with monkeypatch.context() as patch:
                key_fn = blackwell.record_key

                def capture_contract(value):
                    nonlocal contract
                    if contract is None:
                        contract = value
                    return key_fn(value)

                contract = None
                patch.setattr(blackwell, "record_key", capture_contract)
                assert tuner.choose_with_protocol(selection.NAMESPACE, original) is None
        assert keys_seen[0] == key_fn(contract)
        saved = deepcopy(contract)
        if previous:
            if selection is rubin:
                saved["native"]["config"].update(
                    batch_invariant=False,
                    has_fc1_alpha=True,
                    has_fc2_alpha=True,
                    has_fc1_norm_const=True,
                    swiglu_alpha=None,
                    swiglu_beta=None,
                )
            else:
                saved["kernels"]["inference"]["problem"][
                    "batch_invariant_cake_finalize"
                ] = False
            assert keys_seen[1] == key_fn(saved)
        record = {
            "contract": saved,
            "variant": "inference",
            "knobs": knobs,
            "p50_us": 1.0,
            "knob_record": None,
        }
        if selection is blackwell and previous:
            kernel = saved["kernels"]["inference"]
            record["knob_record"] = {
                **kernel,
                "knobs": knobs,
                "live_tokens": 4,
                "p50_us": 1.0,
                "timing_boundary": "complete_forward",
                "protocol_contract": {
                    "kernel": kernel,
                    "execution": saved["execution"]["layouts"],
                },
            }
        context.publish(key_fn(saved), record)
        winner = layer.tune_workspace(tensors, 128, kernel_variant=kernel_variant)
        assert type(winner) is config_type
        assert winner.kernel_variant == "inference"
        assert winner.knobs == knobs
        assert context.lookup(key_fn(saved))["contract"] == saved
        with monkeypatch.context() as patch:
            write_inner = Mock()
            patch.setattr(knob_cache, "write_record", write_inner)
            replay = tuner.choose_with_protocol(selection.NAMESPACE, original)
        assert replay["contract"] == contract
        if record["knob_record"] is None:
            write_inner.assert_not_called()
        else:
            inner = replay["knob_record"]
            kernel = contract["kernels"]["inference"]
            assert inner["problem"] == kernel["problem"]
            assert inner["protocol_contract"]["kernel"] == kernel
            write_inner.assert_called_once_with(inner, overwrite=False)
        assert context.lookup(key_fn(contract))["contract"] == contract
        assert layer.tune_workspace(tensors, 256, kernel_variant=kernel_variant) is None
        other = "inference" if kernel_variant == "auto" else "auto"
        assert layer.tune_workspace(tensors, 128, kernel_variant=other) is None
    with autotune_v2(skip_ops={selection.NAMESPACE}):
        assert layer.tune_workspace(tensors, 128) is None
    allocate.assert_not_called()
    cache_write.assert_not_called()


@pytest.mark.parametrize("use_knobs", [False, True], ids=["config", "knobs"])
def test_workspace_tuning_preserves_blackwell_genphase_schedule(
    use_knobs, monkeypatch, tmp_path
):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import knob_cache

    schedule = ("grouped", None)
    schedule_override = {"schedule_policy": schedule}
    config = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        256,
        2,
        kernel_variant="genphase",
        **({"knobs": schedule_override} if use_knobs else schedule_override),
    )
    bootstrap = moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    fleet = moe_ep.FleetParams(
        num_experts=8, max_tokens_per_rank=128, token_hidden_size=512
    )
    tensors = moe_ep.MoEEpTensors(
        torch.zeros((4, 512), dtype=torch.bfloat16),
        torch.zeros((4, 2), dtype=torch.int32),
        torch.ones((4, 2), dtype=torch.float32),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(knob_cache, "device_identity", lambda: "test-device")
    monkeypatch.setattr(
        blackwell._workspace_type("genphase"), "_build_kernel", lambda cfg: None
    )
    layer = object.__new__(moe_ep.MoEEpMegaLayer)
    layer._kernel = create_mega_kernel(config)
    layer._kernel.bind_ep_bootstrap(bootstrap)
    layer._bootstrap, layer._fleet_params = bootstrap, fleet
    layer._megakernel_config = config
    layer._mega_config = SimpleNamespace(quantize_input=True)
    layer._destroyed, layer._transformed = False, (object(), object())
    backend_type = type(layer._kernel)
    monkeypatch.setattr(backend_type, "validate_forward", Mock())
    monkeypatch.setattr(backend_type, "stage_inputs", Mock())
    trial = SimpleNamespace(
        config=layer._kernel._genphase_config(fleet), destroy=Mock()
    )
    allocate = Mock(return_value=trial)
    monkeypatch.setattr(backend_type, "_allocate_workspace", allocate)

    def measure(*args, candidates, constraints, execution_contract, **kwargs):
        assert constraints == {"schedule_policy": schedule}
        assert execution_contract["genphase_constraints"] == {
            "schedule_policy": ["grouped", None]
        }
        assert candidates and all(
            knobs["schedule_policy"] == schedule for knobs in candidates
        )
        return SimpleNamespace(
            run=lambda context: TuningResult(candidates[0]),
            latency_us=1.0,
            selected_record=None,
        )

    monkeypatch.setattr(blackwell, "BlackwellTuningProtocol", measure)
    # The default search covers both variants. The pin constrains the GenPhase
    # candidates and is left out of the Standard search.
    selector = layer._kernel.workspace_tuning_backend(config, "auto")
    selector.bind_ep_bootstrap(bootstrap)
    assert selector._genphase_pins == schedule_override
    assert selector._config.schedule_policy is None
    assert selector._config.knobs == "auto"
    assert selector._backend("genphase")._genphase_constraints() == schedule_override
    assert selector._backend("inference")._config.schedule_policy is None
    cache_root = str(tmp_path / "cache")
    with autotune_v2(mode="tune", cache_root=cache_root):
        winner = layer.tune_workspace(tensors, 128, kernel_variant="genphase")
    assert winner.kernel_variant == "genphase"
    assert winner.schedule_policy == winner.knobs["schedule_policy"] == schedule
    allocate.assert_called_once()
    trial.destroy.assert_called_once()
    with autotune_v2(mode="replay", cache_root=cache_root):
        assert layer.tune_workspace(tensors, 128, kernel_variant="genphase") == winner
        tuner = AutoTuner.get()
        lookup = tuner.get_protocol_record

        def mismatched_schedule(namespace, key):
            record = lookup(namespace, key)
            assert record is not None
            knobs = {**record["knobs"], "schedule_policy": ("grouped", 16)}
            assert knob_cache._decode({"knobs": knobs}, trial.config) is not None
            return {**record, "knobs": knobs}

        monkeypatch.setattr(tuner, "get_protocol_record", mismatched_schedule)
        assert layer.tune_workspace(tensors, 128, kernel_variant="genphase") is None
    allocate.assert_called_once()

    layer._workspaces = {}
    layer._workspace = layer._default_workspace_handle = None
    monkeypatch.setattr(backend_type, "validate_init", Mock())
    monkeypatch.setattr(backend_type, "prepare_workspace", Mock(return_value=object()))
    workspace = layer.create_workspace(
        128, kernel_variant=winner.kernel_variant, knobs=winner.knobs
    )
    assert workspace._kernel._config.kernel_variant == "genphase"
    assert workspace._kernel._genphase_constraints()["schedule_policy"] == schedule


@pytest.mark.parametrize("previous_inner", [False, True])
def test_workspace_tuning_replays_standard_winner_on_pinned_blackwell_genphase(
    monkeypatch, tmp_path, previous_inner
):
    """A Standard winner of the default search on a pinned layer replays from the cache."""
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import knob_cache

    pins = {"schedule_policy": ("grouped", None)}
    config = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        256, 2, kernel_variant="genphase", **pins
    )
    bootstrap = moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    fleet = moe_ep.FleetParams(
        num_experts=8, max_tokens_per_rank=128, token_hidden_size=512
    )
    tensors = moe_ep.MoEEpTensors(
        torch.zeros((4, 512), dtype=torch.bfloat16),
        torch.zeros((4, 2), dtype=torch.int32),
        torch.ones((4, 2), dtype=torch.float32),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(knob_cache, "device_identity", lambda: "test-device")
    for variant in ("genphase", "inference"):
        monkeypatch.setattr(
            blackwell._workspace_type(variant), "_build_kernel", lambda cfg: None
        )
    layer = object.__new__(moe_ep.MoEEpMegaLayer)
    layer._kernel = create_mega_kernel(config)
    layer._kernel.bind_ep_bootstrap(bootstrap)
    layer._bootstrap, layer._fleet_params = bootstrap, fleet
    layer._megakernel_config = config
    layer._mega_config = SimpleNamespace(quantize_input=True)
    layer._destroyed, layer._transformed = False, (object(), object())
    backend_type = type(layer._kernel)
    monkeypatch.setattr(backend_type, "validate_forward", Mock())
    monkeypatch.setattr(backend_type, "stage_inputs", Mock())

    def allocate(self, fleet_params):
        return SimpleNamespace(
            config=self._genphase_config(fleet_params)
            if self._config.kernel_variant == "genphase"
            else self._workspace_config(fleet_params),
            destroy=Mock(),
        )

    monkeypatch.setattr(backend_type, "_allocate_workspace", allocate)

    def measure(*args, candidates, constraints, execution_contract, **kwargs):
        # The record the native search saves: its contract holds the layouts of
        # the variant it measured, so only the GenPhase one carries the pins.
        cfg = args[-1].config
        standard = not constraints
        assert ("genphase_constraints" in execution_contract) != standard
        latency = 1.0 if standard else 2.0
        record = knob_cache.make_record(
            candidates[0], cfg, live_tokens=tensors.num_tokens, p50_us=latency
        )
        record["timing_boundary"] = "complete_forward"
        record["protocol_contract"] = {
            "kernel": knob_cache._key(cfg),
            "execution": [execution_contract],
        }
        if standard and previous_inner:
            # Remeasuring an older winner returns its original native record.
            record["problem"]["batch_invariant_cake_finalize"] = False
            record["protocol_contract"]["kernel"]["problem"][
                "batch_invariant_cake_finalize"
            ] = False
        return SimpleNamespace(
            run=lambda context: TuningResult(candidates[0]),
            latency_us=latency,
            selected_record=record,
        )

    monkeypatch.setattr(blackwell, "BlackwellTuningProtocol", measure)
    cache_root = str(tmp_path / "cache")
    with autotune_v2(mode="tune", cache_root=cache_root):
        winner = layer.tune_workspace(tensors, 128)
    assert winner.kernel_variant == "inference"
    with autotune_v2(mode="replay", cache_root=cache_root):
        assert layer.tune_workspace(tensors, 128) == winner


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("use_knobs", [False, True], ids=["config", "knobs"])
def test_workspace_tuning_searches_standard_on_pinned_blackwell_genphase(
    use_knobs, monkeypatch, tmp_path
):
    """An inference-only request does not inherit the layer's GenPhase geometry."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires SM100/103")
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    geometry = {
        "mma_tiler_mnk": (256, 64, 128),
        "cluster_shape_mn": (2, 1),
        "schedule_policy": ("grouped", None),
    }
    config = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        192,
        3,
        kernel_variant="genphase",
        **({"knobs": geometry} if use_knobs else geometry),
    )
    torch.manual_seed(192)
    layer = moe_ep.MoEEpLayer(
        moe_ep.BootstrapConfig(world_size=1, rank=0),
        moe_ep.FleetParams(
            num_experts=8, max_tokens_per_rank=129, token_hidden_size=384
        ),
        moe_ep.MoEWeightPack(
            (torch.randn(8, 384, 384, device="cuda") / 384**0.5).bfloat16(),
            (torch.randn(8, 384, 192, device="cuda") / 192**0.5).bfloat16(),
        ),
        backend=moe_ep.MegaConfig(megakernel=config, quantize_input=True),
    )
    tensors = moe_ep.MoEEpTensors(
        hidden_states=torch.randn(17, 384, device="cuda", dtype=torch.bfloat16),
        topk_ids=torch.arange(17 * 3, device="cuda").view(17, 3) % 8,
        topk_weights=torch.full((17, 3), 1 / 3, device="cuda"),
    )
    try:
        # Skipping the native knob search times only the default Standard knobs.
        with autotune_v2(
            cache_root=str(tmp_path), skip_ops={blackwell.NATIVE_NAMESPACE}
        ):
            winner = layer.tune_workspace(tensors, 128, kernel_variant="inference")
        assert winner.kernel_variant == "inference"
        assert all(getattr(winner, name) is None for name in geometry)
        # The winner allocates. Without knobs an inference workspace takes the
        # Standard geometry, whichever way the layer writes its GenPhase pins.
        layer.create_workspace(
            128, kernel_variant=winner.kernel_variant, knobs=winner.knobs
        )
        standard = layer.create_workspace(64, kernel_variant="inference")
        resolved = standard._backend_workspace.config
        assert tuple(resolved.mma_tiler_mnk) != geometry["mma_tiler_mnk"]
        # The default search times both variants on this layer. A GenPhase
        # winner keeps the pins and a Standard winner has none; either allocates.
        with autotune_v2(
            cache_root=str(tmp_path / "both"), skip_ops={blackwell.NATIVE_NAMESPACE}
        ):
            either = layer.tune_workspace(tensors, 128)
        if either.kernel_variant == "genphase":
            assert all(either.knobs[name] == value for name, value in geometry.items())
        else:
            assert either.kernel_variant == "inference"
            assert all(getattr(either, name) is None for name in geometry)
        layer.create_workspace(
            96, kernel_variant=either.kernel_variant, knobs=either.knobs
        )
    finally:
        layer.destroy()
