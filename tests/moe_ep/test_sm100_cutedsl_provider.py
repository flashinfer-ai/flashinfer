"""Provider selection and native Blackwell descriptor compatibility."""

import dataclasses

import pytest
import torch

from flashinfer import moe_ep
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
from flashinfer.moe_ep.shims.cutedsl_internal_wiring import snapshot_revision
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources as native
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
    block_scaled,
    knob_cache,
)


@pytest.mark.parametrize(
    "config_type",
    [
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    ],
)
@pytest.mark.parametrize("variant", ["inference", "genphase", "auto"])
def test_blackwell_native_provider(config_type, variant, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = config_type(intermediate_size=2304, top_k=6)
    internal = dataclasses.replace(
        config,
        kernel_name=config.kernel_name + "_internal",
        kernel_variant=variant,
        knobs="auto" if variant == "auto" else None,
    )
    bootstrap = moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    fleet = moe_ep.FleetParams(
        num_experts=416, token_hidden_size=5120, max_tokens_per_rank=128
    )
    backend = create_mega_kernel(internal)
    backend.bind_ep_bootstrap(bootstrap)
    if variant == "auto":
        assert backend._backend("inference")._resolve_workspace_config(
            fleet
        ).provider == ("cutedsl_internal")
        backend = backend._backend("genphase")
    assert backend._resolve_workspace_config(fleet).provider == "cutedsl_internal"


@pytest.mark.parametrize(
    "workspace_type,config_type",
    [
        (native.Sm100BlockScaledSymmBuffer, native.Sm100BlockScaledMoeConfig),
        (native.Sm100GenphaseSymmBuffer, native.Sm100GenphaseMoeConfig),
    ],
)
def test_blackwell_descriptors_and_cache_provider(
    workspace_type, config_type, monkeypatch
):
    pytest.importorskip("cutlass")
    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster: 148 // cluster
    )
    config = config_type(
        num_total_experts=416,
        max_tokens_per_rank=128,
        num_topk=6,
        hidden=5120,
        intermediate=2304,
        rank=0,
        world_size=2,
    )
    internal = dataclasses.replace(config, provider="cutedsl_internal")
    default_kernel = workspace_type._build_kernel(config)
    internal_kernel = workspace_type._build_kernel(internal)
    assert ".cutedsl_megamoe." in type(default_kernel).__module__
    assert ".cutedsl_internal." in type(internal_kernel).__module__
    workspace = object.__new__(workspace_type)
    workspace.config = internal
    workspace._symmetric_base = 0
    workspace._peer_offsets = (0, 1)
    assert ".cutedsl_internal." in type(workspace._peer_mapper()).__module__

    operand = object()
    for name in (
        "x",
        "x_sf",
        "topk_idx",
        "topk_weights",
        "output_activation",
        "local_workspace",
        "shared_workspace",
    ):
        setattr(workspace, name, operand)
    workspace.tmp_workspace = None
    workspace.num_valid_tokens = None
    workspace.fc1_activation_per_token_scale = None
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(block_scaled, "_cu_stream", lambda stream: stream)
    monkeypatch.setattr(block_scaled, "_to_cute_ptr", lambda data: data)
    monkeypatch.setattr(
        block_scaled, "_to_cute", lambda data, assumed_align=16: (data, assumed_align)
    )
    weight = (operand, operand)
    output_alignment = 32 if internal.kernel_variant == "genphase" else 16
    assert workspace._runtime_kwargs(weight, weight)["output_activation"] == (
        operand,
        output_alignment,
    )
    workspace.config = config
    assert workspace._runtime_kwargs(weight, weight)["output_activation"] == (
        operand,
        16,
    )
    default_key = knob_cache._key(config, device="test")
    internal_key = knob_cache._key(internal, device="test")
    assert "provider" not in default_key["problem"]
    assert internal_key == {
        **default_key,
        "problem": {
            **default_key["problem"],
            "provider": "cutedsl_internal",
            "provider_revision": snapshot_revision(),
        },
    }


def test_internal_blackwell_genphase_geometry_and_scratch():
    config = native.Sm100GenphaseMoeConfig(
        num_total_experts=416,
        max_tokens_per_rank=128,
        num_topk=6,
        hidden=5120,
        intermediate=2304,
        rank=0,
        world_size=2,
        provider="cutedsl_internal",
    )
    candidates = native.sm100_genphase_candidates(config, sm_count=148, live_tokens=1)
    assert {candidate["mma_tiler_mnk"] for candidate in candidates} == {(256, 128, 128)}
    assert {candidate["cluster_shape_mn"] for candidate in candidates} == {(4, 1)}
    with pytest.raises(ValueError, match="does not support shared scratch"):
        native.Sm100GenphaseSymmBuffer._build_kernel(config, separate_tmp=True)


@pytest.mark.parametrize(
    "config_type",
    [
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
    ],
)
def test_internal_blackwell_shared_expert_requires_genphase(config_type, monkeypatch):
    """Only the GenPhase kernel of the internal provider fuses a shared expert."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        block_scaled, "_max_active_clusters", lambda cluster: 148 // cluster
    )
    config = config_type(256, 2, shared_expert=moe_ep.Sm100SharedExpertConfig(128))
    config = dataclasses.replace(
        config, kernel_name=config.kernel_name + "_internal", kernel_variant="genphase"
    )
    bootstrap = moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    fleet = moe_ep.FleetParams(4, 128, 512)

    def attach(backend):
        backend.bind_ep_bootstrap(bootstrap)
        return backend

    unsupported = "Standard does not support a shared expert"
    standard = dataclasses.replace(config, kernel_variant="inference")
    with pytest.raises(ValueError, match=unsupported):
        attach(create_mega_kernel(standard))._workspace_config(fleet)
    automatic = dataclasses.replace(config, kernel_variant="auto", knobs="auto")
    with pytest.raises(MoEEpConfigError, match=unsupported):
        attach(create_mega_kernel(automatic))._eligible(fleet)

    # tune_workspace() on a GenPhase layer selects its candidates the same way.
    genphase = attach(create_mega_kernel(config))
    for request in ("auto", "inference"):
        tuner = attach(genphase.workspace_tuning_backend(config, request))
        with pytest.raises(MoEEpConfigError, match=unsupported):
            tuner._eligible(fleet, request)

    pytest.importorskip("cutlass")
    tuner = attach(genphase.workspace_tuning_backend(config, "genphase"))
    eligible = tuner._eligible(fleet, "genphase")
    assert set(eligible) == {"genphase"}
    assert eligible["genphase"].provider == "cutedsl_internal"
    assert eligible["genphase"].shared_expert == config.shared_expert
    kernel = native.Sm100GenphaseSymmBuffer._build_kernel(eligible["genphase"])
    assert ".cutedsl_internal." in type(kernel).__module__
    assert kernel.shared_expert


def test_outer_selection_admits_both_blackwell_providers(monkeypatch):
    from types import SimpleNamespace

    from flashinfer.moe_ep.backends.mega.kernel.sm100 import standard_cutedsl
    from flashinfer.moe_ep.modes import auto_layer

    device = torch.device("cuda", 0)

    class Weights:
        w13 = SimpleNamespace(
            dtype=torch.bfloat16, device=device, ndim=3, shape=(4, 512, 512)
        )
        w2 = SimpleNamespace(
            dtype=torch.bfloat16, device=device, ndim=3, shape=(4, 512, 256)
        )

    class Prototype:
        def __init__(self, bootstrap, fleet, weights, config):
            self._kernel = create_mega_kernel(config.megakernel)
            self._kernel.bind_ep_bootstrap(bootstrap)

        def destroy(self):
            pass

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Blackwell")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(auto_layer, "_collect_metadata", lambda: {})
    monkeypatch.setattr(auto_layer, "ensure_moe_ep_cuda_device", lambda _: None)
    monkeypatch.setattr(auto_layer, "UnquantizedMoEWeights", Weights)
    monkeypatch.setattr(auto_layer, "validate_fleet_weights", lambda *_: None)
    monkeypatch.setattr(auto_layer, "MoEEpMegaLayer", Prototype)
    monkeypatch.setattr(standard_cutedsl, "validate_mega_arch", lambda: None)
    monkeypatch.setattr(
        standard_cutedsl.StandardNvfp4Backend,
        "ep_weight_pack",
        lambda self, weights: weights,
    )

    config = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=256, top_k=2
    )
    internal = dataclasses.replace(config, kernel_name=config.kernel_name + "_internal")
    layer = auto_layer.MoEEpAutoLayer(
        moe_ep.BootstrapConfig(1, 0, auto_bootstrap=False),
        moe_ep.FleetParams(4, 128, 512),
        Weights(),
        moe_ep.AutoConfig(tuple(map(moe_ep.MegaConfig, (config, internal)))),
    )
    try:
        assert layer.rejected_candidates == {}
        assert set(layer._prototypes) == {0, 1}
        revisions = layer._mega_revisions[0]
        assert revisions["1"]["revision"] == (
            revisions["0"]["revision"] + "-internal-" + snapshot_revision()
        )
    finally:
        layer.destroy()
