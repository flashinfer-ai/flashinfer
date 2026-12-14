"""Blackwell shared-expert configuration and weight preparation contracts."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from flashinfer import moe_ep
from flashinfer.moe_ep.backends.mega.kernel.shared_expert import (
    stage_shared_inputs,
    validate_shared_inputs,
)
from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
from flashinfer.moe_ep.core.validation.common import MoEEpConfigError
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.block_scaled import (
    validate_shared_weights,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.kernel_helpers import (
    quantize_mxfp8_block32,
)


@pytest.mark.parametrize(
    "config_class",
    [
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    ],
)
def test_shared_expert_reaches_native_config(config_class):
    config = config_class(
        256,
        2,
        kernel_variant="genphase",
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    backend = create_mega_kernel(config)
    backend.bind_ep_bootstrap(
        moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    )
    fleet = moe_ep.FleetParams(4, 128, 512)
    native = backend._workspace_config(fleet)
    assert native.shared_expert == config.shared_expert
    assert native.kernel_variant == "genphase"
    assert backend._finalize_mode(fleet) is moe_ep.FinalizeMode.DEFAULT
    assert native != dataclasses.replace(native, shared_expert=None)


@pytest.mark.parametrize("kind", ["mxfp8_e4m3", "mxfp8_e5m2"])
def test_shared_weights_use_same_layout_for_bf16_and_prequantized(kind):
    config = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        128,
        2,
        kernel_variant="genphase",
        shared_expert=moe_ep.Sm100SharedExpertConfig(256, kind=kind),
    )
    backend = create_mega_kernel(config)
    backend.bind_ep_bootstrap(
        moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    )
    fleet = moe_ep.FleetParams(2, 64, 256)
    weight = torch.full((1, 512, 256), 0.25, dtype=torch.bfloat16)
    down = torch.full((1, 256, 256), -0.125, dtype=torch.bfloat16)
    data_dtype = torch.float8_e4m3fn if kind == "mxfp8_e4m3" else torch.float8_e5m2
    q1, s1 = quantize_mxfp8_block32(weight, data_dtype)
    q2, s2 = quantize_mxfp8_block32(down, data_dtype)
    routed_fc1 = torch.ones((2, 256, 256), dtype=torch.bfloat16)
    routed_fc2 = torch.ones((2, 256, 128), dtype=torch.bfloat16)
    prepared = [
        backend.preprocess_weights(
            moe_ep.MoEWeightPack(routed_fc1, routed_fc2, shared_expert=pack), fleet
        )
        for pack in (
            moe_ep.MoEWeightPack(weight, down),
            moe_ep.MoEWeightPack(q1, q2, s1.view(torch.uint8), s2),
        )
    ]
    for weights in prepared:
        assert isinstance(weights, moe_ep.Sm100SharedExpertWeights)
        assert weights[0] is weights.routed[0]
        validate_shared_weights(
            weights.shared, backend._workspace_config(fleet), torch.device("cpu")
        )
    for a, b in zip(prepared[0].shared, prepared[1].shared, strict=True):
        for x, y in zip(a, b, strict=True):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@pytest.mark.parametrize(
    "options",
    [
        {"enable_in_kernel_fc2_reduce": True},
        {"combine_dtype": "mxfp8"},
        {"batch_invariant": True},
        {"finalize_mode": moe_ep.FinalizeMode.NONE},
        {"kernel_name": "sm100_nvfp4_nvfp4_bf16_cutedsl_legacy"},
        {"swiglu_alpha": 1.702, "swiglu_beta": 1.0},
    ],
)
def test_shared_expert_rejects_conflicting_options(options):
    with pytest.raises(ValueError, match="shared_expert"):
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            128,
            2,
            kernel_variant="genphase",
            shared_expert=moe_ep.Sm100SharedExpertConfig(128),
            **options,
        )


def test_shared_expert_requires_compatible_work_id_mode():
    assert moe_ep.Sm100SharedExpertConfig(128).work_id_mode is None
    assert moe_ep.Sm100SharedExpertConfig(
        128, work_id_mode="grid_stride"
    ).work_id_mode == ("grid_stride")
    with pytest.raises(ValueError, match="require grid_stride"):
        moe_ep.Sm100SharedExpertConfig(128, work_id_mode="atomic_counter")


def test_shared_expert_normalizes_uniform_fallback():
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        Sm100GenphaseMoeConfig,
    )

    native = Sm100GenphaseMoeConfig(
        num_total_experts=16,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=128,
        intermediate=128,
        rank=0,
        world_size=2,
        cluster_shape_mn=(4, 1),
        fallback_cluster_shape_mn=(4, 1),
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    assert native.fallback_cluster_shape_mn is None
    with pytest.raises(ValueError, match="requires uniform clusters"):
        dataclasses.replace(native, fallback_cluster_shape_mn=(2, 1))


def test_rejects_missing_prepared_shared_pair(monkeypatch):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources

    config = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        128,
        2,
        kernel_variant="genphase",
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    backend = create_mega_kernel(config)
    bootstrap = moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    backend.bind_ep_bootstrap(bootstrap)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(sources, "validate_standard_weights", lambda *_: None)
    prepared = moe_ep.Sm100SharedExpertWeights(routed=((), ()), shared=None)

    with pytest.raises(ValueError, match="requires prepared shared FC1 and FC2"):
        backend.validate_transformed_weights(
            prepared, bootstrap, moe_ep.FleetParams(2, 128, 256)
        )


@pytest.mark.parametrize("variant", ["inference", "auto"])
def test_shared_expert_requires_genphase(variant):
    with pytest.raises(MoEEpConfigError, match="requires kernel_variant='genphase'"):
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            128,
            2,
            kernel_variant=variant,
            shared_expert=moe_ep.Sm100SharedExpertConfig(128),
        )


@pytest.mark.parametrize("input_rows,scale_rows", [(1, 2), (2, 1)])
def test_shared_staging_checks_rows_on_each_forward(input_rows, scale_rows):
    inputs = moe_ep.MoEEpTensors(
        hidden_states=torch.empty(2, 128, dtype=torch.bfloat16),
        topk_ids=torch.empty(2, 1, dtype=torch.int32),
        topk_weights=torch.empty(2, 1),
        shared_hidden_states=torch.empty(input_rows, 128, dtype=torch.float8_e4m3fn),
        shared_scales=torch.empty(scale_rows, 4, dtype=torch.uint8),
    )
    workspace = SimpleNamespace(
        config=SimpleNamespace(shared_expert=moe_ep.Sm100SharedExpertConfig(128)),
        shared_x=torch.empty(2, 128, dtype=torch.float8_e4m3fn),
    )

    def unexpected_launch(*args):
        pytest.fail("shared inputs should be checked before staging")

    with pytest.raises(MoEEpConfigError, match="match live token rows"):
        stage_shared_inputs(
            inputs,
            workspace,
            quantize_input=True,
            quantize=unexpected_launch,
            block_scales=unexpected_launch,
        )


def test_shared_staging_reuses_padded_routed_scales():
    config = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
        128,
        2,
        kernel_variant="genphase",
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    scales = torch.arange(1, 13, dtype=torch.uint8).reshape(2, 6)
    inputs = moe_ep.MoEEpTensors(
        hidden_states=torch.ones(2, 128, dtype=torch.bfloat16).to(torch.float8_e4m3fn),
        topk_ids=torch.empty(2, 2, dtype=torch.int32),
        topk_weights=torch.empty(2, 2),
        scales=scales,
    )
    workspace = SimpleNamespace(
        config=config,
        shared_x=torch.empty(4, 128, dtype=torch.float8_e4m3fn),
        shared_x_sf_linear=torch.empty(4, 4, dtype=torch.uint8),
        shared_x_sf=torch.empty(4, 4, dtype=torch.uint8),
    )
    validate_shared_inputs(
        config, inputs, moe_ep.FleetParams(2, 4, 128), quantize_input=False
    )

    def unexpected_quantization(*args):
        pytest.fail("packed MXFP8 input should reuse its routed scales")

    stage_shared_inputs(
        inputs,
        workspace,
        quantize_input=False,
        quantize=unexpected_quantization,
        block_scales=lambda scale: scale,
    )
    assert torch.equal(workspace.shared_x_sf[:2], scales[:, :4])
    assert torch.count_nonzero(workspace.shared_x_sf[2:]) == 0
