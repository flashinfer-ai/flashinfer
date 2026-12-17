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


def _e4m3_round_trip(tensor):
    """Quantize to MXFP8 E4M3 along the last dimension and dequantize to FP32."""
    data, scale = quantize_mxfp8_block32(tensor.float(), torch.float8_e4m3fn)
    exponent = scale.view(torch.uint8).int() - 127
    return torch.ldexp(data.float(), exponent.repeat_interleave(32, dim=-1))


def _shared_ffn(x, w13, w2):
    """Evaluate the gate-first SwiGLU FFN with the kernel's E4M3 quantization.

    The input, both weights and the FC1 output are quantized to E4M3, and the
    result is rounded to BF16.
    """
    hidden = _e4m3_round_trip(x) @ _e4m3_round_trip(w13[0]).T
    gate, up = hidden.chunk(2, dim=-1)
    activation = _e4m3_round_trip(torch.nn.functional.silu(gate) * up)
    return (activation @ _e4m3_round_trip(w2[0]).T).bfloat16().float()


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2"])
@pytest.mark.parametrize("quantize_input", [True, False])
def test_genphase_shared_expert_layer(kind, quantize_input, monkeypatch):
    """The fused layer adds the shared FFN to routed, masked and replayed rows."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires SM100/103")
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources as pkg

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    rows, experts, top_k, hidden, shared_intermediate = 17, 8, 3, 384, 256
    intermediate = 256 if kind == "mxfp4_mxfp8" else 192
    options = dict(
        intermediate_size=intermediate,
        top_k=top_k,
        kernel_variant="genphase",
        shared_expert=moe_ep.Sm100SharedExpertConfig(shared_intermediate),
    )
    if kind == "nvfp4":
        kernel_config = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(**options)
    else:
        kernel_config = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            kind=kind, **options
        )

    def weight(*shape):
        return (torch.randn(*shape, device="cuda") / shape[-1] ** 0.5).bfloat16()

    torch.manual_seed(192)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(rows * top_k, device="cuda").view(rows, top_k) % experts
    shared_w13 = weight(1, 2 * shared_intermediate, hidden)
    shared_w2 = weight(1, hidden, shared_intermediate)
    weights = moe_ep.MoEWeightPack(
        weight(experts, 2 * intermediate, hidden),
        weight(experts, hidden, intermediate),
        shared_expert=moe_ep.MoEWeightPack(shared_w13, shared_w2),
    )
    layer = moe_ep.MoEEpLayer(
        moe_ep.BootstrapConfig(world_size=1, rank=0),
        moe_ep.FleetParams(
            num_experts=experts, max_tokens_per_rank=129, token_hidden_size=hidden
        ),
        weights,
        backend=moe_ep.MegaConfig(
            megakernel=kernel_config, quantize_input=quantize_input
        ),
    )
    tensors = moe_ep.MoEEpTensors(
        hidden_states=x,
        topk_ids=ids.clone(),
        topk_weights=torch.full((rows, top_k), 1 / top_k, device="cuda"),
    )
    graph = None
    try:
        if not quantize_input:
            if kind == "nvfp4":
                tensors.hidden_states, tensors.scales = pkg.quantize_nvfp4_block16(
                    x.float()
                )
            else:
                tensors.hidden_states, tensors.scales = pkg.quantize_mxfp8_block32(
                    x.float(),
                    torch.float8_e5m2 if kind == "mxfp8_e5m2" else torch.float8_e4m3fn,
                )
            # E4M3 routed activations also feed the E4M3 shared expert; the
            # other routed formats need a separate shared input.
            if kind in ("nvfp4", "mxfp8_e5m2"):
                tensors.shared_hidden_states = x
        layer.warmup(tensors)
        workspace = layer._ensure_workspace()
        shared_only = _shared_ffn(x, shared_w13, shared_w2)

        def check(output, masked):
            indices, expected = pkg.sampled_reference(
                workspace, *layer._transformed, rows, sample_size=rows
            )
            assert pkg.output_error(output, indices, expected) < 0.025
            if masked:
                # With every route masked the output is the shared FFN alone.
                # The reference quantizes in the test, so it checks the staged
                # input and weights without the workspace or sampled oracle.
                # The bound is nonzero because FP32 summation order differs.
                error = (output[:rows].float() - shared_only).norm()
                assert float(error / shared_only.norm()) < 1e-3

        check(layer.forward(tensors), False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer.forward(tensors, return_workspace_view=True)
        for masked in (True, False, True, False):
            tensors.topk_ids.fill_(-1) if masked else tensors.topk_ids.copy_(ids)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            check(output, masked)
    finally:
        if graph is not None:
            graph.reset()
        layer.destroy()
