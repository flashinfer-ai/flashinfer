"""Blackwell shared-expert configuration and weight preparation contracts."""

import contextlib
import dataclasses
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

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
    swizzled_flat_sf_size,
)


@pytest.mark.parametrize(
    "config_class",
    [
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
        moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig,
    ],
)
@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_shared_expert_reaches_native_config(config_class, variant):
    config = config_class(
        256,
        2,
        kernel_variant=variant,
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    backend = create_mega_kernel(config)
    backend.bind_ep_bootstrap(
        moe_ep.BootstrapConfig(world_size=1, rank=0, auto_bootstrap=False)
    )
    fleet = moe_ep.FleetParams(4, 128, 512)
    native = backend._workspace_config(fleet)
    assert native.shared_expert == config.shared_expert
    assert native.kernel_variant == variant
    assert backend._finalize_mode(fleet) is moe_ep.FinalizeMode.DEFAULT
    assert native != dataclasses.replace(native, shared_expert=None)
    if variant == "inference":
        # The fused shared tiles need a non-overlapping tile and the epilogue
        # token-return path.
        assert native.resolved_mma_tiler_mnk[1] in (64, 128)
        assert native.token_back_mode == "epi_warps"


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
@pytest.mark.parametrize("variant", ["inference", "genphase"])
def test_shared_expert_rejects_conflicting_options(options, variant):
    with pytest.raises(ValueError, match="shared_expert"):
        moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
            128,
            2,
            kernel_variant=variant,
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


@pytest.mark.parametrize("variant", ["inference", "genphase", "auto"])
def test_shared_expert_accepts_every_variant(variant):
    config = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        128,
        2,
        kernel_variant=variant,
        knobs="auto" if variant == "auto" else None,
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    assert create_mega_kernel(config).supports_shared_expert


@pytest.mark.parametrize(
    "knobs,message",
    [({"token_back_mode": "standalone_warps"}, "epi_warps")],
)
def test_standard_shared_expert_rejects_unsupported_native_knobs(knobs, message):
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        Sm100BlockScaledMoeConfig,
    )

    native = Sm100BlockScaledMoeConfig(
        num_total_experts=16,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=128,
        intermediate=128,
        rank=0,
        world_size=2,
        mma_tiler_mnk=(256, 128, 128),
        cluster_shape_mn=(2, 1),
        token_back_mode="epi_warps",
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(native, **knobs)


def test_standard_shared_expert_tuning_candidates_are_admissible():
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
        Sm100BlockScaledMoeConfig,
    )
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.tuning import (
        sm100_standard_candidates,
    )

    native = Sm100BlockScaledMoeConfig(
        num_total_experts=16,
        max_tokens_per_rank=128,
        num_topk=2,
        hidden=128,
        intermediate=128,
        rank=0,
        world_size=2,
        mma_tiler_mnk=(256, 128, 128),
        cluster_shape_mn=(2, 1),
        token_back_mode="epi_warps",
        shared_expert=moe_ep.Sm100SharedExpertConfig(128),
    )
    candidates = sm100_standard_candidates(native)
    # The fused layer searches the routed-only layer's whole space.
    assert candidates == sm100_standard_candidates(
        dataclasses.replace(native, shared_expert=None)
    )
    assert any(knobs["mma_tiler_mnk"][1] == 256 for knobs in candidates)
    assert any(knobs["fallback_cluster_shape_mn"] == (2, 1) for knobs in candidates)
    for knobs in candidates:
        assert knobs["token_back_mode"] == "epi_warps"
        dataclasses.replace(native, **knobs)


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


def _mxfp8_round_trip(tensor, dtype):
    """Quantize to MXFP8 along the last dimension and dequantize to FP32."""
    data, scale = quantize_mxfp8_block32(tensor.float(), dtype)
    exponent = scale.view(torch.uint8).int() - 127
    return torch.ldexp(data.float(), exponent.repeat_interleave(32, dim=-1))


def _shared_ffn(x, w13, w2, gate_up_clamp=None, dtype=torch.float8_e4m3fn):
    """Evaluate the gate-first SwiGLU FFN with the kernel's MXFP8 quantization.

    The input, both weights and the FC1 output are quantized to ``dtype``, and
    the result is rounded to BF16. ``gate_up_clamp`` limits the gate from above
    and the up projection on both sides before the activation.
    """
    hidden = _mxfp8_round_trip(x, dtype) @ _mxfp8_round_trip(w13[0], dtype).T
    gate, up = hidden.chunk(2, dim=-1)
    if gate_up_clamp is not None:
        gate = gate.clamp(max=gate_up_clamp)
        up = up.clamp(min=-gate_up_clamp, max=gate_up_clamp)
    activation = _mxfp8_round_trip(torch.nn.functional.silu(gate) * up, dtype)
    return (activation @ _mxfp8_round_trip(w2[0], dtype).T).bfloat16().float()


def _require_blackwell():
    if not torch.cuda.is_available():
        pytest.skip("requires SM100/103")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/103")


def _run_shared_layer(
    kind,
    quantize_input,
    variant,
    monkeypatch,
    corrupt=None,
    tune=False,
    knobs=None,
    rows=17,
    gate_up_clamp=None,
    reference_clamp=True,
    tune_workspace=None,
    shared_kind="mxfp8_e4m3",
    shared_prequantized=False,
):
    """Run the fused layer eagerly and under graph replay with masked routes.

    Returns the largest relative L2 error of the all-masked output against the
    shared FFN evaluated with the uncorrupted weights. ``corrupt`` names a
    shared weight ("w13" or "w2") that the layer receives scaled by 1.01; the
    sampled oracle then still agrees with the kernel, so only the independent
    FFN reference can detect the fault.

    Under ``torchrun`` every rank runs the same case with eight local experts,
    and errors are reduced over ranks before any assertion.

    With ``tune`` the configuration first goes through the startup search
    (``knobs="auto"``), and the checks run on a layer built from its winner.
    ``knobs`` fixes the native launch instead, and ``rows`` sets the live rows
    per rank.

    ``gate_up_clamp`` configures the routed activation clamp, which the shared
    FFN also applies. With ``reference_clamp=False`` the FFN reference leaves
    it out, so the returned error shows whether the clamp changes the output.

    ``tune_workspace`` names the ``kernel_variant`` passed to
    ``layer.tune_workspace`` ("default" omits the argument). The checks then
    run on a workspace created from the returned variant and knobs.

    ``shared_kind`` selects the shared FFN's MXFP8 format. With
    ``shared_prequantized`` the caller passes a shared input drawn separately
    from the routed rows, in that format with its scales, and the FFN
    reference uses those rows.
    """
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources as pkg

    rank, world = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    if world == 1:
        monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    experts, top_k, hidden, shared_intermediate = 8 * world, 3, 384, 256
    intermediate = 256 if kind == "mxfp4_mxfp8" else 192
    options = dict(
        intermediate_size=intermediate,
        top_k=top_k,
        kernel_variant=variant,
        knobs="auto" if tune else knobs,
        gate_up_clamp=gate_up_clamp,
        shared_expert=moe_ep.Sm100SharedExpertConfig(
            shared_intermediate, kind=shared_kind
        ),
    )
    shared_dtype = (
        torch.float8_e5m2 if shared_kind == "mxfp8_e5m2" else torch.float8_e4m3fn
    )
    if kind == "nvfp4":
        kernel_config = moe_ep.Sm100_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(**options)
    else:
        kernel_config = moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
            kind=kind, **options
        )

    def weight(*shape):
        return (torch.randn(*shape, device="cuda") / shape[-1] ** 0.5).bfloat16()

    def worst(value):
        value = torch.tensor(value, device="cuda")
        if world > 1:
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return value.item()

    # The shared expert is replicated: every rank draws the same weights.
    torch.manual_seed(192)
    shared_w13 = weight(1, 2 * shared_intermediate, hidden)
    shared_w2 = weight(1, hidden, shared_intermediate)
    torch.manual_seed(193 + rank)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    ids = (
        torch.arange(rows * top_k, device="cuda").view(rows, top_k) + rank * 5
    ) % experts
    layer_w13 = shared_w13 * 1.01 if corrupt == "w13" else shared_w13
    layer_w2 = shared_w2 * 1.01 if corrupt == "w2" else shared_w2
    weights = moe_ep.MoEWeightPack(
        weight(8, 2 * intermediate, hidden),
        weight(8, hidden, intermediate),
        shared_expert=moe_ep.MoEWeightPack(layer_w13, layer_w2),
    )
    tensors = moe_ep.MoEEpTensors(
        hidden_states=x,
        topk_ids=ids.clone(),
        topk_weights=torch.full((rows, top_k), 1 / top_k, device="cuda"),
    )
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
    shared_x = x
    if shared_prequantized:
        # These rows differ from the routed input, so a shared FFN that read
        # the routed rows instead would fail the FFN reference.
        shared_x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
        tensors.shared_hidden_states, tensors.shared_scales = (
            pkg.quantize_mxfp8_block32(shared_x.float(), shared_dtype)
        )

    def make_layer(config):
        return moe_ep.MoEEpLayer(
            moe_ep.BootstrapConfig(world_size=world, rank=rank),
            moe_ep.FleetParams(
                num_experts=experts,
                max_tokens_per_rank=max(129, rows),
                token_hidden_size=hidden,
            ),
            weights,
            backend=moe_ep.MegaConfig(megakernel=config, quantize_input=quantize_input),
        )

    @contextlib.contextmanager
    def searching():
        import flashinfer
        from flashinfer.autotune_cache import MeasurementPolicy
        from flashinfer.autotuner import AutoTuner

        # A winner left in memory by an earlier search would skip this one.
        AutoTuner.get().clear_cache()
        with (
            flashinfer.autotune_v2(
                persistent_cache=False,
                measurement_policy=MeasurementPolicy(
                    execution_mode="cuda_graph", cold_l2=False
                ),
            ),
            flashinfer.autotune(cuda_graph_profile_replays=3),
        ):
            yield

    if tune:
        search = make_layer(kernel_config)
        try:
            with searching():
                search.warmup(tensors)
            kernel_config = search.get_tuned_config()
        finally:
            search.destroy()
        assert kernel_config.shared_expert == options["shared_expert"]
        assert isinstance(kernel_config.knobs, dict)
        if variant != "auto":
            assert kernel_config.kernel_variant == variant
        variant = kernel_config.kernel_variant
        assert variant in ("inference", "genphase")
    layer = make_layer(kernel_config)
    graph = None
    masked_errors = []
    try:
        if tune_workspace is not None:
            capacity = layer._fleet_params.max_tokens_per_rank
            request = (
                {}
                if tune_workspace == "default"
                else {"kernel_variant": tune_workspace}
            )
            with searching():
                winner = layer.tune_workspace(tensors, capacity, **request)
            assert winner.shared_expert == options["shared_expert"]
            assert winner.gate_up_clamp == gate_up_clamp
            assert isinstance(winner.knobs, dict)
            if tune_workspace != "default":
                assert winner.kernel_variant == tune_workspace
            variant = winner.kernel_variant
            # At the layer's capacity this handle is the default workspace.
            layer.create_workspace(
                capacity, kernel_variant=winner.kernel_variant, knobs=winner.knobs
            )
        layer.warmup(tensors)
        workspace = layer._resolve_workspace(None)[1]
        assert workspace.config.kernel_variant == variant
        assert workspace.kernel.shared_expert
        shared_only = _shared_ffn(
            shared_x,
            shared_w13,
            shared_w2,
            gate_up_clamp if reference_clamp else None,
            shared_dtype,
        )

        def check(output, masked):
            indices, expected = pkg.sampled_reference(
                workspace, *layer._transformed, rows, sample_size=rows
            )
            assert worst(pkg.output_error(output, indices, expected)) < 0.025
            if masked:
                # With every route masked the output is the shared FFN alone.
                # The reference quantizes in the test, so it checks the staged
                # input and weights without the workspace or sampled oracle.
                error = (output[:rows].float() - shared_only).norm()
                masked_errors.append(worst(float(error / shared_only.norm())))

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
    assert len(masked_errors) == 2
    return max(masked_errors)


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("variant", ["genphase", "inference"])
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2"])
@pytest.mark.parametrize("quantize_input", [True, False])
def test_shared_expert_layer(kind, quantize_input, variant, monkeypatch):
    """The fused layer adds the shared FFN to routed, masked and replayed rows."""
    _require_blackwell()
    # The bound is nonzero because FP32 summation order differs.
    assert _run_shared_layer(kind, quantize_input, variant, monkeypatch) < 1e-3


_WIDE_STANDARD_KNOBS = {
    "n256-mixed": dict(
        mma_tiler_mnk=(256, 256, 128),
        cluster_shape_mn=(4, 1),
        fallback_cluster_shape_mn=(2, 1),
        schedule_policy=("phase_interleave", None),
        work_id_mode="atomic_counter",
        fc2_use_bulk=True,
        fc2_tma_stages=2,
    ),
    "n256-uniform": dict(
        mma_tiler_mnk=(256, 256, 128),
        cluster_shape_mn=(2, 1),
        schedule_policy=("grouped", None),
        work_id_mode="grid_stride",
    ),
    "n128-mixed": dict(
        mma_tiler_mnk=(256, 128, 128),
        cluster_shape_mn=(4, 1),
        fallback_cluster_shape_mn=(2, 1),
        schedule_policy=("phase_interleave", None),
        work_id_mode="atomic_counter",
    ),
}


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("launch", sorted(_WIDE_STANDARD_KNOBS))
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2"])
@pytest.mark.parametrize("rows", [17, 733])
def test_standard_shared_expert_wide_launch(kind, launch, rows, monkeypatch):
    """Standard fuses the shared FFN at N256 and under preferred and fallback clusters.

    733 rows give every routed expert and the shared expert full and partial
    N256 tiles, so both accumulator stages and every subtile order are read.
    """
    _require_blackwell()
    knobs = dict(_WIDE_STANDARD_KNOBS[launch], token_back_mode="epi_warps")
    error = _run_shared_layer(
        kind, True, "inference", monkeypatch, knobs=knobs, rows=rows
    )
    assert error < 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("launch", ["n256-mixed", "n256-uniform"])
def test_standard_shared_expert_wide_launch_detects_wrong_shared_weight(
    launch, monkeypatch
):
    """The N256 launches fail the reference when a shared weight is one percent off."""
    _require_blackwell()
    knobs = dict(_WIDE_STANDARD_KNOBS[launch], token_back_mode="epi_warps")
    error = _run_shared_layer(
        "mxfp8_e4m3",
        True,
        "inference",
        monkeypatch,
        corrupt="w2",
        knobs=knobs,
        rows=733,
    )
    assert error > 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("launch", ["default", "n256-mixed", "genphase"])
def test_shared_expert_runs_live_rows_only(launch, monkeypatch):
    """The kernel runs the shared FFN on the staged rows of a larger workspace.

    One layer with capacity 1,024 takes 733, 17, 300 and 1 rows in turn. Each
    output matches the routed reference and, with every route masked, the
    shared FFN alone. Shared output rows past the last live token tile keep a
    sentinel written before the launch, which a capacity-wide shared pass
    would overwrite, and so do output rows past the staged ones, which a
    capacity-wide reduce would overwrite.
    """
    _require_blackwell()
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources as pkg

    rank, world = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    if world == 1:
        monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    capacity, experts, top_k, hidden, intermediate = 1024, 8 * world, 3, 384, 256
    knobs = None
    variant = "genphase" if launch == "genphase" else "inference"
    if launch == "n256-mixed":
        knobs = dict(_WIDE_STANDARD_KNOBS[launch], token_back_mode="epi_warps")

    def weight(*shape):
        return (torch.randn(*shape, device="cuda") / shape[-1] ** 0.5).bfloat16()

    def worst(value):
        value = torch.tensor(float(value), device="cuda")
        if world > 1:
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return value.item()

    torch.manual_seed(292)
    shared_w13 = weight(1, 2 * intermediate, hidden)
    shared_w2 = weight(1, hidden, intermediate)
    torch.manual_seed(293 + rank)
    weights = moe_ep.MoEWeightPack(
        weight(8, 2 * intermediate, hidden),
        weight(8, hidden, intermediate),
        shared_expert=moe_ep.MoEWeightPack(shared_w13, shared_w2),
    )
    layer = moe_ep.MoEEpLayer(
        moe_ep.BootstrapConfig(world_size=world, rank=rank),
        moe_ep.FleetParams(
            num_experts=experts, max_tokens_per_rank=capacity, token_hidden_size=hidden
        ),
        weights,
        backend=moe_ep.MegaConfig(
            megakernel=moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                kind="mxfp8_e4m3",
                intermediate_size=intermediate,
                top_k=top_k,
                kernel_variant=variant,
                knobs=knobs,
                shared_expert=moe_ep.Sm100SharedExpertConfig(intermediate),
            ),
            quantize_input=True,
        ),
    )
    sentinel = 4096.0  # exact in BF16
    failures = []
    try:
        for step, rows in enumerate((733, 17, 300, 1)):
            x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
            ids = (
                torch.arange(rows * top_k, device="cuda").view(rows, top_k) + rank * 5
            ) % experts
            tensors = moe_ep.MoEEpTensors(
                hidden_states=x,
                topk_ids=ids.clone(),
                topk_weights=torch.full((rows, top_k), 1 / top_k, device="cuda"),
            )
            if step == 0:
                layer.warmup(tensors)
            workspace = layer._ensure_workspace()
            assert workspace.kernel.supports_shared_execution_rows
            tile_n = workspace.config.resolved_mma_tiler_mnk[1]
            live_end = -(-rows // tile_n) * tile_n
            assert live_end < capacity
            for masked in (False, True):
                if masked:
                    tensors.topk_ids.fill_(-1)
                workspace.shared_output.fill_(sentinel)
                workspace.output_activation.fill_(sentinel)
                # NaN bytes in the rows that are not staged must not reach a live row.
                staged = workspace.shared_staging_rows(rows)
                assert rows <= staged < capacity
                workspace.shared_x[staged:].view(torch.uint8).fill_(0x7F)
                scale_columns = workspace.shared_x_sf_linear.shape[1]
                workspace.shared_x_sf.view(torch.uint8)[
                    swizzled_flat_sf_size(staged, scale_columns) :
                ].fill_(0xFF)
                output = layer.forward(tensors)
                torch.cuda.synchronize()
                indices, expected = pkg.sampled_reference(
                    workspace, *layer._transformed, rows, sample_size=rows
                )
                reference = worst(pkg.output_error(output, indices, expected))
                shared_only = _shared_ffn(x, shared_w13, shared_w2)
                alone = worst(
                    (output[:rows].float() - shared_only).norm() / shared_only.norm()
                )
                untouched = worst(
                    (workspace.shared_output[live_end:].float() != sentinel).sum()
                )
                unreduced = worst(
                    (workspace.output_activation[rows:].float() != sentinel).sum()
                )
                written = worst(
                    (workspace.shared_output[:rows].float() == sentinel)
                    .all(dim=-1)
                    .sum()
                )
                if (
                    reference >= 0.025
                    or (masked and alone >= 1e-3)
                    or untouched != 0
                    or unreduced != 0
                    or written != 0
                ):
                    failures.append(
                        (rows, masked, reference, alone, untouched, unreduced, written)
                    )
    finally:
        layer.destroy()
    assert not failures, failures


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("variant", ["genphase", "inference"])
@pytest.mark.parametrize("corrupt", ["w13", "w2"])
def test_shared_expert_reference_detects_wrong_shared_weight(
    corrupt, variant, monkeypatch
):
    """A one percent error in either shared weight exceeds the reference bound."""
    _require_blackwell()
    error = _run_shared_layer("mxfp8_e4m3", True, variant, monkeypatch, corrupt=corrupt)
    assert error > 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("variant", ["genphase", "inference"])
@pytest.mark.parametrize(
    "kind,quantize_input,shared_kind,shared_prequantized",
    [
        ("mxfp4_mxfp8", True, "mxfp8_e5m2", False),
        ("mxfp8_e4m3", True, "mxfp8_e5m2", True),
        ("nvfp4", False, "mxfp8_e4m3", True),
    ],
)
def test_shared_expert_formats(
    kind, quantize_input, shared_kind, shared_prequantized, variant, monkeypatch
):
    """The shared FFN runs in E5M2 and reads MXFP8 rows quantized by the caller."""
    _require_blackwell()
    error = _run_shared_layer(
        kind,
        quantize_input,
        variant,
        monkeypatch,
        shared_kind=shared_kind,
        shared_prequantized=shared_prequantized,
    )
    assert error < 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("variant", ["genphase", "inference"])
@pytest.mark.parametrize("kind", ["nvfp4", "mxfp4_mxfp8", "mxfp8_e4m3", "mxfp8_e5m2"])
def test_shared_expert_applies_gate_up_clamp(kind, variant, monkeypatch):
    """The shared FFN applies the routed ``gate_up_clamp``.

    The clamp of 0.5 changes most shared FC1 outputs of these operands.
    """
    _require_blackwell()
    error = _run_shared_layer(kind, True, variant, monkeypatch, gate_up_clamp=0.5)
    assert error < 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("variant", ["genphase", "inference"])
def test_shared_expert_reference_detects_missing_clamp(variant, monkeypatch):
    """An FFN reference without the clamp is far from the clamped shared output."""
    _require_blackwell()
    error = _run_shared_layer(
        "mxfp8_e4m3",
        True,
        variant,
        monkeypatch,
        gate_up_clamp=0.5,
        reference_clamp=False,
    )
    assert error > 0.5


@pytest.mark.arch_blackwell
@pytest.mark.parametrize(
    "variants",
    [("inference",) * 3, ("genphase",) * 3, ("genphase", "inference", "inference")],
    ids=["inference", "genphase", "mixed"],
)
def test_shared_expert_scratch_group(variants, monkeypatch):
    """Workspaces that share scratch keep separate shared-expert buffers.

    Three capacities of one layer are captured and replayed out of order. Every
    output has the bits of a separately allocated workspace of the same
    capacity and variant, and with every route masked it is the shared FFN
    alone, under the clamp that serving configures.
    """
    _require_blackwell()
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe import sources as pkg

    rank, world = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    if world == 1:
        monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setenv("FLASHINFER_MOE_EP_KNOB_CACHE", "off")
    experts, top_k, hidden, intermediate, clamp = 8 * world, 3, 384, 256, 0.5
    capacities, live_rows = (64, 128, 256), (32, 72, 144)

    def weight(*shape):
        return (torch.randn(*shape, device="cuda") / shape[-1] ** 0.5).bfloat16()

    def worst(value):
        value = torch.tensor(float(value), device="cuda")
        if world > 1:
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return value.item()

    torch.manual_seed(392)
    shared_w13 = weight(1, 2 * intermediate, hidden)
    shared_w2 = weight(1, hidden, intermediate)
    torch.manual_seed(393 + rank)
    weights = moe_ep.MoEWeightPack(
        weight(8, 2 * intermediate, hidden),
        weight(8, hidden, intermediate),
        shared_expert=moe_ep.MoEWeightPack(shared_w13, shared_w2),
    )

    def make_layer():
        return moe_ep.MoEEpLayer(
            moe_ep.BootstrapConfig(world_size=world, rank=rank),
            moe_ep.FleetParams(
                num_experts=experts,
                max_tokens_per_rank=capacities[-1],
                token_hidden_size=hidden,
            ),
            weights,
            backend=moe_ep.MegaConfig(
                megakernel=moe_ep.Sm100_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig(
                    kind="mxfp4_mxfp8",
                    intermediate_size=intermediate,
                    top_k=top_k,
                    gate_up_clamp=clamp,
                    shared_expert=moe_ep.Sm100SharedExpertConfig(intermediate),
                ),
                quantize_input=True,
            ),
        )

    profiles = [
        dict(max_tokens_per_rank=capacity, kernel_variant=variant)
        for capacity, variant in zip(capacities, variants, strict=True)
    ]
    batches, graphs, outputs = [], [], []
    for rows in live_rows:
        x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
        ids = (
            torch.arange(rows * top_k, device="cuda").view(rows, top_k) + rank * 5
        ) % experts
        tensors = moe_ep.MoEEpTensors(
            hidden_states=x,
            topk_ids=ids.clone(),
            topk_weights=torch.full((rows, top_k), 1 / top_k, device="cuda"),
        )
        batches.append((x, ids, tensors))
    separate, grouped = make_layer(), make_layer()
    different, routed, alone = 0.0, 0.0, 0.0
    try:
        baseline = [separate.create_workspace(**profile) for profile in profiles]
        members = grouped.create_workspace_group(profiles)
        scratch = [grouped._resolve_workspace(member)[1] for member in members]
        assert tuple(w.config.kernel_variant for w in scratch) == variants
        assert len({w.tmp_workspace.data_ptr() for w in scratch}) == 1
        for name in ("shared_x", "shared_x_sf", "shared_output"):
            assert len({getattr(w, name).data_ptr() for w in scratch}) == 3
        for (_, _, tensors), ordinary, member in zip(
            batches, baseline, members, strict=True
        ):
            separate.warmup(tensors, workspace=ordinary)
            grouped.warmup(tensors, workspace=member)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs.append(grouped.forward(tensors, workspace=member))
            graphs.append(graph)
        for masked in (False, True, False):
            for _, ids, tensors in batches:
                tensors.topk_ids.fill_(-1) if masked else tensors.topk_ids.copy_(ids)
            expected = [
                separate.forward(tensors, workspace=ordinary)
                for (_, _, tensors), ordinary in zip(batches, baseline, strict=True)
            ]
            for index in (2, 0, 1, 2, 0):
                graphs[index].replay()
                torch.cuda.synchronize()
                x, _, _ = batches[index]
                rows = x.shape[0]
                different = max(
                    different, worst((outputs[index] != expected[index]).sum())
                )
                if masked:
                    shared_only = _shared_ffn(x, shared_w13, shared_w2, clamp)
                    error = (outputs[index][:rows].float() - shared_only).norm()
                    alone = max(alone, worst(error / shared_only.norm()))
                else:
                    indices, reference = pkg.sampled_reference(
                        scratch[index], *grouped._transformed, rows, sample_size=rows
                    )
                    routed = max(
                        routed,
                        worst(pkg.output_error(outputs[index], indices, reference)),
                    )
    finally:
        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
        grouped.destroy()
        separate.destroy()
    assert different == 0
    assert routed < 0.025
    assert alone < 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.gpu_resources(count=2, launcher="torchrun", ranks=2)
@pytest.mark.parametrize("variant", ["genphase", "inference"])
def test_shared_expert_layer_multirank(variant, monkeypatch):
    """Under torchrun every rank adds the shared FFN to the tokens it holds."""
    _require_blackwell()
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("requires torchrun with at least two ranks")
    error = _run_shared_layer(
        "mxfp4_mxfp8", True, variant, monkeypatch, gate_up_clamp=0.5
    )
    assert error < 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("request_variant", ["default", "inference", "genphase"])
def test_shared_expert_workspace_tuning(request_variant, monkeypatch):
    """``tune_workspace`` returns a fused variant and knobs for a serving workspace."""
    _require_blackwell()
    error = _run_shared_layer(
        "mxfp8_e4m3",
        True,
        "inference",
        monkeypatch,
        gate_up_clamp=0.5,
        tune_workspace=request_variant,
    )
    assert error < 1e-3


@pytest.mark.arch_blackwell
@pytest.mark.parametrize("variant", ["auto", "inference", "genphase"])
def test_shared_expert_startup_tuning(variant, monkeypatch):
    """The startup search keeps the shared expert fused in every candidate."""
    _require_blackwell()
    from flashinfer.moe_ep.backends.mega.kernel.sm100 import variant_selection
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import autotune as native

    swept = []
    sweep = native._sweep_sm100_mega_moe

    def recorded_sweep(*args, **kwargs):
        result = sweep(*args, **kwargs)
        config = args[3].config
        swept.append((config.kernel_variant, config.shared_expert is not None))
        return result

    # The variant selector binds the sweep at import, the knob search on use.
    monkeypatch.setattr(native, "_sweep_sm100_mega_moe", recorded_sweep)
    monkeypatch.setattr(variant_selection, "_sweep_sm100_mega_moe", recorded_sweep)
    error = _run_shared_layer("mxfp8_e4m3", True, variant, monkeypatch, tune=True)
    assert error < 1e-3
    expected = ("inference", "genphase") if variant == "auto" else (variant,)
    assert {name for name, _ in swept} == set(expected)
    assert all(shared for _, shared in swept)
