"""PRQ2 source, activation, and prepared-owner contracts."""

import pytest
import torch

from b12x.moe.fused_moe.source import PackedSource
from b12x.moe.fused_moe.weights import PRQ2Weights
from b12x.moe._shared.execution import (
    OperandEncoding,
    PreparedWeightLayout,
    make_moe_spec,
    plan_moe_weight_preparation,
)
from tests.experimental.b12x.moe.prq2_validation import (  # noqa: F401
    drop_cached_expert_views,
    ieee_fp32_matmul,
)


def _spec(group=128, activation="relu2", dtype="bfloat16"):
    return make_moe_spec(
        quant_mode="w4a16",
        source_format="prq2",
        activation=activation,
        io_dtype=dtype,
        w13_layout="w13",
        prq2_group_size=group,
    )


@pytest.mark.parametrize("group", [16, 32, 64, 128])
def test_source_group_reaches_compact_preparation_contract(group):
    source = PackedSource(format="prq2", prq2_group_size=group)
    spec = _spec(source.prq2_group_size)
    plan = plan_moe_weight_preparation(
        spec, num_experts=2, hidden_size=128, intermediate_size=256
    )
    assert spec.weight_encoding is OperandEncoding.PRQ2
    assert spec.activation_encoding is OperandEncoding.BF16
    assert spec.activation_scale is None
    assert plan.w4a16_scale_format == f"prq2_g{group}"
    assert plan.w4a16_weight_layout == "prq2"
    assert plan.required_weight_layout("w4a16") is PreparedWeightLayout.PRQ2_COMPACT
    assert plan.discards_source_parameters


@pytest.mark.parametrize("group", [16, 32, 64, 128, 256])
def test_a4_only_plan_reads_the_row_planes(group):
    """quant_modes=("nvfp4",) alone (no A16 cutoff) still names the row format."""
    spec = make_moe_spec(
        quant_mode="nvfp4",
        source_format="prq2",
        activation="relu2",
        io_dtype="bfloat16",
        w13_layout="w13",
        prq2_group_size=group,
    )
    plan = plan_moe_weight_preparation(
        spec, num_experts=2, hidden_size=256, intermediate_size=256
    )
    assert plan.quant_modes == frozenset({"nvfp4"})
    assert plan.w4a16_scale_format == f"prq2_r{group}"


@pytest.mark.parametrize("group", [True, 0, 8, 32.0])
def test_source_rejects_invalid_group(group):
    with pytest.raises(ValueError, match="scale group"):
        PackedSource(format="prq2", prq2_group_size=group)


def test_group_changes_plan_identity_and_is_not_applied_to_other_formats():
    assert PackedSource(format="prq2").prq2_group_size == 128
    assert _spec(16) != _spec(128)
    with pytest.raises(ValueError, match="requires? PRQ2 weights"):
        PackedSource(format="iq2_xs", prq2_group_size=128)


@pytest.mark.parametrize(
    "activation,dtype", [("situ", "bfloat16"), ("relu2", "float16")]
)
def test_unsupported_arithmetic_is_rejected(activation, dtype):
    with pytest.raises(ValueError, match="BF16"):
        plan_moe_weight_preparation(
            _spec(activation=activation, dtype=dtype),
            num_experts=2,
            hidden_size=128,
            intermediate_size=256,
        )


def test_unaligned_geometry_is_rejected():
    with pytest.raises(ValueError, match="divisible by 128"):
        plan_moe_weight_preparation(
            _spec(), num_experts=2, hidden_size=144, intermediate_size=256
        )


def _weights(group, device="cpu"):
    def projection(n, k):
        seeds = torch.arange(2 * n * (k // 8)).reshape(2, n, k // 8).to(torch.uint16)
        scales = torch.ones((2, n, k // group))
        scales[..., ::2] = -0.5
        return seeds.to(device).view(torch.uint8), scales.to(
            dtype=torch.float8_e4m3fn, device=device
        )

    return PRQ2Weights(*projection(256, 128), *projection(128, 256))


def test_typed_bundle_preserves_seed_and_signed_scale_storage():
    weights = _weights(128)
    assert weights.w13_seeds.dtype == torch.uint8
    assert weights.w13_scales.float().min().item() < 0
    with pytest.raises(TypeError, match="w13_seeds"):
        PRQ2Weights(
            weights.w13_seeds.to(torch.int16),
            weights.w13_scales,
            weights.w2_seeds,
            weights.w2_scales,
        )


@pytest.mark.parametrize("group", [16, 32, 64, 128])
def test_public_plan_to_prepared_owner(group):
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe import fused_moe as moe

    device = require_b12x()
    plan = moe.plan_weights(
        source=moe.PackedSource(format="prq2", prq2_group_size=group),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=2, hidden_size=128, intermediate_size=256),
    )
    prepared = moe.prepare_weights(plan=plan, weights=_weights(group, device))
    value = prepared._impl.representation_for("w4a16")
    assert prepared.plan is plan
    assert value.weight_layout == "prq2"
    assert value.scale_format == f"prq2_g{group}"
    assert not value.is_gated
    assert value.w13.data_ptr() == prepared._impl.w1_fp4.data_ptr()
    assert value.w13_scale.data_ptr() == prepared._impl.w1_blockscale.data_ptr()
    assert value.w2.data_ptr() == prepared._impl.w2_fp4.data_ptr()
    assert value.w2_scale.data_ptr() == prepared._impl.w2_blockscale.data_ptr()
    with pytest.raises(ValueError):
        moe.prepare_weights(
            plan=plan, weights=_weights(64 if group == 128 else 128, device)
        )


@pytest.mark.parametrize("group", [16, 32, 64, 128])
@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.usefixtures("ieee_fp32_matmul")
def test_public_execution_preserves_scale_group(group, tokens, monkeypatch):
    _check_public_execution(group, tokens, monkeypatch)


@pytest.mark.usefixtures("ieee_fp32_matmul")
def test_a16_native_rows_survive_launch_planning(monkeypatch):
    _check_public_execution(128, 1, monkeypatch, packing="source_native")


def _check_public_execution(
    group,
    tokens,
    monkeypatch,
    *,
    config=None,
    packing=None,
    geometry=(4, 256, 384, 2),
    distinct_routes=False,
):
    from b12x.moe import fused_moe as moe
    from b12x.preparation import (
        FrozenMapping,
        PreparationSession,
        PreparedCall,
        require_prepared,
    )
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.test_prq2 import decode, raw_weights

    device = require_b12x()
    e, h, i, topk = geometry
    up_seed, up_scale = [x.to(device) for x in raw_weights(e, i, h, group)]
    down_seed, down_scale = [x.to(device) for x in raw_weights(e, h, i, group)]
    weight_plan = moe.plan_weights(
        constraints=moe.WeightPlanConstraints(required_packing=packing),
        source=moe.PackedSource(format="prq2", prq2_group_size=group),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    experts = moe.prepare_weights(
        plan=weight_plan,
        weights=moe.PRQ2Weights(
            up_seed.view(torch.uint8), up_scale, down_seed.view(torch.uint8), down_scale
        ),
    )
    declaration = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
        routing=moe.RoutingSpec(apply_router_weight_on_input=False),
        invocation=FrozenMapping({"fast_math": False}),
        override=config,
    )
    generator = torch.Generator(device=device).manual_seed(157)
    x = (torch.randn(tokens, h, generator=generator, device=device) * 0.125).bfloat16()
    ids = (
        torch.arange(tokens * topk, device=device, dtype=torch.int32).reshape(
            tokens, topk
        )
        % e
        if distinct_routes
        else torch.randint(
            e, (tokens, topk), generator=generator, device=device, dtype=torch.int32
        )
    )
    probabilities = torch.softmax(
        torch.randn(tokens, topk, generator=generator, device=device), -1
    )
    output = torch.empty_like(x)
    up, down = decode(up_seed, up_scale, group), decode(down_seed, down_scale, group)

    def allocate(state):
        return tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )

    def primer(state):
        scratch = allocate(state)
        binding = state.bind(
            scratch=scratch,
            a=x,
            topk_ids=ids,
            topk_weights=probabilities,
            output=output,
        )
        return PreparedCall(run=binding.run, output=output, owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        request = declaration.request(name=f"prq2-g{group}", prepare_call=primer)
        session.prepare((request,))
        state = require_prepared(request.plan, "moe.decode")
        state = state.variants[tokens] if hasattr(state, "variants") else state
        expected_format = f"prq2_r{group}" if packing else f"prq2_g{group}"
        assert state.scratch.caps.w4a16_scale_format == expected_format
        if config is not None:
            assert state.config.to_dict() == config.to_dict()
        scratch = allocate(state)
        for _ in range(2):
            expected = torch.zeros(tokens, h, device=device)
            # Group the independent oracle by expert for full prefill sizes.
            for expert in range(e):
                rows, routes = (ids == expert).nonzero(as_tuple=True)
                if rows.numel() == 0:
                    continue
                hidden = (x[rows].float() @ up[expert].T).bfloat16().float()
                hidden = hidden.relu().square().bfloat16().float()
                contribution = (hidden @ down[expert].T) * probabilities[
                    rows, routes, None
                ]
                expected.index_add_(0, rows, contribution)
            binding = moe.bind(
                request.plan,
                scratch=scratch,
                a=x,
                topk_ids=ids,
                topk_weights=probabilities,
                output=output,
            )
            actual = moe.run(binding=binding).float()
            delta = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
            assert torch.isfinite(actual).all()
            assert delta < 0.015, f"relative L2={delta.item()}"
            torch.testing.assert_close(
                actual, expected, rtol=0.03, atol=float(expected.abs().max()) * 0.01
            )
            ids.copy_((ids + 1) % e)
            probabilities.copy_(probabilities.flip(-1))
            x.mul_(0.5)


@pytest.mark.parametrize("mode", ["a8", "auto"])
def test_public_plan_rejects_activation_quantization(mode):
    from b12x.moe import fused_moe as moe

    with pytest.raises(ValueError, match="explicit A16/A4"):
        moe.plan_weights(
            source=moe.PackedSource(format="prq2"),
            activation=moe.ActivationSpec(
                mode=mode, nonlinearity="relu2", io_dtype=torch.bfloat16
            ),
            geometry=moe.MoEGeometry(
                num_experts=2, hidden_size=128, intermediate_size=256
            ),
        )


def test_only_paired_small_groups_need_i_divisible_by_128():
    """Pure A16 G32/G16 plans use paired planes (I % 128); I % 64 is for row planes."""
    from b12x.moe import fused_moe as moe

    def plan(mode, i, packing=None):
        return moe.plan_weights(
            source=moe.PackedSource(format="prq2", prq2_group_size=32),
            constraints=moe.WeightPlanConstraints(required_packing=packing),
            activation=moe.ActivationSpec(
                mode=mode, nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=moe.MoEGeometry(
                num_experts=2, hidden_size=2816, intermediate_size=i
            ),
        )

    with pytest.raises(ValueError, match="divisible by 128"):
        plan("a16", 192)
    plan("a16", 256)
    assert plan("a16", 192, "source_native")._impl.w4a16_scale_format == "prq2_r32"
    plan("a4", 192)  # A4 row planes take I % 64 (gated)


@pytest.mark.parametrize(
    "tokens,tiles,block,stages,route",
    [
        pytest.param(1, (128, 128, 128, 128), 8, 2, "direct", id="matched-decode"),
        pytest.param(4096, (64, 256, 64, 256), 64, 4, "packed", id="matched-prefill"),
    ],
)
@pytest.mark.usefixtures("ieee_fp32_matmul")
def test_matched_prq2_tiles_preserve_g128_scales(
    tokens, tiles, block, stages, route, monkeypatch
):
    from b12x.moe import fused_moe as moe

    config = moe.MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode=route,
        w4a16_tile_config=tiles,
        w4a16_block_size_m=block,
        w4a16_pipeline_stages=stages,
    )
    _check_public_execution(
        128,
        tokens,
        monkeypatch,
        config=config,
        geometry=(16, 1024, 2048, 9),
        distinct_routes=True,
    )


@pytest.mark.parametrize(
    "experts,tokens,input_seed,up_seed,down_seed",
    [
        pytest.param(
            240,
            4089,
            91,
            8223064586384065004,
            13213325594364127838,
            id="expert-tails",
        ),
        pytest.param(16, 4096, 157, 151, 151, id="full-blocks-157"),
        pytest.param(16, 4096, 158, 151, 151, id="full-blocks-158"),
    ],
)
@pytest.mark.usefixtures("ieee_fp32_matmul")
def test_prefill_prq2_projection_rounding(
    experts, tokens, input_seed, up_seed, down_seed, monkeypatch
):
    """Check both BF16 stages and exact routes under cancellation."""
    import json
    import math

    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.test_prq2 import decode
    from tests.experimental.b12x.moe.prq2_validation import check_prefill_stages

    device = require_b12x()
    hidden, intermediate, group, top_k = 1024, 2048, 128, 9

    def projection(n, k, seed):
        generator = torch.Generator().manual_seed(seed)
        # Generate all seeds before signs to preserve the original failing input.
        seeds = torch.randint(
            0,
            65536,
            (experts * n, k // 8),
            generator=generator,
            dtype=torch.int32,
        ).to(torch.uint16)
        signs = torch.randint(
            0,
            2,
            (experts * n, k // group),
            generator=generator,
            dtype=torch.int8,
        )
        scales = ((signs.float() * 2 - 1) / (2.64 * math.sqrt(k))).to(
            torch.float8_e4m3fn
        )
        return (
            seeds.reshape(experts, n, k // 8).to(device),
            scales.reshape(experts, n, k // group).to(device),
        )

    up = projection(intermediate, hidden, up_seed)
    down = projection(hidden, intermediate, down_seed)
    plan = moe.plan_weights(
        source=moe.PackedSource(format="prq2", prq2_group_size=group),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=experts, hidden_size=hidden, intermediate_size=intermediate
        ),
    )
    weights = moe.prepare_weights(
        plan=plan,
        weights=moe.PRQ2Weights(
            up[0].view(torch.uint8), up[1], down[0].view(torch.uint8), down[1]
        ),
    )
    declaration = moe.plan_execution(
        experts=weights,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=False),
    )
    generator = torch.Generator(device=device).manual_seed(input_seed)
    x = torch.randn(
        tokens, hidden, generator=generator, device=device, dtype=torch.bfloat16
    )
    ids = (
        torch.arange(tokens * top_k, device=device).reshape(tokens, top_k) % experts
    ).int()
    probabilities = torch.ones(tokens, top_k, device=device)
    output = torch.empty_like(x)
    scratch = None

    def primer(state):
        nonlocal scratch
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch,
            a=x,
            topk_ids=ids,
            topk_weights=probabilities,
            output=output,
        )
        return PreparedCall(run=binding.run, output=output, owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        request = declaration.request(name="prq2-rounding", prepare_call=primer)
        session.prepare((request,))
        assert scratch is not None

        def decoded(expert):
            return (
                decode(up[0][expert], up[1][expert], group).bfloat16(),
                decode(down[0][expert], down[1][expert], group).bfloat16(),
            )

        for kind, values, routes in (
            ("original", x, ids),
            ("changed", -x, (ids + top_k) % experts),
        ):
            expected = torch.zeros_like(values, dtype=torch.float32)
            for expert in routes.unique().tolist():
                rows, slots = (routes == expert).nonzero(as_tuple=True)
                w13 = decode(up[0][expert], up[1][expert], group).bfloat16()
                w2 = decode(down[0][expert], down[1][expert], group).bfloat16()
                projected = (values[rows].float() @ w13.float().T).bfloat16()
                activated = projected.float().relu().square().bfloat16()
                contribution = (activated.float() @ w2.float().T).bfloat16()
                weighted = (
                    contribution.float()
                    * probabilities[rows, slots, None].bfloat16().float()
                ).bfloat16()
                expected.index_add_(0, rows, weighted.float())
            binding = moe.bind(
                request.plan,
                scratch=scratch,
                a=values,
                topk_ids=routes,
                topk_weights=probabilities,
                output=output,
            )
            actual = moe.run(binding=binding)
            stages = check_prefill_stages(
                binding,
                values,
                routes,
                probabilities,
                actual,
                decoded,
                num_experts=experts,
                intermediate_size=intermediate,
            )
            reference = expected.bfloat16()
            delta = actual.float() - reference.float()
            relative_l2 = (
                delta.norm() / reference.float().norm().clamp_min(1e-10)
            ).item()
            cosine = torch.nn.functional.cosine_similarity(
                actual.float().flatten(), reference.float().flatten(), dim=0
            ).item()
            assert relative_l2 <= 0.01
            assert cosine >= 0.999
            # Keep the original cancellation-sensitive gate as a diagnostic.
            strict_mismatches = int(
                (~torch.isclose(actual, reference, rtol=0.05, atol=0.015)).sum()
            )
            print(
                "PRQ2_BF16_VALIDATION "
                + json.dumps(
                    {
                        "case": kind,
                        "input_seed": input_seed,
                        "experts": experts,
                        "tokens": tokens,
                        "relative_l2": relative_l2,
                        "cosine": cosine,
                        "strict_fp32_mismatches": strict_mismatches,
                        "stages": stages,
                    }
                )
            )


def test_a4_source_plan_retains_compact_g128_and_quantized_activation():
    from b12x.moe._shared.execution import ScaleEncoding

    spec = make_moe_spec(
        quant_mode="nvfp4",
        source_format="prq2",
        activation="relu2",
        io_dtype="bfloat16",
        w13_layout="w13",
        prq2_group_size=128,
    )
    plan = plan_moe_weight_preparation(
        spec, num_experts=2, hidden_size=128, intermediate_size=256
    )
    assert spec.activation_encoding is OperandEncoding.FP4_E2M1
    assert spec.activation_scale is ScaleEncoding.E4M3_K16
    assert spec.source_weight_scale is ScaleEncoding.PRQ2_G128
    assert plan.quant_modes == frozenset({"nvfp4"})
    assert plan.required_weight_layout("nvfp4") is PreparedWeightLayout.PRQ2_COMPACT
    assert plan.discards_source_parameters


@pytest.mark.parametrize(
    "tokens,geometry,backend,deterministic_output,range_case",
    [
        (1, (4, 256, 384, 2), "micro", False, False),
        (17, (4, 256, 384, 2), "dynamic", False, False),
        pytest.param(1, (4, 256, 384, 2), "dynamic", False, False, id="m1-fp32-atomic"),
        pytest.param(
            1, (240, 1024, 2048, 9), "dynamic", False, False, id="top9-m1-fp32-atomic"
        ),
        pytest.param(1, (240, 1024, 2048, 9), "micro", False, False, id="top9-decode"),
        pytest.param(
            1, (368, 1024, 2304, 9), "micro", False, False, id="top9-m1-i2304"
        ),
        pytest.param(
            2, (240, 1024, 2048, 9), "micro", False, False, id="top9-m2-rowquad"
        ),
        pytest.param(
            1, (512, 1024, 2688, 22), "micro", False, False, id="top22-m1-packed-micro"
        ),
        pytest.param(
            256, (240, 1024, 2048, 9), "dynamic", True, False, id="top9-prefill"
        ),
        pytest.param(
            256, (240, 1024, 2304, 9), "dynamic", True, False, id="top9-prefill-i2304"
        ),
        pytest.param(
            4096,
            (240, 1024, 1536, 9),
            "dynamic",
            True,
            False,
            id="top9-staged-prefill",
        ),
        pytest.param(
            4096,
            (512, 1024, 2560, 22),
            "dynamic",
            True,
            False,
            id="top22-staged-prefill",
        ),
        pytest.param(
            4096,
            (256, 1024, 1280, 22),
            "dynamic",
            True,
            False,
            id="top22-staged-prefill-i1280",
        ),
        pytest.param(
            4096,
            (512, 1024, 2688, 22),
            "dynamic",
            True,
            False,
            id="top22-staged-prefill-i2688",
        ),
        pytest.param(
            4096,
            (512, 1024, 2816, 22),
            "dynamic",
            True,
            False,
            id="top22-staged-prefill-i2816",
        ),
        pytest.param(1, (4, 256, 384, 2), "micro", False, True, id="micro-high-range"),
    ],
)
def test_w2a4_matches_expanded_nvfp4(
    tokens, geometry, backend, deterministic_output, range_case, monkeypatch
):
    """Check the compact reader against the same quantized NVFP4 computation."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import (
        FrozenMapping,
        PreparationSession,
        PreparedCall,
        require_prepared,
    )
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.test_prq2 import raw_weights
    from tests.experimental.b12x.moe.prq2_validation import (
        expand_prq2_projection,
        check_a4_equivalence,
        check_a4_dynamic_routes,
    )
    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    from b12x._lib.runtime_control import kernel_resolution_guard

    materialized = tokens == 4096
    fp32_atomic = tokens == 1 and backend == "dynamic" and not deterministic_output
    if fp32_atomic:
        from b12x.moe.fused_moe import _impl

        # Both codecs must use the same FP32 accumulation arithmetic.
        monkeypatch.setattr(
            _impl,
            "_m1_fp32_atomic_source",
            lambda source: source in {"prq2", "modelopt_nvfp4"},
        )

    device = require_b12x()
    e, h, i, topk = geometry
    up_seed, up_scale = [t.to(device) for t in raw_weights(e, i, h, 128)]
    down_seed, down_scale = [t.to(device) for t in raw_weights(e, h, i, 128)]
    if range_case:
        up_seed = (
            torch.full(up_seed.shape, 392, dtype=torch.int32)
            .to(torch.uint16)
            .to(device)
        )
        down_seed = (
            torch.full(down_seed.shape, 392, dtype=torch.int32)
            .to(torch.uint16)
            .to(device)
        )
        scale_values = torch.ones(up_scale.shape, device=device)
        scale_values[..., 1::2] = -0.5
        up_scale = scale_values.to(torch.float8_e4m3fn)
        down_scale = torch.full(down_scale.shape, 1 / 16, device=device).to(
            torch.float8_e4m3fn
        )
    original = [
        t.clone()
        for t in (
            up_seed,
            up_scale.view(torch.uint8),
            down_seed,
            down_scale.view(torch.uint8),
        )
    ]
    up, up_sf = expand_prq2_projection(up_seed, up_scale)
    down, down_sf = expand_prq2_projection(down_seed, down_scale)
    one = torch.ones(1, dtype=torch.float32, device=device)
    unit_weights = one.expand(e).contiguous()
    inputs = (
        (
            "prq2",
            moe.PRQ2Weights(
                up_seed.view(torch.uint8),
                up_scale,
                down_seed.view(torch.uint8),
                down_scale,
            ),
        ),
        (
            "modelopt_nvfp4",
            moe.PackedWeights(
                w13=up,
                w2=down,
                w13_block_scales=up_sf,
                w2_block_scales=down_sf,
                w13_global_scales=unit_weights,
                w2_global_scales=unit_weights,
                input_scale=one,
                intermediate_scale=one,
                immutable_input_scales=True,
            ),
        ),
    )
    generator = torch.Generator(device=device).manual_seed(731)
    x = (torch.randn(tokens, h, device=device, generator=generator) * 0.125).bfloat16()
    if range_case:
        x.fill_(2688)
    ids = (
        torch.arange(tokens * topk, device=device, dtype=torch.int32).reshape(
            tokens, topk
        )
        % e
    )
    if tokens == 2 and backend == "micro":
        # Exercise high expert IDs and the allocation-end prefetch boundary.
        ids = (ids + e - topk) % e
    probabilities = torch.softmax(
        torch.randn(tokens, topk, device=device, generator=generator), -1
    )
    config = moe.MoeDecodeConfig(
        backend=backend,
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=(128 if materialized else 16) if backend == "dynamic" else None,
        dynamic_route_mode="grouped" if backend == "dynamic" else None,
        nvfp4_share_input=materialized,
        nvfp4_materialize_intermediate=materialized,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        calls = []
        for source, weights in inputs:
            weight_plan = moe.plan_weights(
                source=moe.PackedSource(format=source),
                activation=moe.ActivationSpec(
                    mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
                ),
                geometry=moe.MoEGeometry(
                    num_experts=e, hidden_size=h, intermediate_size=i
                ),
            )
            experts = moe.prepare_weights(plan=weight_plan, weights=weights)
            if source == "prq2":
                assert experts.plan.activation.a16_max_tokens == 0
                # The W4A16 route on the same planes serves the fused PRQ2 A4 loop.
                assert experts._impl.plan.quant_modes == frozenset({"nvfp4", "w4a16"})
                value = experts._impl.representation_for("nvfp4")
                assert value.w13.shape == (e, i, h // 16)
                assert value.w13_scale.shape == (e, i, h // 128)
                assert (
                    value.w13.untyped_storage().data_ptr()
                    == experts._impl.w1_fp4.untyped_storage().data_ptr()
                )
                assert (
                    value.w13_scale.untyped_storage().data_ptr()
                    == experts._impl.w1_blockscale.untyped_storage().data_ptr()
                )
            output = torch.empty_like(x)
            declaration = moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
                routing=moe.RoutingSpec(
                    apply_router_weight_on_input=False,
                    deterministic_output=deterministic_output,
                ),
                invocation=FrozenMapping({"fast_math": False}),
                override=config,
            )

            def primer(
                state, output=output, a=x, route_ids=ids, route_weights=probabilities
            ):
                scratch = tuple(
                    torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                    for spec in state.scratch.scratch_specs()
                )
                binding = state.bind(
                    scratch=scratch,
                    a=a,
                    topk_ids=route_ids,
                    topk_weights=route_weights,
                    output=output,
                )
                return PreparedCall(
                    run=binding.run, output=output, owners=(scratch, binding)
                )

            request = declaration.request(
                name=f"w2a4-{source}-{tokens}", prepare_call=primer
            )
            session.prepare((request,))
            state = require_prepared(request.plan, "moe.decode")
            state = state.variants[tokens] if hasattr(state, "variants") else state
            if source == "modelopt_nvfp4":
                control_state = state
            prepared = primer(state)
            calls.append(prepared)

        if fp32_atomic:
            from dataclasses import replace

            for call in calls:
                bound = call.owners[1]
                original_row = bound.route_output
                offset_row = torch.empty(h + 1, dtype=torch.float32, device=x.device)[
                    1:
                ].view(1, h)
                assert offset_row.is_contiguous() and offset_row.data_ptr() % 16 == 4
                with kernel_resolution_guard("reject misaligned FP32 scratch"):
                    with pytest.raises(
                        ValueError, match="16-byte-aligned scratch pointer"
                    ):
                        replace(bound, route_output=offset_row).run()
                assert bound.route_output is original_row

        # Nemotron-H prefill uses the existing fixed-order reduction for arithmetic parity.
        # Production atomic accumulation retains its separate full-layer gate.
        # Both paths use the identical activation quantizers and both FC projections.
        def poison(call):
            if fp32_atomic:
                bound = call.owners[1]
                scratch_row = bound.route_output
                assert scratch_row.dtype == torch.float32
                assert scratch_row.shape == (1, h)
                assert call.output.dtype == torch.bfloat16
                scratch_row.fill_(float("nan"))

        for _ in range(2):
            for call in calls:
                poison(call)
                with kernel_resolution_guard("prepared W2A4 eager execution"):
                    call.run()
            reference, actual = calls[1].output.float(), calls[0].output.float()
            assert torch.isfinite(actual).all() and actual.abs().max() > 0
            if backend == "dynamic":
                for call in calls:
                    check_a4_dynamic_routes(
                        call.owners[1],
                        x,
                        ids,
                        probabilities,
                        num_experts=e,
                        tile_m=config.dynamic_tile_m,
                    )
            check_a4_equivalence(
                actual, reference, absolute_bound=_bf16_output_bound(reference)
            )
            graph = torch.cuda.CUDAGraph()
            for call in calls:
                poison(call)
            with kernel_resolution_guard("prepared W2A4 first graph"):
                with torch.cuda.graph(graph):
                    for call in calls:
                        call.run()
            ids.copy_((ids + 1) % e)
            probabilities.copy_(probabilities.flip(-1))
            x.mul_(0.5)
            for call in calls:
                poison(call)
            with kernel_resolution_guard("prepared W2A4 graph replay"):
                graph.replay()
            if backend == "dynamic":
                for call in calls:
                    check_a4_dynamic_routes(
                        call.owners[1],
                        x,
                        ids,
                        probabilities,
                        num_experts=e,
                        tile_m=config.dynamic_tile_m,
                    )
            # An independent eager control must read cloned, changed tensors.
            fresh_x, fresh_ids, fresh_weights = (
                x.clone(),
                ids.clone(),
                probabilities.clone(),
            )
            fresh_call = primer(
                control_state,
                output=torch.empty_like(x),
                a=fresh_x,
                route_ids=fresh_ids,
                route_weights=fresh_weights,
            )
            poison(fresh_call)
            with kernel_resolution_guard("prepared W2A4 changed-input control"):
                fresh_output = fresh_call.run()
            assert fresh_output.data_ptr() == fresh_call.output.data_ptr()
            assert fresh_x.data_ptr() != x.data_ptr()
            assert fresh_ids.data_ptr() != ids.data_ptr()
            assert fresh_weights.data_ptr() != probabilities.data_ptr()
            if backend == "dynamic":
                check_a4_dynamic_routes(
                    fresh_call.owners[1],
                    fresh_x,
                    fresh_ids,
                    fresh_weights,
                    num_experts=e,
                    tile_m=config.dynamic_tile_m,
                )
            for call in calls:
                bound = call.owners[1]
                assert bound.a.data_ptr() == x.data_ptr()
                assert bound.topk_ids.data_ptr() == ids.data_ptr()
                assert bound.topk_weights.data_ptr() == probabilities.data_ptr()
                assert bound.output.data_ptr() == call.output.data_ptr()
                check_a4_equivalence(
                    call.output,
                    fresh_output,
                    absolute_bound=_bf16_output_bound(fresh_output),
                )
        for before, after in zip(
            original,
            (
                up_seed,
                up_scale.view(torch.uint8),
                down_seed,
                down_scale.view(torch.uint8),
            ),
        ):
            assert torch.equal(before, after)


@pytest.mark.parametrize("offset", [0, 1, 2, 8])
@pytest.mark.parametrize("dtype", [torch.uint16, torch.float8_e4m3fn])
def test_a4_compact_planes_copy_offset_views_before_reinterpretation(offset, dtype):
    from b12x.moe.fused_moe.weights import _aligned_prq2_a4_plane

    size = 2 * 128 * 16
    if dtype == torch.uint16:
        storage = torch.arange(size + offset).to(dtype)
    else:
        bits = torch.tensor([0, 128, 1, 129, 24, 152, 40, 168], dtype=torch.uint8)
        storage = bits.repeat((size + offset + 7) // 8)[: size + offset].view(dtype)
    source = storage[offset:].reshape(2, 128, 16)
    assert source.is_contiguous()
    packed = _aligned_prq2_a4_plane(source)
    assert packed.is_contiguous() and packed.storage_offset() == 0
    assert packed.data_ptr() % 16 == 0
    assert torch.equal(packed.view(torch.uint8), source.view(torch.uint8))
    if offset:
        assert packed.data_ptr() != source.data_ptr()
    else:
        assert packed.data_ptr() == source.data_ptr()
    if dtype == torch.uint16:
        assert torch.equal(packed.view(torch.int32).view(torch.uint16), source)


def test_m1_fp32_atomic_scope_and_pool_identity():
    from b12x.moe.fused_moe import _impl

    eligible = ("dynamic", "nvfp4", "relu2", "prq2", 9, 9, False)
    assert _impl._m1_fp32_atomic_eligible(*eligible)
    for index, value in [
        (0, "micro"),
        (1, "w4a16"),
        (2, "silu"),
        (3, "modelopt_nvfp4"),
        (4, 18),
        (6, True),
    ]:
        changed = list(eligible)
        changed[index] = value
        assert not _impl._m1_fp32_atomic_eligible(*changed)
    assert not _impl._m1_fp32_atomic_eligible(*eligible, materialize_intermediate=True)
    kwargs = dict(
        quant_mode="nvfp4",
        activation="relu2",
        state_E=240,
        weight_E=240,
        max_rows=9,
        k=1024,
        n=2048,
        num_topk=9,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    assert _impl._workspace_pool_key("dynamic", **kwargs) != _impl._workspace_pool_key(
        "dynamic", **kwargs, fp32_atomic_output=True
    )


def test_a4_owned_scale_version_survives_inference_mode():
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe import fused_moe as moe

    device = require_b12x()
    plan = moe.plan_weights(
        source=moe.PackedSource(format="prq2", prq2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=2, hidden_size=128, intermediate_size=256),
    )
    with torch.inference_mode():
        owner = moe.prepare_weights(plan=plan, weights=_weights(128, device))._impl
        assert not torch.is_inference(owner.a1_gscale)
        assert owner.a1_gscale is owner.a2_gscale
        assert owner.a1_gscale.shape == (2,)
        assert owner._micro_scale_counts() == (1, 1)
        owner.a1_gscale[-1] = 2
        with pytest.raises(ValueError):
            owner._micro_scale_counts()


@pytest.mark.parametrize(
    "experts,width,tile",
    [(240, 1536, 96), (240, 2048, 128), (240, 2304, 64), (496, 2560, 160)],
)
def test_native_packed_micro_geometry_preserves_intermediate_extent(
    experts, width, tile
):
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels.micro import MoEMicroKernelBackend

    kernel = MoEMicroKernelBackend(
        16,
        (64, 128),
        1,
        activation="relu2",
        weight_layout="prq2",
        single_token=True,
        share_input_across_experts=True,
        _native_packed_m1=True,
    )
    kernel.configure(1, 1024, width, 9, experts, max_active_ctas=48)
    assert kernel._cfg.i_chunk == tile
    assert kernel._cfg.rows_per_warp_fc1 * 16 == tile
    assert kernel._cfg.fc1_chunks * tile == width
    assert kernel.inter_alloc_u32 == 9 * ((width + 255) // 256) * 128
    assert kernel.m1_fc2_rows_per_cta == 24
    assert kernel.grid_x == 48 and kernel.launch_block_dim == 512
    assert kernel.__cache_key__[-1] == "native_packed_m1_balanced_fc1_v1"


@pytest.mark.parametrize("phase", [1, 2])
def test_staged_m128_keeps_m64_default_and_rejects_source64(phase):
    pytest.importorskip("cutlass")
    from b12x.moe._shared.kernels.nvfp4_phase1 import Nvfp4MaterializedPhase1Kernel
    from b12x.moe._shared.kernels.nvfp4_phase2 import Nvfp4MaterializedPhase2Kernel

    cls = Nvfp4MaterializedPhase1Kernel if phase == 1 else Nvfp4MaterializedPhase2Kernel
    options = {"activation": "relu2"} if phase == 1 else {"deterministic_output": True}
    for source in (64, 128):
        ordinary = cls(source_tile_m=source, **options)
        assert ordinary.tile_m == 64 and ordinary.source_halves == source // 64
    private = cls(source_tile_m=128, prq2=True, _compute_tile_m=128, **options)
    assert private.tile_m == 128 and private.source_halves == 1
    with pytest.raises(ValueError):
        cls(source_tile_m=64, prq2=True, _compute_tile_m=128, **options)


def test_staged_prefill_geometry_admits_qualified_shape_and_top_k_pairs():
    from b12x.moe.fused_moe._tuning import _prq2_staged_prefill_geometry as admit

    assert admit(240, 1024, 2048, 9)  # top-k 9
    assert admit(512, 1024, 2560, 22)  # top-k 22
    assert admit(256, 1024, 1280, 22)
    assert admit(512, 1024, 2688, 22)  # the E512/I2688 top-22 shape
    assert admit(512, 1024, 2816, 22)  # E512/I2688, I padded to 2816
    assert not admit(512, 1024, 2560, 8)  # other top-k
    assert not admit(512, 1024, 2688, 9)  # shape qualified at top-k 22 only
    assert not admit(240, 1024, 2048, 22)  # shape qualified at top-k 9 only
    assert not admit(512, 2048, 2560, 22)  # other hidden size
    assert not admit(512, 1024, 1024, 22)  # shape outside the admitted list


def _a4_capacity_outputs(
    source, weights, geometry, x, ids, probs, max_tokens, staged, counts
):
    """Prepare one A4 ReLU2 plan of capacity max_tokens, then run x[:m] for each m.

    The runs happen under a frozen kernel resolution: a short input must reuse the
    programs that preparation compiled.
    """
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe
    from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

    e, h, i, topk = geometry
    pad = max_tokens - x.shape[0]
    full_x = torch.cat((x, x.new_zeros(pad, h)))
    full_ids = torch.cat((ids, ids[:1].expand(pad, topk)))
    full_probs = torch.cat((probs, probs[:1].expand(pad, topk)))
    experts = moe.prepare_weights(
        plan=moe.plan_weights(
            source=moe.PackedSource(format=source),
            activation=moe.ActivationSpec(
                mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
            ),
            geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
        ),
        weights=weights,
    )
    plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=max_tokens, top_k=topk),
        routing=moe.RoutingSpec(
            apply_router_weight_on_input=False, deterministic_output=True
        ),
        invocation=FrozenMapping({"fast_math": False}),
        override=moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=128 if staged else 16,
            dynamic_route_mode="grouped",
            nvfp4_share_input=staged,
            nvfp4_materialize_intermediate=staged,
        ),
    )
    owned = {}

    def prepare_for(count):
        def prepare_call(state):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
                for spec in state.scratch.scratch_specs()
            )
            if count == max_tokens:
                owned["scratch"] = scratch
            out = torch.empty_like(full_x[:count])
            binding = state.bind(
                a=full_x[:count],
                topk_ids=full_ids[:count],
                topk_weights=full_probs[:count],
                output=out,
                scratch=scratch,
            )
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(scratch, binding)
            )

        return prepare_call

    outputs = {}
    with PreparationSession(
        device=x.device, autotune=False, compile_workers=0
    ) as session:
        name = f"a4-{source}-{max_tokens}-{int(staged)}"
        if hasattr(plan, "variants"):
            calls = {n: prepare_for(n) for n in plan.token_counts}
            request = plan.request(name=name, prepare_calls=calls)
        else:
            request = plan.request(name=name, prepare_call=prepare_for(max_tokens))
        session.prepare((request,))
        for m in counts:
            output = torch.empty_like(x[:m])
            binding = moe.bind(
                plan,
                a=x[:m],
                topk_ids=ids[:m],
                topk_weights=probs[:m],
                output=output,
                scratch=owned["scratch"],
            )
            with kernel_resolution_guard(f"{name} M{m}"):
                moe.run(binding=binding)
            torch.cuda.synchronize()
            outputs[m] = output.clone()
    return outputs


@pytest.mark.parametrize("source", ["prq2", "modelopt_nvfp4"])
def test_staged_capacity_plan_serves_short_inputs(source):
    """A staged M4096 plan runs M1, M2, M7 and M64 with the prepared staged program.

    Short-input rows equal the M64 rows bitwise (the staged rows do not depend on M).
    The unstaged dynamic ReLU2 plan is an independent control, also for the
    expanded-NVFP4 source that the staged scope admits. The two paths differ only
    by the staged BF16 rounding and G16 quantization of the intermediate.
    """
    from b12x.moe import fused_moe as moe
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.test_prq2 import raw_weights
    from tests.experimental.b12x.moe.prq2_validation import expand_prq2_projection

    device = require_b12x()
    geometry = e, h, i, topk = (240, 1024, 1536, 9)
    up_seed, up_scale = [t.to(device) for t in raw_weights(e, i, h, 128)]
    down_seed, down_scale = [t.to(device) for t in raw_weights(e, h, i, 128)]
    if source == "prq2":
        weights = moe.PRQ2Weights(
            up_seed.view(torch.uint8), up_scale, down_seed.view(torch.uint8), down_scale
        )
    else:
        up, up_sf = expand_prq2_projection(up_seed, up_scale)
        down, down_sf = expand_prq2_projection(down_seed, down_scale)
        one = torch.ones(1, dtype=torch.float32, device=device)
        unit = one.expand(e).contiguous()
        weights = moe.PackedWeights(
            w13=up,
            w2=down,
            w13_block_scales=up_sf,
            w2_block_scales=down_sf,
            w13_global_scales=unit,
            w2_global_scales=unit,
            input_scale=one,
            intermediate_scale=one,
            immutable_input_scales=True,
        )
    tokens = 64
    generator = torch.Generator(device=device).manual_seed(733)
    x = (torch.randn(tokens, h, device=device, generator=generator) * 0.125).bfloat16()
    ids = torch.stack(
        [
            torch.randperm(e, device=device, generator=generator)[:topk]
            for _ in range(tokens)
        ]
    ).to(torch.int32)
    probs = torch.softmax(
        torch.randn(tokens, topk, device=device, generator=generator), -1
    )
    staged = _a4_capacity_outputs(
        source, weights, geometry, x, ids, probs, 4096, True, (1, 2, 7, tokens)
    )
    full = staged[tokens]
    assert torch.isfinite(full).all() and full.abs().max() > 0
    for m in (1, 2, 7):
        assert torch.equal(staged[m].view(torch.int16), full[:m].view(torch.int16)), m
    control = _a4_capacity_outputs(
        source, weights, geometry, x, ids, probs, tokens, False, (tokens,)
    )[tokens].float()
    delta = full.float() - control
    relative_l2 = float(delta.norm() / control.norm())
    # chunk-sweep measured 0.54% to 0.61% between the staged and unstaged A4 paths.
    assert relative_l2 < 0.02, relative_l2


@pytest.mark.parametrize("mode,tokens", [("a4", 64), ("a4", 1), ("a16", 8)])
def test_autotuned_preparation_covers_the_heuristic_block(mode, tokens, tmp_path):
    """autotune=True: the PRQ2 tuning space holds the heuristic M8/M16 route block,
    so preparation measures candidates instead of rejecting the default."""
    import os

    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    if os.environ.get("B12X_AUTOTUNE") == "0":
        pytest.skip("autotuning is turned off (B12X_AUTOTUNE=0)")
    if os.environ.get("B12X_COMPILE_DISK_CACHE") == "0":
        pytest.skip("autotune compilation planning needs the compile disk cache")
    device = require_b12x()
    e, h, i, topk = 4, 256, 384, 2
    gen = torch.Generator().manual_seed(9)

    def plane(n, k):
        seeds = torch.randint(0, 65536, (e, n, k // 8), generator=gen).to(torch.uint16)
        scales = (torch.randn(e, n, k // 128, generator=gen) * 0.02).to(
            torch.float8_e4m3fn
        )
        return seeds.to(device).view(torch.uint8), scales.to(device)

    weights = PRQ2Weights(*plane(i, h), *plane(h, i))
    plan = moe.plan_weights(
        source=PackedSource(format="prq2"),
        activation=moe.ActivationSpec(
            mode=mode, nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    experts = moe.prepare_weights(plan=plan, weights=weights)
    x = (torch.randn(tokens, h, device=device) * 0.125).bfloat16()
    ids = (torch.arange(tokens * topk, device=device) % e).view(tokens, topk).int()
    probs = torch.full((tokens, topk), 0.5, device=device)
    execution = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
        routing=moe.RoutingSpec(deterministic_output=True),
    )
    out = torch.empty_like(x)

    def prime(state):
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        binding = state.bind(
            a=x, topk_ids=ids, topk_weights=probs, output=out, scratch=scratch
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(scratch, binding)
        )

    source = x.clone()

    def race(state):
        # Candidate races need a call that regenerates its activation input.
        call = prime(state)
        return PreparedCall(
            run=call.run,
            output=call.output,
            produce=lambda: x.copy_(source),
            owners=(*call.owners, source),
        )

    # A fresh selection cache: a saved pick would load without a race.
    with PreparationSession(
        device=device, autotune=True, compile_workers=0, cache_dir=tmp_path
    ) as s:
        if hasattr(execution, "variants"):
            request = execution.request(
                name="prq2-autotune",
                prepare_calls={n: prime for n in execution.token_counts},
                benchmark_calls={n: race for n in execution.token_counts},
            )
        else:
            request = execution.request(
                name="prq2-autotune", prepare_call=prime, benchmark_call=race
            )
        result = s.prepare((request,))
        assert execution.prepared is not None
    if mode == "a4":
        # Tuning ran: the heuristic and the forced M16 block were raced. (Pure A16
        # plans have only the heuristic block as a legal candidate.)
        assert result.benchmarked_candidates >= 2, result.benchmarked_candidates


@pytest.mark.parametrize(
    "codec,group,act",
    [("p1", 128, "silu"), ("p3", 128, "gelu_tanh"), ("p2", 32, "silu")],
)
def test_staged_only_gated_formats_default_to_staged_m128(codec, group, act):
    """Gated P1, P3 and P2 G32 A4, non-deterministic: above the fused loop's
    token limit the default is the staged M128 tile (CPU, no kernel runs)."""
    from types import SimpleNamespace

    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._preparation import _query
    from b12x.moe.fused_moe._tuning import TUNING
    from b12x.preparation import DeviceIdentity, FrozenMapping

    e, h, i = 128, 2816, 768
    plan = moe.plan_weights(
        source=PackedSource(
            format="prq2", prq2_group_size=group, w13_layout="w13", prq_codec=codec
        ),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity=act, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    # Query construction only reads immutable weight and device metadata.
    experts = SimpleNamespace(
        plan=plan,
        num_experts=e,
        hidden_size=h,
        intermediate_size=i,
        device=torch.device("cuda:0"),
        _impl=SimpleNamespace(can_share_input=lambda **kwargs: True),
    )
    device = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    routing = moe.RoutingSpec(deterministic_output=False)

    def default(tokens):
        capacity = moe.ExecutionCapacity(max_tokens=tokens, top_k=8)
        args = (capacity, tokens, routing, FrozenMapping(), FrozenMapping())
        return TUNING.configure(_query(experts, *args), device=device).default

    assert default(1024).backend == "w4a16"  # the fused loop within its limit
    staged = default(1025)
    assert (staged.backend, staged.dynamic_tile_m) == ("dynamic", 128)
    assert staged.nvfp4_materialize_intermediate and staged.nvfp4_share_input


def test_prq2_tuning_space_holds_the_m16_route_block():
    """The PRQ2 space races the heuristic and a forced M16 block, or only the block
    a query declares (CPU: the space itself, no kernel)."""
    from types import SimpleNamespace

    from b12x.moe.fused_moe._tuning import _tuning_parameters

    device = SimpleNamespace(sm_count=48)
    free = SimpleNamespace(source_format="prq2", w4a16_block_size_m=None)
    assert _tuning_parameters(free, device)["w4a16_block_size_m"] == (None, 16)
    pinned = SimpleNamespace(source_format="prq2", w4a16_block_size_m=8)
    assert _tuning_parameters(pinned, device)["w4a16_block_size_m"] == (8,)
