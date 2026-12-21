"""PRQ2 hybrid: A4 prefill and A16 decode on one stored W2A4 weight set."""

from dataclasses import replace

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.execution import PreparedWeightLayout
from tests.experimental.b12x.moe.prq2_validation import drop_cached_expert_views  # noqa: F401


def _plan(
    a16_max_tokens,
    *,
    mode="a4",
    group=128,
    geometry=(2, 128, 256),
    nonlinearity="relu2",
    w13_layout="w13",
    static=False,
):
    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(
            format="prq2",
            prq2_group_size=group,
            prq_static_input=static,
            w13_layout=w13_layout,
        ),
        activation=moe.ActivationSpec(
            mode=mode,
            nonlinearity=nonlinearity,
            io_dtype=torch.bfloat16,
            a16_max_tokens=a16_max_tokens,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


@pytest.mark.parametrize("cutoff", [1, 128])
def test_cutoff_selects_prq2_r128_on_the_a4_layout(cutoff):
    plain, hybrid = _plan(0)._impl, _plan(cutoff)._impl
    # PRQ2 A4 plans keep the W4A16 route (fused A4 loop) on the same planes.
    assert plain.quant_modes == frozenset({"nvfp4", "w4a16"})
    assert plain.required_weight_layout("w4a16") is plain.required_weight_layout(
        "nvfp4"
    )
    assert hybrid.quant_modes == frozenset({"nvfp4", "w4a16"})
    assert hybrid.w4a16_scale_format == "prq2_r128"
    # One prepared layout serves both modes, so no W2A16 copy is planned.
    layout = hybrid.required_weight_layout("nvfp4")
    assert layout is PreparedWeightLayout.PRQ2_COMPACT
    assert hybrid.required_weight_layout("w4a16") is layout
    assert _plan(0, mode="a16")._impl.w4a16_scale_format == hybrid.w4a16_scale_format


def test_a16_rejects_token_cutoff():
    with pytest.raises(ValueError, match="A16 token cutoff"):
        _plan(1, mode="a16")


def test_gated_silu_requires_up_first_rows_and_keeps_one_layout():
    gated = _plan(128, nonlinearity="silu")._impl
    assert gated.quant_modes == frozenset({"nvfp4", "w4a16"})
    assert gated.w4a16_scale_format == "prq2_r128"
    assert gated.required_weight_layout("w4a16") is gated.required_weight_layout(
        "nvfp4"
    )
    with pytest.raises(ValueError, match="up-first"):
        _plan(128, nonlinearity="silu", w13_layout="w31")


def test_gelu_tanh_plans_keep_the_a16_route_on_one_layout():
    for cutoff in (0, 128):
        gated = _plan(cutoff, nonlinearity="gelu_tanh")._impl
        assert gated.quant_modes == frozenset({"nvfp4", "w4a16"})
        assert gated.w4a16_scale_format == "prq2_r128"
        assert gated.required_weight_layout("w4a16") is gated.required_weight_layout(
            "nvfp4"
        )
    assert _plan(0, mode="a16", nonlinearity="gelu_tanh")._impl.quant_modes == (
        frozenset({"w4a16"})
    )
    # ModelOpt NVFP4 GELU-tanh plans both precisions (the W4A16 kernel has GELU-tanh).
    modelopt_gelu = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4"),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity="gelu_tanh",
            io_dtype=torch.bfloat16,
            a16_max_tokens=1,
        ),
        geometry=moe.MoEGeometry(num_experts=2, hidden_size=128, intermediate_size=256),
    )
    assert "w4a16" in modelopt_gelu._impl.quant_modes


# GPU check: the A16 output on the A4 planes meets the PRQ2 A16 BF16 output bound
# against a decoded reference up to the cutoff; above the cutoff it equals plain W2A4.
H, TOPK, E, I = 1024, 9, 240, 1536


def _run(experts, x, ids, weights, *, override=None):
    from b12x.preparation import PreparationSession, PreparedCall

    plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=x.shape[0], top_k=ids.shape[1]),
        invocation={"fast_math": False},
        override=override,
        routing=moe.RoutingSpec(deterministic_output=True),
    )
    owned = {}

    def prepare_for(tokens):
        def prepare_call(state):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
                for spec in state.scratch.scratch_specs()
            )
            if tokens == x.shape[0]:
                owned["scratch"] = scratch
            out = torch.empty_like(x[:tokens])
            binding = state.bind(
                a=x[:tokens],
                topk_ids=ids[:tokens],
                topk_weights=weights[:tokens],
                output=out,
                scratch=scratch,
            )
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(scratch, binding)
            )

        return prepare_call

    with PreparationSession(
        device=x.device, autotune=False, compile_workers=0
    ) as session:
        if hasattr(plan, "variants"):
            calls = {n: prepare_for(n) for n in plan.token_counts}
            request = plan.request(name="prq2-hybrid", prepare_calls=calls)
        else:
            request = plan.request(name="prq2-hybrid", prepare_call=prepare_for(len(x)))
        session.prepare((request,))
        output = torch.empty_like(x)
        binding = moe.bind(
            plan,
            a=x,
            topk_ids=ids,
            topk_weights=weights,
            output=output,
            scratch=owned["scratch"],
        )
        moe.run(binding=binding)
        torch.cuda.synchronize()
        return plan, output.clone()


@pytest.mark.parametrize(
    "cutoff,token_counts", [(1, (1, 2)), (128, (1, 2, 8, 9, 32, 128, 129))]
)
def test_hybrid_a16_meets_the_bf16_bound_and_prefill_matches_w2a4(cutoff, token_counts):
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("The PRQ2 hybrid runs on SM12x")
    gen = torch.Generator().manual_seed(1234)
    weights = moe.PRQ2Weights(
        w13_seeds=torch.randint(0, 65536, (E, I, H // 8), generator=gen)
        .to(torch.uint16)
        .to(device)
        .view(torch.uint8),
        w13_scales=(torch.randn(E, I, H // 128, generator=gen) * 0.02)
        .to(torch.float8_e4m3fn)
        .to(device),
        w2_seeds=torch.randint(0, 65536, (E, H, I // 8), generator=gen)
        .to(torch.uint16)
        .to(device)
        .view(torch.uint8),
        w2_scales=(torch.randn(E, H, I // 128, generator=gen) * 0.02)
        .to(torch.float8_e4m3fn)
        .to(device),
    )
    geometry = (E, H, I)
    plain = moe.prepare_weights(plan=_plan(0, geometry=geometry), weights=weights)
    hybrid = moe.prepare_weights(plan=_plan(cutoff, geometry=geometry), weights=weights)
    for name, source in (
        ("w1_fp4", weights.w13_seeds),
        ("w2_fp4", weights.w2_seeds),
        ("w1_blockscale", weights.w13_scales),
        ("w2_blockscale", weights.w2_scales),
    ):
        assert getattr(hybrid._impl, name).data_ptr() == source.data_ptr()
        assert getattr(plain._impl, name).data_ptr() == source.data_ptr()
    for tokens in token_counts:
        x = torch.randn(tokens, H, generator=gen).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(E, generator=gen)[:TOPK] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        route_weights = torch.softmax(torch.randn(tokens, TOPK, generator=gen), -1)
        route_weights = route_weights.to(device)
        plan, actual = _run(hybrid, x, ids, route_weights)
        if tokens <= cutoff:
            previous = torch.backends.cuda.matmul.fp32_precision
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            try:
                expected = _reference(weights, x, ids, route_weights, I, "relu2")
            finally:
                torch.backends.cuda.matmul.fp32_precision = previous
        else:
            _, expected = _run(plain, x, ids, route_weights)
        query = plan.variants[tokens].query if hasattr(plan, "variants") else plan.query
        assert query.quant_mode == ("w4a16" if tokens <= cutoff else "nvfp4")
        if tokens <= cutoff:
            _assert_bf16_bound(actual, expected)
        else:
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
                tokens
            )


def _random_prq2(e, n13, h, i, gen, device, group=128):
    def seeds(*shape):
        return torch.randint(0, 65536, shape, generator=gen).to(torch.uint16).to(device)

    def scales(*shape):
        return (
            (torch.randn(*shape, generator=gen) * 0.02)
            .to(torch.float8_e4m3fn)
            .to(device)
        )

    return moe.PRQ2Weights(
        w13_seeds=seeds(e, n13, h // 8).view(torch.uint8),
        w13_scales=scales(e, n13, h // group),
        w2_seeds=seeds(e, h, i // 8).view(torch.uint8),
        w2_scales=scales(e, h, i // group),
    )


def _decoded(seeds, scales):
    """BF16 weights [..., N, K] of PRQ2 seeds and signed scales (test oracle); G from shapes."""
    if seeds.dtype == torch.uint8:  # seed bytes -> uint16 seeds
        seeds = seeds.contiguous().view(torch.uint16)
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    shifts = 4 * torch.arange(8, device=seeds.device)
    codes = ((words[..., None] >> shifts) & 15).flatten(-2)
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=seeds.device,
    )
    group = codes.shape[-1] // scales.shape[-1]
    return values[codes] * scales.float().repeat_interleave(group, dim=-1)


def _reference(weights, x, ids, route_weights, i, activation):
    """FP32 MoE output from decoded weights, with BF16 rounding of FC1 and the activation."""
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for expert in ids.unique().tolist():
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        w13 = _decoded(weights.w13_seeds[expert], weights.w13_scales[expert])
        w2 = _decoded(weights.w2_seeds[expert], weights.w2_scales[expert])
        h = (x[tokens].float() @ w13.T).bfloat16().float()
        if activation == "silu":
            up, gate = h[:, :i], h[:, i:]  # up-first FC1 rows
            act = torch.nn.functional.silu(gate).bfloat16().float() * up
        elif activation == "gelu_tanh":
            up, gate = h[:, :i], h[:, i:]
            gelu = torch.nn.functional.gelu(gate, approximate="tanh")
            act = gelu.bfloat16().float() * up
        else:
            act = h.relu().square()
        y = act.bfloat16().float() @ w2.T
        out.index_add_(0, tokens, y * route_weights[tokens, slots, None].float())
    return out


def _assert_bf16_bound(actual, expected):
    """The PRQ2 A16 output bound of test_prq2.py::test_fused_prq2_relu2_routes."""
    actual = actual.float()
    delta = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
    assert torch.isfinite(actual).all()
    assert delta < 0.015, f"relative L2={delta.item()}"
    torch.testing.assert_close(
        actual, expected, rtol=0.03, atol=float(expected.abs().max()) * 0.01
    )


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
def test_gated_a16_on_the_a4_planes_meets_the_bf16_bound(activation):
    """Up-first [up, gate] A4 planes, read in place, against a decoded reference.
    GELU-tanh must also be far from the SiLU reference (a kernel that silently
    computes SiLU fails)."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("The PRQ2 hybrid runs on SM12x")
    e, h, i, topk = 64, 1024, 640, 8
    gen = torch.Generator().manual_seed(4321)
    weights = _random_prq2(e, 2 * i, h, i, gen, device)
    geometry = (e, h, i)
    hybrid = moe.prepare_weights(
        plan=_plan(128, geometry=geometry, nonlinearity=activation), weights=weights
    )
    assert hybrid._impl.w1_fp4.data_ptr() == weights.w13_seeds.data_ptr()
    for tokens in (1, 8, 32, 128):
        x = torch.randn(tokens, h, generator=gen).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1)
        route_weights = route_weights.to(device)
        plan, actual = _run(hybrid, x, ids, route_weights)
        assert plan.query.quant_mode == "w4a16"
        previous = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        try:
            expected = _reference(weights, x, ids, route_weights, i, activation)
            other = _reference(weights, x, ids, route_weights, i, "silu")
        finally:
            torch.backends.cuda.matmul.fp32_precision = previous
        _assert_bf16_bound(actual, expected)
        if activation == "gelu_tanh":
            delta = (actual.float() - other).norm() / other.norm()
            assert delta > 0.05, f"GELU-tanh output is close to SiLU: {delta.item()}"


def _a4_reference(weights, x, ids, route_weights, i, activation):
    """FP32 reference of the A4 kernels (test_prq2_a4_fused oracle): NVFP4 input,
    BF16 activation rounding, NVFP4 requant of the activation, FC2."""
    from tests.experimental.b12x.moe.test_prq2_a4_fused import _nvfp4

    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xq = _nvfp4(x.float())
    for expert in ids.unique().tolist():
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        w13 = _decoded(weights.w13_seeds[expert], weights.w13_scales[expert]).double()
        w2 = _decoded(weights.w2_seeds[expert], weights.w2_scales[expert]).double()
        h = (xq[tokens].double() @ w13.T).float()
        up, gate = h[:, :i], h[:, i:]
        g = (
            torch.nn.functional.gelu(gate, approximate="tanh")
            if activation == "gelu_tanh"
            else torch.nn.functional.silu(gate)
        )
        act = _nvfp4((g * up).bfloat16().float())
        y = (act.double() @ w2.T).float()
        out.index_add_(0, tokens, y * route_weights[tokens, slots, None].float())
    return out


@pytest.mark.parametrize("activation", ["gelu_tanh", "silu"])
def test_gemma4_g64_a16_and_a4_at_i_704(activation):
    """Gemma 4 routed shape at the true I 704 with FC2 G64: A16 on the A4 planes
    meets the BF16 bound; A4 (fused loop) meets the NVFP4-oracle bound."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("The PRQ2 hybrid runs on SM12x")
    e, h, i, topk = 128, 2816, 704, 8
    gen = torch.Generator().manual_seed(704)
    weights = _random_prq2(e, 2 * i, h, i, gen, device, group=64)
    geometry = (e, h, i)
    hybrid = moe.prepare_weights(
        plan=_plan(128, geometry=geometry, nonlinearity=activation, group=64),
        weights=weights,
    )
    a4 = moe.prepare_weights(
        plan=_plan(0, geometry=geometry, nonlinearity=activation, group=64),
        weights=weights,
    )
    assert hybrid._impl.w2_fp4.data_ptr() == weights.w2_seeds.data_ptr()
    for tokens in (1, 8, 32, 128):
        x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1)
        route_weights = route_weights.to(device)
        plan, actual = _run(hybrid, x, ids, route_weights)
        assert plan.query.quant_mode == "w4a16"
        plan4, actual4 = _run(a4, x, ids, route_weights)
        assert plan4.query.quant_mode == "nvfp4"
        previous = torch.backends.cuda.matmul.fp32_precision
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        try:
            expected = _reference(weights, x, ids, route_weights, i, activation)
            expected4 = _a4_reference(weights, x, ids, route_weights, i, activation)
        finally:
            torch.backends.cuda.matmul.fp32_precision = previous
        _assert_bf16_bound(actual, expected)
        delta = (actual4.float() - expected4).norm() / expected4.norm()
        assert torch.isfinite(actual4).all()
        assert delta < 0.01, f"A4 relative L2={delta.item()} at N={tokens}"
        torch.testing.assert_close(
            actual4.float(),
            expected4,
            rtol=0.03,
            atol=float(expected4.abs().max()) * 0.02,
        )


@pytest.mark.parametrize("activation", ["gelu_tanh", "silu"])
@pytest.mark.parametrize("tokens", [129, 512])
def test_gemma4_g64_a4_prefill_at_i_704(activation, tokens):
    """Check G64 prefill at I = 704 against the A4 reference."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("The PRQ2 hybrid runs on SM12x")
    e, h, i, topk = 128, 2816, 704, 8
    gen = torch.Generator().manual_seed(705)
    weights = _random_prq2(e, 2 * i, h, i, gen, device, group=64)
    a4 = moe.prepare_weights(
        plan=_plan(0, geometry=(e, h, i), nonlinearity=activation, group=64),
        weights=weights,
    )
    x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), -1).to(
        device
    )
    plan, actual = _run(a4, x, ids, route_weights)
    assert plan.query.quant_mode == "nvfp4"
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    try:
        expected = _a4_reference(weights, x, ids, route_weights, i, activation)
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
    delta = (actual.float() - expected).norm() / expected.norm()
    assert torch.isfinite(actual).all()
    assert delta < 0.01, f"A4 relative L2={delta.item()} at N={tokens}"
    torch.testing.assert_close(
        actual.float(), expected, rtol=0.03, atol=float(expected.abs().max()) * 0.02
    )


def test_prq2_g128_staged_prefill_matches_dynamic():
    from b12x.moe.fused_moe._tuning import _default_config
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    e, i, topk, tokens = 256, 2048, 22, 512
    gen = torch.Generator().manual_seed(1234)
    weights = replace(
        _random_prq2(e, i, H, i, gen, device),
        w13_input_scale=torch.tensor([11.3125 / 2688], device=device),
        w2_input_scale=torch.tensor([38.25 / 2688], device=device),
    )
    experts = moe.prepare_weights(
        plan=_plan(0, geometry=(e, H, i), static=True), weights=weights
    )
    x = torch.randn(tokens, H, generator=gen).bfloat16().to(device)
    ids = torch.rand(tokens, e, generator=gen).topk(topk).indices.int().to(device)
    probs = torch.randn(tokens, topk, generator=gen).softmax(-1).to(device)
    plan, staged = _run(experts, x, ids, probs)
    config = _default_config(plan.query, None)
    assert config.nvfp4_materialize_intermediate
    _, dynamic = _run(
        experts,
        x,
        ids,
        probs,
        override=replace(config, nvfp4_materialize_intermediate=False),
    )
    # Staging rounds the intermediate to BF16 before G16 requantization.
    assert (staged.float() - dynamic.float()).norm() / dynamic.float().norm() < 0.02


def test_activation_override_graph_replay():
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    gen = torch.Generator().manual_seed(1234)
    experts = moe.prepare_weights(
        plan=_plan(0, geometry=(E, H, I)),
        weights=_random_prq2(E, I, H, I, gen, device),
    )._impl
    tokens = 32
    x = torch.randn(tokens, H, device=device, dtype=torch.bfloat16)
    ids = torch.rand(tokens, E, device=device).topk(TOPK).indices.int()
    probs = torch.randn(tokens, TOPK, device=device).softmax(-1)

    def caps(mode):
        return moe.Caps(
            max_tokens=tokens,
            num_topk=TOPK,
            device=x.device,
            weight_plan=experts.plan,
            quant_mode=mode,
            route_num_experts=0,
            deterministic_output=True,
        )

    plan = moe.plan(caps("w4a16"), prepare_both_modes=True)
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

    def run(p, mode="any"):
        out = torch.empty_like(x)
        binding = moe.bind(
            p,
            required_mode=mode,
            scratch=scratch,
            a=x,
            experts=experts,
            topk_ids=ids,
            topk_weights=probs,
            output=out,
        )
        moe.run(binding=binding)
        return out

    graphs = {}
    fixed = {"a16": moe.plan(caps("w4a16")), "quantized": moe.plan(caps("nvfp4"))}
    for mode in fixed:
        run(plan, mode)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run(plan, mode)
        graphs[mode] = graph, output

    for _ in range(2):
        x.normal_()
        for mode, reference in fixed.items():
            expected = run(reference)
            graph, output = graphs[mode]
            graph.replay()
            assert torch.equal(output, expected)
        assert not torch.equal(graphs["a16"][1], graphs["quantized"][1])
