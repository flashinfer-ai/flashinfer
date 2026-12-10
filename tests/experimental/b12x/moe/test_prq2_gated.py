"""Gated PRQ2 W2A4 (SwiGLU and GeGLU) against the expanded NVFP4 control.

The control is the same model with expanded ModelOpt NVFP4 weights. It runs the
same activation quantizers, routing, activation, and projection kernels. A
separate check compares GELU-tanh with an unquantized FP32 reference, so a
kernel that silently computes SiLU fails.
"""

from contextlib import contextmanager

import pytest
import torch

from tests.experimental.b12x.moe.prq2_validation import drop_cached_expert_views  # noqa: F401


_SCALE_VALUES = (0.0, -0.0, 2**-9, -(2**-9), 0.03125, -0.03125, 0.0625, -0.0625)


def _raw_projection(e, n, k, device, generator):
    """Random seeds and signed scales (as test_prq2.raw_weights), made per expert on the GPU."""
    seeds = torch.empty(e, n, k // 8, dtype=torch.uint16, device=device)
    scales = torch.empty(e, n, k // 128, dtype=torch.float8_e4m3fn, device=device)
    values = torch.tensor(_SCALE_VALUES, device=device)
    for expert in range(e):
        seeds[expert] = torch.randint(
            65536, (n, k // 8), device=device, generator=generator, dtype=torch.int32
        ).to(torch.uint16)
        index = torch.randint(
            len(values), (n, k // 128), device=device, generator=generator
        )
        scales[expert] = values[index].to(torch.float8_e4m3fn)
    return seeds, scales


def _gated_weights(e, h, i, device, *, seed=151):
    generator = torch.Generator(device=device).manual_seed(seed)
    return (
        *_raw_projection(e, 2 * i, h, device, generator),
        *_raw_projection(e, h, i, device, generator),
    )


def _expand(seeds, scales):
    """expand_prq2_projection per expert, to bound the int64 temporaries."""
    from tests.experimental.b12x.moe.prq2_validation import expand_prq2_projection

    parts = [
        expand_prq2_projection(seeds[j : j + 1], scales[j : j + 1])
        for j in range(seeds.shape[0])
    ]
    return torch.cat([p for p, _ in parts]), torch.cat([s for _, s in parts])


def pad_prq2_intermediate(w13_seeds, w13_scales, w2_seeds, w2_scales, padded):
    """Pad a gated PRQ2 expert set from I to ``padded`` rows (offline only).

    New FC1 rows get zero scales, so their up and gate outputs are exactly zero
    and the activation output is zero. New FC2 columns read only these zeros.
    """
    e, two_i, h8 = w13_seeds.shape
    i = two_i // 2
    pad = padded - i
    if pad < 0 or padded % 128 or i % 16:
        raise ValueError("padding must reach a multiple of 128 from I divisible by 16")

    def rows(seeds, scales):
        seeds = torch.cat([seeds, seeds.new_zeros(e, pad, h8)], 1)
        scales = torch.cat([scales, scales.new_zeros(e, pad, scales.shape[2])], 1)
        return seeds, scales

    up_seeds, up_scales = rows(w13_seeds[:, :i], w13_scales[:, :i])
    gate_seeds, gate_scales = rows(w13_seeds[:, i:], w13_scales[:, i:])
    k8 = padded // 8
    down_seeds = w2_seeds.new_zeros(e, w2_seeds.shape[1], k8)
    down_seeds[..., : w2_seeds.shape[2]] = w2_seeds
    down_scales = w2_scales.new_zeros(e, w2_scales.shape[1], padded // 128)
    down_scales[..., : w2_scales.shape[2]] = w2_scales
    return (
        torch.cat([up_seeds, gate_seeds], 1),
        torch.cat([up_scales, gate_scales], 1),
        down_seeds,
        down_scales,
    )


def _reference(x, ids, probs, w13_seeds, w13_scales, w2_seeds, w2_scales, activation):
    """FP32 routed gated MoE with dequantized PRQ2 weights and BF16 inputs."""
    from tests.experimental.b12x.moe.test_prq2 import decode

    w13 = decode(w13_seeds, w13_scales, 128).float()
    w2 = decode(w2_seeds, w2_scales, 128).float()
    i = w13.shape[1] // 2
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf = x.float()
    for slot in range(ids.shape[1]):
        expert = ids[:, slot].long()
        fc1 = torch.einsum("tk,tnk->tn", xf, w13[expert])
        up, gate = fc1[:, :i], fc1[:, i:]
        if activation == "silu":
            act = torch.nn.functional.silu(gate)
        else:
            act = torch.nn.functional.gelu(gate, approximate="tanh")
        inter = (act * up).bfloat16().float()
        out += probs[:, slot, None] * torch.einsum("tn,thn->th", inter, w2[expert])
    return out


@contextmanager
def _run_pair(weights, geometry, activation, x, ids, probs, config, deterministic):
    """Prepare PRQ2 and expanded NVFP4; yield their calls inside the preparation session."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import (
        FrozenMapping,
        PreparationSession,
        PreparedCall,
        require_prepared,
    )

    e, h, i, topk = geometry
    up_seed, up_scale, down_seed, down_scale = weights
    up, up_sf = _expand(up_seed, up_scale)
    down, down_sf = _expand(down_seed, down_scale)
    one = torch.ones(1, dtype=torch.float32, device=x.device)
    unit = one.expand(e).contiguous()
    sources = (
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
                w13_global_scales=unit,
                w2_global_scales=unit,
                input_scale=one,
                intermediate_scale=one,
                immutable_input_scales=True,
            ),
        ),
    )
    calls, states = [], []
    tokens = x.shape[0]
    with PreparationSession(
        device=x.device, autotune=False, compile_workers=0
    ) as session:
        for source, value in sources:
            plan = moe.plan_weights(
                source=moe.PackedSource(format=source),
                activation=moe.ActivationSpec(
                    mode="a4", nonlinearity=activation, io_dtype=torch.bfloat16
                ),
                geometry=moe.MoEGeometry(
                    num_experts=e, hidden_size=h, intermediate_size=i
                ),
            )
            experts = moe.prepare_weights(plan=plan, weights=value)
            if source == "prq2":
                prepared = experts._impl.representation_for("nvfp4")
                assert prepared.w13.shape == (e, 2 * i, h // 16)
                assert prepared.w13.untyped_storage().data_ptr() == (
                    experts._impl.w1_fp4.untyped_storage().data_ptr()
                )
            output = torch.empty_like(x)
            declaration = moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
                routing=moe.RoutingSpec(
                    apply_router_weight_on_input=False,
                    deterministic_output=deterministic,
                ),
                invocation=FrozenMapping({"fast_math": False}),
                override=config,
            )

            def primer(state, output=output, a=x, route_ids=ids, route_weights=probs):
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
                name=f"gated-w2a4-{activation}-{source}-{tokens}", prepare_call=primer
            )
            session.prepare((request,))
            state = require_prepared(request.plan, "moe.decode")
            state = state.variants[tokens] if hasattr(state, "variants") else state
            states.append((state, primer))
            calls.append(primer(state))
        yield calls, states


def _config(backend, tokens):
    from b12x.moe import fused_moe as moe

    staged = backend == "staged"
    # "dynamic<M>" runs the monolithic dynamic kernel with an M-row tile.
    tile = (
        128 if staged else int(backend[7:]) if backend.startswith("dynamic") else None
    )
    return moe.MoeDecodeConfig(
        backend="micro" if backend == "micro" else "dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=tile,
        dynamic_route_mode=None if backend == "micro" else "grouped",
        nvfp4_share_input=staged,
        nvfp4_materialize_intermediate=staged,
    )


# (experts, hidden, intermediate, top-k). Gemma 4 pads I=704 to 768.
_GEMMA4 = (128, 2816, 768, 8)
_E512_I640 = (512, 2560, 640, 10)
_E384_I2304 = (384, 5120, 2304, 6)


_SMALL = (4, 256, 384, 2)

_CASES = [
    pytest.param(1, _SMALL, "micro", id="small-m1-micro"),
    pytest.param(4, _SMALL, "micro", id="small-m4-micro"),
    pytest.param(256, _SMALL, "staged", id="small-m256-staged"),
    pytest.param(17, _SMALL, "dynamic16", id="small-m17-dynamic16"),
    pytest.param(256, _SMALL, "dynamic64", id="small-m256-dynamic64"),
    pytest.param(256, _SMALL, "dynamic128", id="small-m256-dynamic128"),
    pytest.param(1, _GEMMA4, "micro", id="gemma4-m1-micro"),
    pytest.param(8, _GEMMA4, "micro", id="gemma4-m8-micro"),
    pytest.param(4096, _GEMMA4, "staged", id="gemma4-m4096-staged"),
    # Short staged tiles (1-32 rows) take the deep A ring of the PRQ2 phases.
    pytest.param(8, _GEMMA4, "staged", id="gemma4-m8-staged"),
    pytest.param(64, _GEMMA4, "dynamic16", id="gemma4-m64-dynamic16"),
    pytest.param(512, _GEMMA4, "dynamic128", id="gemma4-m512-dynamic128"),
    pytest.param(1, _E512_I640, "micro", id="e512-i640-m1-micro"),
    pytest.param(8, _E512_I640, "micro", id="e512-i640-m8-micro"),
    pytest.param(4096, _E512_I640, "staged", id="e512-i640-m4096-staged"),
    pytest.param(64, _E512_I640, "staged", id="e512-i640-m64-staged"),
    pytest.param(64, _E512_I640, "dynamic16", id="e512-i640-m64-dynamic16"),
    pytest.param(512, _E512_I640, "dynamic128", id="e512-i640-m512-dynamic128"),
    pytest.param(1, _E384_I2304, "micro", id="e384-i2304-m1-micro"),
    pytest.param(8, _E384_I2304, "micro", id="e384-i2304-m8-micro"),
    pytest.param(4096, _E384_I2304, "staged", id="e384-i2304-m4096-staged"),
    pytest.param(64, _E384_I2304, "dynamic16", id="e384-i2304-m64-dynamic16"),
    pytest.param(512, _E384_I2304, "dynamic128", id="e384-i2304-m512-dynamic128"),
]


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("tokens,geometry,backend", _CASES)
def test_gated_w2a4_matches_expanded_nvfp4(tokens, geometry, backend, activation):
    """Compact gated PRQ2 equals expanded NVFP4, eager and in a replayed graph."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    e, h, i, topk = geometry
    weights = _gated_weights(e, h, i, device)
    original = [t.clone() for t in weights]
    generator = torch.Generator(device=device).manual_seed(731)
    x = (torch.randn(tokens, h, device=device, generator=generator) * 0.125).bfloat16()
    ids = (
        torch.arange(tokens * topk, device=device, dtype=torch.int32).reshape(
            tokens, topk
        )
        % e
    )
    probs = torch.softmax(
        torch.randn(tokens, topk, device=device, generator=generator), -1
    )
    # The fixed-order route sum gives arithmetic parity; the atomic BF16 route
    # sum depends on the addition order (about 1% between two runs).
    # The gated staged phases admit it at the model shapes only.
    deterministic = backend.startswith("dynamic") or (
        backend == "staged" and geometry != _SMALL
    )
    with _run_pair(
        weights,
        geometry,
        activation,
        x,
        ids,
        probs,
        _config(backend, tokens),
        deterministic,
    ) as (calls, states):
        _check_pair(calls, states, x, ids, probs, e)
    for before, after in zip(original, weights):
        assert torch.equal(before, after)


def _check_pair(calls, states, x, ids, probs, e):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from tests.experimental.b12x.moe.prq2_validation import check_a4_equivalence
    from tests.experimental.b12x.moe.test_nvfp4_phase_kernels import _bf16_output_bound

    for _ in range(2):
        for call in calls:
            with kernel_resolution_guard("gated W2A4 eager"):
                call.run()
        actual, reference = calls[0].output.float(), calls[1].output.float()
        assert torch.isfinite(actual).all() and actual.abs().max() > 0
        check_a4_equivalence(
            actual, reference, absolute_bound=_bf16_output_bound(reference)
        )
        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("gated W2A4 graph capture"):
            with torch.cuda.graph(graph):
                for call in calls:
                    call.run()
        ids.copy_((ids + 1) % e)
        probs.copy_(probs.flip(-1))
        x.mul_(0.5)
        for call in calls:
            call.output.fill_(float("nan"))
        with kernel_resolution_guard("gated W2A4 graph replay"):
            graph.replay()
        # The exact-state check: an eager control on cloned, changed inputs.
        control_state, primer = states[1]
        fresh = primer(
            control_state,
            output=torch.empty_like(x),
            a=x.clone(),
            route_ids=ids.clone(),
            route_weights=probs.clone(),
        )
        with kernel_resolution_guard("gated W2A4 changed-input control"):
            fresh_output = fresh.run()
        for call in calls:
            bound = call.owners[1]
            assert bound.a.data_ptr() == x.data_ptr()
            assert bound.topk_ids.data_ptr() == ids.data_ptr()
            assert bound.topk_weights.data_ptr() == probs.data_ptr()
            check_a4_equivalence(
                call.output,
                fresh_output,
                absolute_bound=_bf16_output_bound(fresh_output),
            )


@pytest.mark.parametrize(
    "backend,tokens", [("micro", 1), ("staged", 256), ("dynamic128", 256)]
)
def test_gelu_tanh_matches_fp32_reference(backend, tokens):
    """GELU-tanh output is closer to its FP32 reference than to SiLU's."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    geometry = _SMALL
    e, h, i, topk = geometry
    weights = _gated_weights(e, h, i, device)
    generator = torch.Generator(device=device).manual_seed(5)
    # These inputs give O(1) gate values, where GELU and SiLU differ.
    x = (torch.randn(tokens, h, device=device, generator=generator) * 0.25).bfloat16()
    ids = (
        torch.arange(tokens * topk, device=device, dtype=torch.int32).reshape(
            tokens, topk
        )
        % e
    )
    probs = torch.softmax(
        torch.randn(tokens, topk, device=device, generator=generator), -1
    )
    with _run_pair(
        weights, geometry, "gelu_tanh", x, ids, probs, _config(backend, tokens), False
    ) as (calls, _):
        with kernel_resolution_guard("GELU-tanh reference"):
            calls[0].run()
        actual = calls[0].output.float()
    errors = {}
    for activation in ("gelu_tanh", "silu"):
        reference = _reference(x, ids, probs, *weights, activation)
        errors[activation] = float((actual - reference).norm() / reference.norm())
    print(f"GELU-tanh relative L2 error against FP32 references: {errors}")
    # The A4 activation quantization alone gives about 0.15 to 0.2 here.
    assert errors["gelu_tanh"] < 0.3
    assert errors["gelu_tanh"] < 0.8 * errors["silu"]


def test_gemma4_padding_preserves_unpadded_math():
    """Zero-scale padding of I=704 to 768 keeps the FP32 reference unchanged."""
    e, h, i, topk = 4, 256, 704, 2
    from tests.experimental.b12x.moe.test_prq2 import raw_weights

    up_seed, up_scale = raw_weights(e, 2 * i, h, 128)
    full_down_seed, down_scale = raw_weights(e, h, 768, 128)
    # An I=704 FC2 checkpoint keeps a partial last G128 group (6 scale groups).
    down_seed = full_down_seed[..., : i // 8].contiguous()
    padded = pad_prq2_intermediate(up_seed, up_scale, down_seed, down_scale, 768)
    assert padded[0].shape == (e, 2 * 768, h // 8) and padded[2].shape == (e, h, 96)
    x = torch.randn(3, h).bfloat16()
    ids = torch.tensor([[0, 1], [2, 3], [1, 2]], dtype=torch.int32)
    probs = torch.full((3, topk), 0.5)
    from tests.experimental.b12x.moe.test_prq2 import decode

    w13 = decode(up_seed, up_scale, 128).float()
    w2 = decode(full_down_seed, down_scale, 128).float()[..., :i]
    want = torch.zeros(3, h)
    for slot in range(topk):
        expert = ids[:, slot].long()
        fc1 = torch.einsum("tk,tnk->tn", x.float(), w13[expert])
        inter = (torch.nn.functional.silu(fc1[:, i:]) * fc1[:, :i]).bfloat16().float()
        want += probs[:, slot, None] * torch.einsum("tn,thn->th", inter, w2[expert])
    got = _reference(x, ids, probs, *padded, "silu")
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "backend,tokens,route_planner,deterministic,geometry",
    [
        ("dynamic16", 17, "internal", True, _SMALL),
        # The external (Triton) planner runs only for non-deterministic M16.
        ("dynamic16", 17, "triton", False, _SMALL),
        ("dynamic64", 64, "internal", True, _SMALL),
        ("micro", 4, "internal", False, _SMALL),
        # Deterministic split FC2 (staged phases, model shapes only) does not
        # clear route rows: the warm-up leaves data in the skipped rows.
        ("staged", 8, "internal", True, _GEMMA4),
    ],
    ids=["dynamic16", "dynamic16-triton", "dynamic64", "micro", "staged-split-fc2"],
)
def test_dynamic_int64_route_ids_out_of_range_contribute_zero(
    backend, tokens, route_planner, deterministic, geometry
):
    """The unstaged dynamic and micro kernels (PRQ2 and the NVFP4 control) read
    int64 route ids. 1 << 32 (expert 0 if narrowed first) and an id equal to the
    expert count contribute zero: the output equals the run with those slots at
    -1. A first run with valid ids leaves stale route rows, so a deterministic
    top-k sum that read the skipped routes would differ."""
    from dataclasses import replace

    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    e, h, i, topk = geometry
    weights = _gated_weights(e, h, i, device)
    generator = torch.Generator(device=device).manual_seed(733)
    x = (torch.randn(tokens, h, device=device, generator=generator) * 0.125).bfloat16()
    ids = (
        torch.arange(tokens * topk, device=device, dtype=torch.int64).reshape(
            tokens, topk
        )
        % e
    )
    rows = torch.arange(tokens, device=device)
    invalid = ids.clone()
    invalid[:, 1] = torch.where(rows % 2 == 0, 1 << 32, e)
    dropped = ids.clone()
    dropped[:, 1] = -1
    probs = torch.softmax(
        torch.randn(tokens, topk, device=device, generator=generator), -1
    )
    config = replace(_config(backend, tokens), route_planner=route_planner)
    with _run_pair(weights, geometry, "silu", x, ids, probs, config, deterministic) as (
        calls,
        _,
    ):
        for call in calls:
            call.run()  # valid ids: every route row now holds data
        ids.copy_(invalid)
        actual = []
        for call in calls:
            call.run()
            actual.append(call.output.clone())
        ids.copy_(dropped)
        for call, output in zip(calls, actual):
            call.run()
            assert torch.isfinite(output).all() and output.abs().max() > 0
            if deterministic:
                assert torch.equal(output, call.output)
            else:  # atomic route sums: order-dependent rounding only
                diff = (output.float() - call.output.float()).abs().max()
                assert diff <= 0.02 * call.output.float().abs().max(), diff
