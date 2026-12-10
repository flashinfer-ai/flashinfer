"""NRV A4 MoE prefill with static activation scales (NRV2Weights.w13/w2_input_scale,
ModelOpt input_scale = A_x / 2688; the A4 quantizer multiplier is 1 / input_scale),
alone and with W2-s: the staged phases, the fused A4 loop and the default plans
against the B12X NVFP4 control fed with the same multipliers."""

import pytest
import torch

from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

from tests.experimental.b12x.moe.nrv2_validation import (  # noqa: F401
    drop_cached_expert_views,
    expand_nrv2_projection,
)
from tests.experimental.b12x.moe.test_nrv_w2s import (
    RELU2,
    SILU,
    _configs,
    _control_scales,
    _global,
    _projection,
)

# Nemotron-H A_x (one measured routed layer): FC1 11.3125, FC2 38.25.
A_X = (11.3125, 38.25)


def _input_scale(a_x, device):
    return (torch.tensor([a_x], dtype=torch.bfloat16).float() / 2688.0).to(device)


def _run(
    moe,
    session,
    source,
    weights,
    geometry,
    topk,
    act,
    x,
    ids,
    probs,
    config,
    deterministic=True,
    a16_max_tokens=0,
):
    from b12x.preparation import FrozenMapping, PreparedCall, require_prepared

    e, h, i = geometry
    plan = moe.plan_weights(
        source=source,
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity=act,
            io_dtype=torch.bfloat16,
            a16_max_tokens=a16_max_tokens,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    experts = moe.prepare_weights(plan=plan, weights=weights)
    output = torch.empty_like(x)
    tokens = x.shape[0]
    declaration = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
        routing=moe.RoutingSpec(
            apply_router_weight_on_input=False, deterministic_output=deterministic
        ),
        invocation=FrozenMapping({"fast_math": False}),
        override=config,
    )

    def primer(state):
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch, a=x, topk_ids=ids, topk_weights=probs, output=output
        )
        return PreparedCall(
            run=binding.run, output=output, owners=(scratch, binding, experts)
        )

    request = declaration.request(
        name=f"ax-{id(weights)}-{tokens}-{a16_max_tokens}", prepare_call=primer
    )
    session.prepare((request,))
    state = require_prepared(request.plan, "moe.decode")
    state = state.variants[tokens] if hasattr(state, "variants") else state
    primer(state).run()
    torch.cuda.synchronize()
    return output.clone()


@parametrize_product(
    {
        "w2s": [False, True],
        "codec,group,case": [
            ("p2", 128, RELU2),
            ("p1", 128, RELU2),
            ("p3", 128, RELU2),
            ("p2", 32, RELU2),
            ("p2", 16, RELU2),
            ("p2", 128, SILU),
        ],
        "tokens": [1, 8, 128, 512],
    },
    regular=pairwise_product_cases,  # --full: every combination
)
def test_moe_static_input_matches_nvfp4_control(w2s, codec, group, case, tokens):
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    (e, h, i), topk, act = case
    generator = torch.Generator().manual_seed(1408 + group + len(codec) + i)
    rows = 2 * i if act == "silu" else i
    up_seed, up_scale = (
        t.to(device) for t in _projection(codec, e, rows, h, group, generator)
    )
    down_seed, down_scale = (
        t.to(device) for t in _projection(codec, e, h, i, group, generator)
    )
    g13, g2 = (
        _global(up_scale, generator).to(device),
        _global(down_scale, generator).to(device),
    )
    up, up_sf = expand_nrv2_projection(up_seed, up_scale, codec=codec)
    down, down_sf = expand_nrv2_projection(down_seed, down_scale, codec=codec)
    one = torch.ones(1, dtype=torch.float32, device=device)
    s1, s2 = _input_scale(A_X[0], device), _input_scale(A_X[1], device)
    gs1, gs2 = torch.div(one, s1), torch.div(one, s2)
    extra = dict(w13_prefill_global=g13, w2_prefill_global=g2) if w2s else {}
    base = moe.PackedSource(
        format="nrv2", nrv2_group_size=group, nrv_codec=codec, nrv_w2s=w2s
    )
    static = moe.PackedSource(
        format="nrv2",
        nrv2_group_size=group,
        nrv_codec=codec,
        nrv_w2s=w2s,
        nrv_static_input=True,
    )
    nvfp4 = moe.PackedSource(format="modelopt_nvfp4")
    base_weights = moe.NRV2Weights(up_seed, up_scale, down_seed, down_scale, **extra)
    static_weights = moe.NRV2Weights(
        up_seed,
        up_scale,
        down_seed,
        down_scale,
        **extra,
        w13_input_scale=s1,
        w2_input_scale=s2,
    )
    if w2s:
        w13_sf, w2_sf = _control_scales(up_sf, g13), _control_scales(down_sf, g2)
        w13_g, w2_g = g13.contiguous(), g2.contiguous()
    else:
        w13_sf, w2_sf = up_sf, down_sf
        w13_g = w2_g = one.expand(e).contiguous()

    def control(a1, a2):
        return moe.PackedWeights(
            w13=up,
            w2=down,
            w13_block_scales=w13_sf,
            w2_block_scales=w2_sf,
            w13_global_scales=w13_g,
            w2_global_scales=w2_g,
            input_scale=a1,
            intermediate_scale=a2,
            immutable_input_scales=True,
        )

    xg = torch.Generator(device=device).manual_seed(21 + tokens)
    x = torch.randn(tokens, h, device=device, generator=xg) * (A_X[0] / 8)
    x[:, ::97] = 1.5 * A_X[0]  # past A_x: saturated block scales
    x = x.bfloat16()
    ids = (
        torch.rand(tokens, e, device=device, generator=xg)
        .topk(topk, -1)
        .indices.to(torch.int32)
        .contiguous()
    )
    probs = torch.softmax(torch.randn(tokens, topk, device=device, generator=xg), -1)
    staged, fused = _configs(moe)
    args = ((e, h, i), topk, act, x, ids, probs)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        out = {
            "base": _run(moe, session, base, base_weights, *args, staged),
            "base_control": _run(moe, session, nvfp4, control(one, one), *args, staged),
            "static": _run(moe, session, static, static_weights, *args, staged),
            "static_control": _run(
                moe, session, nvfp4, control(gs1, gs2), *args, staged
            ),
            # The default plan without determinism (M1: the FP32 atomic path for NRV
            # with unit globals; scaled globals must take another kernel).
            "static_default_nondet": _run(
                moe, session, static, static_weights, *args, None, False
            ),
        }
        # The default plan's reference (as test_nrv_w2s): P2 G128 takes the unstaged
        # dynamic tile, whose atomic route sums only the NVFP4 control on the same
        # default plan matches; the other formats take the fused A4 loop or the
        # staged phases: the staged output.
        # The same comparison for the unit-scale weights is the yardstick: the
        # default plan's route sums round differently from the reference's.
        out["base_default_nondet"] = _run(
            moe, session, base, base_weights, *args, None, False
        )
        if (codec, group) == ("p2", 128) and tokens > 128:
            out["nondet_reference"] = _run(
                moe, session, nvfp4, control(gs1, gs2), *args, None, False
            )
            out["base_nondet_reference"] = _run(
                moe, session, nvfp4, control(one, one), *args, None, False
            )
        else:
            out["nondet_reference"] = out["static"]
            out["base_nondet_reference"] = out["base"]
        if tokens <= 128:  # vLLM chunks of 1-128 tokens run the fused A4 loop
            out["static_fused"] = _run(
                moe, session, static, static_weights, *args, fused
            )
        # A16 decode ignores the static scales.
        out["a16_base"] = _run(
            moe, session, base, base_weights, *args, None, True, tokens
        )
        out["a16_static"] = _run(
            moe, session, static, static_weights, *args, None, True, tokens
        )
    base_bitwise = torch.equal(out["base"], out["base_control"])
    bitwise = torch.equal(out["static"], out["static_control"])
    ref = out["static_control"].float()
    rel = ((out["static"].float() - ref).norm() / ref.norm()).item()
    fused_bitwise = torch.equal(out.get("static_fused", out["static"]), out["static"])
    nondet_ref = out["nondet_reference"].float()
    nondet_rel = (
        (out["static_default_nondet"].float() - nondet_ref).norm() / nondet_ref.norm()
    ).item()
    base_ref = out["base_nondet_reference"].float()
    base_nondet_rel = (
        (out["base_default_nondet"].float() - base_ref).norm() / base_ref.norm()
    ).item()
    print(
        f"AX-MOE w2s={w2s} codec={codec} group={group} act={act} tokens={tokens} "
        f"base_bitwise={base_bitwise} static_bitwise={bitwise} rel_l2={rel:.3e} "
        f"fused_bitwise={fused_bitwise} default_nondet_rel_l2={nondet_rel:.3e} "
        f"base_default_nondet_rel_l2={base_nondet_rel:.3e}"
    )
    assert bitwise if base_bitwise else rel < 0.01
    assert fused_bitwise  # same NRV operand and multipliers, same K order
    assert base_nondet_rel < 0.03
    assert nondet_rel <= max(0.01, 1.5 * base_nondet_rel)
    assert torch.equal(out["a16_static"], out["a16_base"])
    change = (out["static"].float() - out["base"].float()).norm() / out[
        "base"
    ].float().norm()
    assert change > 1e-3  # the static multipliers are in effect


def test_static_flag_and_scales_go_together():
    from b12x.moe import fused_moe as moe
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    generator = torch.Generator().manual_seed(4)
    (e, h, i), _, act = RELU2
    up = [t.to(device) for t in _projection("p2", e, i, h, 128, generator)]
    down = [t.to(device) for t in _projection("p2", e, h, i, 128, generator)]
    s = _input_scale(A_X[0], device)

    def plan(flag):
        return moe.plan_weights(
            source=moe.PackedSource(format="nrv2", nrv_static_input=flag),
            activation=moe.ActivationSpec(
                mode="a4", nonlinearity=act, io_dtype=torch.bfloat16
            ),
            geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
        )

    with pytest.raises(ValueError, match="nrv_static_input"):
        moe.prepare_weights(plan=plan(True), weights=moe.NRV2Weights(*up, *down))
    with pytest.raises(ValueError, match="nrv_static_input"):
        moe.prepare_weights(
            plan=plan(False),
            weights=moe.NRV2Weights(*up, *down, w13_input_scale=s, w2_input_scale=s),
        )
    with pytest.raises(ValueError, match="both input scales"):
        moe.NRV2Weights(*up, *down, w13_input_scale=s)
    with pytest.raises(ValueError):
        moe.PackedSource(format="modelopt_nvfp4", nrv_static_input=True)


@pytest.mark.parametrize("flag", ["nrv_w2s", "nrv_static_input"])
def test_tensor_weight_plan_refuses_nrv_flags_without_nrv2(flag):
    """The tensor contract (plan_weights(quant_modes=...)) bypasses PackedSource:
    an NRV-only flag on a non-NRV source is refused, not silently dropped."""
    for module in (
        "cuda.bindings.driver",
        "triton",
        "cutlass",
    ):  # the planner needs them
        pytest.importorskip(module)
    from b12x.moe import fused_moe as moe

    with pytest.raises(ValueError, match="source_format='nrv2'"):
        moe.plan_weights(
            quant_modes="nvfp4",
            source_format="modelopt_nvfp4",
            activation="relu2",
            params_dtype=torch.bfloat16,
            num_experts=8,
            hidden_size=1024,
            intermediate_size=1024,
            **{flag: True},
        )


@pytest.mark.parametrize("w2s", [False, True])
def test_m1_dynamic_with_scaled_globals(w2s):
    """One token, unstaged dynamic kernel, no determinism: the NRV M1 FP32 atomic
    output needs unit globals, so scaled NRV globals must run another output mode
    (or be refused clearly), never give wrong values."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    (e, h, i), topk, act = RELU2
    generator = torch.Generator().manual_seed(77)
    up_seed, up_scale = (
        t.to(device) for t in _projection("p2", e, i, h, 128, generator)
    )
    down_seed, down_scale = (
        t.to(device) for t in _projection("p2", e, h, i, 128, generator)
    )
    g13, g2 = (
        _global(up_scale, generator).to(device),
        _global(down_scale, generator).to(device),
    )
    up, up_sf = expand_nrv2_projection(up_seed, up_scale, codec="p2")
    down, down_sf = expand_nrv2_projection(down_seed, down_scale, codec="p2")
    one = torch.ones(1, dtype=torch.float32, device=device)
    s1, s2 = _input_scale(A_X[0], device), _input_scale(A_X[1], device)
    extra = dict(w13_prefill_global=g13, w2_prefill_global=g2) if w2s else {}
    source = moe.PackedSource(format="nrv2", nrv_w2s=w2s, nrv_static_input=True)
    weights = moe.NRV2Weights(
        up_seed,
        up_scale,
        down_seed,
        down_scale,
        **extra,
        w13_input_scale=s1,
        w2_input_scale=s2,
    )
    if w2s:
        w13_sf, w2_sf, w13_g, w2_g = (
            _control_scales(up_sf, g13),
            _control_scales(down_sf, g2),
            g13.contiguous(),
            g2.contiguous(),
        )
    else:
        w13_sf, w2_sf, w13_g, w2_g = (
            up_sf,
            down_sf,
            one.expand(e).contiguous(),
            one.expand(e).contiguous(),
        )
    control = moe.PackedWeights(
        w13=up,
        w2=down,
        w13_block_scales=w13_sf,
        w2_block_scales=w2_sf,
        w13_global_scales=w13_g,
        w2_global_scales=w2_g,
        input_scale=torch.div(one, s1),
        intermediate_scale=torch.div(one, s2),
        immutable_input_scales=True,
    )
    x = (torch.randn(1, h, device=device) * (A_X[0] / 8)).bfloat16()
    ids = torch.randperm(e, device=device)[:topk].to(torch.int32)[None].contiguous()
    probs = torch.full((1, topk), 1.0 / topk, device=device)
    dynamic = moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_share_input=True,
    )
    args = ((e, h, i), topk, act, x, ids, probs)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        out = _run(moe, session, source, weights, *args, dynamic, False)
        ref = _run(
            moe,
            session,
            moe.PackedSource(format="modelopt_nvfp4"),
            control,
            *args,
            dynamic,
            False,
        )
        # Yardstick: the unit-scale W1 weights on the same M1 path against their control.
        base = _run(
            moe,
            session,
            moe.PackedSource(format="nrv2"),
            moe.NRV2Weights(up_seed, up_scale, down_seed, down_scale),
            *args,
            dynamic,
            False,
        )
        base_ref = _run(
            moe,
            session,
            moe.PackedSource(format="modelopt_nvfp4"),
            moe.PackedWeights(
                w13=up,
                w2=down,
                w13_block_scales=up_sf,
                w2_block_scales=down_sf,
                w13_global_scales=one.expand(e).contiguous(),
                w2_global_scales=one.expand(e).contiguous(),
                input_scale=one,
                intermediate_scale=one,
                immutable_input_scales=True,
            ),
            *args,
            dynamic,
            False,
        )
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    base_rel = (
        (base.float() - base_ref.float()).norm() / base_ref.float().norm()
    ).item()
    print(
        f"AX-M1 w2s={w2s} rel_l2={rel:.3e} base_rel_l2={base_rel:.3e} bitwise={torch.equal(out, ref)}"
    )
    # The yardstick itself must be small: the M1 path's FP32 sum of BF16-rounded
    # routes against the control's sum (about 1.2 % at these inputs).
    assert base_rel < 0.03
    assert rel <= max(0.01, 1.5 * base_rel)


def test_static_scales_refuse_the_dynamic_down_scale(monkeypatch):
    """B12X_ENABLE_DYNAMIC_DOWN_SCALE=1 would replace the static FC2 multiplier per
    tile: a static-scale plan refuses it."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()  # skips before the CUDA-only imports below
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe import _impl
    from b12x.preparation import PreparationSession

    (e, h, i), topk, act = RELU2
    generator = torch.Generator().manual_seed(6)
    up = [t.to(device) for t in _projection("p2", e, i, h, 128, generator)]
    down = [t.to(device) for t in _projection("p2", e, h, i, 128, generator)]
    s = _input_scale(A_X[0], device)
    source = moe.PackedSource(format="nrv2", nrv_static_input=True)
    weights = moe.NRV2Weights(*up, *down, w13_input_scale=s, w2_input_scale=s)
    monkeypatch.setattr(_impl, "_DYNAMIC_DOWN_SCALE_CACHE", True)
    x = (torch.randn(512, h, device=device) * 0.125).bfloat16()
    ids = (
        torch.rand(512, e, device=device)
        .topk(topk, -1)
        .indices.to(torch.int32)
        .contiguous()
    )
    probs = torch.full((512, topk), 1.0 / topk, device=device)
    dynamic = moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_share_input=True,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        with pytest.raises((ValueError, RuntimeError), match="DYNAMIC_DOWN_SCALE"):
            _run(
                moe,
                session,
                source,
                weights,
                (e, h, i),
                topk,
                act,
                x,
                ids,
                probs,
                dynamic,
                False,
            )
