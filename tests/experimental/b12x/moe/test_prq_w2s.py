"""PRQ A4 MoE prefill with W2-s block scales: the staged phases and the fused A4 loop against
the B12X NVFP4 control fed with the W2-s operand (codes unchanged, s8 = T_G[|g|], global G)."""

import dataclasses

import pytest
import torch

from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

from tests.experimental.b12x.moe.prq2_validation import (  # noqa: F401
    drop_cached_expert_views,
    expand_prq2_projection,
)

# Admitted staged shapes: Nemotron-H ReLU2 (240 x 1536, top-9), E512/I640 gated SiLU.
RELU2 = ((240, 1024, 1536), 9, "relu2")
SILU = ((128, 2816, 768), 8, "silu")


def _projection(codec, e, n, k, group, generator):
    from b12x._lib.prq_codec import pack_p3_seeds

    if codec == "p3":
        seeds = pack_p3_seeds(torch.randint(4096, (e, n, k // 4), generator=generator))
    else:
        per_seed = 16 if codec == "p1" else 8
        seeds = torch.randint(65536, (e, n, k // per_seed), generator=generator).to(
            torch.uint16
        )
    mag = torch.randint(2, 25, (e, n, k // group), generator=generator)
    mag = torch.where(torch.rand(mag.shape, generator=generator) < 0.02, 0, mag)
    sign = torch.randint(2, mag.shape, generator=generator) << 7
    scales = (mag | sign).to(torch.uint8).view(torch.float8_e4m3fn)
    return seeds.view(torch.uint8), scales


def _global(scales, generator):
    """G per expert from A_w = max|w| x U(1.8, 2.4) in BF16 (the export's A_w / max|w|)."""
    from b12x._lib.prq_codec import w2s_global

    amax = 6.0 * scales.float().abs().flatten(1).amax(1).cpu()
    return w2s_global(
        (amax * (1.8 + 0.6 * torch.rand(amax.shape, generator=generator))).bfloat16()
    )


def _control_scales(swizzled, g):
    from b12x._lib.prq_codec import w2s_scale_table

    table = w2s_scale_table(g).to(swizzled.device)
    return torch.gather(table, 1, swizzled.view(torch.uint8).long()).view(
        torch.float8_e4m3fn
    )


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
    mode="a4",
    a16_max_tokens=0,
    route_dtypes=None,
):
    from b12x.preparation import FrozenMapping, PreparedCall, require_prepared

    e, h, i = geometry
    plan = moe.plan_weights(
        source=source,
        activation=moe.ActivationSpec(
            mode=mode,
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
        if route_dtypes is not None:  # the dtype only: keep no scratch alive
            route = getattr(binding, "route_output", None)
            route_dtypes.append(None if route is None else route.dtype)
        return PreparedCall(
            run=binding.run, output=output, owners=(scratch, binding, experts)
        )

    request = declaration.request(
        name=f"w2s-{id(weights)}-{tokens}", prepare_call=primer
    )
    session.prepare((request,))
    state = require_prepared(request.plan, "moe.decode")
    state = state.variants[tokens] if hasattr(state, "variants") else state
    primer(state).run()
    torch.cuda.synchronize()
    return output.clone()


def _configs(moe):
    staged = moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_share_input=True,
        nvfp4_materialize_intermediate=True,
    )
    fused = moe.MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
    )
    return staged, fused


_CONTROL_CELLS = [(c, g, RELU2) for c in ("p2", "p1", "p3") for g in (128, 32, 16)] + [
    ("p2", 128, SILU)
]


@parametrize_product(
    {"codec,group,case": _CONTROL_CELLS, "tokens": [8, 128, 512]},
    # Each codec/group/shape cell once, token counts in turn; --full: all 30 cells.
    # P2 G128 ReLU2 takes 512 (its own nondeterministic staged branch).
    regular=[(cell, (512, 128, 8)[i % 3]) for i, cell in enumerate(_CONTROL_CELLS)],
)
def test_moe_w2s_matches_nvfp4_control(codec, group, case, tokens):
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    (e, h, i), topk, act = case
    generator = torch.Generator().manual_seed(1208 + group + len(codec) + i)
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
    up, up_sf = expand_prq2_projection(up_seed, up_scale, codec=codec)
    down, down_sf = expand_prq2_projection(down_seed, down_scale, codec=codec)
    one = torch.ones(1, dtype=torch.float32, device=device)
    unit = one.expand(e).contiguous()
    prq = moe.PackedSource(format="prq2", prq2_group_size=group, prq_codec=codec)
    w2s = moe.PackedSource(
        format="prq2", prq2_group_size=group, prq_codec=codec, prq_w2s=True
    )
    nvfp4 = moe.PackedSource(format="modelopt_nvfp4")
    w1_weights = moe.PRQ2Weights(up_seed, up_scale, down_seed, down_scale)
    w2s_weights = moe.PRQ2Weights(
        up_seed,
        up_scale,
        down_seed,
        down_scale,
        w13_prefill_global=g13,
        w2_prefill_global=g2,
    )

    def control(w13_sf, w2_sf, w13_g, w2_g):
        return moe.PackedWeights(
            w13=up,
            w2=down,
            w13_block_scales=w13_sf,
            w2_block_scales=w2_sf,
            w13_global_scales=w13_g,
            w2_global_scales=w2_g,
            input_scale=one,
            intermediate_scale=one,
            immutable_input_scales=True,
        )

    xg = torch.Generator(device=device).manual_seed(11 + tokens)
    x = (torch.randn(tokens, h, device=device, generator=xg) * 0.125).bfloat16()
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
            "w1": _run(moe, session, prq, w1_weights, *args, staged),
            "w1_control": _run(
                moe, session, nvfp4, control(up_sf, down_sf, unit, unit), *args, staged
            ),
            "w2s": _run(moe, session, w2s, w2s_weights, *args, staged),
            "w2s_control": _run(
                moe,
                session,
                nvfp4,
                control(
                    _control_scales(up_sf, g13),
                    _control_scales(down_sf, g2),
                    g13.contiguous(),
                    g2.contiguous(),
                ),
                *args,
                staged,
            ),
        }
        if tokens <= 128:  # vLLM chunks of 1-128 tokens run the fused A4 loop
            out["w2s_fused"] = _run(moe, session, w2s, w2s_weights, *args, fused)
        else:  # the default plan must pick a W2-s kernel (the staged phases) itself
            out["w2s_default"] = _run(moe, session, w2s, w2s_weights, *args, None)
            # Default routing (not deterministic): no staged plan. P2 G128 takes the
            # unstaged dynamic tile: its reference is the NVFP4 control on the same
            # default plan. The other formats take the fused A4 loop: the staged output.
            out["w2s_default_nondet"] = _run(
                moe, session, w2s, w2s_weights, *args, None, False
            )
            if (codec, group) == ("p2", 128):
                out["w2s_nondet_reference"] = _run(
                    moe,
                    session,
                    nvfp4,
                    control(
                        _control_scales(up_sf, g13),
                        _control_scales(down_sf, g2),
                        g13.contiguous(),
                        g2.contiguous(),
                    ),
                    *args,
                    None,
                    False,
                )
            else:
                out["w2s_nondet_reference"] = out["w2s"]
    w1_bitwise = torch.equal(out["w1"], out["w1_control"])
    w2s_bitwise = torch.equal(out["w2s"], out["w2s_control"])
    print(
        f"W2S-MOE codec={codec} group={group} act={act} tokens={tokens} w1_bitwise={w1_bitwise} "
        f"w2s_bitwise={w2s_bitwise} fused_bitwise={torch.equal(out.get('w2s_fused', out['w2s']), out['w2s'])}"
    )
    if w1_bitwise:
        assert w2s_bitwise
    else:
        rel = (out["w2s"].float() - out["w2s_control"].float()).norm() / out[
            "w2s_control"
        ].float().norm()
        assert rel < 0.01
    if "w2s_fused" in out:
        assert torch.equal(
            out["w2s_fused"], out["w2s"]
        )  # same PRQ operand, same K order
    if "w2s_default" in out:
        assert torch.equal(out["w2s_default"], out["w2s"])
        nondet, reference = (
            out["w2s_default_nondet"].float(),
            out["w2s_nondet_reference"].float(),
        )
        assert ((nondet - reference).norm() / reference.norm()) < 0.01
    change = (out["w2s"].float() - out["w1"].float()).norm() / out["w1"].float().norm()
    assert change > 1e-3  # the W2-s scales are in effect


def test_w2s_flag_and_globals_go_together():
    from b12x.moe import fused_moe as moe
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    generator = torch.Generator().manual_seed(3)
    (e, h, i), _, act = RELU2
    up = [t.to(device) for t in _projection("p2", e, i, h, 128, generator)]
    down = [t.to(device) for t in _projection("p2", e, h, i, 128, generator)]
    plan = moe.plan_weights(
        source=moe.PackedSource(format="prq2", prq_w2s=True),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity=act, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    with pytest.raises(ValueError, match="prq_w2s"):
        moe.prepare_weights(plan=plan, weights=moe.PRQ2Weights(*up, *down))
    with pytest.raises(ValueError):
        moe.PackedSource(format="modelopt_nvfp4", prq_w2s=True)


def test_w2s_rejects_kernels_without_the_scale_table():
    """The micro kernel reads |g|: a W2-s plan must not select it."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    generator = torch.Generator().manual_seed(5)
    (e, h, i), topk, act = RELU2
    up = [t.to(device) for t in _projection("p2", e, i, h, 128, generator)]
    down = [t.to(device) for t in _projection("p2", e, h, i, 128, generator)]
    g13, g2 = (
        _global(up[1], generator).to(device),
        _global(down[1], generator).to(device),
    )
    weights = moe.PRQ2Weights(*up, *down, w13_prefill_global=g13, w2_prefill_global=g2)
    source = moe.PackedSource(format="prq2", prq_w2s=True)
    x = (torch.randn(1, h, device=device) * 0.125).bfloat16()
    ids = torch.arange(topk, device=device, dtype=torch.int32)[None]
    probs = torch.full((1, topk), 1.0 / topk, device=device)
    for config in (
        moe.MoeDecodeConfig(
            backend="micro", route_planner="internal", max_active_clusters=None
        ),
    ):
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            with pytest.raises(ValueError, match="W2-s"):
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
                    config,
                )


def test_w2s_tensor_plan_matches_the_session_plan_and_rejects_the_rest(monkeypatch):
    """Tensor-based scratch plans (fused_moe.Caps): W2-s runs the staged phases only.
    The explicit staged plan is bitwise equal to the session plan; the micro kernel,
    a default without resolved determinism (fused A4 fallback) and input router
    weights are refused."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    (e, h, i), topk, act = RELU2
    generator = torch.Generator().manual_seed(9)
    up = [t.to(device) for t in _projection("p2", e, i, h, 128, generator)]
    down = [t.to(device) for t in _projection("p2", e, h, i, 128, generator)]
    g13, g2 = (
        _global(up[1], generator).to(device),
        _global(down[1], generator).to(device),
    )
    source = moe.PackedSource(format="prq2", prq_w2s=True)
    weights = moe.PRQ2Weights(*up, *down, w13_prefill_global=g13, w2_prefill_global=g2)
    plan = moe.plan_weights(
        source=source,
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity=act, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )
    experts = moe.prepare_weights(plan=plan, weights=weights)
    tokens = 512
    xg = torch.Generator(device=device).manual_seed(17)
    x = (torch.randn(tokens, h, device=device, generator=xg) * 0.125).bfloat16()
    ids = (
        torch.rand(tokens, e, device=device, generator=xg)
        .topk(topk, -1)
        .indices.to(torch.int32)
        .contiguous()
    )
    probs = torch.softmax(torch.randn(tokens, topk, device=device, generator=xg), -1)
    staged, _ = _configs(moe)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        expected = _run(
            moe, session, source, weights, (e, h, i), topk, act, x, ids, probs, staged
        )

    def caps(**kwargs):
        # The scratch spec carries the indexed device (cuda:N), as the tensors do.
        indexed = torch.device("cuda", torch.cuda.current_device())
        base = dict(
            max_tokens=tokens,
            num_topk=topk,
            device=indexed,
            weight_plan=experts._impl.plan,
            core_token_counts=(tokens,),
            route_num_experts=0,
            quant_mode="nvfp4",
            apply_router_weight_on_input=False,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            frozen=True,
        )
        return moe.Caps(**(base | kwargs))

    scratch_plan = moe.plan(caps(deterministic_output=True, decode_config=staged))
    spec = scratch_plan.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    out = torch.empty_like(x)
    binding = moe.bind(
        scratch_plan,
        scratch=scratch,
        a=x,
        experts=experts._impl,
        topk_weights=probs,
        topk_ids=ids,
        output=out,
        input_scales_static=True,
        fast_math=False,
    )
    moe.run(binding=binding)
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    micro = moe.MoeDecodeConfig(
        backend="micro", route_planner="internal", max_active_clusters=None
    )
    for kwargs in (
        dict(decode_config=micro),
        dict(
            deterministic_output=True,
            decode_config=staged,
            apply_router_weight_on_input=True,
        ),
    ):
        with pytest.raises(ValueError, match="W2-s"):
            caps(**kwargs)
    # Nondeterministic P2 G128 ReLU2: no staged plan; the unstaged dynamic tile.
    unstaged = caps(deterministic_output=False).decode_config
    assert unstaged.backend == "dynamic" and not unstaged.nvfp4_materialize_intermediate
    # Omitted decode_config at 8 tokens (heuristic: fused A4): the staged phases instead.
    assert caps(
        max_tokens=8, core_token_counts=(8,), deterministic_output=True
    ).decode_config.nvfp4_materialize_intermediate
    # The default plan, passed back explicitly, is accepted (no leftover fused knobs).
    default = caps(deterministic_output=True).decode_config
    assert (
        caps(deterministic_output=True, decode_config=default).decode_config == default
    )
    # A caller-set fused PRQ A4 flag under quant_mode="w4a16" is A4 too: refused.
    _, fused = _configs(moe)
    with pytest.raises(ValueError, match="W2-s"):
        caps(
            deterministic_output=True,
            decode_config=fused,
            quant_mode="w4a16",
            w4a16_prq2_a4=True,
        )
    # Omitted decode_config at 8 tokens without determinism (no staged phases): the
    # unstaged dynamic tile, not a refused fused default.
    small = caps(
        max_tokens=8, core_token_counts=(8,), deterministic_output=False
    ).decode_config
    assert small.backend == "dynamic" and not small.nvfp4_materialize_intermediate
    # B12X_ENABLE_DYNAMIC_DOWN_SCALE=1 (no fused A4 loop): the unstaged dynamic tile.
    from b12x.moe.fused_moe import _impl

    monkeypatch.setattr(_impl, "_DYNAMIC_DOWN_SCALE_CACHE", True)
    down = caps(
        max_tokens=8, core_token_counts=(8,), deterministic_output=False
    ).decode_config
    assert down.backend == "dynamic" and not down.nvfp4_materialize_intermediate


@pytest.mark.parametrize("book", ["dual32", "lcg64", "knuth64"])
@pytest.mark.parametrize("group", [128, 32, 16])
def test_moe_w2s_p1_codebooks(book, group, monkeypatch):
    """PRQ1 W2-s on the routed staged path for every P1 seed codebook (dual32 passed
    explicitly): bitwise equal to the NVFP4 control fed with the W2-s operand."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    # The control expansion decodes P1 seeds with the default codebook; point it at `book`.
    monkeypatch.setenv("B12X_PRQ1_PRNG", book)
    (e, h, i), topk, act = RELU2
    tokens = 512
    generator = torch.Generator().manual_seed(1210 + group + len(book))
    up_seed, up_scale = (
        t.to(device) for t in _projection("p1", e, i, h, group, generator)
    )
    down_seed, down_scale = (
        t.to(device) for t in _projection("p1", e, h, i, group, generator)
    )
    g13, g2 = (
        _global(up_scale, generator).to(device),
        _global(down_scale, generator).to(device),
    )
    up, up_sf = expand_prq2_projection(up_seed, up_scale, codec="p1")
    down, down_sf = expand_prq2_projection(down_seed, down_scale, codec="p1")
    # Pack and run under a different default: the kernels must follow p1_codebook.
    monkeypatch.setenv("B12X_PRQ1_PRNG", OTHER_BOOK[book])
    one = torch.ones(1, dtype=torch.float32, device=device)
    unit = one.expand(e).contiguous()
    prq = moe.PackedSource(
        format="prq2", prq2_group_size=group, prq_codec="p1", p1_codebook=book
    )
    w2s = moe.PackedSource(
        format="prq2",
        prq2_group_size=group,
        prq_codec="p1",
        p1_codebook=book,
        prq_w2s=True,
    )
    nvfp4 = moe.PackedSource(format="modelopt_nvfp4")

    def control(w13_sf, w2_sf, w13_g, w2_g):
        return moe.PackedWeights(
            w13=up,
            w2=down,
            w13_block_scales=w13_sf,
            w2_block_scales=w2_sf,
            w13_global_scales=w13_g,
            w2_global_scales=w2_g,
            input_scale=one,
            intermediate_scale=one,
            immutable_input_scales=True,
        )

    xg = torch.Generator(device=device).manual_seed(23 + group)
    x = (torch.randn(tokens, h, device=device, generator=xg) * 0.125).bfloat16()
    ids = (
        torch.rand(tokens, e, device=device, generator=xg)
        .topk(topk, -1)
        .indices.to(torch.int32)
        .contiguous()
    )
    probs = torch.softmax(torch.randn(tokens, topk, device=device, generator=xg), -1)
    staged, _ = _configs(moe)
    args = ((e, h, i), topk, act, x, ids, probs, staged)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        out = {
            "w1": _run(
                moe,
                session,
                prq,
                moe.PRQ2Weights(up_seed, up_scale, down_seed, down_scale),
                *args,
            ),
            "w1_control": _run(
                moe, session, nvfp4, control(up_sf, down_sf, unit, unit), *args
            ),
            "w2s": _run(
                moe,
                session,
                w2s,
                moe.PRQ2Weights(
                    up_seed,
                    up_scale,
                    down_seed,
                    down_scale,
                    w13_prefill_global=g13,
                    w2_prefill_global=g2,
                ),
                *args,
            ),
            "w2s_control": _run(
                moe,
                session,
                nvfp4,
                control(
                    _control_scales(up_sf, g13),
                    _control_scales(down_sf, g2),
                    g13.contiguous(),
                    g2.contiguous(),
                ),
                *args,
            ),
        }
    w1_bitwise = torch.equal(out["w1"], out["w1_control"])
    w2s_bitwise = torch.equal(out["w2s"], out["w2s_control"])
    print(
        f"W2S-P1-MOE book={book} group={group} tokens={tokens} w1_bitwise={w1_bitwise} w2s_bitwise={w2s_bitwise}"
    )
    assert w1_bitwise and w2s_bitwise
    assert (out["w2s"].float() - out["w1"].float()).norm() / out[
        "w1"
    ].float().norm() > 1e-3


OTHER_BOOK = {"dual32": "lcg64", "lcg64": "knuth64", "knuth64": "dual32"}
GEMMA = (128, 2816, 704, 8)  # Gemma 4: I 704 = 11 K64 units (odd), gated staged shape
GEMMA_PADDED = (128, 2816, 768, 8)  # Gemma 4 with I padded to 768: gated staged shape


def _w2s_cell(
    monkeypatch, codec, group, w2_group, geometry, topk, act, tokens, path, book=None
):
    """One W2-s MoE cell: W1 and W2-s PRQ against the NVFP4 control fed with the same
    operand (W2-s: s8 = T_G[|g|], global G), on the staged phases or the fused A4
    loop or the unstaged dynamic tile. Every cell is a supported W1 configuration: an
    error fails the test. Returns (w1_bitwise, w2s_bitwise, rel change)."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if book is not None:  # the control expansion decodes P1 with the default codebook
        monkeypatch.setenv("B12X_PRQ1_PRNG", book)
    e, h, i = geometry
    generator = torch.Generator().manual_seed(
        1212 + group + w2_group + len(codec) + i + len(act)
    )
    rows = 2 * i if act != "relu2" else i
    up_seed, up_scale = (
        t.to(device) for t in _projection(codec, e, rows, h, group, generator)
    )
    down_seed, down_scale = (
        t.to(device) for t in _projection(codec, e, h, i, w2_group, generator)
    )
    g13, g2 = (
        _global(up_scale, generator).to(device),
        _global(down_scale, generator).to(device),
    )
    # The NVFP4 control needs I % 128 == 0: zero-pad I (each FC1 half, the FC2 K)
    # with zero scales, which expand to zero weights. The PRQ runs keep I.
    ci = -(-i // 128) * 128

    def bits(t):  # cat on integer views (FP8 scales)
        return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t

    def pad_rows(t):  # [E, I, ...] -> [E, CI, ...]
        u = bits(t)
        return torch.cat((u, u.new_zeros((e, ci - i) + tuple(u.shape[2:]))), 1).view(
            t.dtype
        )

    def pad_cols(t):  # [E, H, cols(I)] -> [E, H, cols(CI)]
        u = bits(t)
        return torch.cat(
            (u, u.new_zeros(e, h, u.shape[2] * ci // i - u.shape[2])), 2
        ).view(t.dtype)

    halves = (slice(0, i), slice(i, 2 * i)) if act != "relu2" else (slice(0, i),)
    if ci == i:  # aligned: no copies
        pad_up, pad_down = (up_seed, up_scale), (down_seed, down_scale)
    else:
        pad_up = [
            torch.cat([pad_rows(t[:, half]) for half in halves], 1)
            for t in (up_seed, up_scale)
        ]
        pad_down = (pad_cols(down_seed), pad_cols(down_scale))
    up, up_sf = expand_prq2_projection(*pad_up, codec=codec)
    down, down_sf = expand_prq2_projection(*pad_down, codec=codec)
    del pad_up, pad_down
    if (
        book is not None
    ):  # pack and run under a different default: kernels follow p1_codebook
        monkeypatch.setenv("B12X_PRQ1_PRNG", OTHER_BOOK[book])
    control_geometry = (e, h, ci)
    one = torch.ones(1, dtype=torch.float32, device=device)
    unit = one.expand(e).contiguous()
    extra = dict(prq2_group_size=group, prq_codec=codec)
    if w2_group != group:
        extra["prq2_w2_group_size"] = w2_group
    if book is not None:
        extra["p1_codebook"] = book
    prq = moe.PackedSource(format="prq2", **extra)
    w2s = moe.PackedSource(format="prq2", prq_w2s=True, **extra)
    nvfp4 = moe.PackedSource(format="modelopt_nvfp4")

    def control(w13_sf, w2_sf, w13_g, w2_g):
        return moe.PackedWeights(
            w13=up,
            w2=down,
            w13_block_scales=w13_sf,
            w2_block_scales=w2_sf,
            w13_global_scales=w13_g,
            w2_global_scales=w2_g,
            input_scale=one,
            intermediate_scale=one,
            immutable_input_scales=True,
        )

    xg = torch.Generator(device=device).manual_seed(31 + tokens + group)
    x = (torch.randn(tokens, h, device=device, generator=xg) * 0.125).bfloat16()
    ids = (
        torch.rand(tokens, e, device=device, generator=xg)
        .topk(topk, -1)
        .indices.to(torch.int32)
        .contiguous()
    )
    probs = torch.softmax(torch.randn(tokens, topk, device=device, generator=xg), -1)
    staged, fused = _configs(moe)
    dynamic = moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
    )
    prq_config = {"staged": staged, "fused": fused, "dynamic": dynamic}[path]
    control_config = dynamic if path == "dynamic" else staged
    out = {}
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        out["w1"] = _run(
            moe,
            session,
            prq,
            moe.PRQ2Weights(up_seed, up_scale, down_seed, down_scale),
            geometry,
            topk,
            act,
            x,
            ids,
            probs,
            prq_config,
        )
        out["w1_control"] = _run(
            moe,
            session,
            nvfp4,
            control(up_sf, down_sf, unit, unit),
            control_geometry,
            topk,
            act,
            x,
            ids,
            probs,
            control_config,
        )
        out["w2s"] = _run(
            moe,
            session,
            w2s,
            moe.PRQ2Weights(
                up_seed,
                up_scale,
                down_seed,
                down_scale,
                w13_prefill_global=g13,
                w2_prefill_global=g2,
            ),
            geometry,
            topk,
            act,
            x,
            ids,
            probs,
            prq_config,
        )
        out["w2s_control"] = _run(
            moe,
            session,
            nvfp4,
            control(
                _control_scales(up_sf, g13),
                _control_scales(down_sf, g2),
                g13.contiguous(),
                g2.contiguous(),
            ),
            control_geometry,
            topk,
            act,
            x,
            ids,
            probs,
            control_config,
        )
    change = float(
        (out["w2s"].float() - out["w1"].float()).norm() / out["w1"].float().norm()
    )
    return (
        torch.equal(out["w1"], out["w1_control"]),
        torch.equal(out["w2s"], out["w2s_control"]),
        change,
    )


def _report(tag, cell, result):
    w1_bitwise, w2s_bitwise, change = result
    print(
        f"{tag} {cell} w1_bitwise={w1_bitwise} w2s_bitwise={w2s_bitwise} change={change:.3g}"
    )
    assert w2s_bitwise if w1_bitwise else False, "W1 is not bitwise with its control"
    assert change > 1e-3


@parametrize_product(
    {
        "codec,book": [
            ("p2", None),
            ("p1", "dual32"),
            ("p1", "lcg64"),
            ("p1", "knuth64"),
            ("p3", None),
        ],
        "case": [("relu2", (240, 1024, 1536), 9)]
        + [(act, GEMMA[:3], GEMMA[3]) for act in ("silu", "gelu_tanh")],
        "path": ["staged", "fused"],
    },
    regular=pairwise_product_cases,  # --full: all 30 cells
)
def test_moe_w2s_fc2_g64(codec, book, case, path, monkeypatch):
    """FC2 G64 (prq*_r128_w2g64: FC1 G128, FC2 one scale per K64), staged and fused."""
    act, geometry, topk = case
    tokens = 512 if path == "staged" else 64
    cell = f"codec={codec} book={book} act={act} geometry={geometry} path={path} tokens={tokens}"
    _report(
        "W2S-G64",
        cell,
        _w2s_cell(monkeypatch, codec, 128, 64, geometry, topk, act, tokens, path, book),
    )


@pytest.mark.parametrize("path", ["staged", "fused"])
@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("codec", ["p1", "p3"])
def test_moe_w2s_gated_p1_p3_small_groups(codec, group, act, path, monkeypatch):
    """Item b: gated SiLU / GELU-tanh, P1 (dual32) and P3 at G32 / G16."""
    tokens = 512 if path == "staged" else 64
    book = "dual32" if codec == "p1" else None
    cell = f"codec={codec} group={group} act={act} geometry={GEMMA_PADDED[:3]} path={path} tokens={tokens}"
    _report(
        "W2S-GATED",
        cell,
        _w2s_cell(
            monkeypatch,
            codec,
            group,
            group,
            GEMMA_PADDED[:3],
            GEMMA_PADDED[3],
            act,
            tokens,
            path,
            book,
        ),
    )


@pytest.mark.parametrize("w2_group", [128, 64])
@pytest.mark.parametrize(
    "case",
    [
        ("silu", (32, 1024, 512), 4),
        ("gelu_tanh", (32, 1024, 512), 4),
        ("relu2", (64, 1024, 1024), 8),
    ],
    ids=["silu", "gelu", "relu2"],
)
def test_moe_w2s_unstaged_dynamic_tile(case, w2_group, monkeypatch):
    """Item c: PRQ2 prefill above 128 tokens outside the staged shapes runs the
    unstaged dynamic tile, which now maps its scales through T_G."""
    act, geometry, topk = case
    cell = f"codec=p2 w2_group={w2_group} act={act} geometry={geometry} path=dynamic tokens=256"
    _report(
        "W2S-DYN",
        cell,
        _w2s_cell(
            monkeypatch, "p2", 128, w2_group, geometry, topk, act, 256, "dynamic"
        ),
    )


@pytest.mark.parametrize("tokens", [8, 512])
def test_w2s_kernel_tables_cover_subnormal_and_saturated_scales(tokens):
    """The in-kernel T_G build (prq_w2s_build_table) for extreme globals: per expert, G
    from 1e-3x to 1e3x the export-like value, so T_G holds zero and subnormal bytes
    (large G) and 448 (small G). Staged phases and the fused A4 loop stay bitwise equal
    to the NVFP4 control fed with the CPU reference table (w2s_scale_table)."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    (e, h, i), topk, act = RELU2
    generator = torch.Generator().manual_seed(31)
    up_seed, up_scale = (
        t.to(device) for t in _projection("p2", e, i, h, 128, generator)
    )
    down_seed, down_scale = (
        t.to(device) for t in _projection("p2", e, h, i, 128, generator)
    )
    spread = torch.logspace(-3, 3, e, dtype=torch.float32)[
        torch.randperm(e, generator=generator)
    ]
    g13 = (_global(up_scale, generator) * spread).to(device)
    g2 = (_global(down_scale, generator) * spread.flip(0)).to(device)
    from b12x._lib.prq_codec import w2s_scale_table

    up, up_sf = expand_prq2_projection(up_seed, up_scale, codec="p2")
    down, down_sf = expand_prq2_projection(down_seed, down_scale, codec="p2")
    used = torch.cat(
        [
            _control_scales(up_sf, g13).view(torch.uint8).flatten(),
            _control_scales(down_sf, g2).view(torch.uint8).flatten(),
        ]
    )
    # Bytes the experts actually use: subnormal (1..7) and saturated (448 = 126).
    assert ((used >= 1) & (used <= 7)).any() and (used == 126).any()
    one = torch.ones(1, dtype=torch.float32, device=device)
    w2s = moe.PackedSource(format="prq2", prq_w2s=True)
    weights = moe.PRQ2Weights(
        up_seed,
        up_scale,
        down_seed,
        down_scale,
        w13_prefill_global=g13,
        w2_prefill_global=g2,
    )
    control = moe.PackedWeights(
        w13=up,
        w2=down,
        w13_block_scales=_control_scales(up_sf, g13),
        w2_block_scales=_control_scales(down_sf, g2),
        w13_global_scales=g13.contiguous(),
        w2_global_scales=g2.contiguous(),
        input_scale=one,
        intermediate_scale=one,
        immutable_input_scales=True,
    )
    xg = torch.Generator(device=device).manual_seed(5 + tokens)
    x = (torch.randn(tokens, h, device=device, generator=xg) * 0.125).bfloat16()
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
        ref = _run(
            moe,
            session,
            moe.PackedSource(format="modelopt_nvfp4"),
            control,
            *args,
            staged,
        )
        assert torch.equal(_run(moe, session, w2s, weights, *args, staged), ref)
        if tokens <= 128:
            assert torch.equal(_run(moe, session, w2s, weights, *args, fused), ref)


def test_w2s_backend_rules():
    """Planner restrictions of W2-s A4 (_validate_w2s_backend), without a GPU: the
    staged phases for every format, the unstaged dynamic tile only for P2 FC1 G128,
    never the micro kernel or input router weights; A16 queries are not restricted."""
    from types import SimpleNamespace

    # _tuning only: the fused_moe package imports the CUDA driver bindings.
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig, _validate_w2s_backend

    def query(fmt, mode="nvfp4", router_in=False):
        return SimpleNamespace(
            prq_w2s=True,
            quant_mode=mode,
            w4a16_scale_format=fmt,
            apply_router_weight_on_input=router_in,
            collect_activation_amax=False,
        )

    def dynamic(materialize):
        return MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            nvfp4_share_input=True,
            nvfp4_materialize_intermediate=materialize,
        )

    micro = MoeDecodeConfig(
        backend="micro", route_planner="internal", max_active_clusters=None
    )
    fused = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
    )
    for fmt in ("prq2_r128", "prq2_r128_w2g64"):
        _validate_w2s_backend(query(fmt), dynamic(False))  # unstaged P2 G128
    for fmt in ("prq2_r128", "prq1_r128", "prq3_r16", "prq2_r32"):
        _validate_w2s_backend(query(fmt), dynamic(True))  # staged phases
        _validate_w2s_backend(query(fmt), fused)  # fused A4 loop
    for fmt in ("prq1_r128", "prq2_r32", "prq3_r16"):
        with pytest.raises(ValueError, match="unstaged dynamic"):
            _validate_w2s_backend(query(fmt), dynamic(False))
    with pytest.raises(ValueError, match="W2-s"):
        _validate_w2s_backend(query("prq2_r128"), micro)
    with pytest.raises(ValueError, match="input router weights"):
        _validate_w2s_backend(query("prq2_r128", router_in=True), dynamic(True))
    _validate_w2s_backend(
        query("prq2_r128", mode="w4a16"), micro
    )  # A16 decode: not W2-s A4


@pytest.mark.parametrize(
    "codec,group,case,tokens,mode,path",
    [
        ("p2", 128, RELU2, 1, "a16", None),
        ("p2", 128, RELU2, 1, "a4", "nondet"),  # dynamic M1 FP32 atomic route sum
        ("p2", 32, SILU, 128, "a4", "fused"),
        ("p3", 32, RELU2, 512, "a4", "staged"),
        ("p1", 128, SILU, 512, "a4", "staged"),
        ("p2", 128, SILU, 4, "a4", "micro"),  # micro: no deterministic output
        ("p2", 128, SILU, 256, "a4", "dynamic"),  # unstaged dynamic kernel
        ("p2", 128, RELU2, 128, "a4", "static"),  # prq_static_input
        ("p2", 128, RELU2, 128, "a4", "w2s"),
        ("p2", 128, RELU2, 4, "a4", "hybrid"),  # the A16 route at a16_max_tokens 8
    ],
)
def test_moe_weight_scale_2_matches_folded_block_scales(
    codec, group, case, tokens, mode, path
):
    """Per-expert scale_2 (2 or 4) gives the output of the same experts with scale_2
    folded into their E4M3 block scales; scale_2 = 1 gives the output of none.
    W2-s maps the block scale bytes, so there FC2 scale_2 = 2 doubles the output."""
    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    (e, h, i), topk, act = case
    gen = torch.Generator().manual_seed(1210 + group + tokens)
    rows = 2 * i if act == "silu" else i
    up = [t.to(device) for t in _projection(codec, e, rows, h, group, gen)]
    down = [t.to(device) for t in _projection(codec, e, h, i, group, gen)]
    s13 = torch.tensor([2.0, 4.0], device=device).repeat(e // 2 + 1)[:e, None, None]
    s2 = torch.full((1,), 2.0, device=device)
    folded = moe.PRQ2Weights(  # x2 and x4 stay exact for these E4M3 scale bytes
        up[0],
        (up[1].float() * s13).to(up[1].dtype),
        down[0],
        (down[1].float() * 2).to(down[1].dtype),
    )
    extra = {}
    if path == "static":
        extra = {  # ModelOpt input_scale = A_x / 2688 (test_prq_static_input.A_X)
            f"{p}_input_scale": torch.full((1,), a_x / 2688, device=device)
            for p, a_x in (("w13", 11.3125), ("w2", 38.25))
        }
    elif path == "w2s":
        extra = dict(
            w13_prefill_global=_global(up[1], gen).to(device),
            w2_prefill_global=_global(down[1], gen).to(device),
        )
        s13 = torch.ones_like(s13)  # FC2 scale_2 alone: the output doubles exactly
    cases = {
        "none": moe.PRQ2Weights(*up, *down, **extra),
        "ones": moe.PRQ2Weights(*up, *down, w13_weight_scale_2=s2 / 2, **extra),
        "scaled": moe.PRQ2Weights(
            *up,
            *down,
            w13_weight_scale_2=s13.flatten(),
            w2_weight_scale_2=s2,
            **extra,
        ),
    }
    if path != "w2s":
        cases["folded"] = dataclasses.replace(folded, **extra)
    xg = torch.Generator(device=device).manual_seed(31 + tokens)
    x = (torch.randn(tokens, h, device=device, generator=xg) * 0.125).bfloat16()
    scores = torch.rand(tokens, e, device=device, generator=xg)
    ids = scores.topk(topk, -1).indices.to(torch.int32).contiguous()
    probs = torch.softmax(torch.randn(tokens, topk, device=device, generator=xg), -1)
    staged, fused = _configs(moe)
    config = {
        "staged": staged,
        "fused": fused,
        "micro": moe.MoeDecodeConfig(
            backend="micro", route_planner="internal", max_active_clusters=None
        ),
        "dynamic": dataclasses.replace(
            staged, nvfp4_share_input=False, nvfp4_materialize_intermediate=False
        ),
        "nondet": dataclasses.replace(staged, nvfp4_materialize_intermediate=False),
    }.get(path)
    source = moe.PackedSource(
        format="prq2",
        prq2_group_size=group,
        prq_codec=codec,
        prq_w2s=path == "w2s",
        prq_static_input=path == "static",
    )
    deterministic = path not in ("nondet", "micro")
    args = ((e, h, i), topk, act, x, ids, probs, config, deterministic, mode)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as s:
        cutoff = 8 if path == "hybrid" else 0
        dtypes = {k: [] for k in cases}
        out = {
            k: _run(moe, s, source, w, *args, cutoff, dtypes[k]).float()
            for k, w in cases.items()
        }
    if path == "w2s":
        out["folded"] = out["none"] * 2
    if path == "nondet":  # every case ran the dynamic M1 FP32 atomic route sum
        for case_dtypes in dtypes.values():
            assert case_dtypes and set(case_dtypes) == {torch.float32}

    def rel(a, b):
        return ((out[a] - out[b]).norm() / out[b].norm()).item()

    # FP32 atomics (nondet) may change the last bit; a power of two commutes
    # with every other rounding step.
    tol = 0.0 if deterministic else 1e-3
    assert rel("ones", "none") <= tol
    assert rel("scaled", "folded") <= max(tol, 1e-3)
    assert rel("scaled", "none") > 0.1


def test_expand_prq2_projection_bounds_its_temporaries_per_call():
    """Above 1 GB of int64 temporaries the control expands one expert at a time."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    e, n, k = 5, 1024, 65536  # unchunked: 4 * e * n * k = 1.34 GB of shifted words
    seeds = torch.randint(65536, (e, n, k // 8), device=device).to(torch.uint16)
    scale_bytes = torch.randint(127, (e, n, k // 128), device=device)
    scales = scale_bytes.to(torch.uint8).view(torch.float8_e4m3fn)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    start = torch.cuda.memory_allocated(device)
    payload, swizzled = expand_prq2_projection(seeds, scales, codec="p2")
    peak = torch.cuda.max_memory_allocated(device) - start
    assert payload.shape == (e, n, k // 2) and swizzled.shape == (e, n * k // 16)
    assert peak < 4 * e * n * k  # chunked: about 0.75 GB
