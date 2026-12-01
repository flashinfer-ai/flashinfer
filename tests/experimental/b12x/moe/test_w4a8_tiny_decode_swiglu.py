"""Regression tests for swiglu_limit in w4a8_mx tiny-decode (1 <= T <= 4)."""

from __future__ import annotations

import math

import pytest
import torch

from b12x._lib.compile_plan import evict_unretained_triton
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.reference import (
    moe_reference_w4a8_mx,
    moe_reference_w4a16_fp4_e8m0_k32,
)
from b12x.moe._shared.kernels.tiny_decode import (
    MoETinyDecodeKernelBackendPhase1,
    MoETinyDecodeKernelBackendPhase2,
)
from b12x.moe.fused_moe._impl import (
    _get_tiny_decode_kernel,
    _tiny_decode_supports,
    clear_tp_moe_caches,
)
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x

_E = 8
_TOPK = 2
# Relative L2 error bound for tiny_decode vs the w4a16 oracle. Measured <= 0.004
# on SM120 across every case below; a 2% output gain error measures 0.02.
_MAX_REL_L2 = 0.01


@pytest.fixture(autouse=True, scope="module")
def _cleanup_b12x_caches_after_module():
    yield
    clear_tp_moe_caches()
    evict_unretained_triton(frozenset())


def _make_mxfp4_weights(
    experts: int, k: int, n: int, *, seed: int, device: torch.device
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    w13 = torch.randint(
        0,
        256,
        (experts, 2 * n, k // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2 = torch.randint(
        0, 256, (experts, k, n // 2), dtype=torch.uint8, device=device, generator=gen
    )
    # Use UE8M0 scale 2^-7 (byte 120) so large-std inputs drive substantial SwiGLU clamping.
    s13 = torch.full((experts, 2 * n, k // 32), 120, dtype=torch.uint8, device=device)
    s2 = torch.full((experts, k, n // 32), 120, dtype=torch.uint8, device=device)
    ones = torch.ones((experts,), dtype=torch.float32, device=device)
    return {"w13": w13, "s13": s13, "w2": w2, "s2": s2, "ones": ones}


def _assert_matches_ref(
    out: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float,
    max_rel_l2: float,
    ctx: tuple = (),
) -> None:
    """Check direction (cosine) and amplitude (relative L2 error) against ``ref``.

    Cosine similarity is scale-invariant, so a uniform gain error in the kernel
    output would pass it; the relative L2 error catches that.
    """
    out_f = out.float().flatten()
    ref_f = ref.float().flatten()
    cos = torch.nn.functional.cosine_similarity(out_f, ref_f, dim=0).item()
    rel_l2 = ((out_f - ref_f).norm() / ref_f.norm()).item()
    assert cos > min_cos, (*ctx, "cos", cos)
    assert rel_l2 < max_rel_l2, (*ctx, "rel_l2", rel_l2)


def _make_routed_inputs(
    tokens: int,
    k: int,
    experts: int,
    topk: int,
    *,
    seed: int,
    device: torch.device,
    std: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn(tokens, k, generator=gen, device=device) * std).to(torch.bfloat16)
    logits = torch.randn(tokens, experts, generator=gen, device=device)
    _, topk_ids = torch.topk(logits, topk, dim=-1)
    topk_weights = torch.softmax(
        torch.randn(tokens, topk, generator=gen, device=device), dim=-1
    ).float()
    return x, topk_ids.to(torch.int32), topk_weights


def _run_legacy_caps(
    weights: dict[str, torch.Tensor],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    k: int,
    n: int,
    w13_layout: str,
    swiglu_limit: float | None,
    tiny_decode_env: str = "1",
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[torch.Tensor, str]:
    monkeypatch.setenv("B12X_W4A8_TINY_DECODE", tiny_decode_env)
    wplan = fused_moe.plan_weights(
        quant_modes="w4a8_mx",
        source_format="fp4_e8m0_k32",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=_E,
        hidden_size=k,
        intermediate_size=n,
        w13_layout=w13_layout,
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        params_dtype=torch.bfloat16,
        w1_fp4=weights["w13"].clone(),
        w2_fp4=weights["w2"].clone(),
        w1_blockscale=weights["s13"].clone(),
        w2_blockscale=weights["s2"].clone(),
        w1_global_scale=weights["ones"],
        w2_global_scale=weights["ones"],
        a1_gscale=weights["ones"],
        a2_gscale=weights["ones"],
    )
    caps = fused_moe.Caps(
        max_tokens=int(x.shape[0]),
        num_topk=int(topk_ids.shape[1]),
        device=x.device,
        weight_plan=wplan,
        quant_mode="w4a8_mx",
        swiglu_limit=swiglu_limit,
    )
    plan = fused_moe.plan(caps)
    scratch = tuple(
        torch.zeros(s.shape, dtype=s.dtype, device=s.device)
        for s in plan.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = fused_moe.bind(
        plan,
        scratch=scratch,
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
        input_scales_static=True,
    )
    fused_moe.run(binding=binding)
    torch.cuda.synchronize(x.device)
    return out, plan.launch_plan.implementation


def _run_canonical_session(
    weights: dict[str, torch.Tensor],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    k: int,
    n: int,
    w13_layout: str,
    swiglu_limit: float | None,
) -> tuple[torch.Tensor, str]:
    declaration = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout=w13_layout),
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=swiglu_limit,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=_E, hidden_size=k, intermediate_size=n
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=declaration,
        weights=fused_moe.PackedWeights(
            w13=weights["w13"].clone(),
            w2=weights["w2"].clone(),
            w13_block_scales=weights["s13"].clone(),
            w2_block_scales=weights["s2"].clone(),
            w13_global_scales=weights["ones"],
            w2_global_scales=weights["ones"],
            input_scale=weights["ones"],
            intermediate_scale=weights["ones"],
        ),
    )
    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=int(x.shape[0]), top_k=int(topk_ids.shape[1])
        ),
    )

    def prepare_call(state):
        scratch = tuple(
            torch.zeros(s.shape, dtype=s.dtype, device=x.device)
            for s in state.scratch.scratch_specs()
        )
        out = torch.empty_like(x)
        binding = state.bind(
            scratch=scratch,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(scratch, binding)
        )

    with PreparationSession(
        device=x.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"tiny-decode-lim-{swiglu_limit}", prepare_call=prepare_call
                ),
            )
        )
        impl = plan.prepared.state.scratch.launch_plan.implementation
        scratch = tuple(
            torch.zeros(s.shape, dtype=s.dtype, device=x.device)
            for s in plan.scratch_specs()
        )
        out = torch.empty_like(x)
        binding = fused_moe.bind(
            plan,
            scratch=scratch,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out,
            input_scales_static=True,
        )
        session.freeze()
        fused_moe.run(binding=binding)
        torch.cuda.synchronize(x.device)
    return out, impl


@pytest.mark.cpu_only
def test_tiny_decode_cache_key_and_validation() -> None:
    for cls in (MoETinyDecodeKernelBackendPhase1, MoETinyDecodeKernelBackendPhase2):
        k_none = cls(swiglu_limit=None)
        k_ten_f = cls(swiglu_limit=10.0)
        k_ten_i = cls(swiglu_limit=10)
        k_two = cls(swiglu_limit=2.0)
        for k_obj in (k_none, k_ten_f, k_ten_i, k_two):
            k_obj.configure(1, 512, 256, 2, 8)
        assert k_none.__cache_key__ != k_ten_f.__cache_key__
        assert k_ten_f.__cache_key__ != k_two.__cache_key__
        assert k_ten_f.__cache_key__ == k_ten_i.__cache_key__

        for bad_limit in (0.0, -1.5, float("inf"), float("-inf"), float("nan")):
            with pytest.raises(ValueError, match="positive and finite"):
                cls(swiglu_limit=bad_limit)
        with pytest.raises(ValueError, match="silu only"):
            cls(activation="gelu")

    assert _tiny_decode_supports(num_tokens=1, k=512, n=256, activation="silu")
    assert _tiny_decode_supports(num_tokens=4, k=512, n=288, activation="silu")
    assert not _tiny_decode_supports(num_tokens=1, k=512, n=256, activation="gelu")
    assert not _tiny_decode_supports(num_tokens=5, k=512, n=256, activation="silu")


@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0, 2.0, 7.0])
def test_tiny_decode_matches_dynamic_and_fp32_ref(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    swiglu_limit: float | None,
) -> None:
    device = require_b12x()
    clear_tp_moe_caches()
    k, n, w13_layout = 2048, 512, "w31"
    weights = _make_mxfp4_weights(_E, k, n, seed=11, device=device)
    x, topk_ids, topk_weights = _make_routed_inputs(
        tokens, k, _E, _TOPK, seed=100 + tokens, device=device
    )

    ref_w4a16 = moe_reference_w4a16_fp4_e8m0_k32(
        x.float(),
        weights["w13"],
        weights["s13"],
        weights["ones"],
        weights["w2"],
        weights["s2"],
        weights["ones"],
        topk_ids,
        topk_weights,
        _E,
        k,
        n,
        activation="silu",
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
    )
    ref_w4a8 = moe_reference_w4a8_mx(
        x.float(),
        weights["w13"],
        weights["s13"],
        None,
        weights["ones"],
        weights["w2"],
        weights["s2"],
        None,
        weights["ones"],
        topk_ids,
        topk_weights,
        _E,
        k,
        n,
        activation="silu",
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
    )
    ref_unclamped = moe_reference_w4a16_fp4_e8m0_k32(
        x.float(),
        weights["w13"],
        weights["s13"],
        weights["ones"],
        weights["w2"],
        weights["s2"],
        weights["ones"],
        topk_ids,
        topk_weights,
        _E,
        k,
        n,
        activation="silu",
        w13_layout=w13_layout,
        swiglu_limit=None,
    )
    if swiglu_limit is not None:
        assert not torch.allclose(ref_w4a16, ref_unclamped, rtol=0.05, atol=0.05)

    out_tiny, impl_tiny = _run_legacy_caps(
        weights,
        x,
        topk_ids,
        topk_weights,
        k=k,
        n=n,
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
        tiny_decode_env="1",
        monkeypatch=monkeypatch,
    )
    out_dyn, impl_dyn = _run_legacy_caps(
        weights,
        x,
        topk_ids,
        topk_weights,
        k=k,
        n=n,
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
        tiny_decode_env="0",
        monkeypatch=monkeypatch,
    )
    assert impl_tiny == "micro"
    assert impl_dyn == "dynamic"
    assert out_tiny.isfinite().all()

    # tiny_decode reads unquantized BF16 activations (matches w4a16 oracle cleanly),
    # while dynamic quantizes activations & SwiGLU intermediate to MXFP8 E4M3.
    _assert_matches_ref(
        out_tiny,
        ref_w4a16,
        min_cos=0.9999,
        max_rel_l2=_MAX_REL_L2,
        ctx=(tokens, swiglu_limit),
    )
    cos_dyn_oracle = torch.nn.functional.cosine_similarity(
        out_dyn.float().flatten(), ref_w4a8.float().flatten(), dim=0
    ).item()
    cos_dyn = torch.nn.functional.cosine_similarity(
        out_tiny.float().flatten(), out_dyn.float().flatten(), dim=0
    ).item()
    assert cos_dyn_oracle > 0.998, (tokens, swiglu_limit, cos_dyn_oracle)
    assert cos_dyn > 0.995, (tokens, swiglu_limit, cos_dyn)
    if swiglu_limit is not None:
        cos_unclamped = torch.nn.functional.cosine_similarity(
            out_tiny.float().flatten(), ref_unclamped.float().flatten(), dim=0
        ).item()
        assert cos_unclamped < 0.96, (tokens, swiglu_limit, cos_unclamped)


@pytest.mark.parametrize(
    ("n", "w13_layout"), [(288, "w31"), (352, "w31"), (384, "w13")]
)
@pytest.mark.parametrize("swiglu_limit", [None, 10.0, 2.5])
def test_tiny_decode_canonical_frozen_session_tail_and_layout(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    w13_layout: str,
    swiglu_limit: float | None,
) -> None:
    """Cover tail intermediate dims (k2_tail_g32 > 0), odd kt2, w13/w31, and frozen PreparationSession."""
    device = require_b12x()
    monkeypatch.setenv("B12X_W4A8_TINY_DECODE", "1")
    clear_tp_moe_caches()
    k, tokens = 1024, 2
    weights = _make_mxfp4_weights(_E, k, n, seed=31 + n, device=device)
    x, topk_ids, topk_weights = _make_routed_inputs(
        tokens, k, _E, _TOPK, seed=41 + n, device=device
    )
    ref = moe_reference_w4a16_fp4_e8m0_k32(
        x.float(),
        weights["w13"],
        weights["s13"],
        weights["ones"],
        weights["w2"],
        weights["s2"],
        weights["ones"],
        topk_ids,
        topk_weights,
        _E,
        k,
        n,
        activation="silu",
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
    )
    out, impl = _run_canonical_session(
        weights,
        x,
        topk_ids,
        topk_weights,
        k=k,
        n=n,
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
    )
    assert impl == "micro"
    assert out.isfinite().all()
    _assert_matches_ref(
        out,
        ref,
        min_cos=0.9999,
        max_rel_l2=_MAX_REL_L2,
        ctx=(n, w13_layout, swiglu_limit),
    )


def test_tiny_decode_mixed_clamped_and_unclamped_channel_extremes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact sign/bounds behavior when only a subset of gate/up values hit +/-limit."""
    device = require_b12x()
    monkeypatch.setenv("B12X_W4A8_TINY_DECODE", "1")
    clear_tp_moe_caches()
    k, n, tokens = 512, 256, 2
    limit = 3.0
    weights = _make_mxfp4_weights(_E, k, n, seed=55, device=device)
    # Mix a moderate-amplitude token (mostly unclamped) with a high-amplitude token (heavily clamped).
    x0, ids0, w0 = _make_routed_inputs(1, k, _E, _TOPK, seed=56, device=device, std=0.4)
    x1, ids1, w1 = _make_routed_inputs(1, k, _E, _TOPK, seed=57, device=device, std=8.0)
    x = torch.cat([x0, x1], dim=0)
    topk_ids = torch.cat([ids0, ids1], dim=0)
    topk_weights = torch.cat([w0, w1], dim=0)

    ref_c = moe_reference_w4a16_fp4_e8m0_k32(
        x.float(),
        weights["w13"],
        weights["s13"],
        weights["ones"],
        weights["w2"],
        weights["s2"],
        weights["ones"],
        topk_ids,
        topk_weights,
        _E,
        k,
        n,
        activation="silu",
        w13_layout="w31",
        swiglu_limit=limit,
    )
    ref_u = moe_reference_w4a16_fp4_e8m0_k32(
        x.float(),
        weights["w13"],
        weights["s13"],
        weights["ones"],
        weights["w2"],
        weights["s2"],
        weights["ones"],
        topk_ids,
        topk_weights,
        _E,
        k,
        n,
        activation="silu",
        w13_layout="w31",
        swiglu_limit=None,
    )
    out, impl = _run_legacy_caps(
        weights,
        x,
        topk_ids,
        topk_weights,
        k=k,
        n=n,
        w13_layout="w31",
        swiglu_limit=limit,
        monkeypatch=monkeypatch,
    )
    assert impl == "micro"
    # Token 0 stays close to both clamped & unclamped; token 1 must match clamped and reject unclamped.
    _assert_matches_ref(
        out[0], ref_c[0], min_cos=0.9999, max_rel_l2=_MAX_REL_L2, ctx=("tok0",)
    )
    _assert_matches_ref(
        out[1], ref_c[1], min_cos=0.9999, max_rel_l2=_MAX_REL_L2, ctx=("tok1",)
    )
    cos_tok1_u = torch.nn.functional.cosine_similarity(
        out[1].float(), ref_u[1].float(), dim=0
    ).item()
    assert cos_tok1_u < 0.95, cos_tok1_u


def test_tiny_decode_compile_cache_distinguishes_swiglu_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep distinct compiled programs for None vs 10.0 vs 2.0 in one live process without cache clears."""
    device = require_b12x()
    monkeypatch.setenv("B12X_W4A8_TINY_DECODE", "1")
    clear_tp_moe_caches()
    k, n = 512, 256

    c_none = _get_tiny_decode_kernel(
        _E, 1, k, n, _TOPK, device=device, swiglu_limit=None
    )
    c_10 = _get_tiny_decode_kernel(_E, 1, k, n, _TOPK, device=device, swiglu_limit=10.0)
    c_2 = _get_tiny_decode_kernel(_E, 1, k, n, _TOPK, device=device, swiglu_limit=2.0)
    c_10_int = _get_tiny_decode_kernel(
        _E, 1, k, n, _TOPK, device=device, swiglu_limit=10
    )
    assert c_none[0] is not c_10[0] and c_none[1] is not c_10[1]
    assert c_10[0] is not c_2[0] and c_10[1] is not c_2[1]
    assert c_10_int[0] is c_10[0] and c_10_int[1] is c_10[1]

    weights = _make_mxfp4_weights(_E, k, n, seed=71, device=device)
    x, topk_ids, topk_weights = _make_routed_inputs(
        1, k, _E, _TOPK, seed=72, device=device
    )
    refs = {
        lim: moe_reference_w4a16_fp4_e8m0_k32(
            x.float(),
            weights["w13"],
            weights["s13"],
            weights["ones"],
            weights["w2"],
            weights["s2"],
            weights["ones"],
            topk_ids,
            topk_weights,
            _E,
            k,
            n,
            activation="silu",
            w13_layout="w31",
            swiglu_limit=lim,
        )
        for lim in (None, 10.0, 2.0)
    }

    wplan = fused_moe.plan_weights(
        quant_modes="w4a8_mx",
        source_format="fp4_e8m0_k32",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=_E,
        hidden_size=k,
        intermediate_size=n,
        w13_layout="w31",
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        params_dtype=torch.bfloat16,
        w1_fp4=weights["w13"].clone(),
        w2_fp4=weights["w2"].clone(),
        w1_blockscale=weights["s13"].clone(),
        w2_blockscale=weights["s2"].clone(),
        w1_global_scale=weights["ones"],
        w2_global_scale=weights["ones"],
        a1_gscale=weights["ones"],
        a2_gscale=weights["ones"],
    )

    # Deliberately alternate None -> 10.0 -> 2.0 -> None without clearing caches.
    for lim in (None, 10.0, 2.0, None):
        caps = fused_moe.Caps(
            max_tokens=1,
            num_topk=_TOPK,
            device=x.device,
            weight_plan=wplan,
            quant_mode="w4a8_mx",
            swiglu_limit=lim,
        )
        plan = fused_moe.plan(caps)
        scratch = tuple(
            torch.zeros(s.shape, dtype=s.dtype, device=x.device)
            for s in plan.scratch_specs()
        )
        out = torch.empty_like(x)
        binding = fused_moe.bind(
            plan,
            scratch=scratch,
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out,
            input_scales_static=True,
        )
        fused_moe.run(binding=binding)
        torch.cuda.synchronize(device)
        _assert_matches_ref(
            out, refs[lim], min_cos=0.9999, max_rel_l2=_MAX_REL_L2, ctx=(lim,)
        )


@pytest.mark.parametrize("swiglu_limit", [10.0, 3.5])
def test_tiny_decode_swiglu_limit_cuda_graph_mutated_replay(
    monkeypatch: pytest.MonkeyPatch,
    swiglu_limit: float,
) -> None:
    """Capture a CUDA graph with swiglu_limit and replay after mutating x, routes, and -1 masks."""
    device = require_b12x()
    monkeypatch.setenv("B12X_W4A8_TINY_DECODE", "1")
    clear_tp_moe_caches()
    k, n, tokens = 1024, 352, 4
    weights = _make_mxfp4_weights(_E, k, n, seed=91, device=device)
    x, topk_ids, topk_weights = _make_routed_inputs(
        tokens, k, _E, _TOPK, seed=92, device=device
    )
    x_new, ids_new, w_new = _make_routed_inputs(
        tokens, k, _E, _TOPK, seed=93, device=device
    )
    ids_new[1, 0] = -1  # verify inactive expert padding stays zeroed under replay

    # tiny_decode reads BF16 activations, so the w4a16 oracle is the tight one.
    # That oracle does not skip -1 routes, so mask them with a zero router weight.
    ref_init = moe_reference_w4a16_fp4_e8m0_k32(
        x.float(),
        weights["w13"],
        weights["s13"],
        weights["ones"],
        weights["w2"],
        weights["s2"],
        weights["ones"],
        topk_ids,
        topk_weights,
        _E,
        k,
        n,
        activation="silu",
        w13_layout="w31",
        swiglu_limit=swiglu_limit,
    )
    ref_new = moe_reference_w4a16_fp4_e8m0_k32(
        x_new.float(),
        weights["w13"],
        weights["s13"],
        weights["ones"],
        weights["w2"],
        weights["s2"],
        weights["ones"],
        ids_new.clamp(min=0),
        w_new.masked_fill(ids_new < 0, 0.0),
        _E,
        k,
        n,
        activation="silu",
        w13_layout="w31",
        swiglu_limit=swiglu_limit,
    )

    declaration = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=fused_moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=swiglu_limit,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=_E, hidden_size=k, intermediate_size=n
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=declaration,
        weights=fused_moe.PackedWeights(
            w13=weights["w13"].clone(),
            w2=weights["w2"].clone(),
            w13_block_scales=weights["s13"].clone(),
            w2_block_scales=weights["s2"].clone(),
            w13_global_scales=weights["ones"],
            w2_global_scales=weights["ones"],
            input_scale=weights["ones"],
            intermediate_scale=weights["ones"],
        ),
    )
    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=_TOPK),
    )

    def prepare_call(state):
        scratch = tuple(
            torch.zeros(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        out = torch.empty_like(x)
        binding = state.bind(
            scratch=scratch,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(scratch, binding)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"tiny-graph-{swiglu_limit}", prepare_call=prepare_call
                ),
            )
        )
        assert plan.prepared.state.scratch.launch_plan.implementation == "micro"
        scratch = tuple(
            torch.zeros(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        )
        out = torch.empty_like(x)
        binding = fused_moe.bind(
            plan,
            scratch=scratch,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out,
            input_scales_static=True,
        )
        session.freeze()

        fused_moe.run(binding=binding)
        torch.cuda.synchronize(device)
        _assert_matches_ref(
            out, ref_init, min_cos=0.9999, max_rel_l2=_MAX_REL_L2, ctx=("init",)
        )

        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with session.capture():
            with torch.cuda.stream(capture_stream), torch.cuda.graph(graph):
                fused_moe.run(binding=binding)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize(device)

        x.copy_(x_new)
        topk_ids.copy_(ids_new)
        topk_weights.copy_(w_new)
        out.fill_(math.nan)
        allocs = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs
        assert out.isfinite().all()
        _assert_matches_ref(
            out, ref_new, min_cos=0.9999, max_rel_l2=_MAX_REL_L2, ctx=("replay",)
        )
        graph.reset()
