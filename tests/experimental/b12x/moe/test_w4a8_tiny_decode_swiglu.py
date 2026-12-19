"""Regression tests for swiglu_limit in w4a8_mx tiny-decode (1 <= T <= 4)."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.compile_plan import evict_unretained_triton
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.reference import moe_reference_w4a16_fp4_e8m0_k32
from b12x.moe._shared.kernels.tiny_decode import (
    MoETinyDecodeKernelBackendPhase1,
    MoETinyDecodeKernelBackendPhase2,
)
from b12x.moe.fused_moe._impl import _tiny_decode_supports, clear_tp_moe_caches
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x

_E = 8
_TOPK = 2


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
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[torch.Tensor, str]:
    monkeypatch.setenv("B12X_W4A8_TINY_DECODE", "1")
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


def _reference(
    weights: dict[str, torch.Tensor],
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    k: int,
    n: int,
    w13_layout: str,
    swiglu_limit: float | None,
) -> torch.Tensor:
    # tiny_decode reads BF16 activations directly, so the w4a16 oracle is exact for it.
    return moe_reference_w4a16_fp4_e8m0_k32(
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


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()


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
@pytest.mark.parametrize("swiglu_limit", [None, 2.0, 10.0])
def test_tiny_decode_applies_swiglu_limit(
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
    ref = _reference(
        weights,
        x,
        topk_ids,
        topk_weights,
        k=k,
        n=n,
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
    )
    out, impl = _run_legacy_caps(
        weights,
        x,
        topk_ids,
        topk_weights,
        k=k,
        n=n,
        w13_layout=w13_layout,
        swiglu_limit=swiglu_limit,
        monkeypatch=monkeypatch,
    )
    assert impl == "micro"
    assert out.isfinite().all()
    assert _cos(out, ref) > 0.9999, (tokens, swiglu_limit)
    if swiglu_limit is not None:
        # Before the fix the kernel ignored the limit and matched the unclamped result.
        unclamped = _reference(
            weights,
            x,
            topk_ids,
            topk_weights,
            k=k,
            n=n,
            w13_layout=w13_layout,
            swiglu_limit=None,
        )
        assert _cos(out, unclamped) < 0.96, (tokens, swiglu_limit)


@pytest.mark.parametrize(("n", "w13_layout"), [(288, "w31"), (384, "w13")])
@pytest.mark.parametrize("swiglu_limit", [None, 2.5])
def test_tiny_decode_frozen_session_tail_and_layout(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    w13_layout: str,
    swiglu_limit: float | None,
) -> None:
    """Tail intermediate dims, both w13 layouts, and a frozen PreparationSession."""
    device = require_b12x()
    monkeypatch.setenv("B12X_W4A8_TINY_DECODE", "1")
    clear_tp_moe_caches()
    k, tokens = 1024, 2
    weights = _make_mxfp4_weights(_E, k, n, seed=31 + n, device=device)
    x, topk_ids, topk_weights = _make_routed_inputs(
        tokens, k, _E, _TOPK, seed=41 + n, device=device
    )
    ref = _reference(
        weights,
        x,
        topk_ids,
        topk_weights,
        k=k,
        n=n,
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
    assert _cos(out, ref) > 0.9999, (n, w13_layout, swiglu_limit)
