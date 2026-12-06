# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL router of the multi-head latent MoE: selection and weights vs the fp64 reference, the rank contract of route_plan,
determinism; on SM100 both the tcgen05 kernel and the portable mma.sync kernel (which runs on any SM90+ GPU)."""

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import _plan_cute, _route_cute

from . import multi_head_latent_moe_reference as ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="needs an SM90+ GPU",
)

SHAPES = [
    dict(heads=2, tokens=96, dim=64, experts=8, top_k=2),
    dict(heads=2, tokens=300, dim=256, experts=32, top_k=6),
    dict(
        heads=1, tokens=130, dim=128, experts=200, top_k=8
    ),  # non power-of-two experts, padded expert tile
    dict(heads=3, tokens=1000, dim=256, experts=256, top_k=6),
    dict(heads=2, tokens=5, dim=256, experts=40, top_k=6),
]

KERNELS = ["default", "portable"]


@pytest.fixture(params=KERNELS)
def kernel(request):
    if request.param == "portable" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the portable kernel is the default here")
    _route_cute._KNOBS.clear()
    if request.param == "portable":
        _route_cute._KNOBS["portable"] = True
    yield request.param
    _route_cute._KNOBS.clear()


def _problem(shape, seed=0):
    heads, tokens, dim, experts = (
        shape[k] for k in ("heads", "tokens", "dim", "experts")
    )
    x, gate, bias, *_ = ref.make_problem(heads, tokens, dim, 64, experts, seed=seed)
    return x, gate, bias


@pytest.mark.parametrize(
    "shape",
    SHAPES,
    ids=lambda s: f"H{s['heads']}T{s['tokens']}D{s['dim']}E{s['experts']}K{s['top_k']}",
)
def test_route_matches_fp64(shape, kernel):
    x, gate, bias = _problem(shape)
    K = shape["top_k"]
    idx, probs = _route_cute.route(
        x.cuda(), _route_cute.split_router_weight(gate.cuda()), bias.cuda(), K, 4.9
    )
    probs_r, idx_r = ref.route(x, gate, bias, K, 4.9, dtype=torch.float64)  # [H, T, K]
    idx_r = idx_r.transpose(0, 1).reshape(-1, K).int()
    probs_r = probs_r.transpose(0, 1).reshape(-1, K)
    same = (idx.cpu() == idx_r).all(1)
    assert same.float().mean() >= 0.999
    assert torch.allclose(
        probs.cpu()[same].double(), probs_r[same], rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(
    "shape",
    SHAPES,
    ids=lambda s: f"H{s['heads']}T{s['tokens']}D{s['dim']}E{s['experts']}K{s['top_k']}",
)
def test_route_plan_ranks_and_determinism(shape, kernel):
    x, gate, bias = _problem(shape, seed=1)
    heads, experts, K = shape["heads"], shape["experts"], shape["top_k"]
    xc, r3, bc = x.cuda(), _route_cute.split_router_weight(gate.cuda()), bias.cuda()
    idx, probs = _route_cute.route(xc, r3, bc, K, 4.9)
    counts, ranks = _plan_cute.plan_buffers(idx.numel(), heads * experts, xc.device)
    idx2, probs2 = _route_cute._route_launch(
        xc, r3, bc, K, 4.9, 1e-12, True, counts, ranks
    )
    assert torch.equal(idx, idx2) and torch.equal(probs, probs2)
    group = (
        (torch.arange(idx.shape[0], device=idx.device)[:, None] % heads * experts + idx)
        .reshape(-1)
        .long()
    )
    assert torch.equal(counts.long(), torch.bincount(group, minlength=heads * experts))
    # ranks inside every group are a permutation of 0 .. count-1
    key = group * idx.numel() + ranks.long()
    assert key.unique().numel() == key.numel() and bool(
        (ranks.long() < counts.long()[group]).all()
    )
    out_a = _route_cute.route_plan(xc, r3, bc, K, 4.9, 128)
    out_b = _route_cute.route_plan(xc, r3, bc, K, 4.9, 128)
    assert torch.equal(out_a[0], out_b[0]) and torch.equal(out_a[1], out_b[1])


def test_route_ties_lowest_index(kernel):
    """All-zero tokens: every score is sigmoid(0) = 0.5, the zero bias ties all experts, so the picks are experts 0..K-1."""
    heads, tokens, dim, experts, K = 2, 70, 256, 40, 6
    x = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(heads, experts, dim, device="cuda")
    bias = torch.zeros(heads, experts, device="cuda")
    idx, probs = _route_cute.route(
        x, _route_cute.split_router_weight(gate), bias, K, 4.9
    )
    assert torch.equal(
        idx, torch.arange(K, dtype=torch.int32, device="cuda").expand(tokens * heads, K)
    )
    assert torch.allclose(probs, torch.full_like(probs, 4.9 / K))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SM100 router kernel variants",
)
@pytest.mark.parametrize("experts", [256, 200, 40])
@pytest.mark.parametrize(
    "case", ["normal", "zero", "denormal", "saturated", "integer", "mixed"]
)
def test_route_sm100_epilogue_variants_bitwise(case, experts):
    """The SM100 epilogue's threshold early-out and ex2.approx.ftz select bitwise like the plain insertion network with
    ex2.approx and like the portable kernel, on ties (zero / integer tokens, zero bias), saturated sigmoids (|logit| > 88:
    ex2 overflows to inf or its non-ftz result is denormal), denormal-scale logits, and -0.0 / denormal bias entries."""
    heads, tokens, dim, K = 3, 700, 256, 6
    g = torch.Generator(device="cuda").manual_seed(experts)
    xn = torch.randn(tokens, heads, dim, generator=g, device="cuda")
    x = {
        "normal": xn,
        "zero": torch.zeros_like(xn),
        "denormal": xn * 1e-37,
        "saturated": xn * 1e3,
        "integer": xn.round().clamp(-2, 2),
        "mixed": torch.cat((xn[:200] * 1e3, xn[200:400] * 30, xn[400:] * 1e-37)),
    }[case].bfloat16()
    gate = torch.randn(heads, experts, dim, generator=g, device="cuda") * dim**-0.5
    bias = torch.randn(heads, experts, generator=g, device="cuda") * 0.01
    if case in ("zero", "integer"):
        bias.zero_()
    if case in ("denormal", "mixed"):
        bias[:, ::3] = -0.0
        bias[:, 1::5] = 1e-40
    router3 = _route_cute.split_router_weight(gate)
    outs = []
    for knobs in (
        {},
        {"sm100_queue": False, "sm100_sub_unroll": 0, "sm100_ftz": False},
        {"sm100_ftz": False},
        {"portable": True},
    ):
        _route_cute._KNOBS.clear()
        _route_cute._KNOBS.update(knobs)
        try:
            idx, probs = _route_cute.route(x, router3, bias, K, 4.9)
        finally:
            _route_cute._KNOBS.clear()
        outs.append((idx, probs.view(torch.int32)))
    for idx, probs in outs[1:]:
        assert torch.equal(idx, outs[0][0])
        assert torch.equal(probs, outs[0][1])
