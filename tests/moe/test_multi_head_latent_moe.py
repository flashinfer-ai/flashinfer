# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Public single-GPU MoE correctness on SM90, SM100, and SM120/SM121."""

import os

import pytest
import torch

pytest.importorskip("cutlass.cute")
from flashinfer.fused_moe.multi_head_latent_moe import (
    multi_head_latent_moe,
    prepare_multi_head_latent_moe_weights,
)

from . import multi_head_latent_moe_reference as ref

ARCH = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else None
pytestmark = pytest.mark.skipif(
    ARCH not in (9, 10, 12),
    reason="requires SM90, SM100, or SM120/SM121",
)
PRODUCTION = (256, 1280, 256, 6)
NEAR_TIE = 1e-4
SCALE = 4.9


def _prepared(dim, inter, experts, heads, tokens, seed=0):
    problem = ref.make_problem_on("cuda", heads, tokens, dim, inter, experts, seed=seed)
    _, router, _, w_gate, w_up, w_down = problem
    return problem, prepare_multi_head_latent_moe_weights(w_gate, w_up, w_down, router)


def _op(x, weights, bias, top_k, **kwargs):
    kwargs.setdefault("route_scale", SCALE)
    return multi_head_latent_moe(
        x, weights, bias, top_k=top_k, return_routing=True, **kwargs
    )


def _bound(err_accurate, numel):
    factor = 1.5  # bf16 slot rows: one extra rounding per slot
    # small outputs (e.g. T=1: a few hundred values) give a noisy ratio; floor at one bf16 ulp (2^-8)
    floor = 2.0**-8 if numel < 64 * 1024 else 1e-6
    return max(factor * err_accurate, floor)


def _check(
    problem,
    out,
    idx,
    probs,
    top_k,
    *,
    route_scale=SCALE,
    norm_eps=1e-12,
    alpha=1.702,
    limit=7.0,
    check_sum=True,
):
    """The acceptance criteria of the module docstring; returns (err_kernel, err_accurate, agreement)."""
    x, gate, bias, w_gate, w_up, w_down = problem
    tokens, heads, dim = x.shape
    experts = gate.shape[1]
    assert out.shape == (tokens, heads, dim) and out.dtype == torch.bfloat16
    assert (
        idx.shape == (tokens, heads, top_k)
        and probs.shape == (tokens, heads, top_k)
        and probs.dtype == torch.float32
    )
    assert torch.isfinite(out).all(), "non-finite output"
    if tokens == 0:
        return 0.0, 0.0, 1.0
    idx_h, probs_h = idx.permute(1, 0, 2).long(), probs.permute(1, 0, 2)
    assert ((idx_h >= 0) & (idx_h < experts)).all(), "expert index out of range"
    if top_k > 1:
        assert (torch.sort(idx_h, dim=-1).values.diff(dim=-1) > 0).all(), (
            "repeated expert in a top-k set"
        )
    if check_sum:
        sums = probs_h.double().sum(-1)
        torch.testing.assert_close(
            sums, torch.full_like(sums, route_scale), rtol=1e-5, atol=1e-5
        )
    # expert numerics with the op's routing
    kw = dict(alpha=alpha, limit=limit)
    oracle_same = ref.experts_forward(
        x, idx_h, probs_h.double(), w_gate, w_up, w_down, "oracle", **kw
    )
    accurate_same = ref.experts_forward(
        x, idx_h, probs_h, w_gate, w_up, w_down, "accurate", **kw
    )
    err_kernel, err_accurate = (
        ref.rel_rms(out, oracle_same),
        ref.rel_rms(accurate_same, oracle_same),
    )
    assert err_kernel <= _bound(err_accurate, out.numel()), (err_kernel, err_accurate)
    # routing against an independent fp64 router
    probs_o, idx_o = ref.route(
        x, gate, bias, top_k, route_scale, norm_eps=norm_eps, dtype=torch.float64
    )
    same = (torch.sort(idx_h, -1).values == torch.sort(idx_o, -1).values).all(-1)
    agree = float(same.double().mean())
    assert agree >= 0.999 or int((~same).sum()) <= 1, agree
    if not same.all():
        margin = ref.topk_margin(x, gate, bias, top_k)
        assert (margin[~same] < NEAR_TIE).all(), (
            "top-k disagreement on a row that is not a near-tie"
        )
    # weights of the agreeing rows against the fp64 router (selection order may differ: compare sorted by expert)
    p_k = probs_h.gather(-1, torch.argsort(idx_h, -1))[same]
    p_o = probs_o.gather(-1, torch.argsort(idx_o, -1))[same]
    torch.testing.assert_close(p_k.double(), p_o, rtol=1e-5, atol=1e-6 * route_scale)
    return err_kernel, err_accurate, agree


@pytest.mark.parametrize(
    "shape,heads,tokens,architectures",
    [
        pytest.param(PRODUCTION, 2, 257, (9, 10, 12), id="production"),
        pytest.param((256, 128, 1, 1), 1, 0, (9, 10, 12), id="empty"),
        pytest.param((256, 128, 65, 6), 3, 129, (9, 10, 12), id="odd-experts"),
        pytest.param((128, 256, 8, 2), 1, 1, (9, 10), id="narrow-head"),
        pytest.param((512, 3072, 128, 8), 1, 65, (9, 10), id="large-head"),
        pytest.param((256, 16, 32, 4), 2, 65, (12,), id="sm120-inter-16"),
        pytest.param((256, 48, 32, 4), 2, 65, (12,), id="sm120-inter-48"),
        pytest.param((256, 64, 32, 4), 2, 65, (12,), id="sm120-inter-64"),
        pytest.param((256, 80, 32, 4), 2, 65, (12,), id="sm120-intermediate"),
    ],
)
def test_matches_reference(shape, heads, tokens, architectures):
    if ARCH not in architectures:
        pytest.skip("shape is specific to another architecture")
    dim, inter, experts, top_k = shape
    problem, weights = _prepared(dim, inter, experts, heads, tokens, seed=1)
    x, _, bias = problem[:3]
    out, idx, probs = _op(x, weights, bias, top_k)
    _check(problem, out, idx, probs, top_k)
    if tokens:
        again = _op(x, weights, bias, top_k)
        assert all(
            torch.equal(a, b) for a, b in zip((out, idx, probs), again, strict=True)
        )
        assert torch.equal(_op(x[1:], weights, bias, top_k)[0], out[1:])


@pytest.mark.parametrize("experts,top_k", [(1, 1), (65, 3), (256, 3)])
def test_bias_changes_selection_only(experts, top_k):
    dim, inter = 256, 128
    x, router, bias, w_gate, w_up, w_down = ref.make_problem_on(
        "cuda", 2, 65, dim, inter, experts, seed=3
    )
    x.zero_()
    x[..., 0] = 1
    router.zero_()
    router[..., 0] = -40.0
    logits = torch.arange(top_k, device="cuda", dtype=torch.float32) - 20
    selected = torch.linspace(0, experts - 1, top_k, device="cuda").long()
    router[:, selected, 0] = logits
    bias.zero_()
    bias[:, selected] = 1
    weights = prepare_multi_head_latent_moe_weights(w_gate, w_up, w_down, router)
    out, idx, probs = _op(x, weights, bias, top_k, route_scale=1.0)
    expected_idx = selected.to(idx.dtype).expand_as(idx)
    assert torch.equal(idx, expected_idx)
    expected_probs = logits.sigmoid()
    expected_probs /= expected_probs.sum()
    torch.testing.assert_close(probs, expected_probs.expand_as(probs))
    assert torch.count_nonzero(out).item() > 0
    _check(
        (x, router, bias, w_gate, w_up, w_down),
        out,
        idx,
        probs,
        top_k,
        route_scale=1.0,
    )


def test_reads_unaligned_and_strided_activations():
    problem, weights = _prepared(256, 128, 65, 2, 129, seed=5)
    x, _, bias = problem[:3]
    storage = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)
    offset_view = storage[1:].view_as(x)
    offset_view.copy_(x)
    assert offset_view.is_contiguous() and offset_view.data_ptr() % 16 == 2
    strided = x.transpose(0, 1).contiguous().transpose(0, 1)
    assert not strided.is_contiguous()
    expected = _op(x, weights, bias, 3)
    for view in (offset_view, strided):
        observed = _op(view, weights, bias, 3)
        assert all(torch.equal(a, b) for a, b in zip(expected, observed, strict=True))


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("MHL_MOE_SLOW") != "1", reason="multi-GB regression")
def test_large_token_batch():
    if ARCH == 10:
        pytest.skip("the SM100 router already uses a persistent 1-D grid")
    tokens, dim, inter = 65535 * 64 + 1, 256, 128
    x = torch.zeros((tokens, 1, dim), device="cuda", dtype=torch.bfloat16)
    router = torch.zeros((1, 1, dim), device="cuda")
    gate = torch.zeros((1, dim, inter), device="cuda", dtype=x.dtype)
    down = torch.zeros((1, inter, dim), device="cuda", dtype=x.dtype)
    weights = prepare_multi_head_latent_moe_weights(gate, gate, down, router)
    out, idx, probs = _op(x, weights, router[..., 0].contiguous(), 1, route_scale=1.0)
    assert out.shape == x.shape
    assert torch.count_nonzero(out).item() == 0
    assert torch.count_nonzero(idx).item() == 0
    assert torch.all(probs == 1)


def test_cuda_graph_replay():
    """No host synchronisation: capture once, replay with 3 new inputs and biases (hence new routing and new plans), each
    bitwise equal to eager."""
    dim, inter, experts, top_k = PRODUCTION
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, 257, seed=10)
    static_x, static_b = x.clone(), bias.clone()
    run = lambda t, b: multi_head_latent_moe(
        t, weights, b, top_k=top_k, return_routing=True
    )
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run(static_x, static_b)  # compile outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run(static_x, static_b)
    for seed in (11, 12, 13):
        g = torch.Generator("cuda").manual_seed(seed)
        static_x.copy_(torch.randn(x.shape, generator=g, device="cuda").bfloat16())
        static_b.copy_(
            torch.randn(bias.shape, generator=g, device="cuda")
            * (0.01 if seed == 11 else 2.0)
        )
        graph.replay()
        eager = run(static_x.clone(), static_b.clone())
        for a, b in zip(static_out, eager, strict=True):
            assert torch.equal(a, b), seed


@pytest.mark.skipif(ARCH != 9, reason="SM90-only tactic threshold invariance")
def test_sm90_tactic_thresholds_batch_invariant():
    """Bitwise batch invariance across both SM90 tactic switches: MLP BM=64<->128 and router bm=64<->128."""
    # MLP switch: tokens * top_k <= 48 * experts -> BM=64 vs BM=128 (E=32, K=6 => T=256 vs T=257)
    problem, weights = _prepared(256, 256, 32, 2, 257, seed=21)
    x, _, bias = problem[:3]
    out_hi, idx_hi, probs_hi = _op(x, weights, bias, 6)
    out_lo, idx_lo, probs_lo = _op(x[1:], weights, bias, 6)
    assert torch.equal(out_lo, out_hi[1:])
    assert torch.equal(idx_lo, idx_hi[1:])
    assert torch.equal(probs_lo, probs_hi[1:])

    # Router 1-wave switch: H * ceil(T / 64) <= sms -> bm=64,cm=1 vs bm=128,cm=2
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    heads = 3
    t_switch = (sms // heads) * 64
    problem_r, weights_r = _prepared(256, 128, 64, heads, t_switch + 1, seed=22)
    xr, _, br = problem_r[:3]
    out_r_hi, idx_r_hi, probs_r_hi = _op(xr, weights_r, br, 6)
    out_r_lo, idx_r_lo, probs_r_lo = _op(xr[1:], weights_r, br, 6)
    assert torch.equal(out_r_lo, out_r_hi[1:])
    assert torch.equal(idx_r_lo, idx_r_hi[1:])
    assert torch.equal(probs_r_lo, probs_r_hi[1:])
