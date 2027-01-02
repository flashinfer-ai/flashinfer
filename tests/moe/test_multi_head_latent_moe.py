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
    if ARCH == 12 and dim == 512:
        pytest.importorskip("triton")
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
        # Every expert gets 257 rows, then 256 in the sliced repeat below.
        # This changes both the last unpaired block and the up-GEMM tail split.
        pytest.param((512, 2048, 8, 8), 1, 257, (10,), id="sm100-d512"),
        pytest.param((128, 256, 8, 2), 1, 1, (9, 10), id="narrow-head"),
        pytest.param((512, 3072, 128, 8), 1, 65, (9, 10), id="large-head"),
        pytest.param((512, 2048, 256, 8), 1, 65, (9, 10, 12), id="d512"),
        # Dropping one token crosses the 32/64- and 64/128-row tile boundaries.
        pytest.param((512, 2048, 8, 4), 2, 65, (12,), id="sm120-short-boundary"),
        pytest.param((512, 2048, 8, 4), 2, 384, (12,), id="sm120-tile-boundary"),
        pytest.param((512, 2048, 8, 4), 1, 0, (12,), id="sm120-d512-empty"),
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
@pytest.mark.parametrize(
    "dim,inter",
    [
        (256, 128),
        pytest.param(
            512,
            2048,
            marks=pytest.mark.skipif(ARCH != 12, reason="SM120 D512 row offsets"),
        ),
    ],
)
def test_large_token_batch(dim, inter):
    if ARCH == 10:
        pytest.skip("the SM100 router already uses a persistent 1-D grid")
    if dim == 512:
        pytest.importorskip("triton")
    # Also cross the 32-bit element offset limit for D512 inputs and outputs.
    tokens = 65536 * 64 + 1
    x = torch.zeros((tokens, 1, dim), device="cuda", dtype=torch.bfloat16)
    router = torch.zeros((1, 1, dim), device="cuda")
    gate = torch.zeros((1, dim, inter), device="cuda", dtype=x.dtype)
    down = torch.zeros((1, inter, dim), device="cuda", dtype=x.dtype)
    x[-1, 0, 0] = gate[0, 0, 0] = down[0, 0, 0] = 1
    weights = prepare_multi_head_latent_moe_weights(gate, gate, down, router)
    out, idx, probs = _op(x, weights, router[..., 0].contiguous(), 1, route_scale=1.0)
    assert out.shape == x.shape
    assert torch.count_nonzero(out).item() == 1
    assert out[-1, 0, 0] > 0
    assert torch.count_nonzero(idx).item() == 0
    assert torch.all(probs == 1)


@pytest.mark.parametrize("heads,groups", [(0, 0), (2, 4)])
def test_rejects_mismatched_expert_shard(heads, groups):
    router = torch.empty(heads, 4, 512, device="cuda")
    gate = torch.empty(groups, 512, 2048, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="H > 0 and w_gate"):
        prepare_multi_head_latent_moe_weights(gate, gate, gate.mT, router)


def test_d512_checkpoint_views():
    """A local shard stores [gate | up] together and the down weights as [G, D, I]."""
    if ARCH == 12:
        pytest.importorskip("triton")
    problem = ref.make_problem_on("cuda", 2, 129, 512, 2048, 11, seed=7)
    x, router, bias, gate, up, down = problem
    checkpoint = torch.cat((gate.mT, up.mT), dim=1)
    gate_view, up_view = checkpoint.chunk(2, dim=1)
    weights = prepare_multi_head_latent_moe_weights(
        gate_view.mT, up_view.mT, down.mT.contiguous().mT, router
    )
    out, idx, probs = _op(
        x, weights, bias, 8, route_scale=5.16, swiglu_alpha=1.5, swiglu_limit=1.0
    )
    _check(problem, out, idx, probs, 8, route_scale=5.16, alpha=1.5, limit=1.0)


@pytest.mark.skipif(ARCH != 12, reason="SM120 D512 shape restriction")
def test_sm120_d512_rejects_other_intermediate_sizes():
    with pytest.raises(ValueError, match="does not support D=512, I=1024"):
        _prepared(512, 1024, 8, 1, 1)


@pytest.mark.skipif(ARCH != 12, reason="SM120 D512 chunked intermediate")
@pytest.mark.parametrize("tokens", [63, 65, 385, 769])
def test_sm120_d512_chunked_experts(monkeypatch, tokens):
    """Exercise a partial last chunk, including padding, for all tile sizes."""
    (x, _, bias, *_), weights = _prepared(512, 2048, 8, 2, tokens, seed=6)
    from flashinfer.fused_moe.multi_head_latent_moe import _sm120_d512

    kwargs = dict(top_k=4, route_scale=5.16, swiglu_alpha=1.5, swiglu_limit=3.0)
    expected = _op(x, weights, bias, **kwargs)
    monkeypatch.setattr(_sm120_d512, "_CHUNK_ROWS", 768)
    actual = _op(x, weights, bias, **kwargs)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(ARCH != 12, reason="SM120 D512 descriptor loads")
@pytest.mark.parametrize("tokens", [416, 417, 448, 449, 769])
def test_sm120_d512_descriptor_fallback(monkeypatch, tokens):
    """The descriptor and pointer paths must agree across a partial chunk."""
    (x, _, bias, *_), weights = _prepared(512, 2048, 8, 2, tokens, seed=9)
    if tokens < 769:
        # Route every token to the same four experts. Their last tiles have
        # 32, 33, 64 or 65 live rows, crossing both prefix cutoffs.
        bias.zero_()
        bias[:, :4] = 2.0
    from flashinfer.fused_moe.multi_head_latent_moe import _sm120_d512 as backend

    if backend.TensorDescriptor is None:
        pytest.skip("Triton host tensor descriptors unavailable")
    monkeypatch.setattr(backend, "_CHUNK_ROWS", 3072)
    kwargs = dict(top_k=4, swiglu_alpha=1.5, swiglu_limit=3.0)
    actual = _op(x, weights, bias, **kwargs)
    monkeypatch.setattr(backend, "TensorDescriptor", None)
    expected = _op(x, weights, bias, **kwargs)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "shape,tokens",
    [
        (PRODUCTION, 257),
        ((512, 2048, 16, 4), 257),
        pytest.param(
            (512, 2048, 32, 4),
            256,
            marks=pytest.mark.skipif(ARCH != 12, reason="SM120 D512 short replay"),
        ),
        pytest.param(
            (512, 2048, 8, 4),
            8193,
            marks=pytest.mark.skipif(ARCH != 12, reason="SM120 D512 chunked replay"),
        ),
    ],
)
def test_cuda_graph_replay(shape, tokens):
    """No host synchronisation: capture once, replay with 3 new inputs and biases (hence new routing and new plans), each
    bitwise equal to eager."""
    dim, inter, experts, top_k = shape
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, tokens, seed=10)
    static_x, static_b = x.clone(), bias.clone()
    _check_graph_replay(static_x, static_b, weights, top_k)


@pytest.mark.skipif(ARCH != 10, reason="SM100 D512 schedule")
def test_sm100_d512_graph_replay():
    (x, _, bias, *_), weights = _prepared(512, 2048, 8, 2, 257, seed=10)
    _check_graph_replay(x, bias, weights, 2)


def _check_graph_replay(static_x, static_b, weights, top_k):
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
        static_x.copy_(
            torch.randn(static_x.shape, generator=g, device="cuda").bfloat16()
        )
        static_b.copy_(
            torch.randn(static_b.shape, generator=g, device="cuda")
            * (0.01 if seed == 11 else 2.0)
        )
        graph.replay()
        eager = run(static_x.clone(), static_b.clone())
        for a, b in zip(static_out, eager, strict=True):
            assert torch.equal(a, b), seed


@pytest.mark.skipif(ARCH != 9, reason="SM90 paired FC2 panels")
def test_sm90_expert_panel_pairs():
    """Exercise same-expert and cross-expert pairs with an idle final rank."""
    problem = ref.make_problem_on("cuda", 1, 512, 512, 2048, 2, seed=87)
    x, router, bias, gate, up, down = problem
    router.zero_()
    router[0, :, 0] = torch.tensor([1, -1], device="cuda")
    bias.zero_()
    weights = prepare_multi_head_latent_moe_weights(gate, up, down, router, paired=True)
    x[:, 0, 0] = -1
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _op(x, weights, bias, 1)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _op(x, weights, bias, 1)

    # A multiple of 128 yields four panels of rows. Other splits yield
    # five, so a cluster must handle an odd final tile without storing it twice.
    for split in (0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512, 64):
        x[:, 0, 0] = -1
        x[:split, 0, 0] = 1
        graph.replay()
        out, ids, probs = captured
        assert (ids == 0).sum().item() == split
        _check(problem, out, ids, probs, 1)
        eager = _op(x, weights, bias, 1)
        for got, expected in zip(captured, eager, strict=True):
            assert torch.equal(got, expected), split


@pytest.mark.parametrize("precision", ["fp8", "nvfp4", "mxfp8"])
def test_quantized_d512(precision):
    pytest.importorskip("triton")
    cc = torch.cuda.get_device_capability()
    if cc not in ((9, 0), (10, 0), (10, 3), (12, 0)):
        pytest.skip("unsupported quantized architecture")
    if precision == "nvfp4" and ARCH == 9:
        with pytest.raises(ValueError, match="unsupported quantization"):
            from flashinfer.fused_moe.multi_head_latent_moe.api import _quantized_module

            _quantized_module(precision, torch.device("cuda"))
        return
    problem, reference = _prepared(512, 2048, 256, 2, 129, seed=73)
    x, router, bias, gate, up, down = problem
    weights = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization=precision
    )
    for a in (x, x[:17] * 2**-16):
        target, ids, probs = _op(a, reference, bias, 8)
        result, indices, scores = _op(a, weights, bias, 8)
        assert torch.equal(ids, indices)
        assert torch.equal(probs, scores)
        error = (result.float() - target.float()).norm() / target.float().norm()
        assert error < (0.35 if precision == "nvfp4" else 0.12), error
    with pytest.raises(ValueError, match="top-8"):
        _op(x, weights, bias, 4)
    assert _op(x[:0], weights, bias, 8)[0].shape == x[:0].shape
    _check_graph_replay(x, bias, weights, 8)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 NVFP4 range selection",
)
def test_nvfp4_gain_replay():
    from flashinfer.fused_moe.multi_head_latent_moe import _nvfp4

    x = torch.zeros((257, 512), dtype=torch.bfloat16, device="cuda")
    bound = torch.tensor([2.0], device=x.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _nvfp4._range(x, bound, sm120=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            gain = _nvfp4._range(x, bound, sm120=True)
        for first, last in [
            (0.5, 0.0),
            (0.0, 0.125),
            (0.0, 0.126),
            (1e-8, 0.0),
            (0.0, 0.0),
        ]:
            x[0, 0] = first
            x[-1, -1] = last
            graph.replay()
            assert torch.equal(gain, _nvfp4._range(x, bound))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="SM100/SM103 NVFP4 CuTeDSL 1-CTA/2-CTA backend",
)
def test_nvfp4_sm100_1cta_2cta_parity_and_corners():
    pytest.importorskip("triton")
    from flashinfer.fused_moe.multi_head_latent_moe import _nvfp4_sm100

    # Config auto-selection crossover and guardrails.
    _, fc1_small, fc2_small, _ = _nvfp4_sm100.select_nvfp4_sm100_configs(
        8192, 2, 256, 8
    )
    _, fc1_large, fc2_large, _ = _nvfp4_sm100.select_nvfp4_sm100_configs(
        25296, 2, 256, 8
    )
    assert (fc1_small.cta_group, fc2_small.cta_group) == (1, 1)
    assert (fc1_large.cta_group, fc2_large.cta_group) == (2, 2)
    with pytest.raises(ValueError):
        _nvfp4_sm100.CuteDslSm100Nvfp4FC1Config(n_dim=3072, tail_split=True)

    x, router, bias, gate, up, down = ref.make_problem_on(
        "cuda", 2, 513, 512, 2048, 256, seed=91
    )
    weights = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization="nvfp4"
    )
    skew_bias = bias.clone()
    skew_bias[:, :16] += 4.0

    # 1-CTA == 2-CTA exact bitwise parity across normal, tiny dynamic-gain,
    # skewed routing, and multi-chunk / odd-tail boundaries.
    for inp, b, cap in (
        (x, bias, 524288),
        (x * 2**-16, bias, 524288),
        (x, skew_bias, 4096),
    ):
        o1, idx1, p1 = _nvfp4_sm100.run_fused(
            inp,
            weights.router3,
            b,
            weights.experts,
            top_k=8,
            route_scale=5.16,
            chunk_cap=cap,
            cta_group=1,
        )
        o2, idx2, p2 = _nvfp4_sm100.run_fused(
            inp,
            weights.router3,
            b,
            weights.experts,
            top_k=8,
            route_scale=5.16,
            chunk_cap=cap,
            cta_group=2,
        )
        assert torch.equal(idx1, idx2)
        assert torch.equal(p1, p2)
        assert torch.equal(o1, o2)

    # All-zero produces exact zero; NaN does not hang and keeps unit gain.
    z_out = multi_head_latent_moe(
        torch.zeros_like(x), weights, bias, top_k=8, route_scale=5.16
    )
    assert torch.equal(z_out, torch.zeros_like(x))
    x_nan = x[:64].clone()
    x_nan[-1, -1, -1] = float("nan")
    counts = torch.zeros(2 * 256, dtype=torch.int32, device=x.device)
    ranks = torch.empty(64 * 2 * 8, dtype=torch.int32, device=x.device)
    idx_buf = torch.empty_like(ranks)
    prob_buf = torch.empty(64 * 2 * 8, dtype=torch.float32, device=x.device)
    _, _, nan_gain = _nvfp4_sm100.run_route_encode_nvfp4_sm100(
        x_nan,
        weights.router3,
        bias,
        weights.experts[-1],
        8,
        5.16,
        counts,
        ranks,
        idx_buf,
        prob_buf,
    )
    assert torch.equal(nan_gain, torch.ones(2, dtype=torch.float32, device=x.device))

    # Single captured CUDA Graph cross-gain replay (normal -> tiny -> zero -> normal).
    buf = x.clone()
    b_buf = bias.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        multi_head_latent_moe(buf, weights, b_buf, top_k=8, route_scale=5.16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_out = multi_head_latent_moe(
                buf, weights, b_buf, top_k=8, route_scale=5.16
            )
    torch.cuda.current_stream().wait_stream(stream)
    for sample, sample_bias in (
        (x, bias),
        (x * 2**-16, skew_bias),
        (torch.zeros_like(x), bias),
        (x * 0.5, bias),
    ):
        buf.copy_(sample)
        b_buf.copy_(sample_bias)
        graph.replay()
        eager = multi_head_latent_moe(
            sample, weights, sample_bias, top_k=8, route_scale=5.16
        )
        assert torch.equal(g_out, eager)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="SM100/SM103 NVFP4 2-CTA router + fused MLP backend",
)
def test_nvfp4_sm100_router2cta_and_fused():
    pytest.importorskip("triton")
    from flashinfer.fused_moe.multi_head_latent_moe import (
        _nvfp4_sm100,
        _nvfp4_sm100_fused,
        _nvfp4_sm100_router2cta,
    )

    problem, _ = _prepared(512, 2048, 256, 2, 513, seed=91)
    x, router, bias, gate, up, down = problem
    weights = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization="nvfp4"
    )
    weight_sums = [t.float().sum().item() for t in weights.experts]
    skew_bias = bias.clone()
    skew_bias[:, :16] += 4.0
    nan_bias = bias.clone()
    nan_bias[0, 3] = float("nan")
    nan_bias[1, 131] = float("nan")

    # 2-CTA 3-in-1 router+encode vs 1-CTA reference across edge T, skew, tiny, NaN bias, zero, T=0.
    for sample, sample_bias, rs in (
        (x[:1], bias, 5.16),
        (x[:17], bias, 5.16),
        (x[:128], bias, 5.16),
        (x[:129], bias, 5.16),
        (x[:255], bias, 5.16),
        (x[:256], bias, 5.16),
        (x[:257], bias, 5.16),
        (x[:513], bias, 5.16),
        (x[:257] * 2**-16, bias, 5.16),
        (x[:257], skew_bias, 5.16),
        (x[:257], nan_bias, 5.16),
        (torch.zeros_like(x[:257]), bias, 5.16),
    ):
        t = sample.shape[0]
        n = t * 2 * 8
        c1 = torch.zeros(2 * 256, dtype=torch.int32, device=x.device)
        c2 = torch.zeros_like(c1)
        r1 = torch.empty(n, dtype=torch.int32, device=x.device)
        r2 = torch.empty_like(r1)
        i1 = torch.empty(n, dtype=torch.int32, device=x.device)
        i2 = torch.empty_like(i1)
        p1 = torch.empty(n, dtype=torch.float32, device=x.device)
        p2 = torch.empty_like(p1)
        aq1, s1, g1 = _nvfp4_sm100.run_route_encode_nvfp4_sm100(
            sample,
            weights.router3,
            sample_bias,
            weights.experts[-1],
            8,
            rs,
            c1,
            r1,
            i1,
            p1,
        )
        aq2, s2, g2 = _nvfp4_sm100_router2cta.run_route_encode_2cta_nvfp4_sm100(
            sample,
            weights.router3,
            sample_bias,
            weights.experts[-1],
            8,
            rs,
            c2,
            r2,
            i2,
            p2,
        )
        assert torch.equal(c1, c2)
        assert torch.equal(i1, i2)
        assert torch.equal(p1, p2)
        assert torch.equal(aq1, aq2)
        assert torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))
        assert torch.equal(g1, g2)

    # wide_st=False fallback (16B-aligned but non-32B-aligned output slices).
    t_ws = 257
    n_ws = t_ws * 2 * 8
    c_ws = torch.zeros(2 * 256, dtype=torch.int32, device=x.device)
    raw_i = torch.empty(n_ws + 4, dtype=torch.int32, device=x.device)
    raw_p = torch.empty(n_ws + 4, dtype=torch.float32, device=x.device)
    raw_r = torch.empty(n_ws + 4, dtype=torch.int32, device=x.device)
    i_ws, p_ws, r_ws = raw_i[4:], raw_p[4:], raw_r[4:]
    assert i_ws.data_ptr() % 32 == 16
    aq_ws, s_ws, g_ws = _nvfp4_sm100_router2cta.run_route_encode_2cta_nvfp4_sm100(
        x[:t_ws],
        weights.router3,
        bias,
        weights.experts[-1],
        8,
        5.16,
        c_ws,
        r_ws,
        i_ws,
        p_ws,
    )
    c_ref = torch.zeros_like(c_ws)
    i_ref = torch.empty(n_ws, dtype=torch.int32, device=x.device)
    p_ref = torch.empty(n_ws, dtype=torch.float32, device=x.device)
    r_ref = torch.empty(n_ws, dtype=torch.int32, device=x.device)
    aq_ref, s_ref, g_ref = _nvfp4_sm100.run_route_encode_nvfp4_sm100(
        x[:t_ws],
        weights.router3,
        bias,
        weights.experts[-1],
        8,
        5.16,
        c_ref,
        r_ref,
        i_ref,
        p_ref,
    )
    assert torch.equal(c_ws, c_ref)
    assert torch.equal(i_ws, i_ref)
    assert torch.equal(p_ws, p_ref)
    assert torch.equal(aq_ws, aq_ref)
    assert torch.equal(s_ws.view(torch.uint8), s_ref.view(torch.uint8))
    assert torch.equal(g_ws, g_ref)

    # T=0 early return and NaN activation unit-gain check.
    e0, ei0, ep0 = _nvfp4_sm100.run_fused(
        x[:0],
        weights.router3,
        bias,
        weights.experts,
        top_k=8,
        route_scale=5.16,
        cta_group=2,
    )
    assert e0.shape == (0, 2, 512) and ei0.shape == (0,) and ep0.shape == (0,)
    x_nan = x[:64].clone()
    x_nan[-1, -1, -1] = float("nan")
    c_nan = torch.zeros(2 * 256, dtype=torch.int32, device=x.device)
    r_nan = torch.empty(64 * 2 * 8, dtype=torch.int32, device=x.device)
    i_nan = torch.empty_like(r_nan)
    p_nan = torch.empty(64 * 2 * 8, dtype=torch.float32, device=x.device)
    _, _, nan_gain = _nvfp4_sm100_router2cta.run_route_encode_2cta_nvfp4_sm100(
        x_nan,
        weights.router3,
        bias,
        weights.experts[-1],
        8,
        5.16,
        c_nan,
        r_nan,
        i_nan,
        p_nan,
    )
    assert torch.equal(nan_gain, torch.ones(2, dtype=torch.float32, device=x.device))

    # Full 2-CTA path (2-CTA router + fused MLP) CUDA Graph cross-gain replay vs 1-CTA eager.
    buf = x[:257].clone()
    b_buf = bias.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _nvfp4_sm100.run_fused(
            buf,
            weights.router3,
            b_buf,
            weights.experts,
            top_k=8,
            route_scale=5.16,
            cta_group=2,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_out, _, _ = _nvfp4_sm100.run_fused(
                buf,
                weights.router3,
                b_buf,
                weights.experts,
                top_k=8,
                route_scale=5.16,
                cta_group=2,
            )
    torch.cuda.current_stream().wait_stream(stream)
    for sample, sample_bias in (
        (x[:257], bias),
        (x[:257] * 2**-16, skew_bias),
        (torch.zeros_like(x[:257]), bias),
        (x[:257] * 0.5, bias),
    ):
        buf.copy_(sample)
        b_buf.copy_(sample_bias)
        graph.replay()
        o1, _, _ = _nvfp4_sm100.run_fused(
            sample,
            weights.router3,
            sample_bias,
            weights.experts,
            top_k=8,
            route_scale=5.16,
            cta_group=1,
        )
        assert torch.equal(g_out, o1)

    # Direct capacity==0, nvb==0 idle-cluster exit, and read-only weight immutability.
    aq0 = torch.empty((0, 256), dtype=torch.uint8, device=x.device)
    sc0 = torch.empty((0, 32), dtype=torch.float8_e4m3fn, device=x.device)
    g1 = torch.ones((2,), dtype=torch.float32, device=x.device)
    z1 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    s_empty = _nvfp4_sm100_fused.run_experts_fused_nvfp4_sm100(
        aq0,
        sc0,
        g1,
        torch.empty((0,), dtype=torch.int32, device=x.device),
        torch.empty((0,), dtype=torch.int32, device=x.device),
        z1,
        (torch.empty((0,), dtype=torch.int32, device=x.device), z1),
        weights.experts,
        0,
    )
    assert s_empty.shape == (0, 512)
    s_idle = _nvfp4_sm100_fused.run_experts_fused_nvfp4_sm100(
        torch.zeros((16, 256), dtype=torch.uint8, device=x.device),
        torch.ones((16, 32), dtype=torch.float8_e4m3fn, device=x.device),
        g1,
        torch.zeros((256,), dtype=torch.int32, device=x.device),
        torch.zeros((2,), dtype=torch.int32, device=x.device),
        z1,
        (torch.zeros((2,), dtype=torch.int32, device=x.device), z1),
        weights.experts,
        256,
    )
    assert s_idle.shape == (256, 512)
    assert [t.float().sum().item() for t in weights.experts] == weight_sums


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="SM100/SM103 NVFP4 native 2-CTA fused backend",
)
def test_nvfp4_sm100_fused():
    pytest.importorskip("triton")
    from flashinfer.fused_moe.multi_head_latent_moe import (
        _nvfp4_sm100,
        _nvfp4_sm100_fused,
        _nvfp4_sm100_router2cta,
        _route_cute,
    )
    from flashinfer.trace.templates.multi_head_latent_moe import (
        multi_head_latent_moe_trace,
    )

    problem, reference = _prepared(256, 1280, 256, 3, 513, seed=97)
    x, router, bias, gate, up, down = problem
    weights = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization="nvfp4"
    )
    assert multi_head_latent_moe_trace(weights=weights) is not None
    assert (
        multi_head_latent_moe_trace(weights=weights).name_prefix
        == "multi_head_latent_moe_sm100_nvfp4_fused"
    )
    weight_sums = [t.float().sum().item() for t in weights.experts]

    skew_bias = bias.clone()
    skew_bias[:, :16] += 4.0

    for sample, sample_bias, rs in (
        (x, bias, 1.0),
        (x[:17] * 2**-16, bias, 1.0),
        (x[:129] * 2**-16, skew_bias, 4.9),
        (x[:1], bias, 1.0),
        (x, skew_bias, 1.0),
    ):
        target, ids, probs = multi_head_latent_moe(
            sample, reference, sample_bias, top_k=6, route_scale=rs, return_routing=True
        )
        result, indices, scores = multi_head_latent_moe(
            sample, weights, sample_bias, top_k=6, route_scale=rs, return_routing=True
        )
        assert torch.equal(ids, indices)
        assert torch.equal(probs, scores)
        err = (
            result.float() - target.float()
        ).norm() / target.float().norm().clamp_min(1e-12)
        assert err < 0.35, (sample.shape, rs, err)

    # T=0 early return, invalid top_k rejection, unaligned view, 3x determinism, all-zero, NaN gain.
    empty_out, empty_idx, empty_probs = multi_head_latent_moe(
        x[:0], weights, bias, top_k=6, return_routing=True
    )
    assert empty_out.shape == (0, 3, 256)
    assert empty_idx.shape == (0, 3, 6)
    assert empty_probs.shape == (0, 3, 6)
    with pytest.raises(ValueError, match="top-6"):
        multi_head_latent_moe(x, weights, bias, top_k=8)
    with pytest.raises(ValueError, match="cta_group=2"):
        _nvfp4_sm100.run_fused(
            x[:1],
            weights.router3,
            bias,
            weights.experts,
            top_k=6,
            route_scale=1.0,
            cta_group=1,
        )

    unaligned = torch.empty((130, 3, 257), dtype=torch.bfloat16, device=x.device)
    unaligned[:129, :, 1:] = x[:129]
    x_ua = unaligned[:129, :, 1:]
    o_ref = multi_head_latent_moe(x[:129], weights, bias, top_k=6)
    o_ua = multi_head_latent_moe(x_ua, weights, bias, top_k=6)
    assert torch.equal(o_ua, o_ref)
    for _ in range(2):
        assert torch.equal(
            multi_head_latent_moe(x[:129], weights, bias, top_k=6), o_ref
        )

    assert torch.equal(
        multi_head_latent_moe(torch.zeros_like(x[:64]), weights, bias, top_k=6),
        torch.zeros_like(x[:64]),
    )
    x_nan = x[:64].clone()
    x_nan[-1, -1, -1] = float("nan")
    counts = torch.zeros(3 * 256, dtype=torch.int32, device=x.device)
    ranks = torch.empty(64 * 3 * 6, dtype=torch.int32, device=x.device)
    idx_buf = torch.empty_like(ranks)
    prob_buf = torch.empty(64 * 3 * 6, dtype=torch.float32, device=x.device)
    _, _, nan_gain = _nvfp4_sm100.run_route_encode_nvfp4_sm100(
        x_nan,
        weights.router3,
        bias,
        weights.experts[-1],
        6,
        1.0,
        counts,
        ranks,
        idx_buf,
        prob_buf,
    )
    assert torch.equal(nan_gain, torch.ones(2, dtype=torch.float32, device=x.device))

    # 2-CTA router+encode vs 1-CTA reference parity for D=256, H=3, top_k=6 (incl. NaN bias).
    nan_bias = bias.clone()
    nan_bias[0, 3] = float("nan")
    nan_bias[2, 131] = float("nan")
    for sample, sample_bias in (
        (x[:1], bias),
        (x[:17] * 2**-16, bias),
        (x[:128], bias),
        (x[:255], bias),
        (x[:257], nan_bias),
        (x[:513], skew_bias),
        (torch.zeros_like(x[:257]), bias),
    ):
        t = sample.shape[0]
        n = t * 3 * 6
        c1 = torch.zeros(3 * 256, dtype=torch.int32, device=x.device)
        c2 = torch.zeros_like(c1)
        r1 = torch.empty(n, dtype=torch.int32, device=x.device)
        r2 = torch.empty_like(r1)
        i1 = torch.empty(n, dtype=torch.int32, device=x.device)
        i2 = torch.empty_like(i1)
        p1 = torch.empty(n, dtype=torch.float32, device=x.device)
        p2 = torch.empty_like(p1)
        aq1, s1, g1 = _nvfp4_sm100.run_route_encode_nvfp4_sm100(
            sample,
            weights.router3,
            sample_bias,
            weights.experts[-1],
            6,
            4.9,
            c1,
            r1,
            i1,
            p1,
        )
        aq2, s2, g2 = _nvfp4_sm100_router2cta.run_route_encode_2cta_nvfp4_sm100(
            sample,
            weights.router3,
            sample_bias,
            weights.experts[-1],
            6,
            4.9,
            c2,
            r2,
            i2,
            p2,
        )
        assert torch.equal(c1, c2)
        assert torch.equal(i1, i2)
        assert torch.equal(p1, p2)
        assert torch.equal(aq1, aq2)
        assert torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))
        assert torch.equal(g1, g2)
    counts.zero_()
    _, _, nan_gain2 = _nvfp4_sm100_router2cta.run_route_encode_2cta_nvfp4_sm100(
        x_nan,
        weights.router3,
        bias,
        weights.experts[-1],
        6,
        1.0,
        counts,
        ranks,
        idx_buf,
        prob_buf,
    )
    assert torch.equal(nan_gain2, torch.ones(2, dtype=torch.float32, device=x.device))

    # Single captured CUDA Graph cross-gain replay (normal -> tiny -> zero -> normal).
    buf = x[:129].clone()
    b_buf = bias.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        multi_head_latent_moe(buf, weights, b_buf, top_k=6, route_scale=4.9)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_out = multi_head_latent_moe(buf, weights, b_buf, top_k=6, route_scale=4.9)
    torch.cuda.current_stream().wait_stream(stream)
    for sample, sample_bias in (
        (x[:129], bias),
        (x[:129] * 2**-16, skew_bias),
        (torch.zeros_like(x[:129]), bias),
        (x[:129] * 0.5, bias),
    ):
        buf.copy_(sample)
        b_buf.copy_(sample_bias)
        graph.replay()
        eager = multi_head_latent_moe(
            sample, weights, sample_bias, top_k=6, route_scale=4.9
        )
        assert torch.equal(g_out, eager)

    # Direct capacity==0 and nvb==0 (idle-cluster exit) checks + read-only weight immutability.
    aq0 = torch.empty((0, 128), dtype=torch.uint8, device=x.device)
    sc0 = torch.empty((0, 16), dtype=torch.float8_e4m3fn, device=x.device)
    g1 = torch.ones((2,), dtype=torch.float32, device=x.device)
    z1 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    s_empty = _nvfp4_sm100_fused.run_experts_fused_nvfp4_sm100(
        aq0,
        sc0,
        g1,
        torch.empty((0,), dtype=torch.int32, device=x.device),
        torch.empty((0,), dtype=torch.int32, device=x.device),
        z1,
        (torch.empty((0,), dtype=torch.int32, device=x.device), z1),
        weights.experts,
        0,
    )
    assert s_empty.shape == (0, 256)
    s_idle = _nvfp4_sm100_fused.run_experts_fused_nvfp4_sm100(
        torch.zeros((16, 128), dtype=torch.uint8, device=x.device),
        torch.ones((16, 16), dtype=torch.float8_e4m3fn, device=x.device),
        g1,
        torch.zeros((256,), dtype=torch.int32, device=x.device),
        torch.zeros((2,), dtype=torch.int32, device=x.device),
        z1,
        (torch.zeros((2,), dtype=torch.int32, device=x.device), z1),
        weights.experts,
        256,
    )
    assert s_idle.shape == (256, 256)
    assert [t.float().sum().item() for t in weights.experts] == weight_sums

    # Generalized inter==1536 (z_smem==1) parity check vs 1-CTA 2-GEMM (verifies z_ready[0] TMEM handoff).
    p1536, _ = _prepared(512, 1536, 256, 2, 129, seed=93)
    x1536, r1536, b1536, g1536, u1536, d1536 = p1536
    w1536 = _nvfp4_sm100.prepare_weights(g1536, u1536, d1536)
    r3_1536 = _route_cute.split_router_weight(r1536)
    o1_1536, i1_1536, p1_1536 = _nvfp4_sm100.run_fused(
        x1536, r3_1536, b1536, w1536, top_k=8, route_scale=5.16, cta_group=1
    )
    o2_1536, i2_1536, p2_1536 = _nvfp4_sm100.run_fused(
        x1536, r3_1536, b1536, w1536, top_k=8, route_scale=5.16, cta_group=2
    )
    assert torch.equal(i1_1536, i2_1536)
    assert torch.equal(p1_1536, p2_1536)
    assert torch.equal(o1_1536, o2_1536)


@pytest.mark.skipif(ARCH != 9, reason="SM90 paired router")
def test_paired_routing():
    problem, reference = _prepared(512, 2048, 256, 2, 129, seed=19)
    x, router, bias, gate, up, down = problem
    weights = prepare_multi_head_latent_moe_weights(gate, up, down, router, paired=True)
    for got, expected in zip(
        _op(x, weights, bias, 8), _op(x, reference, bias, 8), strict=True
    ):
        assert torch.equal(got, expected)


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


def test_trace_skips_localized_only_weights():
    """Trace/Apply must skip localized-only weights instead of synthesizing meta tensors."""
    from flashinfer.fused_moe.multi_head_latent_moe import MultiHeadLatentMoEWeights
    from flashinfer.trace.templates.multi_head_latent_moe import (
        multi_head_latent_moe_trace,
    )

    r3 = torch.empty((3, 2, 16, 512), dtype=torch.bfloat16)
    d0 = (
        torch.empty((16, 512, 512), dtype=torch.bfloat16),
        torch.empty((16, 512, 256), dtype=torch.bfloat16),
    )
    d1 = (
        torch.empty((16, 512, 512), dtype=torch.bfloat16),
        torch.empty((16, 512, 256), dtype=torch.bfloat16),
    )
    w_loc = MultiHeadLatentMoEWeights(
        backend="sm100",
        router3=r3,
        experts=(),
        inter=256,
        localized_experts=(d0, d1),
    )
    assert multi_head_latent_moe_trace(weights=w_loc, return_routing=False) is None
    assert multi_head_latent_moe_trace(weights=w_loc, return_routing=True) is None


@pytest.mark.skipif(ARCH != 10, reason="SM100 locality-domain regression")
def test_sm100_localized_graph_concurrency_and_release():
    """Captured small-batch graph survives larger eager scratch growth and release,
    concurrent replay+eager and dual-stream eager stay isolated, and scratch shrinks/releases."""
    import gc

    from flashinfer.fused_moe.multi_head_latent_moe import _sm100_locality

    dim, inter, experts, heads, top_k = 512, 256, 32, 2, 4
    g = torch.Generator("cuda").manual_seed(31)
    wg = (
        torch.randn(
            (heads * experts, dim, inter),
            dtype=torch.bfloat16,
            device="cuda",
            generator=g,
        )
        * 0.05
    )
    wu = (
        torch.randn(
            (heads * experts, dim, inter),
            dtype=torch.bfloat16,
            device="cuda",
            generator=g,
        )
        * 0.05
    )
    wd = (
        torch.randn(
            (heads * experts, inter, dim),
            dtype=torch.bfloat16,
            device="cuda",
            generator=g,
        )
        * 0.05
    )
    rw = (
        torch.randn(
            (heads, experts, dim), dtype=torch.float32, device="cuda", generator=g
        )
        * 0.1
    )
    bias = (
        torch.randn((heads, experts), dtype=torch.float32, device="cuda", generator=g)
        * 0.05
    )
    w_ref = prepare_multi_head_latent_moe_weights(wg, wu, wd, rw)
    assert w_ref.localized_experts is None

    # Malformed localized_experts shards must raise ValueError (not IndexError)
    # so collective validation paths such as _pipeline.check_pipeline catch them.
    from flashinfer.fused_moe.multi_head_latent_moe.api import (
        MultiHeadLatentMoEWeights,
        _check_weights,
    )

    valid_shard = (
        torch.empty(
            (heads * experts // 2, 2 * inter, dim), dtype=torch.bfloat16, device="cuda"
        ),
        torch.empty(
            (heads * experts // 2, dim, inter), dtype=torch.bfloat16, device="cuda"
        ),
    )
    for bad_shards in (
        ((), ()),
        (
            (torch.tensor(0.0, device="cuda"), torch.tensor(0.0, device="cuda")),
            valid_shard,
        ),
    ):
        bad_w = MultiHeadLatentMoEWeights(
            backend="sm100",
            router3=w_ref.router3,
            experts=(),
            inter=inter,
            localized_experts=bad_shards,  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="localized_experts"):
            _check_weights(bad_w, heads, dim, torch.device("cuda:0"))
    del valid_shard

    try:
        weights = prepare_multi_head_latent_moe_weights(
            wg, wu, wd, rw, localize_experts=True
        )
    except RuntimeError:
        pytest.skip("SM100 locality domains unavailable on this runtime")
    assert weights.localized_experts is not None

    x_small = torch.randn(
        (32, heads, dim), dtype=torch.bfloat16, device="cuda", generator=g
    )
    x_large = torch.randn(
        (2048, heads, dim), dtype=torch.bfloat16, device="cuda", generator=g
    )
    x_other = torch.randn(
        (192, heads, dim), dtype=torch.bfloat16, device="cuda", generator=g
    )

    # 1. Capture small-batch graph on stream A
    s_a = torch.cuda.Stream()
    s_b = torch.cuda.Stream()
    cur = torch.cuda.current_stream()
    s_a.wait_stream(cur)
    s_b.wait_stream(cur)
    with torch.cuda.stream(s_a):
        _ = multi_head_latent_moe(x_small, weights, bias, top_k=top_k)
    s_a.synchronize()
    g_small = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_small, stream=s_a):
        out_small_g = multi_head_latent_moe(x_small, weights, bias, top_k=top_k)
    s_a.synchronize()

    # 2. Grow eager scratch with a much larger batch on default stream
    out_large = multi_head_latent_moe(x_large, weights, bias, top_k=top_k)
    torch.cuda.synchronize()
    ref_large = multi_head_latent_moe(x_large, w_ref, bias, top_k=top_k)
    assert torch.equal(out_large, ref_large)

    # 3. Replay g_small on stream A concurrently with eager call on stream B
    ref_small = multi_head_latent_moe(x_small, w_ref, bias, top_k=top_k)
    ref_other = multi_head_latent_moe(x_other, w_ref, bias, top_k=top_k)
    torch.cuda.synchronize()
    for _ in range(3):
        out_small_g.zero_()
        torch.cuda.synchronize()
        with torch.cuda.stream(s_a):
            g_small.replay()
        with torch.cuda.stream(s_b):
            out_other = multi_head_latent_moe(x_other, weights, bias, top_k=top_k)
        s_a.synchronize()
        s_b.synchronize()
        assert torch.equal(out_small_g, ref_small)
        assert torch.equal(out_other, ref_other)

    # 4. Concurrent 2-stream eager calls + auto-shrink + explicit release + owner GC cleanup
    with torch.cuda.stream(s_a):
        out_ea = multi_head_latent_moe(x_large, weights, bias, top_k=top_k)
    with torch.cuda.stream(s_b):
        out_eb = multi_head_latent_moe(x_other, weights, bias, top_k=top_k)
    s_a.synchronize()
    s_b.synchronize()
    assert torch.equal(out_ea, ref_large)
    assert torch.equal(out_eb, ref_other)

    # Verify shared runtime slot across distinct weight sets (no per-layer scratch
    # multiplication) and auto-shrink when batch shrinks
    rt, _ = _sm100_locality._get_runtime(0)
    assert rt is not None
    slot = rt._slot
    large_h_buf = slot.bufs[(0, "h", torch.bfloat16)]
    large_h_ptr = large_h_buf.data_ptr()
    large_h_numel = large_h_buf.numel()
    weights_b = prepare_multi_head_latent_moe_weights(
        wg, wu, wd, rw, localize_experts=True
    )
    out_b = multi_head_latent_moe(x_large, weights_b, bias, top_k=top_k)
    torch.cuda.synchronize()
    assert torch.equal(out_b, ref_large)
    assert slot.bufs[(0, "h", torch.bfloat16)].data_ptr() == large_h_ptr
    del large_h_buf, weights_b, out_b

    old_floor = _sm100_locality._SCRATCH_SHRINK_FLOOR_BYTES
    try:
        _sm100_locality._SCRATCH_SHRINK_FLOOR_BYTES = 1
        out_shrunk = multi_head_latent_moe(x_small, weights, bias, top_k=top_k)
        torch.cuda.synchronize()
        assert torch.equal(out_shrunk, ref_small)
        assert slot.bufs[(0, "h", torch.bfloat16)].numel() < large_h_numel
    finally:
        _sm100_locality._SCRATCH_SHRINK_FLOOR_BYTES = old_floor

    # Dropping localized weights immediately after async launch (cached-slot and
    # concurrent fallback paths) must keep VMM mappings alive until GPU completion.
    w_tmp_a = prepare_multi_head_latent_moe_weights(
        wg, wu, wd, rw, localize_experts=True
    )
    w_tmp_b = prepare_multi_head_latent_moe_weights(
        wg, wu, wd, rw, localize_experts=True
    )
    cur = torch.cuda.current_stream()
    s_a.wait_stream(cur)
    s_b.wait_stream(cur)
    with torch.cuda.stream(s_a):
        out_tmp_a = multi_head_latent_moe(x_large, w_tmp_a, bias, top_k=top_k)
    with torch.cuda.stream(s_b):
        out_tmp_b = multi_head_latent_moe(x_other, w_tmp_b, bias, top_k=top_k)
    del w_tmp_a, w_tmp_b
    gc.collect()
    s_a.synchronize()
    s_b.synchronize()
    assert torch.equal(out_tmp_a, ref_large)
    assert torch.equal(out_tmp_b, ref_other)

    from flashinfer.fused_moe.multi_head_latent_moe import release_localized_scratch

    assert release_localized_scratch(0) == 1
    assert release_localized_scratch("cuda:0") == 0
    assert len(rt._inflight_weights) == 0
    with pytest.raises(TypeError):
        release_localized_scratch(True)
    with pytest.raises(ValueError):
        release_localized_scratch("cpu")
    # Captured graph must still replay cleanly after eager scratch was explicitly released
    with torch.cuda.stream(s_a):
        out_small_g.zero_()
        g_small.replay()
    s_a.synchronize()
    assert torch.equal(out_small_g, ref_small)
    del (
        g_small,
        out_small_g,
        out_large,
        out_other,
        out_ea,
        out_eb,
        out_shrunk,
        out_tmp_a,
        out_tmp_b,
        slot,
        weights,
    )
    gc.collect()
    torch.cuda.synchronize()
    assert not rt._slot.bufs
