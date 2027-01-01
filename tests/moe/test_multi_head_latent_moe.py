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


@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("heads", [1, 3, 4, 8])
def test_blackwell_quantized_multi_heads(precision, heads):
    """SM100/SM103 fused nvfp4/mxfp8 supports arbitrary H >= 1, T=0 shapes, and cross-gain graph replay."""
    pytest.importorskip("triton")
    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3)):
        pytest.skip("requires Blackwell datacenter GPU (SM100/SM103)")
    from flashinfer.fused_moe.multi_head_latent_moe._layout import quantized_layout
    from flashinfer.trace.templates.multi_head_latent_moe import (
        multi_head_latent_moe_trace,
    )

    for bad_heads in (True, 1.5, 0, -1):
        with pytest.raises(ValueError, match="heads"):
            list(quantized_layout("sm100", precision, heads=bad_heads))

    problem, reference = _prepared(512, 2048, 256, heads, 129, seed=77 + heads)
    x, router, bias, gate, up, down = problem
    weights = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization=precision
    )
    assert multi_head_latent_moe_trace(weights=weights, return_routing=False) is None

    outlier = (x[:17] * 2**-16).clone()
    outlier[-1, heads - 1, -1] = 2.0
    for a in (x, x[:17] * 2**-16, outlier):
        target, ids, probs = _op(a, reference, bias, 8)
        result, indices, scores = _op(a, weights, bias, 8)
        assert torch.isfinite(result).all()
        assert torch.equal(ids, indices)
        assert torch.equal(probs, scores)
        error = (result.float() - target.float()).norm() / target.float().norm()
        assert error < (0.35 if precision == "nvfp4" else 0.12), error

    empty_out, empty_idx, empty_probs = _op(x[:0], weights, bias, 8)
    assert empty_out.shape == (0, heads, 512)
    assert empty_idx.shape == (0, heads, 8) and empty_idx.dtype == torch.int32
    assert empty_probs.shape == (0, heads, 8) and empty_probs.dtype == torch.float32

    # Single captured CUDA Graph replayed across normal -> tiny -> zero -> normal inputs.
    static_x, static_b = x[:33].clone(), bias.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _op(static_x, weights, static_b, 8)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _op(static_x, weights, static_b, 8)
    for step_x in (
        x[:33],
        x[:33] * 2**-16,
        torch.zeros_like(static_x),
        x[:33] * 0.5,
    ):
        static_x.copy_(step_x)
        graph.replay()
        eager = _op(static_x.clone(), weights, static_b.clone(), 8)
        for got, exp in zip(captured, eager, strict=True):
            assert torch.equal(got, exp)


@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
def test_blackwell_quantized_internal_compile_keys(precision):
    """Verify internal _blackwell_fused compile keys (int8_b64 and SM103 emu_tanh)."""
    pytest.importorskip("triton")
    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3)):
        pytest.skip("requires Blackwell datacenter GPU (SM100/SM103)")
    from flashinfer.fused_moe.multi_head_latent_moe import _blackwell_fused

    problem, reference = _prepared(512, 2048, 256, 2, 129, seed=91)
    x, router, bias, gate, up, down = problem
    weights = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization=precision
    )
    target, ref_ids, ref_probs = _op(x, reference, bias, 8)
    backend = (
        _blackwell_fused.nvfp4_backend
        if precision == "nvfp4"
        else _blackwell_fused.mxfp8_backend
    )
    out_i8, idx_i8, probs_i8 = backend.run_full(
        x,
        weights.router3,
        bias,
        weights.experts,
        route_scale=SCALE,
        norm_eps=1e-12,
        fc2_output_format="int8_b64",
        deterministic=True,
    )
    assert torch.isfinite(out_i8).all()
    assert torch.equal(idx_i8.view_as(ref_ids), ref_ids)
    assert torch.equal(probs_i8.view_as(ref_probs), ref_probs)
    err = (out_i8.float() - target.float()).norm() / target.float().norm()
    assert err < (0.35 if precision == "nvfp4" else 0.12), err

    if precision == "nvfp4" and cc == (10, 3):
        out_emu, idx_emu, probs_emu = backend.run_full(
            x,
            weights.router3,
            bias,
            weights.experts,
            route_scale=SCALE,
            norm_eps=1e-12,
            emu_tanh=True,
            fc2_output_format="bf16",
            deterministic=True,
        )
        assert torch.isfinite(out_emu).all()
        assert torch.equal(idx_emu.view_as(ref_ids), ref_ids)
        assert torch.equal(probs_emu.view_as(ref_probs), ref_probs)
        err_emu = (out_emu.float() - target.float()).norm() / target.float().norm()
        assert err_emu < 0.35, err_emu


@pytest.mark.parametrize("heads", [1, 2, 3, 4])
def test_blackwell_nvfp4_gather4_v2_parity_and_guards(heads):
    """Verify SM103 FastQuantizeGather4Nvfp4 v2 bitwise parity across H>=1, gains, and guards."""
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103 GPU (B300/GB300)")
    from flashinfer.fused_moe.multi_head_latent_moe import _plan_cute
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._nvfp4_gather4 import (
        fast_quantize_gather4_nvfp4,
    )

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(1337 + heads)
    tokens = 65
    n_rows = tokens * heads
    groups = heads * 256
    n_slots = n_rows * 8
    capacity = _plan_cute.max_sorted_rows(n_slots, groups, 128)

    flat_x = torch.randn(
        (n_rows, 512), dtype=torch.bfloat16, device=device, generator=rng
    )
    idx = torch.randint(
        0, 256, (n_rows, 8), dtype=torch.int32, device=device, generator=rng
    )
    counts = torch.zeros(groups, dtype=torch.int32, device=device)
    ranks = torch.empty((n_rows, 8), dtype=torch.int32, device=device)
    for r in range(n_rows):
        h = r % heads
        for k in range(8):
            g = h * 256 + int(idx[r, k].item())
            ranks[r, k] = counts[g]
            counts[g] += 1
    padded = ((counts + 127) // 128) * 128
    offs = torch.cumsum(padded, dim=0, dtype=torch.int32) - padded

    for gain_val in (1.0, 8.0, 65536.0):
        gain = torch.tensor(
            [gain_val, 1.0 / gain_val], dtype=torch.float32, device=device
        )
        pos_ref = torch.empty(n_slots, dtype=torch.int32, device=device)
        src_ref = torch.zeros(capacity, dtype=torch.int32, device=device)
        q_ref = torch.empty((n_rows, 256), dtype=torch.uint8, device=device)
        sf_ref = torch.empty((n_rows, 32), dtype=torch.uint8, device=device)
        fast_quantize_gather4_nvfp4(
            flat_x,
            gain,
            idx.view(-1),
            ranks.view(-1),
            offs,
            pos_ref,
            src_ref,
            q_ref,
            sf_ref,
            heads=heads,
            warps=8,
            use_shfl_rcp=False,
            hoist_mx=False,
            x_ef=False,
        )
        for warps, x_ef, rpw in (
            (8, True, 1),
            (8, True, 2),
            (4, True, 2),
            (8, False, 2),
            (8, None, None),
        ):
            pos_c = torch.empty_like(pos_ref)
            src_c = torch.zeros_like(src_ref)
            q_c = torch.empty_like(q_ref)
            sf_c = torch.empty_like(sf_ref)
            fast_quantize_gather4_nvfp4(
                flat_x,
                gain,
                idx.view(-1),
                ranks.view(-1),
                offs,
                pos_c,
                src_c,
                q_c,
                sf_c,
                heads=heads,
                warps=warps,
                use_shfl_rcp=True,
                hoist_mx=True,
                x_ef=x_ef,
                rows_per_warp=rpw,
            )
            assert torch.equal(pos_c, pos_ref)
            assert torch.equal(src_c, src_ref)
            assert torch.equal(q_c, q_ref)
            assert torch.equal(sf_c, sf_ref)

    # Verify adaptive x_ef policy boundaries (rpw=1 caps at 1M rows; rpw=2 always-on on SM103).
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._nvfp4_gather4 import (
        _QG4_X_EF_MAX_ROWS,
        _resolve_nvfp4_qg4_x_ef,
    )

    assert _QG4_X_EF_MAX_ROWS == 1_000_000
    assert _resolve_nvfp4_qg4_x_ef(True, 1_000_000, 1, None) is True
    assert _resolve_nvfp4_qg4_x_ef(True, 1_000_001, 1, None) is False
    assert _resolve_nvfp4_qg4_x_ef(True, 1_000_001, 2, None) is True
    assert _resolve_nvfp4_qg4_x_ef(False, 64, 2, None) is False

    # Verify hardened launch guards (bool heads, short src capacity, x_ef, rows_per_warp).
    gain = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="heads"):
        fast_quantize_gather4_nvfp4(
            flat_x,
            gain,
            idx.view(-1),
            ranks.view(-1),
            offs,
            pos_ref,
            src_ref,
            q_ref,
            sf_ref,
            heads=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="src"):
        fast_quantize_gather4_nvfp4(
            flat_x,
            gain,
            idx.view(-1),
            ranks.view(-1),
            offs,
            pos_ref,
            src_ref[:16],
            q_ref,
            sf_ref,
            heads=heads,
        )
    with pytest.raises(ValueError, match="x_ef"):
        fast_quantize_gather4_nvfp4(
            flat_x,
            gain,
            idx.view(-1),
            ranks.view(-1),
            offs,
            pos_ref,
            src_ref,
            q_ref,
            sf_ref,
            heads=heads,
            wide_ld=False,
            x_ef=True,
        )
    with pytest.raises(ValueError, match="rows_per_warp"):
        fast_quantize_gather4_nvfp4(
            flat_x,
            gain,
            idx.view(-1),
            ranks.view(-1),
            offs,
            pos_ref,
            src_ref,
            q_ref,
            sf_ref,
            heads=heads,
            rows_per_warp=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="rows_per_warp"):
        fast_quantize_gather4_nvfp4(
            flat_x,
            gain,
            idx.view(-1),
            ranks.view(-1),
            offs,
            pos_ref,
            src_ref,
            q_ref,
            sf_ref,
            heads=heads,
            hoist_mx=False,
            rows_per_warp=2,
        )


@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
def test_blackwell_tensormap_inplace_overwrite_visibility(precision):
    """Verify system-scope tensormap acquire visibility across in-place descriptor overwrites."""
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103 GPU (B300/GB300)")
    import struct
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused import (
        _compile_mxfp8_sm103,
        _compile_nvfp4_sm103,
        _compile_write_tma_desc,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._combine import (
        INT8_OUT_ROW_BYTES,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._mxfp8_gather4 import (
        encode_mxfp8_gather4_tma_bytes,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._nvfp4_gather4 import (
        encode_nvfp4_gather4_tma_bytes,
    )

    device = torch.device("cuda")
    arch = (10, 3)
    sms = torch.cuda.get_device_properties(device).multi_processor_count // 2 * 2
    problem, _ = _prepared(512, 2048, 256, 1, 64, seed=2026)
    _, router, _, gate, up, down = problem
    weights = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization=precision
    )
    w_i32 = tuple(
        w.view(torch.uint8).view(torch.int32).view(-1) for w in weights.experts[:4]
    )
    counts = torch.zeros(256, dtype=torch.int32, device=device)
    counts[:32] = 128
    ends = counts.cumsum(0, dtype=torch.int32)
    valid = int(ends[-1].item())
    capacity = valid
    rng = torch.Generator(device=device).manual_seed(404)
    n_src = 256
    src = torch.randint(
        0, n_src, (capacity,), dtype=torch.int32, device=device, generator=rng
    )
    counter = torch.zeros(1, dtype=torch.int32, device=device)
    write_desc = _compile_write_tma_desc(arch)
    x_desc = torch.empty(16, dtype=torch.int64, device=device)
    x_desc_fresh = torch.empty(16, dtype=torch.int64, device=device)

    out_a1 = torch.empty(
        capacity * INT8_OUT_ROW_BYTES, dtype=torch.uint8, device=device
    )
    out_b = torch.empty_like(out_a1)
    out_a2 = torch.empty_like(out_a1)
    out_b_fresh = torch.empty_like(out_a1)

    if precision == "nvfp4":
        q_a = torch.randint(
            0, 256, (n_src, 256), dtype=torch.uint8, device=device, generator=rng
        )
        q_b = torch.randint(
            0, 256, (n_src, 256), dtype=torch.uint8, device=device, generator=rng
        )
        sf_a = torch.full((n_src, 32), 0x38, dtype=torch.uint8, device=device)
        sf_b = torch.full((n_src, 32), 0x40, dtype=torch.uint8, device=device)
        gain = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
        raw_a = encode_nvfp4_gather4_tma_bytes(q_a.data_ptr(), n_src)
        raw_b = encode_nvfp4_gather4_tma_bytes(q_b.data_ptr(), n_src)
        fn = _compile_nvfp4_sm103(arch, "int8_b64", False, True)
        counter.zero_()
        write_desc(x_desc, *struct.unpack("<16q", raw_a))
        fn(
            x_desc,
            src,
            sf_a.view(torch.int32).view(-1),
            gain,
            *w_i32,
            ends,
            counts,
            counter,
            out_a1,
            sms,
        )
        counter.zero_()
        write_desc(x_desc, *struct.unpack("<16q", raw_b))
        fn(
            x_desc,
            src,
            sf_b.view(torch.int32).view(-1),
            gain,
            *w_i32,
            ends,
            counts,
            counter,
            out_b,
            sms,
        )
        counter.zero_()
        write_desc(x_desc, *struct.unpack("<16q", raw_a))
        fn(
            x_desc,
            src,
            sf_a.view(torch.int32).view(-1),
            gain,
            *w_i32,
            ends,
            counts,
            counter,
            out_a2,
            sms,
        )
        counter.zero_()
        write_desc(x_desc_fresh, *struct.unpack("<16q", raw_b))
        fn(
            x_desc_fresh,
            src,
            sf_b.view(torch.int32).view(-1),
            gain,
            *w_i32,
            ends,
            counts,
            counter,
            out_b_fresh,
            sms,
        )
    else:
        q_a = torch.randint(
            0, 120, (n_src, 512), dtype=torch.uint8, device=device, generator=rng
        )
        q_b = torch.randint(
            0, 120, (n_src, 512), dtype=torch.uint8, device=device, generator=rng
        )
        sf_a = torch.full((n_src, 16), 0x7F, dtype=torch.uint8, device=device)
        sf_b = torch.full((n_src, 16), 0x80, dtype=torch.uint8, device=device)
        raw_a = encode_mxfp8_gather4_tma_bytes(q_a.data_ptr(), n_src)
        raw_b = encode_mxfp8_gather4_tma_bytes(q_b.data_ptr(), n_src)
        fn = _compile_mxfp8_sm103(arch, "int8_b64", True)
        counter.zero_()
        write_desc(x_desc, *struct.unpack("<16q", raw_a))
        fn(
            x_desc,
            src,
            sf_a.view(torch.int32).view(-1),
            capacity,
            *w_i32,
            ends,
            counter,
            out_a1,
            sms,
        )
        counter.zero_()
        write_desc(x_desc, *struct.unpack("<16q", raw_b))
        fn(
            x_desc,
            src,
            sf_b.view(torch.int32).view(-1),
            capacity,
            *w_i32,
            ends,
            counter,
            out_b,
            sms,
        )
        counter.zero_()
        write_desc(x_desc, *struct.unpack("<16q", raw_a))
        fn(
            x_desc,
            src,
            sf_a.view(torch.int32).view(-1),
            capacity,
            *w_i32,
            ends,
            counter,
            out_a2,
            sms,
        )
        counter.zero_()
        write_desc(x_desc_fresh, *struct.unpack("<16q", raw_b))
        fn(
            x_desc_fresh,
            src,
            sf_b.view(torch.int32).view(-1),
            capacity,
            *w_i32,
            ends,
            counter,
            out_b_fresh,
            sms,
        )

    torch.cuda.synchronize()
    assert torch.equal(out_a1, out_a2)
    assert torch.equal(out_b, out_b_fresh)
    assert not torch.equal(out_a1, out_b)


def test_blackwell_router_unified_wg_and_dec_popc():
    """Verify unified WG0/WG1 epilogue, _pop_lsb_dec_popc edge masks, <=-87 fallback, and NaN-bias fallback."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 Blackwell GPU")
    import cutlass
    import cutlass.cute as cute
    from flashinfer.fused_moe.multi_head_latent_moe import _route_cute
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._router import (
        _compile_router,
        _pop_lsb_dec_popc,
        fast_route_rank,
    )

    device = torch.device("cuda")
    arch = torch.cuda.get_device_capability(device)

    class _DirectPopLsb:
        @cute.jit
        def __call__(
            self,
            mIn: cute.Tensor,
            mNext: cute.Tensor,
            mIdx: cute.Tensor,
            mHad: cute.Tensor,
            stream,
        ):
            self.kernel(mIn, mNext, mIdx, mHad).launch(
                grid=(1, 1, 1), block=(32, 1, 1), stream=stream
            )

        @cute.kernel
        def kernel(self, mIn, mNext, mIdx, mHad):
            lane = cute.arch.lane_idx()
            nxt, jj, had = _pop_lsb_dec_popc(mIn[lane])
            mNext[lane] = nxt
            mIdx[lane] = jj
            mHad[lane] = had

    edge_masks = [
        0,
        1,
        2,
        4,
        8,
        16,
        1 << 15,
        1 << 30,
        -0x80000000,
        -1,
        0x00000003,
        0x00010002,
        0x55555555,
        -0x55555556,
        0x0F0F0F00,
        -0x00000100,
    ]
    while len(edge_masks) < 32:
        edge_masks.append((len(edge_masks) * 0x9E3779B1) & 0x7FFFFFFF)
    m_in = torch.tensor(edge_masks, device=device, dtype=torch.int32)
    m_nxt = torch.empty_like(m_in)
    m_jj = torch.empty_like(m_in)
    m_had = torch.empty_like(m_in)

    def _fake_vec():
        return cute.runtime.make_fake_tensor(
            cutlass.Int32, (32,), (1,), assumed_align=4
        )

    fn_pop = cute.compile(
        _DirectPopLsb(),
        _fake_vec(),
        _fake_vec(),
        _fake_vec(),
        _fake_vec(),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{arch[0]}{arch[1]}a",
    )
    fn_pop(m_in, m_nxt, m_jj, m_had)
    torch.cuda.synchronize()
    for i, raw in enumerate(edge_masks):
        u = raw & 0xFFFFFFFF
        exp_had = 1 if u != 0 else 0
        exp_jj = ((u & -u).bit_length() - 1) if u != 0 else 0
        exp_nxt = (u & (u - 1)) & 0xFFFFFFFF
        assert int(m_had[i].item()) == exp_had
        assert int(m_jj[i].item()) == exp_jj
        assert (int(m_nxt[i].item()) & 0xFFFFFFFF) == exp_nxt

    torch.manual_seed(321)
    for tokens, heads, mode, force_one_cluster in (
        (1, 1, "normal", True),
        (129, 2, "normal", True),
        (1025, 1, "normal", True),  # 5 units on 1 cluster: WG0=3 tiles, WG1=2 tiles
        (257, 4, "normal", False),
        (260, 2, "subnormal", True),  # deterministic -88.0 logits forced into top-8
        (260, 2, "nan_bias", True),  # NaN bias on head 1 exercises integer-key fallback
    ):
        if mode == "subnormal":
            # Logit -88.0 gives 1/(1+exp(88)) ~ 6.05e-39 (FP32 subnormal): rcp.approx.ftz
            # flushes it to 0.0 whereas exact div.full preserves non-zero probs.
            # Force experts across all three selection regions (s=0 seed [0,1],
            # s=0 filter [16,17], and s>=1 [32..35]) into top-8.
            forced_experts = (0, 1, 16, 17, 32, 33, 34, 35)
            x = torch.ones((tokens, heads, 512), device=device, dtype=torch.bfloat16)
            w_fp32 = torch.zeros((heads, 256, 512), device=device, dtype=torch.float32)
            w_fp32[:, :, 0] = -88.5
            bias = torch.zeros((heads, 256), device=device, dtype=torch.float32)
            for e_idx in forced_experts:
                w_fp32[:, e_idx, 0] = -88.0
                bias[:, e_idx] = 10.0
            router3 = _route_cute.split_router_weight(w_fp32)
        else:
            x = torch.randn(
                (tokens, heads, 512), device=device, dtype=torch.bfloat16
            ).contiguous()
            w_fp32 = torch.randn(
                (heads, 256, 512), device=device, dtype=torch.float32
            ) * (512**-0.5)
            router3 = _route_cute.split_router_weight(w_fp32)
            bias = (
                torch.randn((heads, 256), device=device, dtype=torch.float32) * 0.05
            ).contiguous()
            if mode == "nan_bias":
                bias[1, 17] = float("nan")
        n = tokens * heads * 8
        counts = torch.zeros(heads * 256, dtype=torch.int32, device=device)
        ranks = torch.empty(n, dtype=torch.int32, device=device)
        idx = torch.empty(n, dtype=torch.int32, device=device)
        probs = torch.empty(n, dtype=torch.float32, device=device)
        if force_one_cluster:
            wide_st = (
                idx.data_ptr() % 32 == 0
                and probs.data_ptr() % 32 == 0
                and ranks.data_ptr() % 32 == 0
            )
            _compile_router(arch, 512, 256, 8, wide_st)(
                x.view(tokens * heads, 512),
                router3.view(-1, 512),
                bias.reshape(-1),
                idx.view(-1),
                probs.view(-1),
                counts.view(-1),
                ranks.view(-1),
                tokens,
                heads,
                5.16,
                1e-12,
                1,
            )
        else:
            fast_route_rank(
                x, router3, bias, counts, ranks, idx, probs, route_scale=5.16
            )
        torch.cuda.synchronize()
        ref_idx, ref_probs, _, _, _, _, _ = _route_cute.route_plan(
            x, router3, bias, 8, 5.16, 128
        )
        if mode == "subnormal":
            assert torch.all(ref_probs > 0)
            expected_forced = torch.tensor(
                (0, 1, 16, 17, 32, 33, 34, 35), device=device, dtype=torch.int32
            )
            assert torch.equal(
                torch.sort(ref_idx, dim=-1).values,
                expected_forced.expand_as(ref_idx),
            )
        assert torch.equal(idx.view(-1, 8), ref_idx)
        assert torch.equal(
            probs.view(-1, 8).view(torch.int32), ref_probs.view(torch.int32)
        )
        # Verify counts and ranks form a per-(head, expert) bijection onto [0, count).
        idx_h = idx.view(tokens, heads, 8).cpu()
        rk_h = ranks.view(tokens, heads, 8).cpu()
        cnt_h = counts.view(heads, 256).cpu()
        for h_i in range(heads):
            e_flat = idx_h[:, h_i, :].reshape(-1)
            r_flat = rk_h[:, h_i, :].reshape(-1)
            expected_cnt = torch.bincount(e_flat, minlength=256)
            assert torch.equal(cnt_h[h_i], expected_cnt)
            for e_i in torch.unique(e_flat).tolist():
                seen = torch.sort(r_flat[e_flat == e_i]).values
                assert torch.equal(
                    seen, torch.arange(int(expected_cnt[e_i]), dtype=torch.int32)
                )


def test_blackwell_norm_split_pack_two_stage_peel_parity():
    """Verify 2-stage B[0..1] peel (stages=2,3,7) and 1-stage fallback (stages=1) with state self-reset."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 Blackwell GPU")
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._fused_outer import (
        fused_split_pack,
        make_counter,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._norm_split_pack import (
        fused_norm_split_pack,
        make_norm_split_state,
    )

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(404)
    norm_w = (
        torch.randn((3, 6144), device=device, dtype=torch.float32, generator=g)
        .mul_(0.1)
        .add_(1.0)
    )
    split_w = torch.randn(
        (8192, 6144), device=device, dtype=torch.bfloat16, generator=g
    ).mul_(6144**-0.5)
    cnt = make_counter(device)
    for rows, peers in ((58, 4), (3162, 8), (6324, 4)):
        x = torch.randn((rows, 6144), device=device, dtype=torch.bfloat16, generator=g)
        ids = torch.randint(
            0, 3, (rows,), device=device, dtype=torch.int64, generator=g
        )
        st = make_norm_split_state(rows, device)
        ref_n, ref_s = fused_norm_split_pack(
            x, ids, norm_w, split_w, peers, state=st, stages=7
        )
        ref_sp = fused_split_pack(ref_n, split_w, peers, counter=cnt)
        torch.cuda.synchronize()
        assert torch.equal(ref_s.view(torch.int16), ref_sp.view(torch.int16))
        assert torch.equal(st, torch.zeros_like(st))
        assert torch.equal(cnt, torch.zeros_like(cnt))
        for stages in (1, 2, 3):
            out_n, out_s = fused_norm_split_pack(
                x, ids, norm_w, split_w, peers, state=st, stages=stages
            )
            torch.cuda.synchronize()
            assert torch.equal(out_n.view(torch.int16), ref_n.view(torch.int16))
            assert torch.equal(out_s.view(torch.int16), ref_s.view(torch.int16))
            assert torch.equal(st, torch.zeros_like(st))


def test_blackwell_router_s567_early_release_shfl_bias_and_mutated_graph():
    """Verify SM103 s=5,6,7 early TMEM release, shuffle_sync bias drain, AS3 LDS.128, and mutated CUDA Graph."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 Blackwell GPU")
    from flashinfer.fused_moe.multi_head_latent_moe import _route_cute
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._router import (
        _compile_router,
    )

    device = torch.device("cuda")
    arch = torch.cuda.get_device_capability(device)
    g = torch.Generator(device=device).manual_seed(20261231)

    for tokens, heads in ((513, 1), (513, 3), (513, 4), (769, 2)):
        x = (
            torch.randn(
                (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
            )
            * 0.5
        ).contiguous()
        w_fp32 = torch.randn(
            (heads, 256, 512), dtype=torch.float32, device=device, generator=g
        ) * (512**-0.5)
        # Force strongly negative logits (<= -90) inside s=0 and s=5,6,7 subtiles.
        w_fp32[:, 17, :] = -1.5
        w_fp32[:, 165, :] = -1.5
        w_fp32[:, 200, :] = -1.5
        w_fp32[:, 250, :] = -1.5
        x[0, :, :] = 1.0
        router3 = _route_cute.split_router_weight(w_fp32)
        bias = (
            torch.randn((heads, 256), dtype=torch.float32, device=device, generator=g)
            * 0.2
            + torch.arange(heads, device=device, dtype=torch.float32).view(heads, 1)
            * 0.35
        ).contiguous()

        ref_idx, ref_probs, _, _, _, _, _ = _route_cute.route_plan(
            x, router3, bias, 8, 5.16, 128
        )
        n = tokens * heads * 8
        idx = torch.empty(n, dtype=torch.int32, device=device)
        probs = torch.empty(n, dtype=torch.float32, device=device)
        counts = torch.zeros(heads * 256, dtype=torch.int32, device=device)
        ranks = torch.empty(n, dtype=torch.int32, device=device)
        wide_st = (
            idx.data_ptr() % 32 == 0
            and probs.data_ptr() % 32 == 0
            and ranks.data_ptr() % 32 == 0
        )
        fn = _compile_router(arch, 512, 256, 8, wide_st)
        fn(
            x.view(tokens * heads, 512),
            router3.view(-1, 512),
            bias.reshape(-1),
            idx,
            probs,
            counts,
            ranks,
            tokens,
            heads,
            5.16,
            1e-12,
            1,
        )
        torch.cuda.synchronize()
        assert torch.equal(idx.view(-1, 8), ref_idx)
        assert torch.equal(
            probs.view(-1, 8).view(torch.int32), ref_probs.view(torch.int32)
        )

        if heads == 4:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                counts.zero_()
                fn(
                    x.view(tokens * heads, 512),
                    router3.view(-1, 512),
                    bias.reshape(-1),
                    idx,
                    probs,
                    counts,
                    ranks,
                    tokens,
                    heads,
                    5.16,
                    1e-12,
                    1,
                )
            x.copy_(
                torch.randn(x.shape, dtype=x.dtype, device=device, generator=g) * 0.5
            )
            bias.add_(
                torch.randn(bias.shape, dtype=bias.dtype, device=device, generator=g)
                * 0.5
            )
            ref_idx2, ref_probs2, _, _, _, _, _ = _route_cute.route_plan(
                x, router3, bias, 8, 5.16, 128
            )
            assert not torch.equal(ref_idx, ref_idx2)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.equal(idx.view(-1, 8), ref_idx2)
            assert torch.equal(
                probs.view(-1, 8).view(torch.int32), ref_probs2.view(torch.int32)
            )


def test_blackwell_fast_scan_and_gain_1wave_parity_and_mutated_graph():
    """Verify single-kernel 1-wave scan+gain parity, self-resetting peak_done, mutated graph, and guards."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 Blackwell GPU")
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._dispatch import (
        fast_scan_and_gain,
        fast_scan_and_gain_1wave,
    )

    device = torch.device("cuda")
    torch.manual_seed(42)
    bound = torch.tensor([1.0], device=device, dtype=torch.float32)
    counts = torch.randint(0, 900, (1024,), device=device, dtype=torch.int32)
    pd = torch.zeros(2, device=device, dtype=torch.int32)

    late_peak = torch.zeros((4096, 512), device=device, dtype=torch.bfloat16)
    late_peak[-1, -1] = 1e-2
    cases: list[tuple[str, torch.Tensor]] = [
        ("unit", torch.randn((4096, 512), device=device, dtype=torch.bfloat16)),
        (
            "tiny_1e-4",
            torch.randn((4096, 512), device=device, dtype=torch.bfloat16) * 1e-4,
        ),
        ("all_zero", torch.zeros((4096, 512), device=device, dtype=torch.bfloat16)),
        ("late_peak", late_peak),
        (
            "thresh_below",
            torch.full((64, 512), 0.25, device=device, dtype=torch.bfloat16),
        ),
        (
            "thresh_above",
            torch.full((64, 512), 0.252, device=device, dtype=torch.bfloat16),
        ),
        (
            "has_nan",
            torch.cat(
                [
                    torch.zeros((1024, 512), device=device, dtype=torch.bfloat16),
                    torch.full(
                        (1, 512), float("nan"), device=device, dtype=torch.bfloat16
                    ),
                ]
            ),
        ),
        (
            "has_inf",
            torch.cat(
                [
                    torch.zeros((1024, 512), device=device, dtype=torch.bfloat16),
                    torch.full(
                        (1, 512), float("inf"), device=device, dtype=torch.bfloat16
                    ),
                ]
            ),
        ),
        (
            "short_lt256w",
            torch.randn((1, 128), device=device, dtype=torch.bfloat16) * 1e-3,
        ),
        ("empty", torch.empty((0, 512), device=device, dtype=torch.bfloat16)),
    ]
    for rem_w in (1, 2, 3):
        t_rem = torch.zeros((1, 512 + rem_w * 2), device=device, dtype=torch.bfloat16)
        t_rem[0, -1] = 1e-2
        cases.append((f"rem_tail_{rem_w}", t_rem))

    for groups in (256, 512, 1024, 1536):
        cnt_g = torch.randint(0, 900, (groups,), device=device, dtype=torch.int32)
        o0, e0, g0 = (
            torch.empty_like(cnt_g),
            torch.empty_like(cnt_g),
            torch.empty(2, device=device),
        )
        o1, e1, g1 = (
            torch.empty_like(cnt_g),
            torch.empty_like(cnt_g),
            torch.empty(2, device=device),
        )
        pk = torch.empty(2, device=device, dtype=torch.int32)
        dn = torch.empty(1, device=device, dtype=torch.int32)
        x_g = torch.randn((64, 512), device=device, dtype=torch.bfloat16) * 1e-4
        fast_scan_and_gain(cnt_g, o0, e0, x_g, bound, g0, pk, dn)
        fast_scan_and_gain_1wave(cnt_g, o1, e1, x_g, bound, g1, pd)
        torch.cuda.synchronize()
        assert torch.equal(o0, o1)
        assert torch.equal(e0, e1)
        assert torch.equal(g0.view(torch.int32), g1.view(torch.int32))
        assert pd.cpu().tolist() == [0, 0]

    # Certified unit-gain path must leave nonzero sentinel scratch untouched.
    pd_sentinel = torch.tensor([123, 456], device=device, dtype=torch.int32)
    x_u = torch.randn((64, 512), device=device, dtype=torch.bfloat16)
    o_u, e_u, g_u = (
        torch.empty_like(counts),
        torch.empty_like(counts),
        torch.empty(2, device=device),
    )
    fast_scan_and_gain_1wave(counts, o_u, e_u, x_u, bound, g_u, pd_sentinel)
    torch.cuda.synchronize()
    assert pd_sentinel.cpu().tolist() == [123, 456]

    for _name, flat in cases:
        o0, e0, g0 = (
            torch.empty_like(counts),
            torch.empty_like(counts),
            torch.empty(2, device=device),
        )
        o1, e1, g1 = (
            torch.empty_like(counts),
            torch.empty_like(counts),
            torch.empty(2, device=device),
        )
        pk = torch.empty(2, device=device, dtype=torch.int32)
        dn = torch.empty(1, device=device, dtype=torch.int32)
        fast_scan_and_gain(counts, o0, e0, flat, bound, g0, pk, dn)
        fast_scan_and_gain_1wave(counts, o1, e1, flat, bound, g1, pd)
        torch.cuda.synchronize()
        assert torch.equal(o0, o1)
        assert torch.equal(e0, e1)
        assert torch.equal(g0.view(torch.int32), g1.view(torch.int32))
        assert pd.cpu().tolist() == [0, 0]

    # Mutated CUDA Graph replay alternating unit-gain and non-unit fallback inputs.
    x_mut = torch.randn((4096, 512), device=device, dtype=torch.bfloat16)
    o1, e1, g1 = (
        torch.empty_like(counts),
        torch.empty_like(counts),
        torch.empty(2, device=device),
    )
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fast_scan_and_gain_1wave(counts, o1, e1, x_mut, bound, g1, pd)
    st.synchronize()
    g_mut = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mut, stream=st):
        fast_scan_and_gain_1wave(counts, o1, e1, x_mut, bound, g1, pd)
    for rep_x in (
        torch.randn((4096, 512), device=device, dtype=torch.bfloat16),
        torch.randn((4096, 512), device=device, dtype=torch.bfloat16) * 1e-4,
        torch.randn((4096, 512), device=device, dtype=torch.bfloat16),
        torch.zeros((4096, 512), device=device, dtype=torch.bfloat16),
        late_peak,
        torch.randn((4096, 512), device=device, dtype=torch.bfloat16),
    ):
        x_mut.copy_(rep_x)
        o0, e0, g0 = (
            torch.empty_like(counts),
            torch.empty_like(counts),
            torch.empty(2, device=device),
        )
        pk = torch.empty(2, device=device, dtype=torch.int32)
        dn = torch.empty(1, device=device, dtype=torch.int32)
        fast_scan_and_gain(counts, o0, e0, x_mut, bound, g0, pk, dn)
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            g_mut.replay()
        st.synchronize()
        assert torch.equal(o0, o1)
        assert torch.equal(e0, e1)
        assert torch.equal(g0.view(torch.int32), g1.view(torch.int32))
        assert pd.cpu().tolist() == [0, 0]

    with pytest.raises(ValueError):
        fast_scan_and_gain_1wave(
            counts,
            o1,
            e1,
            x_mut,
            bound,
            g1,
            torch.zeros(1, device=device, dtype=torch.int32),
        )
    with pytest.raises(ValueError):
        fast_scan_and_gain_1wave(
            counts,
            o1,
            e1,
            x_mut,
            bound,
            g1,
            torch.zeros(2, device=device, dtype=torch.float32),
        )
    with pytest.raises(ValueError):
        fast_scan_and_gain_1wave(
            counts,
            o1,
            e1,
            x_mut,
            bound,
            g1,
            torch.zeros(3, device=device, dtype=torch.int32)[1:],
        )
    # Odd last dim with even total elements must succeed via flat view, while oversized bound/gain or aliasing peak_done fail.
    odd_last = torch.randn((2, 3), device=device, dtype=torch.bfloat16) * 1e-3
    fast_scan_and_gain_1wave(counts, o1, e1, odd_last, bound, g1, pd)
    torch.cuda.synchronize()
    assert pd.cpu().tolist() == [0, 0]
    with pytest.raises(ValueError):
        fast_scan_and_gain_1wave(
            counts, o1, e1, x_mut, torch.ones(2, device=device), g1, pd
        )
    with pytest.raises(ValueError):
        fast_scan_and_gain_1wave(
            counts, o1, e1, x_mut, bound, torch.ones(3, device=device), pd
        )
    with pytest.raises(ValueError, match="alias"):
        fast_scan_and_gain_1wave(counts, o1, e1, x_mut, bound, g1, counts[:2])
    with pytest.raises(ValueError, match="alias"):
        fast_scan_and_gain_1wave(
            counts, o1, e1, x_mut, bound, g1, x_mut.view(-1).view(torch.int32)[:2]
        )


def test_blackwell_nvfp4_bf16_w228_plan_policy_and_guards():
    """Verify SM103 228-warp BF16 combine-overlap head/token planning and constructor guards."""
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._nvfp4_gather4 import (
        ComplementCombineBf16,
        GroupedNvfp4K96TanhPipeGather4W228,
        resolve_bf16_combine_overlap_plan,
    )

    assert resolve_bf16_combine_overlap_plan(0, 4) is None
    assert resolve_bf16_combine_overlap_plan(25296, 4) is None
    assert resolve_bf16_combine_overlap_plan(678120, 1) is None
    assert resolve_bf16_combine_overlap_plan(46968, 4) == (2, int(46968 * 0.90))
    assert resolve_bf16_combine_overlap_plan(46968, 2) == (2, int(46968 * 0.90))
    assert resolve_bf16_combine_overlap_plan(93800, 4) == (4, int(93800 * 0.90))
    assert resolve_bf16_combine_overlap_plan(678120, 4) == (4, int(678120 * 0.90))
    assert resolve_bf16_combine_overlap_plan(678120, 2) == (2, int(678120 * 0.90))
    assert resolve_bf16_combine_overlap_plan(678120, 3) == (2, int(678120 * 0.90))
    assert resolve_bf16_combine_overlap_plan(678120, 8) == (4, int(678120 * 0.90))
    for bad_t, bad_h in ((-1, 4), (True, 4), (46968, 0), (46968, False)):
        with pytest.raises(ValueError):
            resolve_bf16_combine_overlap_plan(bad_t, bad_h)
    with pytest.raises(ValueError, match="BF16"):
        GroupedNvfp4K96TanhPipeGather4W228(512, 2048, out_int8=True)
    with pytest.raises(ValueError, match="emu_tanh"):
        GroupedNvfp4K96TanhPipeGather4W228(512, 2048, emu_tanh=True)
    with pytest.raises(ValueError, match="comb_prefetch"):
        GroupedNvfp4K96TanhPipeGather4W228(512, 2048, comb_prefetch=5)
    with pytest.raises(ValueError, match="comb_prefetch"):
        GroupedNvfp4K96TanhPipeGather4W228(512, 2048, comb_prefetch=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ld_hint"):
        ComplementCombineBf16(ld_hint="bad")
    with pytest.raises(ValueError, match="st_ef"):
        ComplementCombineBf16(st_ef=1)  # type: ignore[arg-type]


def test_blackwell_nvfp4_bf16_w228_combine_overlap_parity_and_mutated_graph(
    monkeypatch,
):
    """Verify SM103 228-warp BF16 combine overlap 0-bit parity, guards, mutated graph, and backend wiring."""
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103 GPU (B300/GB300)")

    from flashinfer.fused_moe.multi_head_latent_moe import _blackwell_fused as bf
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused import (
        _compile_nvfp4_sm103,
        _write_tma_desc_graph_safe,
        nvfp4_backend,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._combine import (
        fast_combine,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._dispatch import (
        fast_scan_and_gain_1wave,
    )
    from flashinfer.fused_moe.multi_head_latent_moe._blackwell_fused._nvfp4_gather4 import (
        encode_nvfp4_gather4_tma_bytes,
        fast_quantize_gather4_nvfp4,
        run_nvfp4_gather4_bf16_combine_overlap,
    )

    device = torch.device("cuda")
    arch = (10, 3)
    sms = torch.cuda.get_device_properties(device).multi_processor_count // 2 * 2
    fn_ref = _compile_nvfp4_sm103(arch, "bf16", False, True)

    def build_routing(
        tokens: int, heads: int, seed: int, *, empty_h0: bool = False
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        groups = heads * 256
        n_rows = tokens * heads
        gen = torch.Generator(device=device).manual_seed(seed)
        idx_2d = torch.empty((n_rows, 8), device=device, dtype=torch.int32)
        cnt = torch.zeros((groups,), device=device, dtype=torch.int32)
        rank_2d = torch.empty((n_rows, 8), device=device, dtype=torch.int32)
        offsets = torch.randint(
            0, 256, (n_rows,), device=device, dtype=torch.int32, generator=gen
        ).tolist()
        for r in range(n_rows):
            h = r % heads
            base_e = offsets[r]
            for k in range(8):
                e = k if (empty_h0 and h == 0) else ((base_e + k * 7) & 255)
                idx_2d[r, k] = e
                g = h * 256 + e
                rank_2d[r, k] = int(cnt[g].item())
                cnt[g] += 1
        offs_list: list[int] = []
        ends_list: list[int] = []
        cur = 0
        for c_val in cnt.tolist():
            offs_list.append(cur)
            cur += ((c_val + 127) // 128) * 128
            ends_list.append(cur)
        offs = torch.tensor(offs_list, dtype=torch.int32, device=device)
        ends = torch.tensor(ends_list, dtype=torch.int32, device=device)
        n_slots = n_rows * 8
        max_pad = ((n_slots + min(n_slots, groups) * 127) // 128) * 128
        cap = max(cur, max_pad, 128)
        pos = torch.empty((n_rows, 8), device=device, dtype=torch.int32)
        src = torch.full((cap,), -999999, device=device, dtype=torch.int32)
        for r in range(n_rows):
            h = r % heads
            for k in range(8):
                e = int(idx_2d[r, k].item())
                rk = int(rank_2d[r, k].item())
                slot = offs_list[h * 256 + e] + rk
                pos[r, k] = slot
                src[slot] = r
        return idx_2d.view(-1), rank_2d.view(-1), cnt, offs, ends, pos, src, cap

    for ci, (tokens, heads, stages, gain_val, force_empty_h0) in enumerate(
        (
            (1, 2, 2, 1.0, False),
            (3, 4, 4, 8.0, True),
            (129, 4, 4, 32768.0, True),
            (129, 3, 2, 1.0, False),
            (512, 4, 2, 1.0, False),
            (512, 4, 4, 1.0, False),
            (512, 2, 2, 8.0, False),
            (64, 8, 4, 1.0, False),
        )
    ):
        groups = heads * 256
        n_rows = tokens * heads
        gen = torch.Generator(device=device).manual_seed(4100 + ci)
        x = torch.randn(
            (n_rows, 512), device=device, dtype=torch.bfloat16, generator=gen
        )
        probs = (
            torch.rand((n_rows, 8), device=device, dtype=torch.float32, generator=gen)
            * 0.65
        )
        gain = torch.tensor(
            [gain_val, 1.0 / gain_val], device=device, dtype=torch.float32
        )

        idx, rank, cnt, offs, ends, pos, src, cap = build_routing(
            tokens, heads, 4200 + ci, empty_h0=force_empty_h0
        )
        q_src = torch.zeros((n_rows, 256), device=device, dtype=torch.uint8)
        q_sf = torch.zeros((n_rows, 32), device=device, dtype=torch.uint8)
        fast_quantize_gather4_nvfp4(
            x, gain, idx, rank, offs, pos, src, q_src, q_sf, heads=heads, warps=8
        )
        raw = encode_nvfp4_gather4_tma_bytes(q_src.data_ptr(), n_rows)
        desc = _write_tma_desc_graph_safe(raw, device, arch)

        b1 = torch.randint(
            0,
            256,
            (groups * 4096 * 256,),
            device=device,
            dtype=torch.uint8,
            generator=gen,
        )
        s1 = torch.randint(
            0x30,
            0x48,
            (groups * 4096 * 32,),
            device=device,
            dtype=torch.uint8,
            generator=gen,
        ).view(torch.float8_e4m3fn)
        b2 = torch.randint(
            0,
            256,
            (groups * 512 * 1024,),
            device=device,
            dtype=torch.uint8,
            generator=gen,
        )
        s2 = torch.randint(
            0x30,
            0x48,
            (groups * 512 * 128,),
            device=device,
            dtype=torch.uint8,
            generator=gen,
        ).view(torch.float8_e4m3fn)
        weights = (b1, s1, b2, s2)
        w_i32 = tuple(w.view(torch.uint8).view(torch.int32).view(-1) for w in weights)

        y_ref = torch.full(
            (cap, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        out_ref = torch.full(
            (n_rows, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        ctr_ref = torch.zeros((1,), device=device, dtype=torch.int32)
        fn_ref(
            desc,
            src,
            q_sf.view(torch.int32).view(-1),
            gain,
            *w_i32,
            ends,
            cnt,
            ctr_ref,
            y_ref.view(-1),
            sms,
        )
        fast_combine(y_ref, pos.view(-1), probs, out_ref)

        y_ovl = torch.full(
            (cap, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        out_ovl = torch.full(
            (n_rows, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        ctr_ovl = torch.zeros((4,), device=device, dtype=torch.int32)
        comb_tokens = max(0, int(tokens * 0.90))
        run_nvfp4_gather4_bf16_combine_overlap(
            desc,
            src,
            q_sf,
            gain,
            weights,
            ends,
            cnt,
            ctr_ovl,
            y_ovl,
            pos,
            probs,
            out_ovl,
            tokens=tokens,
            heads=heads,
            sms=sms,
            stages=stages,
            comb_tokens=comb_tokens,
            q_src=q_src,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_ovl).all()
        assert torch.equal(out_ovl.view(torch.int16), out_ref.view(torch.int16))

        if ci == 4:
            # Verify boundary comb_tokens=0 and comb_tokens=tokens plus prezeroed=True and validation guards.
            for ct_bound in (0, tokens):
                out_ovl.fill_(float("nan"))
                ctr_ovl.zero_()
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=ct_bound,
                    prezeroed=True,
                    q_src=q_src,
                )
                torch.cuda.synchronize()
                assert torch.equal(out_ovl.view(torch.int16), out_ref.view(torch.int16))

            # Validation & zero-mutation aliasing guards.
            with pytest.raises(ValueError, match="q_src"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                )
            with pytest.raises(ValueError, match="q_src"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf[:0],
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos[:0],
                    probs[:0],
                    out_ovl[:0],
                    tokens=0,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=0,
                )
            with pytest.raises(ValueError, match="y_buf"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl[:1],
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            with pytest.raises(ValueError, match="counters"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl.view(2, 2),
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            ends_before = ends.clone()
            with pytest.raises(ValueError, match="alias|overlap"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ends[:4],
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            assert torch.equal(ends, ends_before)
            with pytest.raises(ValueError, match="alias|overlap"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs,
                    y_ovl[:n_rows],
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            big_out = torch.empty(
                (n_rows * 512 + 8,), device=device, dtype=torch.bfloat16
            )
            mis_out = big_out[8:].view(n_rows, 512)
            assert mis_out.data_ptr() % 32 != 0
            with pytest.raises(ValueError, match="out_rows"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs,
                    mis_out,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            with pytest.raises(ValueError, match="probs"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs.view(8, n_rows),
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            with pytest.raises(ValueError, match="weights"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    (b1[: b1.numel() // 2], s1, b2, s2),
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            q_src_before = q_src.clone()
            with pytest.raises(ValueError, match="alias|overlap"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    q_src.view(torch.int32).view(-1)[:4],
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            assert torch.equal(q_src, q_src_before)
            # Scalar validation guards (float dim/hidden, out-of-range int32 sms).
            with pytest.raises(ValueError, match="dim"):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    dim=512.0,  # type: ignore[arg-type]
                    stages=stages,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            for bad_sms in (2**32, sms + 2):
                with pytest.raises(ValueError, match="SM count"):
                    run_nvfp4_gather4_bf16_combine_overlap(
                        desc,
                        src,
                        q_sf,
                        gain,
                        weights,
                        ends,
                        cnt,
                        ctr_ovl,
                        y_ovl,
                        pos,
                        probs,
                        out_ovl,
                        tokens=tokens,
                        heads=heads,
                        sms=bad_sms,
                        stages=stages,
                        comb_tokens=comb_tokens,
                        q_src=q_src,
                    )

        if ci == 6:
            # True 0-tile empty-stage (seq == 0) checks for BOTH Stage-0 Range and Stage-1 W228.
            for empty_stage in (0, 1):
                cnt_e = cnt.clone()
                if empty_stage == 0:
                    cnt_e[:256].zero_()
                else:
                    cnt_e[256:].zero_()
                ends_e_list: list[int] = []
                cur_e = 0
                for cv in cnt_e.tolist():
                    cur_e += ((cv + 127) // 128) * 128
                    ends_e_list.append(cur_e)
                ends_e = torch.tensor(ends_e_list, dtype=torch.int32, device=device)
                # Point every row's pos slots into populated slots of the non-empty stage.
                non_empty_slots = [
                    s
                    for g in range(groups)
                    if int(cnt_e[g].item()) > 0
                    for s in range(
                        (ends_e_list[g - 1] if g > 0 else 0),
                        (ends_e_list[g - 1] if g > 0 else 0) + int(cnt_e[g].item()),
                    )
                ]
                assert len(non_empty_slots) >= 8
                src_e = torch.full((cap,), -999999, device=device, dtype=torch.int32)
                for si, slot_v in enumerate(non_empty_slots):
                    src_e[slot_v] = si % n_rows
                pos_e = torch.tensor(
                    [
                        [
                            non_empty_slots[(r * 8 + k) % len(non_empty_slots)]
                            for k in range(8)
                        ]
                        for r in range(n_rows)
                    ],
                    dtype=torch.int32,
                    device=device,
                )
                y_ref_e = torch.full(
                    (cap, 512), float("nan"), device=device, dtype=torch.bfloat16
                )
                out_ref_e = torch.full(
                    (n_rows, 512), float("nan"), device=device, dtype=torch.bfloat16
                )
                ctr_ref.zero_()
                fn_ref(
                    desc,
                    src_e,
                    q_sf.view(torch.int32).view(-1),
                    gain,
                    *w_i32,
                    ends_e,
                    cnt_e,
                    ctr_ref,
                    y_ref_e.view(-1),
                    sms,
                )
                fast_combine(y_ref_e, pos_e.view(-1), probs, out_ref_e)

                y_ovl_e = torch.full(
                    (cap, 512), float("nan"), device=device, dtype=torch.bfloat16
                )
                out_ovl_e = torch.full(
                    (n_rows, 512), float("nan"), device=device, dtype=torch.bfloat16
                )
                ctr_ovl.zero_()
                # When stage 0 is empty, head-0 outputs are not yet produced before stage 1, so comb_tokens=0;
                # when stage 1 is empty, stage 0 populated all slots so stage 1 runs 0 expert tiles + full 228-warp combine!
                ct_e = 0 if empty_stage == 0 else tokens
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src_e,
                    q_sf,
                    gain,
                    weights,
                    ends_e,
                    cnt_e,
                    ctr_ovl,
                    y_ovl_e,
                    pos_e,
                    probs,
                    out_ovl_e,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=2,
                    comb_tokens=ct_e,
                    q_src=q_src,
                )
                torch.cuda.synchronize()
                assert torch.isfinite(out_ovl_e).all()
                assert torch.equal(
                    out_ovl_e.view(torch.int16), out_ref_e.view(torch.int16)
                )

        if ci == 5:
            # Mutated CUDA-Graph A -> B -> A replay changing inputs, gain, and routing.
            x_b = -x.clone()
            idx_b, rank_b, cnt_b, offs_b, ends_b, pos_b, src_b, _ = build_routing(
                tokens, heads, 9999
            )
            gain_b = torch.tensor([8.0, 0.125], device=device, dtype=torch.float32)
            bound = torch.tensor([1.0], device=device, dtype=torch.float32)
            peak_b = torch.zeros(2, device=device, dtype=torch.int32)
            fast_scan_and_gain_1wave(cnt_b, offs_b, ends_b, x_b, bound, gain_b, peak_b)
            gain_b[0], gain_b[1] = 8.0, 0.125
            q_src_b = torch.zeros_like(q_src)
            q_sf_b = torch.zeros_like(q_sf)
            fast_quantize_gather4_nvfp4(
                x_b,
                gain_b,
                idx_b,
                rank_b,
                offs_b,
                pos_b,
                src_b,
                q_src_b,
                q_sf_b,
                heads=heads,
                warps=8,
            )
            saved_a = (
                q_src.clone(),
                q_sf.clone(),
                gain.clone(),
                ends.clone(),
                cnt.clone(),
                pos.clone(),
                src.clone(),
            )
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(st), torch.cuda.graph(g, stream=st):
                run_nvfp4_gather4_bf16_combine_overlap(
                    desc,
                    src,
                    q_sf,
                    gain,
                    weights,
                    ends,
                    cnt,
                    ctr_ovl,
                    y_ovl,
                    pos,
                    probs,
                    out_ovl,
                    tokens=tokens,
                    heads=heads,
                    sms=sms,
                    stages=4,
                    comb_tokens=comb_tokens,
                    q_src=q_src,
                )
            out_ovl.fill_(float("nan"))
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                g.replay()
            st.synchronize()
            assert torch.equal(out_ovl.view(torch.int16), out_ref.view(torch.int16))

            q_src.copy_(q_src_b)
            q_sf.copy_(q_sf_b)
            gain.copy_(gain_b)
            ends.copy_(ends_b)
            cnt.copy_(cnt_b)
            pos.copy_(pos_b)
            src.copy_(src_b)
            ctr_ref.zero_()
            fn_ref(
                desc,
                src,
                q_sf.view(torch.int32).view(-1),
                gain,
                *w_i32,
                ends,
                cnt,
                ctr_ref,
                y_ref.view(-1),
                sms,
            )
            out_ref_b = torch.empty_like(out_ref)
            fast_combine(y_ref, pos.view(-1), probs, out_ref_b)
            assert not torch.equal(
                out_ref_b.view(torch.int16), out_ref.view(torch.int16)
            )
            out_ovl.fill_(float("nan"))
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                g.replay()
            st.synchronize()
            assert torch.equal(out_ovl.view(torch.int16), out_ref_b.view(torch.int16))

            for dst_t, src_t in zip(
                (q_src, q_sf, gain, ends, cnt, pos, src), saved_a, strict=True
            ):
                dst_t.copy_(src_t)
            out_ovl.fill_(float("nan"))
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                g.replay()
            st.synchronize()
            assert torch.equal(out_ovl.view(torch.int16), out_ref.view(torch.int16))

    # Verify live _Nvfp4Backend.run_full end-to-end wiring at threshold T=46,968, H=2
    # for BOTH default scratch (prezeroed=False, counter=None) and caller-owned prezeroed scratch,
    # plus zero-mutation readonly_inputs alias rejection before any scratch zeroing.
    problem, _ = _prepared(512, 2048, 256, 2, 64, seed=4242)
    _, router, bias, gate, up, down = problem
    w_prep = prepare_multi_head_latent_moe_weights(
        gate, up, down, router, quantization="nvfp4"
    )
    gen_be = torch.Generator(device=device).manual_seed(4243)
    x_be = torch.randn(
        (46968, 2, 512), device=device, dtype=torch.bfloat16, generator=gen_be
    )
    # Alias checks must fail BEFORE zeroing caller weights/inputs.
    b1_head_before = w_prep.experts[0].view(-1)[:2048].clone()
    with pytest.raises(ValueError, match="must not alias"):
        nvfp4_backend.run_full(
            x_be,
            w_prep.router3,
            bias,
            w_prep.experts,
            route_scale=5.16,
            norm_eps=1e-12,
            fc2_output_format="bf16",
            counter=w_prep.experts[0].view(-1).view(torch.int32)[:4],
            prezeroed=False,
        )
    assert torch.equal(w_prep.experts[0].view(-1)[:2048], b1_head_before)
    with pytest.raises(ValueError, match="must not alias"):
        nvfp4_backend.run_full(
            x_be,
            w_prep.router3,
            bias,
            w_prep.experts,
            route_scale=5.16,
            norm_eps=1e-12,
            fc2_output_format="bf16",
            counts=w_prep.experts[0].view(-1).view(torch.int32)[: 2 * 256],
            prezeroed=False,
        )
    assert torch.equal(w_prep.experts[0].view(-1)[:2048], b1_head_before)

    y_def_be, idx_def_be, p_def_be = nvfp4_backend.run_full(
        x_be,
        w_prep.router3,
        bias,
        w_prep.experts,
        route_scale=5.16,
        norm_eps=1e-12,
        fc2_output_format="bf16",
    )
    cnt_be = torch.zeros(2 * 256, dtype=torch.int32, device=device)
    ctr_be = torch.zeros(4, dtype=torch.int32, device=device)
    pd_be = torch.zeros(2, dtype=torch.int32, device=device)
    y_ovl_be, idx_ovl_be, p_ovl_be = nvfp4_backend.run_full(
        x_be,
        w_prep.router3,
        bias,
        w_prep.experts,
        route_scale=5.16,
        norm_eps=1e-12,
        fc2_output_format="bf16",
        counts=cnt_be,
        counter=ctr_be,
        peak_done=pd_be,
        prezeroed=True,
    )
    with monkeypatch.context() as mp:
        mp.setattr(bf, "resolve_bf16_combine_overlap_plan", lambda _t, _h: None)
        y_ref_be, idx_ref_be, p_ref_be = nvfp4_backend.run_full(
            x_be,
            w_prep.router3,
            bias,
            w_prep.experts,
            route_scale=5.16,
            norm_eps=1e-12,
            fc2_output_format="bf16",
        )
    torch.cuda.synchronize()
    assert torch.equal(y_def_be.view(torch.int16), y_ref_be.view(torch.int16))
    assert torch.equal(idx_def_be, idx_ref_be)
    assert torch.equal(p_def_be.view(torch.int32), p_ref_be.view(torch.int32))
    assert torch.equal(y_ovl_be.view(torch.int16), y_ref_be.view(torch.int16))
    assert torch.equal(idx_ovl_be, idx_ref_be)
    assert torch.equal(p_ovl_be.view(torch.int32), p_ref_be.view(torch.int32))
    assert pd_be.cpu().tolist() == [0, 0]
