# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Correctness of the public multi-head latent MoE op on the CuTe DSL backend of this GPU (SM90, SM100, SM120 / SM121).

Everything is checked against the independent PyTorch reference (``multi_head_latent_moe_reference``, run on the GPU), never
against another kernel. Acceptance criteria of every op-level case (:func:`_check`):

- output finite, shape [T, H, D] bf16; routing idx [T, H, K] distinct experts in [0, E), probs sum to ``route_scale`` (1e-5);
- expert numerics: with the op's own routing, the error against the fp64 oracle is <= 1.5x the error of the reference
  ``accurate`` numerics (bf16 slot rows add one rounding per slot; floor one bf16 ulp (2^-8) for outputs too small for a stable ratio);
- routing: top-k set agreement with an independent fp64 router >= 0.999 (ties go to the lower expert index), every
  disagreeing (head, token) is a near-tie of the fp64 selection keys, and the weights of the agreeing rows match fp64.

Notation: T tokens, H heads per GPU, D head dim, I expert intermediate size, E experts per head, K top-k.
Slow cases run with ``MHL_MOE_SLOW=1`` (they also carry ``@pytest.mark.slow``).
"""

import dataclasses
import functools
import os

import pytest
import torch

from flashinfer.fused_moe.multi_head_latent_moe import api

from . import multi_head_latent_moe_reference as ref

SLOW = os.environ.get("MHL_MOE_SLOW", "0") == "1"
SLOW_MARKS = [
    pytest.mark.slow,
    pytest.mark.skipif(not SLOW, reason="slow tier: set MHL_MOE_SLOW=1"),
]


def _arch_backend():
    if not torch.cuda.is_available():
        return None
    name = api._ARCH_BACKENDS.get(torch.cuda.get_device_capability()[0])
    if name is None:
        return None
    try:
        api._load(name)
    except ImportError:  # no nvidia-cutlass-dsl
        return None
    return name


ARCH = _arch_backend()
pytestmark = pytest.mark.skipif(
    ARCH is None,
    reason="needs an SM90, SM100 or SM120 / SM121 GPU with nvidia-cutlass-dsl",
)

SCALE = 4.9
NEAR_TIE = 1e-4  # fp64 selection-key gap below which two fp32 routers may legitimately pick differently

# (D, I, E, K)
SHAPE_GROUPS = {
    "production": (256, 1280, 256, 6),
    "flagship": (512, 3072, 128, 8),
    "small": (128, 256, 8, 2),
    "nonpow2_E": (256, 1280, 200, 6),
    "large_E": (256, 512, 1000, 8),
    "narrow_I": (256, 128, 64, 6),
}
PRODUCTION = SHAPE_GROUPS["production"]


@functools.lru_cache(maxsize=3)
def _problem(dim, inter, experts, heads, tokens, seed=0, bias_scale=0.01):
    """GPU problem (x, gate, bias, w_gate, w_up, w_down); cached so tests on the same problem share it."""
    return ref.make_problem_on(
        "cuda", heads, tokens, dim, inter, experts, seed=seed, bias_scale=bias_scale
    )


def _supported(dim, inter, experts, backend=None):
    return api._supports(backend or ARCH, dim, inter, experts, torch.device("cuda"))


def _prepare(w_gate, w_up, w_down, gate, backend=None):
    backend = backend or ARCH
    dim, inter, experts = w_gate.shape[1], w_gate.shape[2], gate.shape[1]
    if not _supported(dim, inter, experts, backend):
        pytest.skip(
            f"{backend} does not implement D={dim} I={inter} E={experts} (test_unsupported_shapes_raise covers it)"
        )
    return api.prepare_weights(w_gate, w_up, w_down, gate, backend=backend)


@functools.lru_cache(maxsize=3)
def _prepared(dim, inter, experts, heads, tokens, seed=0, bias_scale=0.01):
    problem = _problem(dim, inter, experts, heads, tokens, seed, bias_scale)
    return problem, _prepare(*problem[3:], problem[1])


def _op(x, weights, bias, top_k, **kw):
    """The op with routing returned (``route_scale`` 4.9 unless given); a router shape limit (a clear ValueError naming the
    router) becomes a skip."""
    kw.setdefault("route_scale", SCALE)
    try:
        return api.multi_head_latent_moe(
            x, weights, bias, top_k=top_k, return_routing=True, **kw
        )
    except ValueError as e:
        if "router" in str(e):
            pytest.skip(f"router limit, raised a clear error: {e}")
        raise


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


def _run_and_check(problem, weights, top_k, **kw):
    """Run the op on ``problem`` and :func:`_check` it; ``kw``: route_scale, norm_eps, alpha, limit, check_sum. Returns out."""
    x, _, bias = problem[:3]
    kw.setdefault("route_scale", SCALE)
    op_kw = {k: v for k, v in kw.items() if k in ("route_scale", "norm_eps")}
    if "alpha" in kw:
        op_kw["swiglu_alpha"] = kw["alpha"]
    if "limit" in kw:
        op_kw["swiglu_limit"] = kw["limit"]
    out, idx, probs = _op(x, weights, bias, top_k, **op_kw)
    _check(problem, out, idx, probs, top_k, **kw)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# shapes, token counts, heads


def _shape_params():
    return [
        pytest.param(name, id=f"{name}-D{d}I{i}E{e}K{k}")
        for name, (d, i, e, k) in SHAPE_GROUPS.items()
    ]


@pytest.mark.parametrize("name", _shape_params())
def test_shape_groups(name):
    dim, inter, experts, top_k = SHAPE_GROUPS[name]
    heads = 1 if name == "flagship" else 2
    problem, weights = _prepared(dim, inter, experts, heads, 257, seed=1)
    assert weights.backend == ARCH
    _run_and_check(problem, weights, top_k)


@pytest.mark.parametrize("name", list(SHAPE_GROUPS))
def test_unsupported_shapes_raise(name):
    """An explicitly selected backend that does not implement a shape refuses it at prepare time (no silent compute)."""
    dim, inter, experts, _ = SHAPE_GROUPS[name]
    if _supported(dim, inter, experts):
        pytest.skip(f"{ARCH} implements {name}")
    w = torch.zeros(experts, dim, inter, dtype=torch.bfloat16, device="cuda")
    w_down = torch.zeros(experts, inter, dim, dtype=torch.bfloat16, device="cuda")
    gate = torch.zeros(1, experts, dim, device="cuda")
    with pytest.raises(ValueError, match="does not support"):
        api.prepare_weights(w, w, w_down, gate, backend=ARCH)


TOKENS = [0, 1, 2, 5, 127, 128, 129, 255, 256, 257, 1000]


@pytest.mark.parametrize("tokens", TOKENS)
def test_token_counts(tokens):
    """Empty, single-token, odd, and around-a-128-row-tile batches on the production shape (H=2)."""
    dim, inter, experts, top_k = PRODUCTION
    problem, weights = _prepared(dim, inter, experts, 2, tokens, seed=2)
    _run_and_check(problem, weights, top_k)


@pytest.mark.parametrize("heads", [1, 2, 3, 6, 12])
def test_heads(heads):
    dim, inter, experts, top_k = PRODUCTION
    problem, weights = _prepared(dim, inter, experts, heads, 129, seed=3)
    _run_and_check(problem, weights, top_k)


def test_padded_ep_head():
    """Expert parallelism with a head count that does not divide (e.g. 12 heads over 8 GPUs -> 2 per GPU, padded): the padding
    head has zero router and expert weights (its activations may hold anything). Its output is exactly zero (ties pick experts
    0..K-1, whose zero weights give swiglu(0, 0) = 0), and the real head gives the same bits as an H=1 problem."""
    dim, inter, experts, top_k = PRODUCTION
    x, gate, bias, w_gate, w_up, w_down = (
        t.clone() for t in _problem(dim, inter, experts, 2, 200, seed=4)
    )
    gate[1], bias[1] = 0, 0
    for w in (w_gate, w_up, w_down):
        w[experts:] = 0
    problem = (x, gate, bias, w_gate, w_up, w_down)
    weights = _prepare(w_gate, w_up, w_down, gate)
    out, idx, probs = _op(x, weights, bias, top_k)
    assert torch.equal(out[:, 1], torch.zeros_like(out[:, 1]))
    assert (idx[:, 1].sort(-1).values == torch.arange(top_k, device="cuda")).all()
    _check(problem, out, idx, probs, top_k)
    alone = _prepare(
        w_gate[:experts], w_up[:experts], w_down[:experts], gate[:1].contiguous()
    )
    out1 = _op(x[:, :1].contiguous(), alone, bias[:1].contiguous(), top_k)[0]
    assert torch.equal(out1[:, 0], out[:, 0])


# ----------------------------------------------------------------------------------------------------------------------
# routing distributions

DISTS = ["uniform", "skewed", "hot", "zero_token", "all_same", "ties", "ties_saturated"]


def _routing_problem(dist):
    dim, inter, experts, top_k = PRODUCTION
    x, gate, bias, w_gate, w_up, w_down = (
        t.clone() for t in _problem(dim, inter, experts, 2, 257, seed=5)
    )
    if dist == "uniform":
        bias.zero_()
    elif dist == "skewed":  # large bias spread: a heavy-tailed load
        bias.normal_(0.0, 3.0, generator=torch.Generator("cuda").manual_seed(0))
    elif dist == "hot":  # three experts per head take every token
        bias.zero_()
        bias[:, [3, 77, 200]] = 2.0
    elif dist == "zero_token":  # three quarters of the experts never receive a token
        bias.zero_()
        bias[:, experts // 4 :] = -4.0
    elif dist == "all_same":  # every token picks the same K experts
        bias.zero_()
        bias[:, 100 : 100 + top_k] = 4.0
    elif dist in (
        "ties",
        "ties_saturated",
    ):  # expert pairs (2j, 2j+1) have identical gate rows and biases
        gate[:, 1::2], bias[:, 1::2] = gate[:, 0::2], bias[:, 0::2]
        if (
            dist == "ties_saturated"
        ):  # 50x gate saturates the fp32 sigmoid at 1.0 for most experts: the bias orders them
            gate *= 50.0
    return (x, gate, bias, w_gate, w_up, w_down), top_k


@pytest.mark.parametrize("dist", DISTS)
def test_routing_distributions(dist):
    problem, top_k = _routing_problem(dist)
    x, gate, bias, w_gate, w_up, w_down = problem
    experts = gate.shape[1]
    weights = _prepare(w_gate, w_up, w_down, gate)
    out, idx, probs = _op(x, weights, bias, top_k)
    _check(problem, out, idx, probs, top_k)
    idx = idx.long()
    if dist == "zero_token":
        assert (idx < experts // 4).all()
    elif dist == "all_same":
        assert (
            idx.sort(-1).values == torch.arange(100, 100 + top_k, device="cuda")
        ).all()
    elif dist == "hot":
        assert ((idx == 3).any(-1) & (idx == 77).any(-1) & (idx == 200).any(-1)).all()
    elif dist.startswith("ties"):
        sel = torch.zeros(*idx.shape[:2], experts, dtype=torch.bool, device="cuda")
        sel.scatter_(-1, idx, True)
        assert not (sel[..., 1::2] & ~sel[..., 0::2]).any(), (
            "an odd expert was chosen over its tied even twin"
        )


# ----------------------------------------------------------------------------------------------------------------------
# activation, route scale, normalisation, scalar validation


def _clamp_problem():
    dim, inter, experts, top_k = PRODUCTION
    x, gate, bias, w_gate, w_up, w_down = _problem(dim, inter, experts, 2, 129, seed=6)
    return (
        x,
        gate,
        bias,
        w_gate * 8,
        w_up * 8,
        w_down,
    ), top_k  # 8x: many gate/up pre-activations past the limit


@pytest.mark.parametrize(
    "alpha,limit", [(1.702, 7.0), (1.702, 3.0), (1.0, 7.0), (1.0, 3.0)]
)
def test_swiglu_alpha_limit(alpha, limit):
    problem, top_k = _clamp_problem()
    weights = _prepare(*problem[3:], problem[1])
    _run_and_check(problem, weights, top_k, alpha=alpha, limit=limit)


def test_swiglu_clamp_is_active():
    """With 8x weights an infinite limit changes the output (the clamp is not a no-op) and matches the unclamped reference."""
    problem, top_k = _clamp_problem()
    x, _, bias = problem[:3]
    weights = _prepare(*problem[3:], problem[1])
    clamped = _op(x, weights, bias, top_k)[0]
    unclamped = _run_and_check(problem, weights, top_k, limit=float("inf"))
    assert ref.rel_rms(unclamped, clamped) > 0.05


@pytest.mark.parametrize(
    "limit", [0.0, -1.0, float("nan")], ids=["zero", "negative", "nan"]
)
def test_invalid_swiglu_limit_rejected(limit):
    """A non-positive or NaN SwiGLU limit has no meaning (clamp(min=-limit, max=limit) with limit <= 0) and must be refused."""
    dim, inter, experts, top_k = PRODUCTION
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, 16, seed=0)
    with pytest.raises(ValueError, match="swiglu_limit"):
        api.multi_head_latent_moe(x, weights, bias, top_k=top_k, swiglu_limit=limit)


@pytest.mark.parametrize(
    "kw",
    [
        dict(route_scale=float("nan")),
        dict(route_scale=float("inf")),
        dict(norm_eps=0.0),
        dict(norm_eps=-1.0),
        dict(norm_eps=float("nan")),
        dict(swiglu_alpha=float("nan")),
        dict(swiglu_alpha=float("inf")),
    ],
    ids=[
        "route_scale_nan",
        "route_scale_inf",
        "norm_eps_0",
        "norm_eps_neg",
        "norm_eps_nan",
        "alpha_nan",
        "alpha_inf",
    ],
)
def test_invalid_scalars_rejected(kw):
    dim, inter, experts, top_k = PRODUCTION
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, 16, seed=0)
    with pytest.raises(ValueError, match=next(iter(kw))):
        api.multi_head_latent_moe(x, weights, bias, top_k=top_k, **kw)


@pytest.mark.parametrize(
    "route_scale,norm_eps",
    [(1.0, 1e-12), (4.9, 1e-12), (4.9, 10.0), (1.0, 1e3)],
    ids=["s1", "s4.9", "s4.9-eps10", "s1-eps1e3"],
)
def test_route_scale_and_norm_eps(route_scale, norm_eps):
    """``probs = score / max(sum(score), norm_eps) * route_scale``; a ``norm_eps`` above K disables the normalisation, so the
    weights no longer sum to ``route_scale``."""
    dim, inter, experts, top_k = PRODUCTION
    problem, weights = _prepared(dim, inter, experts, 2, 129, seed=7)
    _run_and_check(
        problem,
        weights,
        top_k,
        route_scale=route_scale,
        norm_eps=norm_eps,
        check_sum=norm_eps <= top_k / 2,
    )


# ----------------------------------------------------------------------------------------------------------------------
# determinism, batch invariance, CUDA graphs, poisoned memory


@pytest.mark.parametrize("name", ["production", "small", "flagship"])
def test_deterministic(name):
    """Bitwise identical outputs and routing across repeated runs (the plan's atomic row order inside an expert segment must
    not leak into the output)."""
    dim, inter, experts, top_k = SHAPE_GROUPS[name]
    (x, _, bias, *_), weights = _prepared(
        dim, inter, experts, 1 if name == "flagship" else 3, 700, seed=8, bias_scale=1.0
    )
    first = _op(x, weights, bias, top_k)
    for _ in range(3):
        again = _op(x, weights, bias, top_k)
        for a, b in zip(first, again, strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("name", ["production", "small", "flagship"])
def test_batch_invariance(name):
    """A token's output row is bitwise identical whether computed alone, in a slice of the batch, in the full batch, in a
    duplicated batch or after permuting the batch (every row is routed and computed on its own with a fixed reduction order)."""
    dim, inter, experts, top_k = SHAPE_GROUPS[name]
    (x, _, bias, *_), weights = _prepared(
        dim, inter, experts, 1 if name == "flagship" else 2, 300, seed=9
    )
    run = lambda t: _op(t.contiguous(), weights, bias, top_k)[0]
    full = run(x)
    for t in (0, 137, 299):
        assert torch.equal(run(x[t : t + 1]), full[t : t + 1]), f"token {t} alone"
    assert torch.equal(run(x[50:177]), full[50:177]), "slice"
    perm = torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(0)).cuda()
    assert torch.equal(run(x[perm]), full[perm]), "permuted"
    doubled = run(torch.cat((x, x)))
    assert torch.equal(doubled[:300], full) and torch.equal(doubled[300:], full), (
        "duplicated batch"
    )


@pytest.mark.parametrize("name", ["production", "small", "flagship"])
def test_cuda_graph_replay(name):
    """No host synchronisation: capture once, replay with 3 new inputs and biases (hence new routing and new plans), each
    bitwise equal to eager."""
    dim, inter, experts, top_k = SHAPE_GROUPS[name]
    (x, _, bias, *_), weights = _prepared(
        dim, inter, experts, 1 if name == "flagship" else 2, 257, seed=10
    )
    static_x, static_b = x.clone(), bias.clone()
    run = lambda t, b: api.multi_head_latent_moe(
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


def _poison_allocator(byte):
    """Fill the free blocks of the caching allocator with ``byte`` (0xFF: NaN floats and -1 ints; 0x7F: huge finite floats)
    so that reads of unwritten memory show up. Best effort: the op's torch.empty buffers reuse these blocks."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    sizes = [1 << 12] * 64 + [1 << 20] * 32 + [1 << 26] * 8
    blocks = [torch.full((n,), byte, dtype=torch.uint8, device="cuda") for n in sizes]
    del blocks
    torch.cuda.synchronize()


@pytest.mark.parametrize("byte", [0xFF, 0x7F], ids=["nan", "huge"])
@pytest.mark.parametrize("name", ["production", "small", "narrow_I"])
def test_poisoned_memory(name, byte):
    """Every value the op reads is written first: with the free device memory poisoned, outputs and routing are finite and
    bitwise equal to a clean run. (The per-arch tests pass NaN-filled intermediate buffers explicitly.)"""
    dim, inter, experts, top_k = SHAPE_GROUPS[name]
    (x, _, bias, *_), weights = _prepared(
        dim, inter, experts, 2, 333, seed=14, bias_scale=1.0
    )
    clean = _op(x, weights, bias, top_k)
    _poison_allocator(byte)
    poisoned = _op(x, weights, bias, top_k)
    assert torch.isfinite(poisoned[0]).all()
    for a, b in zip(clean, poisoned, strict=True):
        assert torch.equal(a, b)


# ----------------------------------------------------------------------------------------------------------------------
# bad inputs and backend selection


def test_rejects_bad_inputs():
    dim, inter, experts, top_k = PRODUCTION
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, 8, seed=0)
    first = weights.experts[0]
    replace = lambda **kw: dataclasses.replace(weights, **kw)
    bad = {
        "x fp16": dict(x=x.half()),
        "x fp32": dict(x=x.float()),
        "x on cpu": dict(x=x.cpu()),
        "x 2-D": dict(x=x[:, 0].contiguous()),
        "x wrong H": dict(x=x[:, :1].contiguous()),
        "D not a power of two": dict(x=x[..., :96].contiguous()),
        "D < 64": dict(x=x[..., :32].contiguous()),
        "top_k > E": dict(top_k=experts + 1),
        "top_k 0": dict(top_k=0),
        "top_k negative": dict(top_k=-1),
        "bias fp64": dict(expert_bias=bias.double()),
        "bias bf16": dict(expert_bias=bias.bfloat16()),
        "bias wrong shape": dict(expert_bias=bias[:, :-1].contiguous()),
        "bias on cpu": dict(expert_bias=bias.cpu()),
        "bias non-contiguous": dict(expert_bias=bias.t().contiguous().t()),
        "router3 fp32": dict(weights=replace(router3=weights.router3.float())),
        "router3 wrong H": dict(
            weights=replace(router3=weights.router3[:, :1].contiguous())
        ),
        "router3 on cpu": dict(weights=replace(router3=weights.router3.cpu())),
        "experts truncated": dict(
            weights=replace(experts=(first[:, :1].contiguous(),) + weights.experts[1:])
        ),
        "experts fp16": dict(
            weights=replace(experts=tuple(w.half() for w in weights.experts))
        ),
        "experts non-contiguous": dict(
            weights=replace(
                experts=(first.transpose(1, 2).contiguous().transpose(1, 2),)
                + weights.experts[1:]
            )
        ),
        "experts count": dict(weights=replace(experts=weights.experts[:1]))
        if len(weights.experts) > 1
        else dict(weights=replace(experts=weights.experts * 2)),
        "inter mismatch": dict(weights=replace(inter=inter * 2)),
    }
    wrong = []
    for what, override in bad.items():
        args = dict(x=x, weights=weights, expert_bias=bias, top_k=top_k)
        args.update(override)
        try:
            api.multi_head_latent_moe(
                args.pop("x"), args.pop("weights"), args.pop("expert_bias"), **args
            )
            torch.cuda.synchronize()
            wrong.append(f"{what}: accepted")
        except ValueError:
            pass
        except Exception as e:  # noqa: BLE001
            wrong.append(
                f"{what}: {type(e).__name__} instead of ValueError: {str(e)[:120]}"
            )
    assert not wrong, wrong


def test_rejects_unknown_backend_label():
    dim, inter, experts, top_k = PRODUCTION
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, 8, seed=0)
    with pytest.raises(ValueError, match="weights.backend"):
        api.multi_head_latent_moe(
            x, dataclasses.replace(weights, backend="cuda"), bias, top_k=top_k
        )


@pytest.mark.parametrize("other", ["sm90", "sm100", "sm120"])
def test_rejects_weights_of_another_backend(other):
    """Weights relabelled as another arch's backend must be refused, not run with the wrong kernel or layout."""
    if other == ARCH:
        pytest.skip("same backend")
    dim, inter, experts, top_k = PRODUCTION
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, 8, seed=0)
    with pytest.raises(ValueError, match="weights.backend|prepared for backend"):
        api.multi_head_latent_moe(
            x, dataclasses.replace(weights, backend=other), bias, top_k=top_k
        )


def test_non_contiguous_x_is_accepted():
    """x is only read; a strided view gives the same bits as its contiguous copy."""
    dim, inter, experts, top_k = PRODUCTION
    (x, _, bias, *_), weights = _prepared(dim, inter, experts, 2, 64, seed=0)
    strided = x.transpose(0, 1).contiguous().transpose(0, 1)
    assert not strided.is_contiguous()
    assert torch.equal(
        _op(strided, weights, bias, top_k)[0], _op(x, weights, bias, top_k)[0]
    )


def test_backend_selection():
    dim, inter, experts, _ = PRODUCTION
    _, gate, _, w_gate, w_up, w_down = _problem(dim, inter, experts, 2, 8, seed=0)
    assert (
        api.prepare_weights(w_gate, w_up, w_down, gate, backend="auto").backend == ARCH
    )
    assert api.prepare_weights(w_gate, w_up, w_down, gate, backend=ARCH).backend == ARCH
    with pytest.raises(ValueError):
        api.prepare_weights(w_gate, w_up, w_down, gate, backend="cuda")
    for other in ("sm90", "sm100", "sm120"):
        if other != ARCH:  # another arch's backend is never usable on this GPU
            with pytest.raises(ValueError):
                api.prepare_weights(w_gate, w_up, w_down, gate, backend=other)


# ----------------------------------------------------------------------------------------------------------------------
# slow tier: shape groups x token counts x heads, large batches


def _slow_matrix():
    params = []
    for name, (_dim, _inter, _experts, _top_k) in SHAPE_GROUPS.items():
        for tokens in (1, 129, 1000):
            for heads in (1, 3, 6):
                if name in ("flagship", "large_E") and heads > 3:
                    continue
                params.append(
                    pytest.param(
                        name,
                        tokens,
                        heads,
                        marks=SLOW_MARKS,
                        id=f"{name}-T{tokens}-H{heads}",
                    )
                )
    return params


@pytest.mark.parametrize("name,tokens,heads", _slow_matrix())
def test_slow_matrix(name, tokens, heads):
    dim, inter, experts, top_k = SHAPE_GROUPS[name]
    problem, weights = _prepared(
        dim, inter, experts, heads, tokens, seed=15, bias_scale=0.5
    )
    _run_and_check(problem, weights, top_k)


@pytest.mark.parametrize(
    "tokens", [pytest.param(t, marks=SLOW_MARKS) for t in (4096, 16384)]
)
def test_slow_large_batch(tokens):
    """Large batches: many blocks per expert, every CTA busy."""
    dim, inter, experts, top_k = PRODUCTION
    problem, weights = _prepared(dim, inter, experts, 2, tokens, seed=16)
    _run_and_check(problem, weights, top_k)
