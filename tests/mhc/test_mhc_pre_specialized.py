"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Tests for the generic full-op mHC PRE entry (mhc_pre) and its SM103
"specialized" backend: correctness vs an fp32 reference, parity with the
big-fuse composition, backend-dispatch semantics (auto / explicit / kill
switch / allowlist boundary), and back-to-back determinism (the kernels use
programmatic dependent launch, so overlap with a predecessor grid is the
racy regime).
"""

import os

import pytest
import torch

import flashinfer.mhc_pre_glm_cuda as spec_mod
from flashinfer.mhc import mhc_pre

requires_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the specialized GLM mHC PRE kernel is SM103-only",
)

HC, H, NF, EPS, SINK = 4, 4096, 24, 1e-6, 20

# The audited tolerance contract the kernel was accepted under (per-tensor:
# |err| <= atol + rtol * |ref| for >= 99.5% of elements, max |err| <= cap).
ATOL, RTOL, MATCHED, CAP = 0.004, 0.01, 0.995, 0.05


def _make_inputs(T, seed=0):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    residual = (
        torch.randn((T, HC, H), generator=g, device=dev, dtype=torch.float32) * 0.5
    ).to(torch.bfloat16)
    fn = torch.randn((NF, HC * H), generator=g, device=dev, dtype=torch.float32) * 0.02
    hc_scale = torch.randn((3,), generator=g, device=dev, dtype=torch.float32) * 0.1
    hc_base = torch.randn((NF,), generator=g, device=dev, dtype=torch.float32) * 0.1
    return residual, fn, hc_scale, hc_base


def _reference(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps=EPS,
    post_mult=1.0,
    norm_weight=None,
    norm_eps=EPS,
):
    """fp32 reference: verbatim serve math (vLLM mhc_pre_torch), plus the
    optional output RMSNorm of the bf16 layer_input."""
    T, hc, Hd = residual.shape
    x = residual.reshape(T, hc * Hd).to(torch.float32)
    mixes = x @ fn.t()
    sqrsum = x.square().sum(-1, keepdim=True)
    mixes = mixes * torch.rsqrt(sqrsum / (hc * Hd) + rms_eps)
    pre = torch.sigmoid(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]) + EPS
    post = torch.sigmoid(mixes[:, hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    post = post * post_mult
    comb = mixes[:, 2 * hc :].reshape(T, hc, hc) * hc_scale[2] + hc_base[
        2 * hc :
    ].reshape(1, hc, hc)
    comb = torch.softmax(comb, -1) + EPS
    comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    for _ in range(SINK - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    layer_input = (pre.unsqueeze(-1) * residual.float()).sum(1).to(torch.bfloat16)
    if norm_weight is not None:
        layer_input = _rms_norm(layer_input, norm_weight, norm_eps)
    return post.reshape(T, hc, 1), comb, layer_input


def _rms_norm(x, weight, eps):
    xf = x.float()
    scale = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * scale * weight.float()).to(torch.bfloat16)


def _make_norm_weight(seed=0):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1000 + seed)
    w = 1.0 + 0.1 * torch.randn((H,), generator=g, device=dev, dtype=torch.float32)
    return w.to(torch.bfloat16)


# Scalars a serving stack passes for this geometry, off the entry defaults.
SERVE_RMS_EPS, SERVE_POST_MULT, SERVE_NORM_EPS = 1e-5, 2.0, 1e-5


def _assert_tol(got, want, layer_input_gain=None):
    """``layer_input_gain``: per-element gain of the output norm. The audited
    absolute terms are stated for the unnormalized layer_input, so with the
    norm fused they scale by the gain the norm applies to that error."""
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        gf, wf = g.float(), w.float()
        assert torch.isfinite(gf).all()
        gain = layer_input_gain if (i == 2 and layer_input_gain is not None) else 1.0
        err = (gf - wf).abs()
        lim = ATOL * gain + RTOL * wf.abs()
        frac = float((err <= lim).float().mean())
        assert frac >= MATCHED, f"matched ratio {frac} < {MATCHED}"
        assert bool((err <= CAP * gain).all()), f"max error {float(err.max())}"


def _norm_gain(layer_input, weight, eps):
    """|d(normed)/d(layer_input)| to first order, floored at 1."""
    scale = torch.rsqrt(layer_input.float().square().mean(-1, keepdim=True) + eps)
    return (scale * weight.float().abs()).clamp_min(1.0)


# Token counts on both sides of every launch-policy boundary, counts that are
# not a multiple of a projection tile (64 or 128 rows), and counts that are a
# multiple of the tile but not one of the tuned powers of two.
OFF_GRID_T = [
    17, 63, 65, 100, 112, 113, 127, 129, 191, 192, 200, 255, 257, 300, 320, 511,
    513, 576, 577, 640, 700, 1000, 1023, 1025, 1152, 1153, 1280, 1300, 1471, 1472, 1536,
    2047, 2049, 3000, 3072, 4097, 4352, 4353, 5888, 5889, 8191, 8193, 12160,
    12161, 16383,
]  # fmt: skip


@requires_sm103
@pytest.mark.parametrize("T", [1, 3, 37, 64, 128, 256, 333, 512, 1024, 2048, 4096])
def test_specialized_matches_reference(T):
    inputs = _make_inputs(T, seed=T)
    out = mhc_pre(*inputs, backend="specialized")
    assert spec_mod.LAST_FALLBACK_REASONS == []
    ref = _reference(*inputs)
    assert out[0].shape == (T, HC, 1) and out[0].dtype == torch.float32
    assert out[1].shape == (T, HC, HC) and out[1].dtype == torch.float32
    assert out[2].shape == (T, H) and out[2].dtype == torch.bfloat16
    _assert_tol(out, ref)


@requires_sm103
@pytest.mark.parametrize("T", [37, 256, 2048])
def test_specialized_matches_big_fuse(T):
    inputs = _make_inputs(T, seed=100 + T)
    spec = mhc_pre(*inputs, backend="specialized")
    fused = mhc_pre(*inputs, backend="big-fuse")
    for s, f in zip(spec, fused, strict=True):
        assert s.shape == f.shape and s.dtype == f.dtype
    # Both must satisfy the audited contract vs the fp32 reference; they are
    # not required to be bitwise equal to each other.
    ref = _reference(*inputs)
    _assert_tol(spec, ref)
    _assert_tol(fused, ref)


@requires_sm103
@pytest.mark.parametrize("backend", ["big-fuse", "auto"])
def test_big_fuse_projection_unaffected_by_autocast(backend):
    """The big-fuse projection must stay fp32 under torch.autocast: the
    downstream kernel requires fp32 dot_mix, and results must match the
    non-autocast call bitwise. For "auto", a non-default rms_eps forces the
    big-fuse fallback path so autocast is exercised on the fallback too."""
    inputs = _make_inputs(3, seed=7)
    kwargs = {} if backend == "big-fuse" else {"rms_eps": 2e-6}
    ref_out = mhc_pre(*inputs, backend=backend, **kwargs)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ac_out = mhc_pre(*inputs, backend=backend, **kwargs)
    for a, r in zip(ac_out, ref_out, strict=True):
        assert a.dtype == r.dtype
        assert torch.equal(a, r)


@requires_sm103
@pytest.mark.parametrize("T", [1, 37, 64, 128, 256, 512, 1024, 2048])
def test_back_to_back_determinism(T):
    """Three back-to-back pairs on the same inputs must be bitwise equal.
    T=256/512 exercise the programmatic-dependent-launch (overlapped) arms,
    where a missing fence would show up as run-to-run divergence; T<=64 and
    T=128 exercise the cluster arms whose owner-push DSMEM partials and
    staging-slab reuse are published with release arrivals."""
    inputs = _make_inputs(T, seed=7)
    runs = [mhc_pre(*inputs, backend="specialized") for _ in range(6)]
    torch.cuda.synchronize()
    first = runs[0]
    for later in runs[1:]:
        for a, b in zip(first, later, strict=True):
            assert torch.equal(a, b)


@requires_sm103
@pytest.mark.parametrize("T", [1, 37, 64, 128, 1024, 2048])
def test_graph_replay_determinism(T):
    """Capture one specialized call in a CUDA graph and replay it 20 times,
    checking every replay bitwise against the eager result on the same
    inputs. T<=64 and T=128 are the cluster arms whose DSMEM publication
    uses release arrivals; graph replay keeps launch-to-launch timing tight,
    the adversarial regime for a publication race."""
    inputs = _make_inputs(T, seed=11)
    eager = mhc_pre(*inputs, backend="specialized")  # eager build before capture
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        mhc_pre(*inputs, backend="specialized")  # warm the capture stream
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mhc_pre(*inputs, backend="specialized")
    for _ in range(20):
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(eager, captured, strict=True):
            assert torch.equal(a, b)


@requires_sm103
def test_auto_routes_specialized_on_allowlist():
    inputs = _make_inputs(64, seed=1)
    before = dict(spec_mod.DISPATCH_STATS)
    out = mhc_pre(*inputs, backend="auto")
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"] + 1
    assert spec_mod.LAST_FALLBACK_REASONS == []
    _assert_tol(out, _reference(*inputs))


@requires_sm103
def test_auto_falls_back_off_allowlist():
    # Non-default sinkhorn_repeat is off the specialized allowlist: "auto"
    # must serve it on the big-fuse path, with the reason recorded.
    inputs = _make_inputs(16, seed=2)
    before = dict(spec_mod.DISPATCH_STATS)
    out = mhc_pre(*inputs, sinkhorn_repeat=5, backend="auto")
    assert spec_mod.DISPATCH_STATS["fallback"] == before["fallback"] + 1
    assert "sinkhorn_repeat_pinned" in spec_mod.LAST_FALLBACK_REASONS
    assert out[0].shape == (16, HC, 1)


@requires_sm103
def test_explicit_specialized_never_swapped():
    inputs = _make_inputs(16, seed=3)
    with pytest.raises(ValueError, match="never"):
        mhc_pre(*inputs, sinkhorn_repeat=5, backend="specialized")


@requires_sm103
def test_kill_switch_disables_specialized():
    inputs = _make_inputs(16, seed=4)
    os.environ[spec_mod.KILL_SWITCH_ENV] = "1"
    try:
        out = mhc_pre(*inputs, backend="auto")
        assert spec_mod.LAST_FALLBACK_REASONS == [
            "kill_switch:" + spec_mod.KILL_SWITCH_ENV + "=1"
        ]
        with pytest.raises(ValueError, match="never"):
            mhc_pre(*inputs, backend="specialized")
    finally:
        os.environ.pop(spec_mod.KILL_SWITCH_ENV, None)
    _assert_tol(out, _reference(*inputs))


@requires_sm103
def test_big_fuse_explicit_never_touches_specialized():
    inputs = _make_inputs(16, seed=5)
    before = dict(spec_mod.DISPATCH_STATS)
    mhc_pre(*inputs, backend="big-fuse")
    assert before == spec_mod.DISPATCH_STATS


def test_backend_validation():
    residual = torch.zeros(2, HC, H, dtype=torch.bfloat16)
    fn = torch.zeros(NF, HC * H)
    with pytest.raises(ValueError, match="backend"):
        mhc_pre(residual, fn, torch.zeros(3), torch.zeros(NF), backend="fastest")


@requires_sm103
def test_allowlist_reasons_cover_geometry():
    residual, fn, hc_scale, hc_base = _make_inputs(8, seed=6)
    reasons = spec_mod.supported_with_reasons(
        residual.half(), fn, hc_scale, hc_base, EPS, EPS, EPS, 1.0, SINK
    )
    assert "residual_geometry" in reasons
    reasons = spec_mod.supported_with_reasons(
        residual, fn.t().contiguous(), hc_scale, hc_base, EPS, EPS, EPS, 1.0, SINK
    )
    assert "fn_geometry" in reasons
    reasons = spec_mod.supported_with_reasons(
        residual, fn, hc_scale, hc_base, EPS, EPS, EPS, 1.0, SINK
    )
    assert reasons == []


@requires_sm103
def test_unaligned_base_falls_back():
    residual, fn, hc_scale, hc_base = _make_inputs(8, seed=8)
    backing = torch.empty(NF * HC * H + 4, dtype=torch.float32, device=fn.device)
    fn_unaligned = backing[1 : 1 + NF * HC * H].view(NF, HC * H)
    fn_unaligned.copy_(fn)
    if fn_unaligned.data_ptr() % 16 == 0:
        pytest.skip("could not construct an unaligned base on this allocator")
    reasons = spec_mod.supported_with_reasons(
        residual, fn_unaligned, hc_scale, hc_base, EPS, EPS, EPS, 1.0, SINK
    )
    assert "fn_not_16B_aligned" in reasons
    out = mhc_pre(residual, fn_unaligned, hc_scale, hc_base, backend="auto")
    _assert_tol(out, _reference(residual, fn_unaligned, hc_scale, hc_base))


@requires_sm103
@pytest.mark.parametrize(
    "T", [1, 2, 8, 16, 37, 64, 128, 256, 333, 512, 1024, 2048, 4096, 8192, 16384]
)
def test_specialized_serving_scalars_match_reference(T):
    """Non-default rms_eps / post multiplier and the fused output norm, as one
    call, against the fp32 reference at the same values."""
    inputs = _make_inputs(T, seed=200 + T)
    w = _make_norm_weight(T)
    kwargs = dict(
        rms_eps=SERVE_RMS_EPS,
        mhc_post_mult_value=SERVE_POST_MULT,
        norm_weight=w,
        norm_eps=SERVE_NORM_EPS,
    )
    out = mhc_pre(*inputs, backend="specialized", **kwargs)
    assert spec_mod.LAST_FALLBACK_REASONS == []
    assert out[2].shape == (T, H) and out[2].dtype == torch.bfloat16
    ref = _reference(*inputs, SERVE_RMS_EPS, SERVE_POST_MULT, w, SERVE_NORM_EPS)
    unnormed = _reference(*inputs, SERVE_RMS_EPS, SERVE_POST_MULT)[2]
    _assert_tol(out, ref, _norm_gain(unnormed, w, SERVE_NORM_EPS))


@requires_sm103
@pytest.mark.parametrize("T", [4, 128, 512])
@pytest.mark.parametrize("rms_eps", [1e-6, 1e-5])
@pytest.mark.parametrize("post_mult", [1.0, 2.0])
@pytest.mark.parametrize("with_norm", [False, True])
def test_specialized_scalar_cross_product(T, rms_eps, post_mult, with_norm):
    """Every allowlisted (rms_eps, post multiplier, norm) combination, one
    token count per kernel arm."""
    inputs = _make_inputs(T, seed=300 + T)
    w = _make_norm_weight(T) if with_norm else None
    out = mhc_pre(
        *inputs,
        rms_eps=rms_eps,
        mhc_post_mult_value=post_mult,
        backend="specialized",
        norm_weight=w,
        norm_eps=SERVE_NORM_EPS,
    )
    gain = None
    if with_norm:
        unnormed = _reference(*inputs, rms_eps, post_mult)[2]
        gain = _norm_gain(unnormed, w, SERVE_NORM_EPS)
    _assert_tol(out, _reference(*inputs, rms_eps, post_mult, w, SERVE_NORM_EPS), gain)


@requires_sm103
@pytest.mark.parametrize("T", OFF_GRID_T)
@pytest.mark.parametrize("serving", [False, True])
def test_specialized_off_grid_token_counts_match_reference(T, serving):
    """Token counts between the tuned ones run the tuned configurations (on a
    partial last projection tile where needed), in both argument contracts."""
    inputs = _make_inputs(T, seed=600 + T)
    if not serving:
        out = mhc_pre(*inputs, backend="specialized")
        assert spec_mod.LAST_FALLBACK_REASONS == []
        _assert_tol(out, _reference(*inputs))
        return
    w = _make_norm_weight(T)
    out = mhc_pre(
        *inputs,
        rms_eps=SERVE_RMS_EPS,
        mhc_post_mult_value=SERVE_POST_MULT,
        backend="specialized",
        norm_weight=w,
        norm_eps=SERVE_NORM_EPS,
    )
    assert spec_mod.LAST_FALLBACK_REASONS == []
    ref = _reference(*inputs, SERVE_RMS_EPS, SERVE_POST_MULT, w, SERVE_NORM_EPS)
    unnormed = _reference(*inputs, SERVE_RMS_EPS, SERVE_POST_MULT)[2]
    _assert_tol(out, ref, _norm_gain(unnormed, w, SERVE_NORM_EPS))


@requires_sm103
@pytest.mark.parametrize(
    "T,cluster_cap",
    [(40, 1), (65, 2), (100, 5), (112, 5), (112, 2), (112, 1)],
)
def test_compact_kernel_with_several_tiles_per_cluster(T, cluster_cap):
    """The compact kernel on fewer clusters than tiles: a cluster then runs
    several tiles in a row and has to finish each tile's cluster phase before
    it publishes the next. A device with few resident clusters reaches this at
    the upper end of the compact range; the launcher's test hook forces it
    here. Repeated so that an early barrier release would show."""
    module = spec_mod.get_mhc_pre_glm_module()
    inputs = _make_inputs(T, seed=900 + T)
    ref = _reference(*inputs)
    module.set_compact_cluster_cap_for_testing(cluster_cap)
    try:
        first = None
        for _ in range(50):
            out = mhc_pre(*inputs, backend="specialized")
            assert spec_mod.LAST_FALLBACK_REASONS == []
            _assert_tol(out, ref)
            if first is None:
                first = [t.clone() for t in out]
            for got, want in zip(out, first, strict=True):
                assert torch.equal(got, want)
    finally:
        module.set_compact_cluster_cap_for_testing(0)


LAZY_NEG_INPUTS = ["residual", "fn", "hc_scale", "hc_base", "norm_weight"]


def _lazy_neg_case(name, T):
    residual, fn, hc_scale, hc_base = _make_inputs(T, seed=700 + T)
    tensors = {
        "residual": residual,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "norm_weight": _make_norm_weight(T),
    }
    lazy = dict(tensors)
    lazy[name] = torch._neg_view(-tensors[name])  # same values, negated storage
    assert lazy[name].is_neg()
    assert torch.equal(lazy[name].resolve_neg(), tensors[name])
    return tensors, lazy


def _serve_call(t, backend):
    return mhc_pre(
        t["residual"],
        t["fn"],
        t["hc_scale"],
        t["hc_base"],
        rms_eps=SERVE_RMS_EPS,
        mhc_post_mult_value=SERVE_POST_MULT,
        backend=backend,
        norm_weight=t["norm_weight"],
        norm_eps=SERVE_NORM_EPS,
    )


@requires_sm103
@pytest.mark.parametrize("name", LAZY_NEG_INPUTS)
@pytest.mark.parametrize("T", [1, 128])
def test_lazy_negative_views_are_not_dispatched(name, T):
    """A lazy negative view (torch._neg_view) has the dtype, shape and layout
    the kernel accepts and storage of the opposite sign, and the kernel reads
    storage. No tensor of the call may reach it that way: "auto" keeps the
    generic path and an explicit "specialized" request raises like its other
    guard failures."""
    _, lazy = _lazy_neg_case(name, T)
    reasons = spec_mod.supported_with_reasons(
        lazy["residual"],
        lazy["fn"],
        lazy["hc_scale"],
        lazy["hc_base"],
        SERVE_RMS_EPS,
        EPS,
        EPS,
        SERVE_POST_MULT,
        SINK,
        norm_weight=lazy["norm_weight"],
        norm_eps=SERVE_NORM_EPS,
    )
    assert reasons == [f"{name}_lazy_negative_view"]
    before = dict(spec_mod.DISPATCH_STATS)
    _serve_call(lazy, "auto")
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
    assert spec_mod.DISPATCH_STATS["fallback"] == before["fallback"] + 1
    with pytest.raises(ValueError, match="never"):
        _serve_call(lazy, "specialized")


@requires_sm103
@pytest.mark.parametrize("T", [1, 128])
def test_lazy_negative_fn_keeps_its_logical_sign_under_auto(T):
    """With a non-default RMS epsilon "auto" used to project through PyTorch,
    which honours a lazy negative ``fn``. The call is now inside the
    specialized kernel's scalar allowlist, so the guard has to keep it on the
    generic path: the result is that of the materialized ``fn``, not of its
    backing storage."""
    tensors, lazy = _lazy_neg_case("fn", T)
    out = _serve_call(lazy, "auto")
    resolved = dict(lazy)
    resolved["fn"] = lazy["fn"].resolve_neg()
    for got, want in zip(out, _serve_call(resolved, "big-fuse"), strict=True):
        assert torch.equal(got, want)
    w = tensors["norm_weight"]
    args = (tensors["residual"], tensors["fn"], tensors["hc_scale"], tensors["hc_base"])
    ref = _reference(*args, SERVE_RMS_EPS, SERVE_POST_MULT, w, SERVE_NORM_EPS)
    unnormed = _reference(*args, SERVE_RMS_EPS, SERVE_POST_MULT)[2]
    _assert_tol(out, ref, _norm_gain(unnormed, w, SERVE_NORM_EPS))
    # The storage has the opposite sign: reading it gives a different result.
    flipped = dict(lazy)
    flipped["fn"] = -tensors["fn"]
    wrong = _serve_call(flipped, "specialized")
    assert not torch.equal(wrong[0], out[0])


def _bf16_step(want):
    """Spacing of bf16 values in the binade of each element (exact)."""
    _, exponent = torch.frexp(want.abs().clamp_min(2.0**-120))
    return torch.ldexp(torch.ones_like(want), exponent - 8)


@requires_sm103
@pytest.mark.parametrize(
    "T", [1, 2, 4, 8, 16, 37, 64, 256, 300, 1000, 1024, 1300, 3000, 4096, 6100, 13000]
)  # fmt: skip
def test_normalized_output_is_the_norm_of_an_fp32_collapse(T):
    """With the output norm every launch forms layer_input in fp32 before
    normalizing it, also at the token counts whose dedicated kernels use the
    packed bf16 chain without the norm. The result then equals the norm of
    the correctly rounded collapse on all but a few percent of the elements
    (the gates and the norm are fp32); the packed chain differs from it on
    more than a quarter of the elements."""
    residual, fn, hc_scale, hc_base = _make_inputs(T, seed=950 + T)
    fn = fn.to(torch.bfloat16).float()
    residual = (residual.float() * 30.0).to(torch.bfloat16)
    w = _make_norm_weight(T)
    got = mhc_pre(
        residual, fn, hc_scale, hc_base,
        rms_eps=SERVE_RMS_EPS, mhc_post_mult_value=SERVE_POST_MULT,
        backend="specialized", norm_weight=w, norm_eps=SERVE_NORM_EPS,
    )[2]  # fmt: skip
    assert spec_mod.LAST_FALLBACK_REASONS == []
    x = residual.reshape(T, HC * H).double()
    mixes = (x @ fn.double().t()) * torch.rsqrt(
        x.square().mean(-1, keepdim=True) + SERVE_RMS_EPS
    )
    pre = torch.sigmoid(mixes[:, :HC] * hc_scale[0].double() + hc_base[:HC].double())
    collapsed = ((pre + EPS).unsqueeze(-1) * residual.double()).sum(1)
    collapsed = collapsed.to(torch.bfloat16).double()
    scale = torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + SERVE_NORM_EPS)
    want = (collapsed * scale * w.double()).to(torch.bfloat16).double()
    step = _bf16_step(want)
    err = (got.double() - want).abs()
    assert torch.isfinite(got.float()).all()
    frac = float((err > 0).double().mean())
    assert frac < 0.03, f"{frac} of the elements differ from the reference"
    frac2 = float((err >= 2 * step).double().mean())
    assert frac2 < 0.003, f"{frac2} of the elements are 2+ steps off"


@requires_sm103
@pytest.mark.parametrize(
    "T", [100, 200, 300, 471, 700, 1000, 1300, 3000, 6000, 13000, 16383]
)
def test_off_grid_collapse_is_fp32_with_large_activations(T):
    """Without the output norm, a token count that has no dedicated kernel
    forms layer_input in fp32 and rounds once, so it is the correctly rounded
    collapse up to the gates' fp32 error, also on tokens whose activations
    are large (where one bf16 step of the output exceeds the absolute cap of
    the audited tolerance, so that contract cannot be used to check them).
    The packed bf16 chain of the dedicated kernels differs from the correctly
    rounded collapse on more than a quarter of the elements."""
    residual, fn, hc_scale, hc_base = _make_inputs(T, seed=900 + T)
    # bf16-representable projection weights, as a bf16 checkpoint has: the
    # reduced-precision projection then adds no gate error of its own.
    fn = fn.to(torch.bfloat16).float()
    res = residual.float()
    stream_gain = torch.tensor([30.0, 60.0, 200.0, 500.0], device=res.device)
    res[1] *= stream_gain.view(HC, 1)
    res[T // 2] *= 2000.0
    residual = res.to(torch.bfloat16)
    got = mhc_pre(residual, fn, hc_scale, hc_base, backend="specialized")[2]
    assert spec_mod.LAST_FALLBACK_REASONS == []
    x = residual.reshape(T, HC * H).double()
    mixes = (x @ fn.double().t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    pre = torch.sigmoid(mixes[:, :HC] * hc_scale[0].double() + hc_base[:HC].double())
    exact = ((pre + EPS).unsqueeze(-1) * residual.double()).sum(1)
    want = exact.to(torch.bfloat16).double()
    step = _bf16_step(want)
    err = (got.double() - want).abs()
    assert torch.isfinite(got.float()).all()
    frac = float((err > 0).double().mean())
    assert frac < 0.01, f"{frac} of the elements differ"
    # Largest error: two steps (a binade boundary) plus the fp32 gate error.
    slack = 1e-4 * residual.double().abs().sum(1)
    worst = float(((err - slack) / step).max())
    assert worst <= 2.0, f"an element is off by {worst} bf16 steps"


DEDICATED_T = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]


def _collapse_inputs_and_reference(T, seed):
    """Inputs with bf16-representable projection weights and large
    activations, and the correctly rounded collapse for default arguments."""
    residual, fn, hc_scale, hc_base = _make_inputs(T, seed=seed)
    fn = fn.to(torch.bfloat16).float()
    residual = (residual.float() * 30.0).to(torch.bfloat16)
    x = residual.reshape(T, HC * H).double()
    mixes = (x @ fn.double().t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    pre = torch.sigmoid(mixes[:, :HC] * hc_scale[0].double() + hc_base[:HC].double())
    exact = ((pre + EPS).unsqueeze(-1) * residual.double()).sum(1)
    return (residual, fn, hc_scale, hc_base), exact.to(torch.bfloat16).double()


@requires_sm103
@pytest.mark.parametrize("T", DEDICATED_T)
def test_default_collapse_is_fp32_at_dedicated_token_counts(T, monkeypatch):
    """Without the output norm, the token counts that have a dedicated kernel
    also form layer_input in fp32 and round once, unless the packed bf16
    chain is requested through the environment."""
    monkeypatch.delenv("FLASHINFER_MHC_PRE_PACKED_COLLAPSE", raising=False)
    inputs, want = _collapse_inputs_and_reference(T, seed=970 + T)
    got = mhc_pre(*inputs, backend="specialized")[2]
    assert spec_mod.LAST_FALLBACK_REASONS == []
    assert torch.isfinite(got.float()).all()
    frac = float(((got.double() - want).abs() > 0).double().mean())
    assert frac < 0.01, f"{frac} of the elements differ"


@requires_sm103
@pytest.mark.parametrize("T", [16, 128, 1024])
def test_packed_collapse_is_opt_in(T, monkeypatch):
    """FLASHINFER_MHC_PRE_PACKED_COLLAPSE=1 selects the dedicated packed-chain
    kernels without the output norm: the result stays inside the audited
    tolerance on ordinary inputs but is no longer the correctly rounded
    collapse. With the output norm the variable has no effect."""
    inputs, want = _collapse_inputs_and_reference(T, seed=990 + T)
    w = _make_norm_weight(T)
    monkeypatch.delenv("FLASHINFER_MHC_PRE_PACKED_COLLAPSE", raising=False)
    normed = mhc_pre(*inputs, backend="specialized", norm_weight=w)[2].clone()
    monkeypatch.setenv("FLASHINFER_MHC_PRE_PACKED_COLLAPSE", "1")
    got = mhc_pre(*inputs, backend="specialized")[2]
    assert spec_mod.LAST_FALLBACK_REASONS == []
    frac = float(((got.double() - want).abs() > 0).double().mean())
    assert frac > 0.1, f"only {frac} of the elements differ: not the packed chain"
    assert torch.equal(
        mhc_pre(*inputs, backend="specialized", norm_weight=w)[2], normed
    )
    plain = _make_inputs(T, seed=990 + T)
    _assert_tol(mhc_pre(*plain, backend="specialized"), _reference(*plain))


@requires_sm103
@pytest.mark.parametrize(
    "T", [17, 65, 100, 129, 300, 513, 1000, 1300, 2049, 4353, 8193]
)
@pytest.mark.parametrize("with_norm", [False, True])
def test_partial_tile_writes_stay_inside_the_outputs(T, with_norm):
    """A partial last projection tile must not write past row T-1 of any
    output: run the module on views of larger sentinel-filled buffers."""
    residual, fn, hc_scale, hc_base = _make_inputs(T, seed=700 + T)
    w = _make_norm_weight(T) if with_norm else None
    dev, pad = residual.device, 130
    post = torch.full((T + pad, HC, 1), 7.0, dtype=torch.float32, device=dev)
    comb = torch.full((T + pad, HC, HC), 7.0, dtype=torch.float32, device=dev)
    layer = torch.full((T + pad, H), 7.0, dtype=torch.bfloat16, device=dev)
    spec_mod.get_mhc_pre_glm_module().run(
        residual, fn, hc_scale, hc_base, post[:T], comb[:T], layer[:T],
        EPS, 1.0, w, SERVE_NORM_EPS,
    )  # fmt: skip
    torch.cuda.synchronize()
    for buf in (post, comb, layer):
        assert bool((buf[T:] == 7.0).all())
    want = mhc_pre(
        residual, fn, hc_scale, hc_base, backend="specialized",
        norm_weight=w, norm_eps=SERVE_NORM_EPS,
    )  # fmt: skip
    for got, exp in zip((post[:T], comb[:T], layer[:T]), want, strict=True):
        assert torch.equal(got, exp)


@requires_sm103
@pytest.mark.parametrize("T", [100, 300, 1000, 1300, 3000, 6000, 13000])
@pytest.mark.parametrize("with_norm", [False, True])
def test_off_grid_graph_replay_determinism(T, with_norm):
    inputs = _make_inputs(T, seed=800 + T)
    kwargs = dict(backend="specialized")
    if with_norm:
        kwargs.update(norm_weight=_make_norm_weight(T), norm_eps=SERVE_NORM_EPS)
    eager = mhc_pre(*inputs, **kwargs)  # eager build before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mhc_pre(*inputs, **kwargs)
    for _ in range(10):
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(eager, captured, strict=True):
            assert torch.equal(a, b)


@requires_sm103
@pytest.mark.parametrize("T", [1, 16, 256, 512, 1024, 2048, 4096, 8192])
def test_new_arguments_leave_other_outputs_bitwise(T):
    """The post multiplier only scales post_mix (x2 is exact), and the output
    norm leaves post_mix and comb alone where it does not change the
    projection kernels (not at 1 and 16 tokens, where a call with the norm
    runs another instantiation). layer_input with the norm is the RMSNorm of
    an fp32 collapse; a call without the norm forms the same collapse only at
    2048 tokens (elsewhere in this list it uses the packed bf16 chain), so
    that is where the two are compared; the tolerance tests cover the rest."""
    inputs = _make_inputs(T, seed=400 + T)
    w = _make_norm_weight(T)
    base = mhc_pre(*inputs, backend="specialized")
    scaled = mhc_pre(*inputs, mhc_post_mult_value=2.0, backend="specialized")
    assert torch.equal(scaled[0], base[0] * 2.0)
    assert torch.equal(scaled[1], base[1]) and torch.equal(scaled[2], base[2])
    normed = mhc_pre(
        *inputs, backend="specialized", norm_weight=w, norm_eps=SERVE_NORM_EPS
    )
    if T in (1, 16):
        return
    assert torch.equal(normed[0], base[0]) and torch.equal(normed[1], base[1])
    if T != 2048:
        return
    want = _rms_norm(base[2], w, SERVE_NORM_EPS).float()
    # same formula on the same bf16 input: at most one bf16 ulp apart
    err = (normed[2].float() - want).abs()
    assert float((err <= 2.0**-7 * want.abs() + 1e-6).float().mean()) == 1.0


@requires_sm103
@pytest.mark.parametrize("T", [1, 128, 1024])
def test_graph_replay_serving_scalars(T):
    inputs = _make_inputs(T, seed=500 + T)
    w = _make_norm_weight(T)
    kwargs = dict(
        rms_eps=SERVE_RMS_EPS,
        mhc_post_mult_value=SERVE_POST_MULT,
        backend="specialized",
        norm_weight=w,
        norm_eps=SERVE_NORM_EPS,
    )
    eager = mhc_pre(*inputs, **kwargs)  # eager build before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mhc_pre(*inputs, **kwargs)
    for _ in range(10):
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(eager, captured, strict=True):
            assert torch.equal(a, b)


@requires_sm103
def test_new_argument_allowlist_and_fallback():
    residual, fn, hc_scale, hc_base = _make_inputs(8, seed=9)
    w = _make_norm_weight(9)
    args = (residual, fn, hc_scale, hc_base)

    def reasons(rms_eps=EPS, post_mult=1.0, norm_weight=None, norm_eps=EPS):
        return spec_mod.supported_with_reasons(
            *args,
            rms_eps,
            EPS,
            EPS,
            post_mult,
            SINK,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )

    assert reasons(SERVE_RMS_EPS, SERVE_POST_MULT, w, SERVE_NORM_EPS) == []
    assert "rms_eps_pinned" in reasons(rms_eps=2e-6)
    assert "post_mult_pinned" in reasons(post_mult=1.5)
    assert "norm_eps_pinned" in reasons(norm_weight=w, norm_eps=3e-6)
    assert reasons(norm_eps=3e-6) == []  # norm_eps is unused without a weight
    assert "norm_weight_geometry" in reasons(norm_weight=w.float())
    assert "norm_weight_geometry" in reasons(norm_weight=w[: H // 2])
    with pytest.raises(ValueError, match="never"):
        mhc_pre(*args, backend="specialized", norm_weight=w.float())
    # "auto" serves an fp32 norm weight on the big-fuse path, norm included.
    before = dict(spec_mod.DISPATCH_STATS)
    out = mhc_pre(
        *args,
        rms_eps=SERVE_RMS_EPS,
        mhc_post_mult_value=SERVE_POST_MULT,
        norm_weight=w.float(),
        norm_eps=SERVE_NORM_EPS,
    )
    assert spec_mod.DISPATCH_STATS["fallback"] == before["fallback"] + 1
    ref = _reference(*args, SERVE_RMS_EPS, SERVE_POST_MULT, w, SERVE_NORM_EPS)
    _assert_tol(out, ref)
    with pytest.raises(ValueError, match="norm_weight"):
        mhc_pre(*args, backend="big-fuse", norm_weight=w[: H // 2])
