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
"""

import ctypes
import importlib
import json
import os
import shlex
import subprocess
import sys
import textwrap
from importlib import resources
from unittest.mock import Mock

import pytest
import torch

import flashinfer
from flashinfer.autotuner import autotune
from flashinfer.cuda_utils import checkCudaErrors, driver
from flashinfer.norm import RMSNORM_BACKENDS
from tests.utils.test_helpers.pdl import late_store

# The serve kernel is a CuTe DSL kernel: its module needs the DSL runtime.
pytest.importorskip("cutlass")
serve = importlib.import_module("flashinfer.norm.kernels.rmsnorm_serve_sm90")
_dispatch_table = serve._dispatch_table
_reset_rmsnorm_serve_sm90_stats = serve._reset_rmsnorm_serve_sm90_stats
_rmsnorm_serve_sm90_stats = serve._rmsnorm_serve_sm90_stats

DISABLE_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"
ALIAS_ENV = "FLASHINFER_SM90_SERVE_RMSNORM"  # "0" = deprecated kill alias


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monkeypatch.delenv(ALIAS_ENV, raising=False)
    _reset_rmsnorm_serve_sm90_stats()
    yield
    _reset_rmsnorm_serve_sm90_stats()


def _sm90_or_skip(*, dsl=False):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 required")
    if dsl:
        reason = flashinfer.norm._cute_dsl_norm_unavailable(torch.device("cuda"))
        if reason is not None:
            pytest.skip(reason)


def _ref(x, w, eps=1e-6):
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rms * w.float()).to(x.dtype)


# --------------------------------------------------------------------------
# Backend surface (#5667 pattern, GPU-free)
# --------------------------------------------------------------------------


def test_backends_tuple_is_plain_strings_with_specialized():
    assert RMSNORM_BACKENDS == ("auto", "specialized", "cuda", "cute-dsl")
    assert all(isinstance(b, str) for b in RMSNORM_BACKENDS)


@pytest.mark.parametrize("name", ["cutedsl", "cute", "stock", "fa2"])
def test_other_backend_names_are_rejected(name):
    x = torch.zeros((4, 2048), dtype=torch.bfloat16)
    w = torch.zeros((2048,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="never silently swapped"):
        flashinfer.norm.rmsnorm(x, w, backend=name)


def test_explicit_cute_dsl_unavailable_raises_value_error(monkeypatch):
    """An explicitly requested backend that cannot serve raises ValueError,
    as the sibling norm ops do (GPU-free: the DSL opt-out is a process
    constant checked before any device query)."""
    monkeypatch.setattr(flashinfer.norm, "_USE_CUDA_NORM", True)
    x = torch.zeros((4, 2048), dtype=torch.bfloat16)
    w = torch.zeros((2048,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="backend='cute-dsl' cannot serve"):
        flashinfer.norm.rmsnorm(x, w, backend="cute-dsl")
    assert _rmsnorm_serve_sm90_stats()["calls"] == 0


def test_explicit_specialized_refusal_is_value_error():
    """GPU-free: a CPU tensor is outside the guard, so the explicit pin
    raises ValueError (not NotImplementedError) and records the reason."""
    x = torch.zeros((4, 2048), dtype=torch.bfloat16)
    w = torch.zeros((2048,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="never falls back") as excinfo:
        flashinfer.norm.rmsnorm(x, w, backend="specialized")
    assert not isinstance(excinfo.value, NotImplementedError)
    assert "'cute-dsl'" in str(excinfo.value)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["fallback_reasons"] == {"specialized: non-CUDA device": 1}, stats
    assert stats["calls"] == 1, stats


def test_dispatch_table_loads_and_matches_guard_constants():
    table = json.loads(
        resources.files("flashinfer").joinpath(serve._DISPATCH_FILE).read_text()
    )
    assert _dispatch_table() == serve._parse_policy(table)
    assert _dispatch_table() is not None
    assert table["kill_switch"] == DISABLE_ENV
    assert "specialized" in table["backends"]
    op = table["ops"]["rmsnorm_serve"]
    assert op["envelope"]["max_tokens"] == 8192
    assert table["backends"] == list(RMSNORM_BACKENDS)
    caps = op["envelope"]["auto_max_tokens_by_hidden"]
    assert "auto_max_tokens" not in op["envelope"]  # no band-wide cap
    band = op["envelope"]["hidden_band"]
    assert band == {"min": 512, "max": 6144, "multiple_of": 8}
    # {hidden: max tokens}: measured widths only, each with its own cap; the
    # package data and the compiled-in table agree
    policy = _dispatch_table()
    assert policy == {int(h): t for h, t in caps.items()}
    assert policy == serve._AUTO_MAX_TOKENS_BY_H
    assert all(h % 8 == 0 and 512 <= h <= 6144 for h in policy)
    assert policy[512] == 64
    assert {h for h, t in policy.items() if t == 256} == {
        2056, 3080, 3840, 4608, 5888, 6136,
    }  # fmt: skip
    assert {h for h, t in policy.items() if t == 512} == {
        2048, 2560, 2816, 3072, 3584, 4352, 4864, 5120, 6144,
    }  # fmt: skip
    assert len(policy) == 16
    # measured and left out, and widths never measured
    assert not {520, 768, 1024, 1536, 1792, 4096, 528, 4104, 6128} & set(policy)


def test_unknown_backend_raises():
    x = torch.zeros((4, 512), dtype=torch.bfloat16)
    w = torch.zeros((512,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="never silently swapped"):
        flashinfer.norm.rmsnorm(x, w, backend="fa2")


def test_sm90_probe_caches_only_indexed_devices(monkeypatch):
    probes = []
    caps = iter([(9, 0), (8, 0), (8, 0), (9, 0)])

    def capability(device):
        probes.append(device.index)
        return next(caps)

    monkeypatch.setattr(serve, "_SM90_DEVICE_CACHE", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    for _ in range(2):
        assert serve._is_sm90(torch.device("cuda:1"))
        assert not serve._is_sm90(torch.device("cuda:0"))
    assert not serve._is_sm90(torch.device("cuda"))
    assert serve._is_sm90(torch.device("cuda"))
    assert probes == [1, 0, None, None]


def test_stats_structure():
    stats = _rmsnorm_serve_sm90_stats()
    assert set(stats) == {
        "calls",
        "backend_dispatches",
        "fallback_reasons",
        "backends",
        "dispatch_table_loaded",
    }
    assert set(stats["backend_dispatches"]) == {"specialized", "cuda", "cute-dsl"}
    assert stats["backends"] == RMSNORM_BACKENDS
    assert "fallback_reasons" in stats and "dispatch_table_loaded" in stats


# --------------------------------------------------------------------------
# Device tests (SM90)
# --------------------------------------------------------------------------


def _case(tokens=64, hidden=2048, seed=0, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn((tokens, hidden), generator=g, device=device) * 0.5).to(
        torch.bfloat16
    )
    w = (torch.randn((hidden,), generator=g, device=device) * 0.5).to(torch.bfloat16)
    return x, w


def _matched(y, ref, rtol=0.02, atol=0.01):
    yf, rf = y.float(), ref.float()
    return float(((yf - rf).abs() <= (atol + rtol * rf.abs())).float().mean().item())


# Shape grid: the plan's launch regimes (H=512 one warp, H=2048 one-warp sum
# with the output spread over four warps, H=6144 two warps, H=520 a row that
# does not fill the last vector of every thread) at small and large T.
@pytest.mark.parametrize(
    "tokens,hidden",
    [(64, 2048), (2, 2048), (16, 512), (8, 520), (64, 6144), (65, 6144)],
)
def test_specialized_dispatches_and_matches_stock(tokens, hidden):
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=tokens, hidden=hidden)
    y_spec = flashinfer.norm.rmsnorm(x, w, backend="specialized")
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 1, stats
    y_stock = flashinfer.norm.rmsnorm(x, w, backend="cute-dsl")
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 1, stats
    assert stats["backend_dispatches"]["cute-dsl"] == 1, stats
    ref = _ref(x, w)
    assert _matched(y_spec, ref) >= 0.999
    assert _matched(y_stock, ref) >= 0.999
    # determinism
    y2 = flashinfer.norm.rmsnorm(x, w, backend="specialized")
    assert torch.equal(y_spec, y2)


# --------------------------------------------------------------------------
# Bitwise equality with the incumbent CuTe DSL kernel: backend="auto" switches
# between the two on the token count, so a row's result must not depend on
# which one served it.
# --------------------------------------------------------------------------

_AUTO_WIDTHS = sorted(serve._AUTO_MAX_TOKENS_BY_H)
# Explicit-backend widths outside the auto table: one- and two-warp sums,
# rows that do not fill the last vector of every thread, and the lower edge
# of the spread output pass (1792 is the last width without it, 1800 the
# first with it, 2040 the last below the auto table's 2048).
_OTHER_WIDTHS = [520, 768, 1280, 1792, 1800, 2040, 4096, 6128]
assert not set(_OTHER_WIDTHS) & set(_AUTO_WIDTHS)


def _bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _bit_inputs(tokens, hidden):
    """bf16 inputs that stress the order of the sum of squares and the output
    rounding: scales, activations with a few dominant channels, constant and
    alternating rows, one large outlier, the subnormal range, squares that
    underflow or overflow fp32, products next to bf16 rounding ties."""
    g = torch.Generator(device="cuda").manual_seed(hidden)

    def randn(*shape):
        return torch.randn(*shape, generator=g, device="cuda")

    serve_like = randn(tokens, hidden) * torch.exp(randn(tokens, 1))
    serve_like[:, torch.randint(0, hidden, (8,), generator=g, device="cuda")] *= 40
    alternating = torch.ones(hidden, device="cuda")
    alternating[1::2] = -1
    outlier = randn(tokens, hidden) * 1e-2
    outlier[:, hidden // 3] = 3e4
    mantissa = torch.randint(128, 256, (tokens, hidden), generator=g, device="cuda")
    exponent = torch.randint(-3, 4, (tokens, hidden), generator=g, device="cuda")
    cases = {
        "normal": randn(tokens, hidden),
        "small": randn(tokens, hidden) * 0.05,
        "large": randn(tokens, hidden) * 30,
        "serve": serve_like,
        "constant": torch.ones(tokens, hidden, device="cuda") * randn(tokens, 1),
        "alternating": alternating * (randn(tokens, 1).abs() + 0.1),
        "outlier": outlier,
        "subnormal": randn(tokens, hidden) * 1e-39,
        "underflow": randn(tokens, hidden) * 1e-19,
        "overflow": randn(tokens, hidden) * 1e25,
        "ties": mantissa.float() / 128 * torch.exp2(exponent.float()),
        "zeros": torch.zeros(tokens, hidden, device="cuda"),
    }
    weight = randn(hidden).to(torch.bfloat16)
    weight[::7] = -0.0  # the sign of a zero weight is part of the result
    weight[3::11] = 0.0
    return {name: x.to(torch.bfloat16) for name, x in cases.items()}, weight


@pytest.mark.parametrize("hidden", _AUTO_WIDTHS + _OTHER_WIDTHS)
def test_specialized_bits_equal_the_cute_dsl_kernel(hidden):
    """Every width of the auto table (and other widths of the explicit
    backend): the specialized kernel returns the incumbent CuTe DSL kernel's
    bits, for whole batches and for single rows."""
    _sm90_or_skip(dsl=True)
    tokens = serve._AUTO_MAX_TOKENS_BY_H.get(hidden, 64) + 1
    inputs, w = _bit_inputs(tokens, hidden)
    for name, x in inputs.items():
        ref = flashinfer.norm.rmsnorm(x, w, backend="cute-dsl")
        for rows in (tokens, tokens - 1, 3, 1):
            y = flashinfer.norm.rmsnorm(x[:rows], w, backend="specialized")
            assert _bits_equal(y, ref[:rows]), (name, rows)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 4 * len(inputs), stats


@pytest.mark.parametrize("enable_pdl", [None, False])
@pytest.mark.parametrize("hidden", _AUTO_WIDTHS)
def test_default_call_is_batch_invariant_across_the_auto_switch(hidden, enable_pdl):
    """backend="auto" serves T <= cap on the specialized kernel and T > cap
    on the incumbent: a row's output is bitwise the same on both sides of the
    switch, at any batch size."""
    _sm90_or_skip(dsl=True)
    cap = serve._AUTO_MAX_TOKENS_BY_H[hidden]
    inputs, w = _bit_inputs(cap + 1, hidden)
    for name, x in inputs.items():
        _reset_rmsnorm_serve_sm90_stats()
        beyond = flashinfer.norm.rmsnorm(x, w, enable_pdl=enable_pdl)
        assert _rmsnorm_serve_sm90_stats()["calls"] == 0  # the incumbent
        for rows in (cap, cap - 1, max(cap // 2, 1), 2, 1):
            y = flashinfer.norm.rmsnorm(x[:rows], w, enable_pdl=enable_pdl)
            assert _bits_equal(y, beyond[:rows]), (name, rows)
        stats = _rmsnorm_serve_sm90_stats()
        assert stats["backend_dispatches"]["specialized"] == 5, stats
        assert stats["calls"] == 5, stats


@pytest.mark.parametrize("enable_pdl", [None, False])
@pytest.mark.parametrize("hidden", [512, 2048, 6144])
def test_graph_replay_is_bitwise_the_incumbent_across_the_switch(hidden, enable_pdl):
    """The default call captured in a CUDA graph, behind another kernel and
    back to back, on both sides of the token cap: replays return the
    incumbent kernel's eager bits."""
    _sm90_or_skip(dsl=True)
    if hidden not in serve._AUTO_MAX_TOKENS_BY_H:
        pytest.skip("width not on the auto table")
    cap = serve._AUTO_MAX_TOKENS_BY_H[hidden]
    inputs, w = _bit_inputs(cap + 1, hidden)
    for rows, specialized in ((cap, 2), (cap + 1, 0)):
        x = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
        mid, out_a, out_b = (torch.empty_like(x) for _ in range(3))

        def body():
            torch.mul(x, 0.5, out=mid)  # another kernel writes the input
            flashinfer.norm.rmsnorm(mid, w, out=out_a, enable_pdl=enable_pdl)
            flashinfer.norm.rmsnorm(mid, w, out=out_b, enable_pdl=enable_pdl)

        x.copy_(inputs["normal"][:rows])
        body()  # warm: nothing compiles under capture
        torch.cuda.synchronize()
        _reset_rmsnorm_serve_sm90_stats()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        stats = _rmsnorm_serve_sm90_stats()
        assert stats["backend_dispatches"]["specialized"] == specialized, stats
        for name, values in inputs.items():
            x.copy_(values[:rows])
            out_a.zero_()
            out_b.zero_()
            graph.replay()
            torch.cuda.synchronize()
            ref = flashinfer.norm.rmsnorm(
                mid, w, backend="cute-dsl", enable_pdl=enable_pdl
            )
            assert _bits_equal(out_a, ref), (name, rows)
            assert _bits_equal(out_b, ref), (name, rows)


def test_plan_follows_the_incumbent_row_plan():
    """The sum of squares is accumulated by the incumbent's threads per row,
    in its order; the plan takes that from the incumbent kernel class, and
    the incumbent runs these widths as one CTA per row group (no cluster)."""
    _sm90_or_skip(dsl=True)
    import cutlass

    from flashinfer.norm.kernels.rmsnorm import RMSNormKernel

    for hidden in range(512, 6144 + 1, 8):
        vec, nv, threads, vpt, sum_threads, sum_vpt = serve._plan(hidden)
        incumbent = RMSNormKernel(cutlass.BFloat16, hidden, sm_version=90)
        assert incumbent.cluster_n == 1
        assert (vec, sum_threads) == (incumbent.vec_size, incumbent.threads_per_row)
        assert sum_vpt == incumbent.num_vec_blocks
        assert vec * nv == hidden and sum_threads in (32, 64)
        assert (sum_vpt - 1) * sum_threads < nv <= sum_vpt * sum_threads
        assert (vpt - 1) * threads < nv <= vpt * threads
        # the output pass is spread over more warps from H = 1800 (225
        # vectors, 8 for the first lane) to H = 3072 (the last one-warp sum)
        assert (threads != sum_threads) == (1800 <= hidden <= 3072)
        if threads != sum_threads:
            assert sum_threads == 32 and threads % 32 == 0 and vpt <= 2


def test_incompatible_captured_target_declines_specialized():
    _sm90_or_skip()
    env = dict(os.environ, CUTE_DSL_ARCH="sm_100a", FLASHINFER_USE_CUDA_NORM="0")
    script = textwrap.dedent(
        """\
        import sys
        from unittest.mock import patch

        import pytest
        import torch
        import flashinfer.norm as norm
        import importlib

        serve = importlib.import_module("flashinfer.norm.kernels.rmsnorm_serve_sm90")
        torch.cuda.set_device(int(sys.argv[1]))
        probe = norm._dsl_captured_arch
        if probe is None or probe() is None:
            sys.exit(77)  # This DSL installation has no captured-target probe.
        assert probe() == 'sm_100a'
        # Use an auto-admitted shape so this exercises the architecture refusal.
        x = torch.randn(4, 2048, dtype=torch.bfloat16, device='cuda')
        w = torch.randn(2048, dtype=x.dtype, device=x.device)
        xf = x.double()
        ref = (xf / (xf.square().mean(-1, keepdim=True) + 1e-6).sqrt() * w).to(x.dtype)
        with patch.object(serve, '_COMPILED') as cache:
            y = norm.rmsnorm(x, w)
            torch.testing.assert_close(y, ref, atol=0.01, rtol=0.02)
            assert serve._rmsnorm_serve_sm90_stats()['backend_dispatches'] == {
                'specialized': 0, 'cuda': 1, 'cute-dsl': 0,
            }
            with pytest.raises(ValueError, match='not binary-compatible'):
                norm.rmsnorm(x, w, backend='specialized')
            with pytest.raises(ValueError, match='not binary-compatible'):
                norm.rmsnorm(x, w, backend='cute-dsl')
            cache.get.assert_not_called()
        y = norm.rmsnorm(x, w, backend='cuda')
        torch.testing.assert_close(y, ref, atol=0.01, rtol=0.02)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(torch.cuda.current_device())], env=env
    )
    if result.returncode == 77:
        pytest.skip("installed DSL exposes no captured target")
    result.check_returncode()


def test_explicit_incumbent_backends_are_never_swapped():
    """backend="cuda"/"cute-dsl" on an allowlisted shape must never reach the
    specialized kernel, and each pins its own implementation."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=16, hidden=2048)
    for incumbent in ("cuda", "cute-dsl", "cuda"):
        flashinfer.norm.rmsnorm(x, w, backend=incumbent)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 0, stats
    assert stats["backend_dispatches"]["cuda"] == 2, stats
    assert stats["backend_dispatches"]["cute-dsl"] == 1, stats
    assert stats["calls"] == 3, stats


def test_auto_routes_on_allowlist_only():
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=32, hidden=2048)
    y = flashinfer.norm.rmsnorm(x, w)  # auto default
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 1, stats
    assert _matched(y, _ref(x, w)) >= 0.999
    # off-allowlist H (not a multiple of 8): the cheap pre-gate keeps auto
    # off the specialized dispatch entirely (not consulted, not counted)
    _reset_rmsnorm_serve_sm90_stats()
    x2, w2 = _case(tokens=8, hidden=516)
    y2 = flashinfer.norm.rmsnorm(x2, w2)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["calls"] == 0, stats
    assert stats["backend_dispatches"]["specialized"] == 0, stats
    assert _matched(y2, _ref(x2, w2)) >= 0.999
    # beyond the measured-win token cap: same — auto serves via the
    # incumbent path without consulting the specialized dispatch
    _reset_rmsnorm_serve_sm90_stats()
    x3, w3 = _case(tokens=1024, hidden=2048)
    y3 = flashinfer.norm.rmsnorm(x3, w3)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["calls"] == 0, stats
    assert stats["backend_dispatches"]["specialized"] == 0, stats
    assert _matched(y3, _ref(x3, w3)) >= 0.999


@pytest.mark.parametrize(
    "tokens,hidden,backend,specialized",
    [
        (1, 512, "auto", 1),
        (4, 512, "auto", 1),
        (64, 512, "auto", 1),
        (65, 512, "auto", 0),
        (128, 512, "auto", 0),
        (256, 512, "auto", 0),
        (512, 2048, "auto", 1),
        (513, 2048, "auto", 0),
        (256, 2056, "auto", 1),
        (257, 2056, "auto", 0),
        (512, 3072, "auto", 1),
        (513, 3072, "auto", 0),
        (256, 3080, "auto", 1),
        (257, 3080, "auto", 0),
        (512, 4352, "auto", 1),
        (256, 3840, "auto", 1),
        (257, 3840, "auto", 0),
        (256, 4608, "auto", 1),
        (257, 4608, "auto", 0),
        (256, 5888, "auto", 1),
        (257, 5888, "auto", 0),
        (512, 5888, "auto", 0),
        (256, 6136, "auto", 1),
        (512, 6136, "auto", 0),
        (64, 6144, "auto", 1),
        (65, 6144, "auto", 1),
        (512, 6144, "auto", 1),
        (513, 6144, "auto", 0),
        # measured widths left out, and widths never measured
        (1, 520, "auto", 0),
        (128, 520, "auto", 0),
        (1, 768, "auto", 0),
        (4, 768, "auto", 0),
        (4, 1024, "auto", 0),
        (4, 1536, "auto", 0),
        (4, 1792, "auto", 0),
        (1, 4096, "auto", 0),
        (4, 4096, "auto", 0),
        (4, 528, "auto", 0),
        (4, 4104, "auto", 0),
        (8192, 512, "auto", 0),
        (2048, 4096, "auto", 0),
        (4, 768, "specialized", 1),
        (8192, 512, "specialized", 1),
    ],
)
def test_token_routing_boundary(tokens, hidden, backend, specialized):
    _sm90_or_skip(dsl=bool(specialized))
    x, w = _case(tokens=tokens, hidden=hidden)
    y = flashinfer.norm.rmsnorm(x, w, backend=backend)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["calls"] == specialized, stats  # auto misses bypass the census
    assert stats["backend_dispatches"]["specialized"] == specialized, stats
    torch.testing.assert_close(y, _ref(x, w), atol=0.01, rtol=0.02)


def test_explicit_specialized_off_envelope_raises():
    _sm90_or_skip()
    x, w = _case(tokens=4, hidden=516)  # H off the envelope
    with pytest.raises(ValueError, match="never falls back"):
        flashinfer.norm.rmsnorm(x, w, backend="specialized")
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 0, stats
    assert any("off the allowlist" in r for r in stats["fallback_reasons"]), stats
    # the same call under auto is served by the incumbent path
    assert _matched(flashinfer.norm.rmsnorm(x, w), _ref(x, w)) >= 0.999


@pytest.mark.parametrize("env,value", [(DISABLE_ENV, "1"), (ALIAS_ENV, "0")])
def test_kill_switch_and_deprecated_alias_force_incumbent(env, value, monkeypatch):
    _sm90_or_skip()
    x, w = _case()
    monkeypatch.setenv(env, value)
    y = flashinfer.norm.rmsnorm(x, w, backend="auto")
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 0, stats
    if flashinfer.norm._USE_CUDA_NORM:
        assert stats["calls"] == 0 and not stats["fallback_reasons"], stats
    else:
        assert stats["calls"] == 1, stats
        assert stats["fallback_reasons"] == {"auto: kill switch": 1}, stats
    assert _matched(y, _ref(x, w)) >= 0.999
    # explicit "specialized" under the kill switch raises (never falls back)
    with pytest.raises(ValueError, match="kill switch"):
        flashinfer.norm.rmsnorm(x, w, backend="specialized")


def test_in_place_is_supported():
    """The kernel is one CTA per row with register staging, so exact
    out-is-input aliasing stays on the specialized path and is correct."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=16, hidden=2048)
    ref = _ref(x, w)
    y = flashinfer.norm.rmsnorm(x, w, out=x, backend="specialized")
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 1, stats
    assert y.data_ptr() == x.data_ptr()
    assert _matched(y, ref) >= 0.999


def test_stats_census_sums_to_calls(monkeypatch):
    """Every call that reaches the backend surface is attributed exactly
    once: served calls to a backend, and an explicit "specialized" call the
    guard refuses to a recorded refusal (it raises — an explicitly selected
    backend never falls back): calls == specialized + cuda + cute-dsl +
    explicit refusals."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=16, hidden=2048)
    flashinfer.norm.rmsnorm(x, w, backend="specialized")  # specialized
    flashinfer.norm.rmsnorm(x, w, backend="cute-dsl")  # explicit incumbent
    x2, w2 = _case(tokens=8, hidden=516)
    with pytest.raises(ValueError, match="never falls back"):
        flashinfer.norm.rmsnorm(x2, w2, backend="specialized")  # refusal
    monkeypatch.setenv(DISABLE_ENV, "1")
    flashinfer.norm.rmsnorm(x, w)  # kill-switch fallback under auto
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["calls"] == 4, stats
    refusals = sum(
        n
        for reason, n in stats["fallback_reasons"].items()
        if reason.startswith("specialized:")
    )
    assert refusals == 1, stats
    assert (
        stats["backend_dispatches"]["specialized"]
        + stats["backend_dispatches"]["cuda"]
        + stats["backend_dispatches"]["cute-dsl"]
        + refusals
        == stats["calls"]
    ), stats


def test_use_cuda_norm_env_still_pins_legacy_cuda_kernels(monkeypatch):
    """FLASHINFER_USE_CUDA_NORM=1 keeps its pre-existing meaning under
    backend="auto": the legacy CUDA JIT norm kernels serve the call and the
    specialized dispatch is not consulted."""
    _sm90_or_skip()
    monkeypatch.setattr(flashinfer.norm, "_USE_CUDA_NORM", True)
    x, w = _case(tokens=16, hidden=2048)  # on the auto allowlist
    y = flashinfer.norm.rmsnorm(x, w)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["calls"] == 0, stats
    assert stats["backend_dispatches"]["specialized"] == 0, stats
    assert _matched(y, _ref(x, w)) >= 0.999


def test_weight_overlapping_out_is_declined():
    """weight sharing storage with out is a read/write race for the
    specialized kernel (each row's CTA reads the full weight row while other
    rows write out), so the specialized path never runs such a call: explicit
    "specialized" raises, auto declines to the incumbent dispatch."""
    _sm90_or_skip()
    x, w = _case(tokens=16, hidden=2048)
    out = torch.empty_like(x)
    out[0] = w  # the overlapping "weight" view is out's first row
    with pytest.raises(ValueError, match="never falls back"):
        flashinfer.norm.rmsnorm(x, out[0], out=out, backend="specialized")
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 0, stats
    assert any("weight overlaps out" in r for r in stats["fallback_reasons"]), stats


def test_manifest_policy_loaded_once(tmp_path, monkeypatch):
    table = json.loads(
        resources.files("flashinfer").joinpath(serve._DISPATCH_FILE).read_text()
    )
    env = table["ops"]["rmsnorm_serve"]["envelope"]
    env.update(
        auto_max_tokens_by_hidden={
            "1024": 4,  # below the file's band
            "2048": 2,
            "2056": 4,  # off the file's step
            "4096": 4,  # measured, but not a compiled-in width
            "4104": 4,  # never measured
            "4352": 1024,  # above the compiled-in cap
            "6144": 7,
        }
    )
    env["hidden_band"].update(min=2048, max=6144, multiple_of=256)
    path = tmp_path / serve._DISPATCH_FILE
    path.write_text(json.dumps(table))
    monkeypatch.setattr(resources, "files", lambda package: tmp_path)
    monkeypatch.delattr(serve, "_DISPATCH_TABLE", raising=False)
    p = _dispatch_table()
    # the package data narrows, never widens, the compiled-in envelope
    assert p == {2048: 2, 4352: 512, 6144: 7}
    path.write_text("{}")
    assert _dispatch_table() is p
    monkeypatch.delattr(serve, "_DISPATCH_TABLE")
    assert _dispatch_table() is None
    for op_patch in (
        {"dtype": "float16"},
        {"input_dim": 3},
        {"compute_capability": [9, False]},
    ):
        op = table["ops"]["rmsnorm_serve"]
        path.write_text(
            json.dumps({**table, "ops": {"rmsnorm_serve": {**op, **op_patch}}})
        )
        monkeypatch.delattr(serve, "_DISPATCH_TABLE")
        assert _dispatch_table() is None


def test_manifest_narrows_auto_only(monkeypatch):
    _sm90_or_skip(dsl=True)
    monkeypatch.setattr(serve, "_DISPATCH_TABLE", {2048: 1})
    x, w = _case(tokens=2)
    out = torch.empty_like(x)
    assert not serve.try_rmsnorm_serve_sm90(out, x, w, 1e-6)
    assert _rmsnorm_serve_sm90_stats()["fallback_reasons"] == {
        "auto: outside dispatch allowlist": 1
    }
    assert serve.try_rmsnorm_serve_sm90(out, x, w, 1e-6, "specialized")
    torch.testing.assert_close(out, _ref(x, w), atol=0.01, rtol=0.02)


def test_auto_build_cooldown(monkeypatch):
    _sm90_or_skip(dsl=True)
    monkeypatch.setattr(serve, "_RETRY_AT", {})
    clock = [100.0]
    monkeypatch.setattr(serve, "monotonic", lambda: clock[0])
    launch = Mock()
    build = Mock(side_effect=[RuntimeError("build sentinel"), launch, launch])
    monkeypatch.setattr(serve, "_COMPILED", {})
    monkeypatch.setattr(serve, "_build", build)
    x, w = _case(tokens=2)
    args = (torch.empty_like(x), x, w, 1e-6)
    monkeypatch.setattr(serve, "_capturing_on", lambda device: True)
    assert not serve.try_rmsnorm_serve_sm90(*args)
    assert not serve._RETRY_AT and not build.called
    monkeypatch.setattr(serve, "_capturing_on", lambda device: False)
    assert not serve.try_rmsnorm_serve_sm90(*args)
    assert not serve.try_rmsnorm_serve_sm90(*args)
    assert build.call_count == 1 and not launch.called
    assert _rmsnorm_serve_sm90_stats()["fallback_reasons"] == {
        "auto: kernel uncompiled under capture": 1,
        "auto: JIT build failed": 1,
        "auto: JIT build cooldown": 1,
    }
    # the cooldown is per (H, dtype, PDL mode): another width still builds
    other, weight = _case(tokens=2, hidden=3072)
    assert serve.try_rmsnorm_serve_sm90(torch.empty_like(other), other, weight, 1e-6)
    # an explicit pin retries at once and raises on a failed build
    build.side_effect = [RuntimeError("build sentinel"), launch]
    with pytest.raises(ValueError, match="JIT build failed"):
        serve.try_rmsnorm_serve_sm90(*args, "specialized")
    clock[0] += serve._BUILD_BACKOFF + 1
    assert serve.try_rmsnorm_serve_sm90(*args)
    assert build.call_count == 4
    assert not serve._RETRY_AT


@pytest.mark.parametrize("route", ["specialized", "cuda", "cute-dsl", "auto"])
def test_failed_submission_not_attributed(monkeypatch, route):
    _sm90_or_skip(dsl=True)
    if route == "auto":
        monkeypatch.setenv(DISABLE_ENV, "1")
    failure = RuntimeError("launch sentinel")
    specialist = Mock(side_effect=failure)
    incumbent = Mock(side_effect=failure)
    x, w = _case(tokens=2)
    monkeypatch.setattr(
        serve,
        "_COMPILED",
        {(2048, torch.bfloat16, pdl): specialist for pdl in (False, True)},
    )
    monkeypatch.setattr(
        flashinfer.norm, "get_norm_module", lambda: Mock(rmsnorm=incumbent)
    )
    monkeypatch.setattr(flashinfer.norm, "rmsnorm_cute", incumbent)
    with pytest.raises(RuntimeError, match="launch sentinel"):
        flashinfer.norm.rmsnorm(
            x, w, backend=route, enable_pdl=None if route == "auto" else False
        )
    assert specialist.call_count == int(route == "specialized")
    assert incumbent.call_count == int(route != "specialized")
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["calls"] == 0
    assert not any(stats["backend_dispatches"].values())
    assert stats["fallback_reasons"] == (
        {"auto: kill switch": 1} if route == "auto" else {}
    )


def test_single_row_strides():
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=1)
    x = x.as_strided(x.shape, (1, 1))
    out = torch.empty_strided(x.shape, (1, 1), device=x.device, dtype=x.dtype)
    assert x.is_contiguous() and out.is_contiguous()
    flashinfer.norm.rmsnorm(x, w, out=out, backend="specialized")
    assert _rmsnorm_serve_sm90_stats()["backend_dispatches"]["specialized"] == 1
    torch.testing.assert_close(out, _ref(x, w), atol=0.01, rtol=0.02)


# --------------------------------------------------------------------------
# Programmatic dependent launch: enable_pdl is honoured like on the incumbent
# --------------------------------------------------------------------------


def _record_specialized_launches(monkeypatch, hidden):
    """Compile both launch modes of ``hidden``, then wrap them so a test sees
    which (H, dtype, PDL mode) kernel each call launched."""
    x, w = _case(tokens=2, hidden=hidden)
    for enable_pdl in (None, False):
        flashinfer.norm.rmsnorm(x, w, backend="specialized", enable_pdl=enable_pdl)
    launched = []

    def recording(key, fn):
        def launch(*args):
            launched.append(key)
            return fn(*args)

        return launch

    wrapped = {key: recording(key, fn) for key, fn in serve._COMPILED.items()}
    monkeypatch.setattr(serve, "_COMPILED", wrapped)
    _reset_rmsnorm_serve_sm90_stats()
    return launched


@pytest.mark.parametrize("backend", ["auto", "specialized"])
@pytest.mark.parametrize(
    "enable_pdl,launched_with_pdl", [(None, True), (True, True), (False, False)]
)
def test_enable_pdl_selects_the_launch_mode(
    monkeypatch, backend, enable_pdl, launched_with_pdl
):
    """None and True launch the specialized kernel with PDL, False without,
    under auto and under the explicit pin; the route does not depend on it."""
    _sm90_or_skip(dsl=True)
    launched = _record_specialized_launches(monkeypatch, 2048)
    x, w = _case(tokens=4, hidden=2048)
    y = flashinfer.norm.rmsnorm(x, w, backend=backend, enable_pdl=enable_pdl)
    assert launched == [(2048, torch.bfloat16, launched_with_pdl)]
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 1, stats
    assert not stats["fallback_reasons"], stats
    torch.testing.assert_close(y, _ref(x, w), atol=0.01, rtol=0.02)


@pytest.mark.parametrize(
    "tokens,hidden",
    [(64, 2048), (2, 2048), (16, 512), (8, 520), (64, 6144), (65, 6144), (256, 768)],
)
def test_pdl_on_and_off_match_reference_and_each_other(tokens, hidden):
    """The two launch modes share their arithmetic: same bits, both within
    tolerance of the reference."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=tokens, hidden=hidden)
    outs = {
        enable_pdl: flashinfer.norm.rmsnorm(
            x, w, backend="specialized", enable_pdl=enable_pdl
        )
        for enable_pdl in (None, True, False)
    }
    assert _rmsnorm_serve_sm90_stats()["backend_dispatches"]["specialized"] == 3
    ref = _ref(x, w)
    for y in outs.values():
        assert _matched(y, ref) >= 0.999
    assert torch.equal(outs[None], outs[True])
    assert torch.equal(outs[None], outs[False])


def _capture_on_side_stream(body):
    """Capture ``body`` with the driver API and return the graph handle (the
    caller destroys it), so its nodes and edges can be inspected."""
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        checkCudaErrors(
            driver.cuStreamBeginCapture(
                side.cuda_stream,
                driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_GLOBAL,
            )
        )
        try:
            body()
        finally:
            graph = checkCudaErrors(driver.cuStreamEndCapture(side.cuda_stream))
    return graph


class _EdgeData(ctypes.Structure):
    """``CUgraphEdgeData``."""

    _fields_ = [
        ("from_port", ctypes.c_ubyte),
        ("to_port", ctypes.c_ubyte),
        ("type", ctypes.c_ubyte),
        ("reserved", ctypes.c_ubyte * 5),
    ]


def _graph_edge_data(graph, capacity=8):
    """``(from_port, to_port, type)`` of every edge of ``graph``, or ``None``
    where the driver library cannot be asked.

    The driver's ``cuGraphGetEdges_v2`` is called directly. The Python
    bindings cannot be used for this: their edge-data query is named
    ``cuGraphGetEdges_v2`` in cuda-bindings 12.x and ``cuGraphGetEdges`` in
    13.x (where the 12.x query without edge data is gone), and in both
    12.9.4 and 13.0.3 the edge data they return is not what the driver
    wrote."""
    try:
        library = ctypes.CDLL(
            "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        )
        query = library.cuGraphGetEdges_v2
    except (OSError, AttributeError):
        return None
    query.restype = ctypes.c_int
    query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_EdgeData),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    sources = (ctypes.c_void_p * capacity)()
    targets = (ctypes.c_void_p * capacity)()
    data = (_EdgeData * capacity)()
    count = ctypes.c_size_t(capacity)
    status = query(int(graph), sources, targets, data, ctypes.byref(count))
    assert status == 0, f"cuGraphGetEdges_v2 returned {status}"
    assert count.value <= capacity
    return [(e.from_port, e.to_port, e.type) for e in data[: count.value]]


@pytest.mark.parametrize("backend", ["auto", "specialized"])
@pytest.mark.parametrize(
    "enable_pdl,programmatic", [(None, True), (True, True), (False, False)]
)
def test_captured_launch_carries_the_pdl_attribute(backend, enable_pdl, programmatic):
    """What a CUDA graph records for the launch itself. Two calls back to
    back give two kernel nodes and one edge: launched with programmatic
    stream serialization, the second node's dependency on the first is a
    programmatic one, leaving the first node's programmatic port; a plain
    launch leaves a default edge. Fails if the kernel is launched without
    ``use_pdl``."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=4, hidden=2048)
    mid, out = torch.empty_like(x), torch.empty_like(x)

    def body():
        flashinfer.norm.rmsnorm(x, w, out=mid, backend=backend, enable_pdl=enable_pdl)
        flashinfer.norm.rmsnorm(mid, w, out=out, backend=backend, enable_pdl=enable_pdl)

    body()  # warm: nothing compiles under capture
    torch.cuda.synchronize()
    _reset_rmsnorm_serve_sm90_stats()
    graph = _capture_on_side_stream(body)
    try:
        stats = _rmsnorm_serve_sm90_stats()
        assert stats["backend_dispatches"]["specialized"] == 2, stats
        nodes, count = checkCudaErrors(driver.cuGraphGetNodes(graph, 4))
        assert count == 2
        assert all(
            checkCudaErrors(driver.cuGraphNodeGetType(node))
            == driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
            for node in nodes[:count]
        )
        edges = _graph_edge_data(graph)
        if edges is not None:
            dependency = driver.CUgraphDependencyType
            expected = (
                (
                    driver.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
                    driver.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT,
                    int(dependency.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC),
                )
                if programmatic
                else (
                    driver.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT,
                    driver.CU_GRAPH_KERNEL_NODE_PORT_DEFAULT,
                    int(dependency.CU_GRAPH_DEPENDENCY_TYPE_DEFAULT),
                )
            )
            assert edges == [expected], edges
        elif hasattr(driver, "cuGraphGetEdges_v2"):
            # The driver library could not be queried directly. On bindings
            # that keep the query without edge data apart from the one with
            # it, the former refuses to report a non-default edge.
            status = driver.cuGraphGetEdges(graph, 4)[0]
            assert status == (
                driver.CUresult.CUDA_ERROR_LOSSY_QUERY
                if programmatic
                else driver.CUresult.CUDA_SUCCESS
            ), status
        else:
            pytest.skip("no query on this setup tells the edge types apart")
    finally:
        checkCudaErrors(driver.cuGraphDestroy(graph))


@pytest.mark.parametrize("hidden", [512, 520, 1800, 2048, 6136, 6144])
def test_pdl_build_waits_on_entry_and_releases_after_the_last_store(
    monkeypatch, tmp_path, hidden
):
    """The device code of the two launch modes, read from the PTX the DSL
    emits: the PDL build has exactly one ``griddepcontrol.wait``, ahead of
    the first global load, and exactly one
    ``griddepcontrol.launch_dependents``, behind the last global store; the
    plain build has neither. Fails if the entry wait or the completion
    trigger is removed or moved, which no output comparison can show for the
    trigger (without it the dependents are released when the kernel exits,
    with the same results)."""
    _sm90_or_skip(dsl=True)
    compile_ = serve.cute.compile

    def keep_ptx(*args, options="", **kwargs):
        kept = f"{options} --keep-ptx --dump-dir {shlex.quote(str(tmp_path))}"
        return compile_(*args, options=kept, **kwargs)

    monkeypatch.setattr(serve.cute, "compile", keep_ptx)
    for pdl in (True, False):
        ptx = serve._build(hidden, torch.bfloat16, pdl).__ptx__
        assert ptx, "the DSL returned no PTX for --keep-ptx"
        lines = ptx.splitlines()

        def at(instruction):
            return [i for i, line in enumerate(lines) if instruction in line]

        waits = at("griddepcontrol.wait")
        triggers = at("griddepcontrol.launch_dependents")
        loads, stores = at("ld.global"), at("st.global")
        assert loads and stores
        if pdl:
            assert len(waits) == 1 and len(triggers) == 1, (waits, triggers)
            assert waits[0] < loads[0], (waits, loads[0])
            assert triggers[0] > stores[-1], (triggers, stores[-1])
        else:
            assert not waits and not triggers, (waits, triggers)


@pytest.mark.parametrize("hidden", [512, 2048, 6144])
def test_pdl_launch_reads_its_input_after_a_running_producer(hidden):
    """A producer that releases its dependents on entry, spins and only then
    writes two elements of the input: launched with PDL right behind it, the
    kernel starts while the producer still runs and must wait before its
    first read, or row 0 is normalized with the stale elements."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=64, hidden=hidden)
    expected = flashinfer.norm.rmsnorm(x, w, backend="specialized", enable_pdl=True)
    # late_store takes an int32 destination: the first two bf16 elements.
    words = x.view(torch.int32)[0]
    final = int(words[0].item())
    stale = int(
        torch.tensor([512.0, -512.0], dtype=torch.bfloat16).view(torch.int32).item()
    )
    assert stale != final
    # Warm the producer so the store below does not overlap first-use loading.
    late_store(words[:1], final)
    torch.cuda.synchronize()

    words[0] = stale
    late_store(words[:1], final)
    y = flashinfer.norm.rmsnorm(x, w, backend="specialized", enable_pdl=True)
    torch.cuda.synchronize()
    assert int(words[0].item()) == final
    assert _bits_equal(y, expected)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_explicit_pdl_reaches_the_pinned_incumbent(monkeypatch, enable_pdl):
    _sm90_or_skip()
    monkeypatch.setattr(flashinfer.norm, "device_support_pdl", lambda device: True)
    module = Mock()
    monkeypatch.setattr(flashinfer.norm, "get_norm_module", lambda: module)
    x, w = _case(tokens=4)
    flashinfer.norm.rmsnorm(x, w, backend="cuda", enable_pdl=enable_pdl)
    module.rmsnorm.assert_called_once()
    assert module.rmsnorm.call_args.args[-1] is enable_pdl
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"] == {"specialized": 0, "cuda": 1, "cute-dsl": 0}


# --------------------------------------------------------------------------
# CUDA graphs: launches queued back to back, with and without PDL neighbours
# --------------------------------------------------------------------------

_GRAPH_DEPTH = 8


def _replay_matches_eager(body, x, replays=6):
    """Capture ``body`` (which reads ``x`` and returns its result tensor),
    then check every replay bitwise against the same calls run eagerly on
    the same, freshly changed, input."""
    body()  # warm: nothing compiles under capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = body()
    for _ in range(replays):
        x.copy_((torch.randn_like(x, dtype=torch.float32) * 2.0).to(x.dtype))
        start = x.clone()
        graph.replay()
        torch.cuda.synchronize()
        got = result.clone()
        x.copy_(start)
        expected = body().clone()
        torch.cuda.synchronize()
        assert torch.equal(got, expected)


@pytest.mark.parametrize("enable_pdl", [None, False])
@pytest.mark.parametrize("backend", ["auto", "specialized"])
@pytest.mark.parametrize(
    "tokens,hidden", [(256, 3080), (4, 512), (512, 2048), (64, 6144)]
)
def test_graph_of_back_to_back_calls_matches_eager(tokens, hidden, backend, enable_pdl):
    """A chain of calls in one graph, each reading the previous call's
    output: with PDL every kernel must wait for its predecessor before its
    first read. Replays are bitwise equal to eager execution."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=tokens, hidden=hidden)
    bufs = [torch.empty_like(x) for _ in range(_GRAPH_DEPTH)]

    def body():
        src = x
        for dst in bufs:
            flashinfer.norm.rmsnorm(
                src, w, out=dst, backend=backend, enable_pdl=enable_pdl
            )
            src = dst
        return src

    body()
    _reset_rmsnorm_serve_sm90_stats()
    _replay_matches_eager(body, x, replays=4)
    stats = _rmsnorm_serve_sm90_stats()
    # warm + capture + one eager run per replay, every call on the kernel
    assert stats["backend_dispatches"]["specialized"] == _GRAPH_DEPTH * 6, stats
    assert not stats["fallback_reasons"], stats


def test_graph_capture_follows_the_auto_envelope():
    """Capture changes nothing about routing: a cell auto admits is captured
    on the specialized kernel, one it does not admit (H=512 at T=128, where
    it only ties with the incumbent when replayed back to back) on the
    incumbent."""
    _sm90_or_skip(dsl=True)
    for tokens, specialized in ((64, 4), (128, 0)):
        x, w = _case(tokens=tokens, hidden=512)
        out = torch.empty_like(x)
        flashinfer.norm.rmsnorm(x, w, out=out)  # warm
        torch.cuda.synchronize()
        _reset_rmsnorm_serve_sm90_stats()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(4):
                flashinfer.norm.rmsnorm(x, w, out=out)
        stats = _rmsnorm_serve_sm90_stats()
        assert stats["backend_dispatches"]["specialized"] == specialized, stats
        assert stats["calls"] == specialized, stats
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, _ref(x, w), atol=0.01, rtol=0.02)


@pytest.mark.parametrize("enable_pdl", [None, False])
def test_graph_of_in_place_back_to_back_calls_matches_eager(enable_pdl):
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=256, hidden=2048)
    work = torch.empty_like(x)

    def body():
        work.copy_(x)
        for _ in range(_GRAPH_DEPTH):
            flashinfer.norm.rmsnorm(work, w, out=work, enable_pdl=enable_pdl)
        return work

    body()
    _reset_rmsnorm_serve_sm90_stats()
    _replay_matches_eager(body, x)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == _GRAPH_DEPTH * 8, stats


@pytest.mark.parametrize("neighbour", ["pdl", "plain"])
@pytest.mark.parametrize("enable_pdl", [None, False])
def test_graph_with_predecessor_and_successor_matches_eager(neighbour, enable_pdl):
    """The specialized kernel between two other kernels in one graph: a
    PDL-launched incumbent rmsnorm on each side (it writes the specialized
    call's input and reads its output), or plain non-PDL torch kernels."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=256, hidden=2048)
    a, b, c = (torch.empty_like(x) for _ in range(3))

    def other(src, dst):
        if neighbour == "pdl":
            flashinfer.norm.rmsnorm(
                src, w, out=dst, backend="cute-dsl", enable_pdl=True
            )
        else:
            torch.mul(src, 0.5, out=dst)

    def body():
        other(x, a)
        flashinfer.norm.rmsnorm(a, w, out=b, enable_pdl=enable_pdl)
        other(b, c)
        return c

    body()
    _reset_rmsnorm_serve_sm90_stats()
    _replay_matches_eager(body, x)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"]["specialized"] == 8, stats
    torch.testing.assert_close(
        b, _ref(a, w), atol=0.01, rtol=0.02
    )  # the specialized link itself


# --------------------------------------------------------------------------
# autotune(True): rmsnorm has no tactics, every backend serves inside it
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", RMSNORM_BACKENDS)
def test_every_backend_serves_under_autotune(backend):
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=4, hidden=2048)
    expected = backend if backend in ("cuda", "cute-dsl") else "specialized"
    with autotune(True):
        from flashinfer.autotuner import AutoTuner

        assert AutoTuner.get().is_tuning_mode
        y = flashinfer.norm.rmsnorm(x, w, backend=backend)
        y_out = flashinfer.norm.rmsnorm(x, w, out=torch.empty_like(x), backend=backend)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["backend_dispatches"][expected] == 2, stats
    assert stats["calls"] == 2 and not stats["fallback_reasons"], stats
    torch.testing.assert_close(y, _ref(x, w), atol=0.01, rtol=0.02)
    assert torch.equal(y, y_out)
    # and the same call outside the context gives the same bits
    assert torch.equal(y, flashinfer.norm.rmsnorm(x, w, backend=backend))


# --------------------------------------------------------------------------
# Decisions resolved once (per process / per device) vs read per call
# --------------------------------------------------------------------------


def test_kill_switch_values_read_per_call(monkeypatch):
    """GPU-free: the documented contract is that both kill envs are read on
    every call."""
    assert not serve._disabled()
    for env, value, disabled in [
        (DISABLE_ENV, "1", True),
        (DISABLE_ENV, "true", True),
        (DISABLE_ENV, " 1 ", True),
        (DISABLE_ENV, "0", False),
        (DISABLE_ENV, "", False),
        (ALIAS_ENV, "0", True),
        (ALIAS_ENV, "OFF", True),
        (ALIAS_ENV, "disabled", True),
        (ALIAS_ENV, "1", False),
        (ALIAS_ENV, "cuda", False),  # no longer selects anything
        (ALIAS_ENV, "", False),
    ]:
        monkeypatch.setenv(env, value)
        assert serve._disabled() is disabled, (env, value)
        monkeypatch.delenv(env)
        assert not serve._disabled(), (env, value)
    monkeypatch.setenv(DISABLE_ENV, "0")
    monkeypatch.setenv(ALIAS_ENV, "0")
    assert serve._disabled()


def test_kill_switch_honoured_after_set_and_clear_on_warm_path(monkeypatch):
    """The switch still flips a warm admitted call both ways, per call."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=4, hidden=2048)
    ref = _ref(x, w)

    def served_by_specialized():
        _reset_rmsnorm_serve_sm90_stats()
        y = flashinfer.norm.rmsnorm(x, w)
        torch.testing.assert_close(y, ref, atol=0.01, rtol=0.02)
        return _rmsnorm_serve_sm90_stats()["backend_dispatches"]["specialized"] == 1

    assert served_by_specialized()
    assert served_by_specialized()  # warm
    for env, value in [(DISABLE_ENV, "1"), (ALIAS_ENV, "0")]:
        os.environ[env] = value  # set mid-process, not through a fixture
        try:
            assert not served_by_specialized()
            assert _rmsnorm_serve_sm90_stats()["fallback_reasons"] == {
                "auto: kill switch": 1
            }
            with pytest.raises(ValueError, match="kill switch"):
                flashinfer.norm.rmsnorm(x, w, backend="specialized")
        finally:
            del os.environ[env]
        assert served_by_specialized()
    monkeypatch.setenv(DISABLE_ENV, "0")
    assert served_by_specialized()


def test_warm_admitted_call_pays_only_tensor_checks(monkeypatch):
    """After the first call the process- and device-level decisions are not
    re-resolved: a warm admitted default call makes no capability query, no
    captured-target probe and no incumbent routing; the kill switch is the
    only thing still read per call."""
    _sm90_or_skip(dsl=True)
    x, w = _case(tokens=4, hidden=2048)
    monkeypatch.setattr(serve, "_CUTE_ARCH_REASON", serve._UNRESOLVED)
    probe = Mock(wraps=flashinfer.norm._cute_dsl_norm_arch_unavailable)
    monkeypatch.setattr(flashinfer.norm, "_cute_dsl_norm_arch_unavailable", probe)
    for _ in range(3):
        flashinfer.norm.rmsnorm(x, w)
    assert probe.call_count == 1  # resolved on the first call only
    assert flashinfer.norm._RMSNORM_SERVE_AUTO is _dispatch_table()
    forbidden = Mock(side_effect=AssertionError("re-resolved on a warm call"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", forbidden)
    monkeypatch.setattr(flashinfer.norm, "_cute_dsl_norm_arch_unavailable", forbidden)
    monkeypatch.setattr(flashinfer.norm, "_use_cuda_norm", forbidden)
    monkeypatch.setattr(flashinfer.norm, "device_support_pdl", forbidden)
    environ_get = os.environ.get
    switch_reads = []

    def counting_get(name, default=None):
        if name in (DISABLE_ENV, ALIAS_ENV):
            switch_reads.append(name)
        return environ_get(name, default)

    monkeypatch.setattr(os.environ, "get", counting_get, raising=False)
    _reset_rmsnorm_serve_sm90_stats()
    y = flashinfer.norm.rmsnorm(x, w)
    monkeypatch.undo()
    assert not forbidden.called
    assert switch_reads == [DISABLE_ENV, ALIAS_ENV]
    torch.testing.assert_close(y, _ref(x, w), atol=0.01, rtol=0.02)
    assert _rmsnorm_serve_sm90_stats()["backend_dispatches"]["specialized"] == 1


def test_process_flag_is_resolved_on_first_cuda_call_only(monkeypatch):
    """GPU-free: the process-level auto table is undecided until a CUDA call
    (CUDA must be initialized to enumerate devices), then fixed."""
    caps = Mock(return_value={})
    monkeypatch.setattr(flashinfer.norm, "_RMSNORM_SERVE_AUTO", None)
    monkeypatch.setattr(flashinfer.norm, "_rmsnorm_serve_auto_caps", caps)
    cpu = torch.zeros((1, 8))
    assert flashinfer.norm._resolve_rmsnorm_serve_auto(cpu) == {}
    assert flashinfer.norm._RMSNORM_SERVE_AUTO is None and not caps.called
    gpu = Mock(device=torch.device("cuda", 0))
    assert flashinfer.norm._resolve_rmsnorm_serve_auto(gpu) == {}
    assert flashinfer.norm._RMSNORM_SERVE_AUTO == {}
    caps.assert_called_once_with()


def test_auto_caps_empty_without_an_sm90_device(monkeypatch):
    devices = {0: (8, 9), 1: (9, 0), 2: (12, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: devices[d.index])
    for count, present in [(0, False), (1, False), (2, True), (3, True)]:
        monkeypatch.setattr(serve, "_SM90_DEVICE_CACHE", {})
        monkeypatch.setattr(torch.cuda, "device_count", lambda count=count: count)
        caps = serve.rmsnorm_serve_auto_caps()
        assert caps == (_dispatch_table() if present else {})
    # no dispatch table: nothing to route, whatever the devices are
    monkeypatch.setattr(serve, "_DISPATCH_TABLE", None)
    assert serve.rmsnorm_serve_auto_caps() == {}


@pytest.mark.parametrize("enable_pdl", [None, True, False])
def test_no_sm90_process_reads_no_tensor_attribute_before_incumbent(
    monkeypatch, enable_pdl
):
    """GPU-free: once the process table is empty, a default call goes
    straight to the incumbent routing — the specialized dispatch is not
    consulted and no tensor attribute is read for it (the mock input has no
    dtype or shape; device is the incumbent's own read) — and nothing is
    attributed afterwards. The empty table is the only thing that keeps the
    call off the dispatch: it holds for every ``enable_pdl`` value, the
    default ``None`` included."""
    gate = Mock(side_effect=AssertionError("specialized dispatch consulted"))
    record = Mock(side_effect=AssertionError("attributed"))
    launch = Mock()
    x = Mock(spec=["device", "dim"])
    out, w = Mock(spec=[]), Mock(spec=[])

    def route(device):
        x.dim.assert_not_called()
        return True

    monkeypatch.setattr(flashinfer.norm, "_RMSNORM_SERVE_AUTO", {})
    monkeypatch.setattr(flashinfer.norm, "_rmsnorm_serve_device_eligible", gate)
    monkeypatch.setattr(flashinfer.norm, "_try_rmsnorm_serve_sm90", gate)
    monkeypatch.setattr(flashinfer.norm, "_record_rmsnorm_incumbent", record)
    monkeypatch.setattr(flashinfer.norm, "_use_cuda_norm", Mock(side_effect=route))
    monkeypatch.setattr(flashinfer.norm, "get_norm_module", lambda: launch)
    monkeypatch.setattr(flashinfer.norm, "device_support_pdl", lambda device: True)
    flashinfer.norm._rmsnorm_impl(out, x, w, 1e-6, enable_pdl)
    launch.rmsnorm.assert_called_once_with(out, x, w, 1e-6, enable_pdl is not False)
    assert not gate.called and not record.called


@pytest.mark.parametrize("enable_pdl", [None, True, False])
def test_populated_process_table_consults_the_dispatch(monkeypatch, enable_pdl):
    """GPU-free counterpart: with a populated process table the same call
    does reach the specialized dispatch, for every ``enable_pdl`` value; a
    width that is not in the table leaves after the one lookup, before the
    dtype or the device is read."""
    served = Mock(return_value=True)
    eligible = Mock(return_value=True)
    monkeypatch.setattr(flashinfer.norm, "_RMSNORM_SERVE_AUTO", {2048: 512})
    monkeypatch.setattr(flashinfer.norm, "_USE_CUDA_NORM", False)
    monkeypatch.setattr(flashinfer.norm, "_rmsnorm_serve_device_eligible", eligible)
    monkeypatch.setattr(flashinfer.norm, "_try_rmsnorm_serve_sm90", served)
    x = Mock(spec=["shape", "dtype", "device"])
    x.shape, x.dtype = torch.Size((4, 2048)), torch.bfloat16
    out, w = Mock(spec=[]), Mock(spec=[])
    flashinfer.norm._rmsnorm_impl(out, x, w, 1e-6, enable_pdl)
    served.assert_called_once_with(out, x, w, 1e-6, "auto", enable_pdl)
    eligible.assert_called_once_with(x.device)

    # a width that misses the table: only the shape is read before the
    # incumbent's own routing
    served.reset_mock()
    eligible.reset_mock()
    launch = Mock()
    miss = Mock(spec=["shape", "device"])
    miss.shape = torch.Size((4, 8192))
    monkeypatch.setattr(flashinfer.norm, "_use_cuda_norm", lambda device: True)
    monkeypatch.setattr(flashinfer.norm, "get_norm_module", lambda: launch)
    monkeypatch.setattr(flashinfer.norm, "device_support_pdl", lambda device: True)
    flashinfer.norm._rmsnorm_impl(out, miss, w, 1e-6, enable_pdl)
    launch.rmsnorm.assert_called_once_with(out, miss, w, 1e-6, enable_pdl is not False)
    assert not served.called and not eligible.called


def test_process_flag_false_keeps_sm90_call_on_incumbent(monkeypatch):
    _sm90_or_skip()
    monkeypatch.setattr(flashinfer.norm, "_RMSNORM_SERVE_AUTO", {})
    x, w = _case(tokens=4, hidden=2048)
    y = flashinfer.norm.rmsnorm(x, w)
    stats = _rmsnorm_serve_sm90_stats()
    assert stats["calls"] == 0 and not stats["fallback_reasons"], stats
    torch.testing.assert_close(y, _ref(x, w), atol=0.01, rtol=0.02)


def test_mixed_devices_in_one_process():
    """A process that holds an SM90 device and another architecture: calls on
    the other device are never consulted, calls on the SM90 device are, in
    any order (fresh process, every device visible)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    script = textwrap.dedent(
        """\
        import importlib
        import sys

        import torch

        caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
        sm90 = [i for i, cap in enumerate(caps) if cap == (9, 0)]
        other = [i for i, cap in enumerate(caps) if cap != (9, 0)]
        if not sm90 or not other:
            sys.exit(77)
        import flashinfer.norm as norm

        try:
            serve = importlib.import_module("flashinfer.norm.kernels.rmsnorm_serve_sm90")
        except ImportError:
            sys.exit(77)
        if norm._USE_CUDA_NORM:
            sys.exit(77)
        assert norm._RMSNORM_SERVE_AUTO is None

        def call(index):
            x = torch.randn(4, 2048, dtype=torch.bfloat16, device=f"cuda:{index}")
            w = torch.randn(2048, dtype=x.dtype, device=x.device)
            xf = x.double()
            ref = (xf / (xf.square().mean(-1, keepdim=True) + 1e-6).sqrt() * w).to(x.dtype)
            torch.testing.assert_close(norm.rmsnorm(x, w), ref, atol=0.01, rtol=0.02)
            return serve._rmsnorm_serve_sm90_stats()["calls"]

        assert call(other[0]) == 0  # resolves the process flag; not consulted
        assert norm._RMSNORM_SERVE_AUTO  # an SM90 device is visible
        assert call(sm90[0]) == 1  # consulted: served, or declined and attributed
        assert call(other[0]) == 1
        assert call(sm90[0]) == 2
        assert serve._SM90_DEVICE_CACHE[other[0]] is False
        assert serve._SM90_DEVICE_CACHE[sm90[0]] is True
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["FLASHINFER_USE_CUDA_NORM"] = "0"
    result = subprocess.run([sys.executable, "-c", script], env=env)
    if result.returncode == 77:
        pytest.skip("needs an SM90 device and another architecture on one host")
    result.check_returncode()
