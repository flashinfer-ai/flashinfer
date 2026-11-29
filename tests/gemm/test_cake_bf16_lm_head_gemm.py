"""Tests for the generated sm_107a BF16 lm_head program of
``mm_bf16(backend="cake")`` and of its ``auto`` route on a weight homed by
``flashinfer.gemm.cake_bf16_lm_head_gemm.localize_weights``.

The program is one launch over both dies' halves of a ``(20480, 7168)`` weight;
``auto`` runs it at 1, 2, 4, 8 and 16 tokens on a homed weight only.  The GPU
tests (a 212-SM sm_107a device with an SM table, a CUDA 13.5 toolkit and the
memory at its full clock) check it against an FP64 reference, no less accurate
than ``mm_bf16``'s cuDNN backend on the same inputs.
"""

import math

import pytest
import torch

import flashinfer.gemm.cake_bf16_lm_head_gemm as host
from flashinfer import autotune, mm_bf16
from flashinfer.gemm import _cake_sm107a_decode as gate
from flashinfer.gemm.gemm_base import _cake_mm_bf16_requirement

BF16 = torch.bfloat16
KILL = "FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES"
TOKENS = (1, 2, 4, 8, 16)


def test_routes_are_the_tested_cells():
    assert {
        ("sm_107a", 212, "homed", die, 20480, 7168, n): host.PROGRAM
        for die in ("even", "uneven")
        for n in TOKENS
    } == host._CAKE_LM_HEAD_ROUTES
    assert {(20480, 7168, n) for n in TOKENS} == host._CELLS


def test_program_matches_the_generated_loader():
    from flashinfer.jit import cake_bf16_lm_head_gemm as programs

    assert (getattr(programs, host.PROGRAM),) == programs.PROGRAMS
    record = getattr(programs, host.PROGRAM)
    assert record.targets == ("sm_107a",) and record.args == host.ARGS
    assert record.use_pdl is False and record.cooperative is False
    assert dict(record.compile_options)["sm_107a"] == ("--use_fast_math", "--fmad=true")
    assert host.TWIN_M0 % host.UNIT == 0 and host.UNIT == 2 * host.PAIRS * 128
    assert host.grid(16) == (2 * host.PAIRS * 40, 1, 1)
    assert host.launch_grid(host.PROGRAM, 20480, 17, 2, 10240) == (
        2 * host.PAIRS * 160,
        1,
        1,
    )


def test_requirement_reads_nothing():
    assert _cake_mm_bf16_requirement(None, None) is True


@pytest.mark.parametrize("tokens", [1, 16, 17, 64])
def test_auto_route_is_closed_on_ordinary_weights_and_gates(monkeypatch, tokens):
    monkeypatch.delenv(KILL, raising=False)
    a = torch.empty(tokens, 7168, dtype=BF16)
    b = torch.empty(20480, 7168, dtype=BF16).t()
    out = torch.empty(tokens, 20480, dtype=BF16)
    assert host.dispatch(a, b, None, False, out, torch.float16, explicit=False) is False
    monkeypatch.setenv(KILL, "1")
    assert host.dispatch(a, b, None, False, out, BF16, explicit=False) is False
    monkeypatch.delenv(KILL)
    with autotune(True):
        assert host.dispatch(a, b, None, False, out, BF16, explicit=False) is False


def test_explicit_refusals_name_the_reason():
    a = torch.empty(4, 7168, dtype=BF16)
    b = torch.empty(20480, 7168, dtype=BF16).t()
    out = torch.empty(4, 20480, dtype=BF16)
    with pytest.raises(NotImplementedError, match="bias"):
        host.dispatch(
            a, b, torch.empty(20480, dtype=BF16), False, out, BF16, explicit=True
        )
    with pytest.raises(NotImplementedError, match="PDL"):
        host.dispatch(a, b, None, True, out, BF16, explicit=True)
    with pytest.raises(NotImplementedError, match="serves W"):
        host.dispatch(
            a[:, :4096],
            torch.empty(20480, 4096, dtype=BF16).t(),
            None,
            False,
            out,
            BF16,
            explicit=True,
        )
    with pytest.raises(NotImplementedError, match="CUDA device"):
        host.dispatch(a, b, None, False, out, BF16, explicit=True)


def _serves():
    if not torch.cuda.is_available():
        return False
    index = torch.cuda.current_device()
    return (
        gate.device_serves(torch.device("cuda", index))
        and gate.cake_locality.sm_table(index) is not None
        and gate.cake_locality.memory_at_full_clock(index)
    )


gpu = pytest.mark.skipif(
    not _serves(),
    reason="needs a 212-SM sm_107a device with an SM table, its memory at full clock and CUDA 13.5",
)


@pytest.fixture(scope="module")
def weights():
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(20480, 7168, device="cuda", generator=g) * 7168**-0.5).to(BF16)
    return w, host.localize_weights(w)


def _errors(out, ref):
    d = out.double() - ref
    return float(d.norm() / ref.norm()), float(d.abs().max() / ref.abs().max())


def _ulp(x, dtype):
    return 2.0 ** math.floor(math.log2(abs(x))) * torch.finfo(dtype).eps


@gpu
def test_localize_homes_a_bitwise_copy(weights):
    w, homed = weights
    index = torch.cuda.current_device()
    assert homed is not w and torch.equal(homed, w)
    assert host.weight_homed(homed.t(), index) and not host.weight_homed(w.t(), index)
    assert host.localize_weights(
        torch.empty(2048, 7168, dtype=BF16, device="cuda")
    ).shape == (2048, 7168)


@gpu
@pytest.mark.parametrize("tokens", TOKENS)
def test_routed_cells(monkeypatch, weights, tokens):
    monkeypatch.delenv(KILL, raising=False)
    w, homed = weights
    g = torch.Generator(device="cuda").manual_seed(tokens)
    a = torch.randn(tokens, 7168, device="cuda", generator=g).to(BF16)
    ref = a.double() @ w.double().T
    out = torch.full((tokens, 20480), float("nan"), device="cuda", dtype=BF16)
    mm_bf16(a, homed.t(), out=out, backend="cake")
    assert torch.isfinite(out).all()
    fi = mm_bf16(a, w.t(), backend="cudnn")
    l2, mx = _errors(out, ref)
    fl2, fmx = _errors(fi, ref)
    peak = float(ref.abs().max())
    assert l2 <= fl2 * (1 + 2**-7), (l2, fl2)
    assert mx <= fmx + _ulp(peak, BF16) / peak, (mx, fmx)
    plain = mm_bf16(a, w.t(), backend="cake")
    assert torch.equal(plain, out), "the same bits on an ordinary weight"
    seen = []
    real = host._PROGRAMS.entry
    monkeypatch.setattr(
        host._PROGRAMS,
        "entry",
        lambda p, *, explicit: (seen.append(p), real(p, explicit=explicit))[1],
    )
    auto = mm_bf16(a, homed.t(), backend="auto")
    assert seen == [host.PROGRAM] and torch.equal(auto, out)
    seen.clear()
    mm_bf16(a, w.t(), backend="auto")
    mm_bf16(a, homed.t())  # the default cuDNN backend is never swapped
    assert seen == []


@gpu
def test_off_cells_keep_the_other_backends(monkeypatch, weights):
    monkeypatch.delenv(KILL, raising=False)
    _, homed = weights
    seen = []
    real = host._PROGRAMS.entry
    monkeypatch.setattr(
        host._PROGRAMS,
        "entry",
        lambda p, *, explicit: (seen.append(p), real(p, explicit=explicit))[1],
    )
    for tokens in (3, 17, 64):
        a = torch.randn(tokens, 7168, device="cuda").to(BF16)
        mm_bf16(a, homed.t(), backend="auto")
    assert seen == []
    with pytest.raises(NotImplementedError, match="1-16 tokens"):
        mm_bf16(
            torch.randn(17, 7168, device="cuda").to(BF16), homed.t(), backend="cake"
        )


@gpu
def test_counters_streams_and_graphs(monkeypatch, weights):
    monkeypatch.delenv(KILL, raising=False)
    _, homed = weights
    a = torch.randn(8, 7168, device="cuda").to(BF16)
    first = mm_bf16(a, homed.t(), backend="auto")
    outs = [mm_bf16(a, homed.t(), backend="auto") for _ in range(200)]
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    side = []
    for i in range(50):
        with torch.cuda.stream(s1 if i % 2 else s2):
            side.append(mm_bf16(a, homed.t(), backend="auto"))
    torch.cuda.synchronize()
    assert all(torch.equal(o, first) for o in outs + side)
    out = torch.empty(8, 20480, device="cuda", dtype=BF16)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mm_bf16(a, homed.t(), out=out, backend="auto")
    for _ in range(50):
        out.fill_(float("nan"))
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)
