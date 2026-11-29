"""Tests for the generated sm_107a FP8 decode programs of
``mm_fp8(a, b, alpha=None, out_dtype=torch.float16, backend="cake")`` and of its
``auto`` route.

``flashinfer.gemm.cake_fp8_e4m3_e5m2_decode_gemm`` routes the measured cells of
``_CAKE_FP8_DECODE_ROUTES`` under ``backend="auto"`` (calls that raised before:
the other ``mm_fp8`` backends write bfloat16 only) and serves the classes of
``CLASSES`` under ``backend="cake"``.  The GPU tests (a 212-SM sm_107a device
and a CUDA 13.5 toolkit) check every routed cell against the FP64 product of
the same FP8 operands, no less accurate than ``bmm_fp8``'s default backend
writing float16 on the same inputs.
"""

import math

import pytest
import torch

import flashinfer.gemm.cake_fp8_e4m3_e5m2_decode_gemm as host
from flashinfer import autotune, bmm_fp8, mm_fp8
from flashinfer.gemm import _cake_sm107a_decode as gate
from flashinfer.gemm.gemm_base import _cake_mm_fp8_requirement

F16, BF16 = torch.float16, torch.bfloat16
E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
KILL = "FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES"

# (N, K, M, program): every measured cell.
ROUTED = [
    *((7168, 7168, m, "PAIR_T16_S28") for m in (1, 2, 4, 8)),
    *((2048, 7168, m, "DECODE_T16_K8_S7") for m in (1, 2, 4, 8, 16)),
    *((2048, 7168, m, "PAIR_K64_T32_K3_S16") for m in (24, 32, 48, 64)),
]
UNROUTED = [(7168, 7168, 16), (7168, 7168, 3), (2048, 7168, 128), (2048, 7168, 12)]


def test_routes_are_the_tested_cells():
    assert {
        ("sm_107a", 212, n, k, m): program for n, k, m, program in ROUTED
    } == host._CAKE_FP8_DECODE_ROUTES
    assert {(n, k, m) for n, k, m, _ in ROUTED} == host._CELLS


def test_classes_serve_the_cells_with_their_programs():
    for n, k, m, program in ROUTED:
        assert host._class_program(n, k, m) == program


def test_programs_match_the_generated_loader():
    from flashinfer.jit import cake_fp8_e4m3_e5m2_decode_gemm as programs

    assert set(host._CAKE_FP8_DECODE_ROUTES.values()) <= set(host.GEOMETRY)
    assert {programs.__dict__[name] for name in host.GEOMETRY} == set(programs.PROGRAMS)
    for name, (schedule, _tile_t, splits) in host.GEOMETRY.items():
        record = getattr(programs, name)
        assert record.targets == ("sm_107a",) and record.args == host.ARGS
        cluster = {"decode": splits, "pair": 2, "pair_k64": 2 * splits}[schedule]
        assert record.cluster == (cluster, 1, 1)
        assert record.use_pdl is False and record.cooperative is False


def test_launch_grid():
    assert host.launch_grid("DECODE_T16_K8_S7", 17, 2048) == (8, 16, 2)
    assert host.launch_grid("PAIR_T16_S28", 8, 7168) == (2, 56, 1)
    assert host.launch_grid("PAIR_K64_T32_K3_S16", 64, 2048) == (6, 8, 2)


@pytest.mark.parametrize("n,k,m", [cell[:3] for cell in ROUTED[:2]] + UNROUTED)
def test_auto_route_is_closed_off_its_cells_and_gates(monkeypatch, n, k, m):
    monkeypatch.delenv(KILL, raising=False)
    a = torch.empty(m, k, dtype=E4M3)
    b = torch.empty(n, k, dtype=E5M2)
    alpha = torch.ones(1)
    assert host.dispatch(a, b, None, BF16, None, explicit=False) is None
    assert host.dispatch(a, b, alpha, F16, None, explicit=False) is None
    monkeypatch.setenv(KILL, "1")
    assert host.dispatch(a, b, None, F16, None, explicit=False) is None
    monkeypatch.delenv(KILL)
    with autotune(True):
        assert host.dispatch(a, b, None, F16, None, explicit=False) is None
    monkeypatch.setattr(gate.cake_locality, "memory_at_full_clock", lambda i: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert host.dispatch(a, b, None, F16, None, explicit=False) is None


def test_explicit_refusals_name_the_reason():
    a = torch.empty(8, 7168, dtype=E4M3)
    b = torch.empty(7168, 7168, dtype=E5M2)
    with pytest.raises(NotImplementedError, match="alpha"):
        host.dispatch(a, b, torch.ones(1), F16, None, explicit=True)
    with pytest.raises(NotImplementedError, match="float16"):
        host.dispatch(a, b, None, BF16, None, explicit=True)
    with pytest.raises(NotImplementedError, match="float8_e5m2"):
        host.dispatch(a, b.view(E4M3), None, F16, None, explicit=True)
    with pytest.raises(NotImplementedError, match="CUDA device"):
        host.dispatch(a, b, None, F16, None, explicit=True)


# ------------------------------------------------------------------------ GPU


def _serves():
    if not torch.cuda.is_available():
        return False
    return gate.device_serves(torch.device("cuda", torch.cuda.current_device()))


gpu = pytest.mark.skipif(
    not _serves(), reason="needs a 212-SM sm_107a device and a CUDA 13.5 toolkit"
)


def _problem(m, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = (torch.randn(m, k, device="cuda", generator=g) * 0.25).to(E4M3)
    b = (torch.randn(n, k, device="cuda", generator=g) * 0.25).to(E5M2)
    return a, b, a.double() @ b.double().T


def _errors(out, ref):
    d = out.double() - ref
    return float(d.norm() / ref.norm()), float(d.abs().max() / ref.abs().max())


def _ulp(x: float, dtype) -> float:
    return 2.0 ** math.floor(math.log2(abs(x))) * torch.finfo(dtype).eps


def _fi_default(a, b):
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    return bmm_fp8(a.unsqueeze(0), b.unsqueeze(0).transpose(1, 2), one, one, F16)[0]


def _no_less_accurate(out, fi_out, ref):
    l2, mx = _errors(out, ref)
    fl2, fmx = _errors(fi_out, ref)
    peak = float(ref.abs().max())
    assert l2 <= fl2 * (1 + 2**-7), (l2, fl2)
    assert mx <= fmx + _ulp(peak, F16) / peak, (mx, fmx)


@gpu
@pytest.mark.parametrize("n,k,m,program", ROUTED)
def test_routed_cells(monkeypatch, n, k, m, program):
    monkeypatch.delenv(KILL, raising=False)
    a, b, ref = _problem(m, n, k)
    out = torch.full((m, n), float("nan"), device="cuda", dtype=F16)
    mm_fp8(a, b, None, F16, out, backend="cake")
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.double(), ref, atol=1e-1, rtol=1e-2)
    _no_less_accurate(out, _fi_default(a, b), ref)
    assert torch.equal(mm_fp8(a, b, None, F16, backend="cake"), out)
    if not gate.cake_locality.memory_at_full_clock(torch.cuda.current_device()):
        pytest.skip("auto routes only with the memory at its full clock")
    entries = []
    real = host._PROGRAMS.entry
    monkeypatch.setattr(
        host._PROGRAMS,
        "entry",
        lambda p, *, explicit: (entries.append(p), real(p, explicit=explicit))[1],
    )
    auto = mm_fp8(a, b, None, F16, backend="auto")
    assert entries == [program] and torch.equal(auto, out)


@gpu
@pytest.mark.parametrize(
    "n,k,m", [(7168, 7168, 3), (7168, 7168, 12), (2048, 7168, 13), (2048, 7168, 40)]
)
def test_explicit_cake_on_unlisted_m(n, k, m):
    a, b, ref = _problem(m, n, k, seed=1)
    _no_less_accurate(mm_fp8(a, b, None, F16, backend="cake"), _fi_default(a, b), ref)


@gpu
def test_auto_off_cell_behaves_as_before(monkeypatch):
    monkeypatch.delenv(KILL, raising=False)
    a, b, ref = _problem(16, 7168, 7168, seed=2)
    with pytest.raises(ValueError, match="Unsupported output dtype"):
        mm_fp8(a, b, None, F16, backend="auto")
    out = mm_fp8(a, b, None, BF16, backend="auto")
    assert out.dtype == BF16
    a, b, ref = _problem(8, 2048, 7168, seed=2)
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="Unsupported output dtype"):
        mm_fp8(a, b, one, F16, backend="auto")


@gpu
def test_explicit_cake_refuses_other_calls():
    a, b, _ = _problem(32, 7168, 7168)
    with pytest.raises(NotImplementedError, match="serves"):
        mm_fp8(a, b, None, F16, backend="cake")
    a, b, _ = _problem(8, 4096, 7168)
    with pytest.raises(NotImplementedError, match="serves"):
        mm_fp8(a, b, None, F16, backend="cake")


def test_requirement_admits_explicit_cake_only():
    assert _cake_mm_fp8_requirement(None, None, backend="cake") is True
    assert _cake_mm_fp8_requirement(None, None, backend="auto") is False
    assert _cake_mm_fp8_requirement(None, None) is False
