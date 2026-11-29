"""Tests for the generated sm_107a MXFP8 decode programs of
``mm_mxfp8(out_dtype=torch.float16, backend="cake")`` and of its ``auto`` route.

``flashinfer.gemm.cake_mxfp8_decode_gemm`` routes the measured cells of
``_CAKE_MXFP8_DECODE_ROUTES`` under ``backend="auto"`` and serves the classes of
``CLASSES`` under ``backend="cake"``; every other call keeps ``mm_mxfp8``'s other
backends.  The CPU tests hold the tables and the route gates; the GPU tests (a
212-SM sm_107a device and a CUDA 13.5 toolkit) check every routed cell against
an FP64 reference of the same quantized operands, no less accurate than the
CUTLASS backend with float16 output on the same inputs.
"""

import math

import pytest
import torch

import flashinfer.gemm.cake_mxfp8_decode_gemm as host
from flashinfer import autotune, mm_mxfp8
from flashinfer.gemm import _cake_sm107a_decode as gate
from flashinfer.gemm.gemm_base import _cake_mm_mxfp8_requirement

F16, BF16, E4M3 = torch.float16, torch.bfloat16, torch.float8_e4m3fn
KILL = "FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES"

# (N, K, M, program): every measured cell (plain weight).
ROUTED = [
    *((7168, 7168, m, "T16_K3_S17") for m in (1, 2, 4, 8, 16)),
    *((7168, 7168, m, "T64_K3_S14") for m in (24, 32, 48, 64)),
    *((7168, 7168, m, "T128_K3_S11") for m in (72, 96, 112, 127, 128)),
    (2048, 7168, 16, "T16_K4_S17"),
    *((2048, 7168, m, "T64_K4_S14") for m in (24, 32, 48, 64)),
    *((2048, 7168, m, "T128_K3_S11") for m in (96, 128, 192, 256)),
]
# Calls next to the cells, which keep the other backends under auto.
UNROUTED = [(7168, 7168, 3), (7168, 7168, 20), (7168, 7168, 256), (2048, 7168, 8)]
UNROUTED += [(2048, 7168, 12), (2048, 7168, 320), (4096, 7168, 16), (7168, 2048, 16)]


def _cpu_operands(m, n, k, out_dtype=F16):
    a = torch.empty(m, k, dtype=E4M3)
    w = torch.empty(n, k, dtype=E4M3)
    a_sf = torch.empty(-(-m // 128) * 128 * (k // 32), dtype=torch.uint8)
    w_sf = torch.empty(n * (k // 32), dtype=torch.uint8)
    out = torch.empty(m, n, dtype=out_dtype)
    return a, w.t(), a_sf, w_sf, out


def test_routes_are_the_tested_cells():
    table = {(key, program) for key, program in host._CAKE_MXFP8_DECODE_ROUTES.items()}
    expected = {
        (("sm_107a", 212, "plain", "any", n, k, m), program)
        for n, k, m, program in ROUTED
    }
    assert {row for row in table if row[0][2] == "plain"} == expected
    assert {key[4:] for key in host._CAKE_MXFP8_DECODE_ROUTES} == host._CELLS


def test_classes_serve_the_cells_with_their_programs():
    for n, k, m, program in ROUTED:
        assert host._class_program(n, k, m) == program
    for (n, k), classes in host.CLASSES.items():
        assert [bound for bound, _ in classes] == sorted(b for b, _ in classes)
        assert host._class_program(n, k, classes[-1][0] + 1) is None


def test_programs_match_the_generated_loader():
    from flashinfer.jit import cake_mxfp8_decode_gemm as programs

    named = set(host._CAKE_MXFP8_DECODE_ROUTES.values()) | {
        program for classes in host.CLASSES.values() for _, program in classes
    }
    assert named <= set(host.GEOMETRY)
    assert {programs.__dict__[name] for name in host.GEOMETRY} == set(programs.PROGRAMS)
    for name, (tile_t, splits) in host.GEOMETRY.items():
        record = getattr(programs, name)
        assert record.targets == ("sm_107a",)
        assert record.args == host.WHOLE_ARGS
        assert record.cluster == (2 * splits, 1, 1)
        assert record.use_pdl is False and record.cooperative is False
        assert name.startswith(f"T{tile_t}_K{splits}_S")


def test_launch_grid():
    # one cluster of 2 x splits CTAs per 256 weight rows and token tile
    assert host.launch_grid("T16_K3_S17", 8, 7168) == (6, 28, 1)
    assert host.launch_grid("T128_K3_S11", 129, 2048) == (6, 8, 2)


def test_requirement_reads_nothing():
    assert _cake_mm_mxfp8_requirement(None, None, None, None) is True


@pytest.mark.parametrize("n,k,m", [cell[:3] for cell in ROUTED[:3]] + UNROUTED)
def test_auto_route_is_closed_off_its_cells_and_gates(monkeypatch, n, k, m):
    """Off a cell, at bf16 output, under the kill switch, in a tuning context
    or with the memory below its full clock, auto routes nothing and touches no
    device (the operands are CPU tensors)."""
    monkeypatch.delenv(KILL, raising=False)
    launched = []
    monkeypatch.setattr(host, "_launch", lambda *a: launched.append(a))
    a, b, a_sf, b_sf, out = _cpu_operands(m, n, k)
    on_cell = (n, k, m) in host._CELLS
    assert host.dispatch(a, b, a_sf, b_sf, out, BF16, False, explicit=False) is False
    monkeypatch.setenv(KILL, "1")
    assert host.dispatch(a, b, a_sf, b_sf, out, F16, False, explicit=False) is False
    monkeypatch.delenv(KILL)
    with autotune(True):
        assert host.dispatch(a, b, a_sf, b_sf, out, F16, False, explicit=False) is False
    if on_cell:
        monkeypatch.setattr(gate.cake_locality, "memory_at_full_clock", lambda i: False)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        assert host.dispatch(a, b, a_sf, b_sf, out, F16, False, explicit=False) is False
    else:
        assert host.dispatch(a, b, a_sf, b_sf, out, F16, False, explicit=False) is False
    assert launched == []


def test_explicit_refusals_name_the_reason():
    a, b, a_sf, b_sf, out = _cpu_operands(16, 7168, 7168)
    with pytest.raises(NotImplementedError, match="float16"):
        host.dispatch(a, b, a_sf, b_sf, out, BF16, False, explicit=True)
    with pytest.raises(NotImplementedError, match="128x4"):
        host.dispatch(a, b, a_sf, b_sf, out, F16, True, explicit=True)
    strided = torch.empty(16, 2 * 7168, dtype=E4M3)[:, :7168]
    with pytest.raises(NotImplementedError, match="contiguous"):
        host.dispatch(strided, b, a_sf, b_sf, out, F16, False, explicit=True)
    with pytest.raises(NotImplementedError, match="CUDA device"):
        host.dispatch(a, b, a_sf, b_sf, out, F16, False, explicit=True)


# ------------------------------------------------------------------------ GPU


def _serves():
    if not torch.cuda.is_available():
        return False
    return gate.device_serves(torch.device("cuda", torch.cuda.current_device()))


gpu = pytest.mark.skipif(
    not _serves(), reason="needs a 212-SM sm_107a device and a CUDA 13.5 toolkit"
)


def _swizzle_128x4(sf: torch.Tensor) -> torch.Tensor:
    """``(rows, K/32)`` UE8M0 bytes in FlashInfer's 1-D 128x4 swizzled layout."""
    rows, blocks = sf.shape
    padded = -(-rows // 128) * 128
    sf = torch.nn.functional.pad(sf, (0, 0, 0, padded - rows))
    atoms = sf.view(padded // 128, 4, 32, blocks // 4, 4).permute(0, 3, 2, 1, 4)
    return atoms.contiguous().reshape(-1)


def _problem(m, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = (torch.randn(m, k, device="cuda", generator=g) * 0.5).to(E4M3)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.5).to(E4M3)
    sfa = (127 + torch.randint(-2, 3, (m, k // 32), device="cuda", generator=g)).to(
        torch.uint8
    )
    sfw = (127 + torch.randint(-2, 3, (n, k // 32), device="cuda", generator=g)).to(
        torch.uint8
    )

    def deq(q, sf):
        return q.double() * torch.exp2(sf.double() - 127).repeat_interleave(32, dim=1)

    ref = deq(a, sfa) @ deq(w, sfw).T
    return a, w, _swizzle_128x4(sfa), _swizzle_128x4(sfw), ref


def _errors(out, ref):
    d = out.double() - ref
    return float(d.norm() / ref.norm()), float(d.abs().max() / ref.abs().max())


def _ulp(x: float, dtype) -> float:
    eps = torch.finfo(dtype).eps
    return 2.0 ** math.floor(math.log2(abs(x))) * eps


def _no_less_accurate(out, fi_out, ref, dtype):
    """The predeclared accuracy rule: rel_l2 within output-rounding slack of the
    FI arm's, rel_max no more than one output ulp at max|ref| above it."""
    l2, mx = _errors(out, ref)
    fl2, fmx = _errors(fi_out, ref)
    peak = float(ref.abs().max())
    assert l2 <= fl2 * (1 + 2**-7), (l2, fl2)
    assert mx <= fmx + _ulp(peak, dtype) / peak, (mx, fmx)


def _nan_out(m, n):
    return torch.full((m, n), float("nan"), device="cuda", dtype=F16)


@gpu
@pytest.mark.parametrize("n,k,m,program", ROUTED)
def test_routed_cells(monkeypatch, n, k, m, program):
    """Explicit cake on every cell: FP64-accurate, no less accurate than CUTLASS
    float16; auto on the cell launches the cell's program with the same bits."""
    monkeypatch.delenv(KILL, raising=False)
    a, w, a_sf, w_sf, ref = _problem(m, n, k)
    out = _nan_out(m, n)
    mm_mxfp8(a, w.t(), a_sf, w_sf, out=out, out_dtype=F16, backend="cake")
    assert torch.isfinite(out).all()
    cos = torch.nn.functional.cosine_similarity(
        out.double().reshape(-1), ref.reshape(-1), dim=0
    )
    assert cos > 0.99
    torch.testing.assert_close(out.double(), ref, atol=1e-1, rtol=1e-2)
    fi = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cutlass")
    _no_less_accurate(out, fi, ref, F16)
    again = _nan_out(m, n)
    mm_mxfp8(a, w.t(), a_sf, w_sf, out=again, out_dtype=F16, backend="cake")
    assert torch.equal(out, again), "deterministic"
    if not gate.cake_locality.memory_at_full_clock(torch.cuda.current_device()):
        pytest.skip("auto routes only with the memory at its full clock")
    seen = []
    real = host._launch
    monkeypatch.setattr(
        host, "_launch", lambda p, *args: (seen.append(p), real(p, *args))
    )
    auto = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16)
    assert seen == [program]
    assert torch.equal(auto, out)


@gpu
@pytest.mark.parametrize(
    "n,k,m",
    [
        (7168, 7168, 3),
        (7168, 7168, 20),
        (7168, 7168, 100),
        (2048, 7168, 5),
        (2048, 7168, 40),
        (2048, 7168, 200),
    ],
)
def test_explicit_cake_on_unlisted_m(n, k, m):
    a, w, a_sf, w_sf, ref = _problem(m, n, k, seed=1)
    out = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    fi = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cutlass")
    _no_less_accurate(out, fi, ref, F16)


@gpu
@pytest.mark.parametrize("n,k,m", UNROUTED[:6])
def test_auto_off_cell_keeps_the_other_backends(monkeypatch, n, k, m):
    monkeypatch.delenv(KILL, raising=False)

    def refuse(*args):
        raise AssertionError("auto launched a Cake program off its cells")

    monkeypatch.setattr(host, "_launch", refuse)
    a, w, a_sf, w_sf, ref = _problem(m, n, k, seed=2)
    out = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16)
    assert (
        torch.nn.functional.cosine_similarity(
            out.double().reshape(-1), ref.reshape(-1), dim=0
        )
        > 0.99
    )
    out = mm_mxfp8(a, w.t(), a_sf, w_sf)  # default bfloat16 output
    assert out.dtype == BF16


@gpu
def test_explicit_cake_refuses_other_calls():
    a, w, a_sf, w_sf, _ = _problem(16, 4096, 7168)
    with pytest.raises(NotImplementedError, match="serves"):
        mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    a, w, a_sf, w_sf, _ = _problem(300, 7168, 7168)
    with pytest.raises(NotImplementedError, match="serves"):
        mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    a, w, a_sf, w_sf, _ = _problem(16, 7168, 7168)
    with pytest.raises(NotImplementedError, match="float16"):
        mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=BF16, backend="cake")
    shifted = torch.empty(16 * 7168 + 1, device="cuda", dtype=E4M3)[1:].view(16, 7168)
    shifted.copy_(a)
    with pytest.raises(NotImplementedError, match="16-byte"):
        mm_mxfp8(shifted, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")


@gpu
def test_auto_under_graph_capture_replays_the_eager_bits(monkeypatch):
    monkeypatch.delenv(KILL, raising=False)
    if not gate.cake_locality.memory_at_full_clock(torch.cuda.current_device()):
        pytest.skip("auto routes only with the memory at its full clock")
    a, w, a_sf, w_sf, _ = _problem(8, 7168, 7168, seed=3)
    eager = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16)
    out = _nan_out(8, 7168)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mm_mxfp8(a, w.t(), a_sf, w_sf, out=out, out_dtype=F16)
    for _ in range(3):
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
