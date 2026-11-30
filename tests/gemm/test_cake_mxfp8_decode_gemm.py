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

import inspect
import math
import textwrap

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
        assert record.args == (
            host.TWIN_ARGS if name in host.TWIN_OF else host.WHOLE_ARGS
        )
        assert record.cluster == (2 * splits, 1, 1)
        assert record.use_pdl is False and record.cooperative is False
        assert name.startswith(f"T{tile_t}_K{splits}_S")


def test_launch_grid():
    # one cluster of 2 x splits CTAs per 256 weight rows and token tile
    assert host.launch_grid("T16_K3_S17", 8, 7168) == (6, 28, 1)
    assert host.launch_grid("T128_K3_S11", 129, 2048) == (6, 8, 2)
    # a twin's: one dimension over the weight blocks and token tiles
    assert host.launch_grid("T64_K3_S14_DOMAIN", 72, 7168) == (6, 56, 1)


def test_requirement_admits_explicit_cake_only():
    assert _cake_mm_mxfp8_requirement(None, None, None, None, backend="cake") is True
    assert _cake_mm_mxfp8_requirement(None, None, None, None) is False  # "auto"
    assert {(m, n) for n, _, m, _ in ROUTED} <= host.CELL_OUTPUTS
    assert {(m, n) for n, _, m in host._CELLS} == host.CELL_OUTPUTS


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


def test_auto_builds_a_failing_program_once_across_waiting_callers(monkeypatch):
    """Auto calls that wait on the lock while the first build of a program fails
    take the other backends: the build runs once (CPU only, a stub build)."""
    import threading

    programs = gate.Programs("unused", lambda identifier: ())

    class CountingLock:
        def __init__(self):
            self.lock = threading.Lock()
            self.cv = threading.Condition()
            self.arrived = 0

        def __enter__(self):
            with self.cv:
                self.arrived += 1
                self.cv.notify_all()
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    callers = 5
    lock = CountingLock()
    loads = []

    def load(identifier):
        loads.append(identifier)
        if len(loads) == 1:
            with lock.cv:  # every caller has passed the checks before the lock
                assert lock.cv.wait_for(lambda: lock.arrived == callers, timeout=60)
        raise RuntimeError("build failed")

    monkeypatch.setattr(programs, "_lock", lock)
    monkeypatch.setattr(programs, "_load", load)
    monkeypatch.setattr(gate.cake_locality, "_stream_capturing", lambda index: False)
    results = []

    def call():
        results.append(programs.entry("P", explicit=False, device_index=0))

    threads = [threading.Thread(target=call) for _ in range(callers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert results == [None] * callers
    assert loads == ["P"]
    with pytest.raises(RuntimeError, match="build failed"):
        programs.entry("P", explicit=True, device_index=0)  # explicit retries
    assert loads == ["P", "P"]


def test_auto_does_not_build_while_the_operands_device_captures(monkeypatch):
    """The capture check reads the operands' device, not the current one."""
    programs = gate.Programs("unused", lambda identifier: ())
    loads = []
    monkeypatch.setattr(programs, "_load", lambda i: loads.append(i) or "loaded")
    seen = []
    monkeypatch.setattr(
        gate.cake_locality,
        "_stream_capturing",
        lambda index: seen.append(index) or index == 1,
    )
    assert programs.entry("P", explicit=False, device_index=1) is None
    assert loads == [] and seen == [1]
    assert programs.entry("P", explicit=False, device_index=0) == "loaded"
    assert programs.entry("P", explicit=False, device_index=1) == "loaded"  # loaded
    assert loads == ["P"] and seen == [1, 0]


def test_homed_route_reads_no_sm_table_when_the_die_classes_agree(monkeypatch):
    """Every homed cell lists one program for both die classes: its route reads
    no SM table. A cell whose classes differ reads the device's die class, and
    has no route on a device without an SM table."""
    probes = []

    class Table:
        counts = (100, 112)

    table = {"now": Table()}
    monkeypatch.setattr(
        host.cake_locality, "sm_table", lambda i: probes.append(i) or table["now"]
    )
    for m, program in HOMED:
        assert host._homed_route(7168, 7168, m, 0) == program
    assert probes == []
    # a homed weight under the kill switch: no route and no SM table read
    monkeypatch.setattr(host, "weight_homed", lambda *args: True)
    monkeypatch.setenv(KILL, "1")
    for m, _ in HOMED:
        a, b, a_sf, b_sf, out = _cpu_operands(m, 7168, 7168)
        assert host.dispatch(a, b, a_sf, b_sf, out, F16, False, explicit=False) is False
    assert probes == []
    routes = dict(host._CAKE_MXFP8_DECODE_ROUTES)
    routes[("sm_107a", 212, "homed", "uneven", 7168, 7168, 8)] = "T64_K3_S14_DOMAIN"
    monkeypatch.setattr(host, "_CAKE_MXFP8_DECODE_ROUTES", routes)
    assert host._homed_route(7168, 7168, 8, 0) == "T64_K3_S14_DOMAIN"  # uneven
    table["now"] = None
    assert host._homed_route(7168, 7168, 8, 0) is None
    assert probes == [0, 0]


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


def _two_serving_gpus():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    return all(
        gate.device_serves(torch.device("cuda", i))
        and gate.cake_locality.memory_at_full_clock(i)
        for i in (0, 1)
    )


@pytest.mark.skipif(
    not _two_serving_gpus(),
    reason="needs two 212-SM sm_107a devices with the memory at its full clock",
)
def test_auto_builds_nothing_while_the_operands_device_captures(monkeypatch):
    """GPU 1's operands while GPU 1's stream captures and the current device is
    GPU 0: auto builds nothing; the next eager call builds the program and runs
    it with the explicit call's bits."""
    monkeypatch.delenv(KILL, raising=False)
    fresh = gate.Programs(host._PROGRAMS._loader, host._PROGRAMS._args)
    loads = []
    real = fresh._load
    monkeypatch.setattr(fresh, "_load", lambda i: (loads.append(i), real(i))[1])
    monkeypatch.setattr(host, "_PROGRAMS", fresh)
    with torch.cuda.device(1):
        a, w, a_sf, w_sf, _ = _problem(8, 7168, 7168, seed=3)
        out = _nan_out(8, 7168)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.cuda.device(0):
            assert not torch.cuda.is_current_stream_capturing()
            routed = host.dispatch(
                a, w.t(), a_sf, w_sf, out, F16, False, explicit=False
            )
        assert routed is False and loads == []
        assert host.dispatch(a, w.t(), a_sf, w_sf, out, F16, False, explicit=False)
        assert loads == ["T16_K3_S17"]
        explicit = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
        torch.cuda.synchronize()
        assert torch.equal(out, explicit)


# ------------------------------------------------------------- die-homed weights

HOMED = [
    *((m, "T16_K3_S17_DOMAIN") for m in (1, 2, 4, 8, 16)),
    *((m, "T64_K3_S14_DOMAIN") for m in (24, 32, 48, 64)),
    *((m, "T128_K3_S11") for m in (72, 96, 112, 127, 128)),
]


# The homing of mm_mxfp8's docstring ("cake" notes), line for line
# (test_home_is_the_documented_example): the only homing the routes know.
def _home(w):
    from flashinfer import cake_locality

    dev = w.device  # w: the contiguous (7168, 7168) float8_e4m3fn weight
    ok = cake_locality.sm_table(dev) is not None
    if ok and cake_locality.memory_at_full_clock(dev):
        w_homed = cake_locality.split_empty(w.shape, w.dtype, 25165824, dev)
        w_homed.copy_(w)
        cake_locality.reserve_launch_counters(2, dev)
        w = w_homed  # pass w.t() as b; b_descale is unchanged
    return w


def _doc_block(doc: str, first: str) -> str:
    """The literal block of ``doc`` that starts at the line ``first``."""
    lines = doc.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == first)
    indent = len(lines[start]) - len(lines[start].lstrip())
    block = []
    for line in lines[start:]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        block.append(line[indent:])
    return "\n".join(block).strip()


def test_home_is_the_documented_example():
    body = inspect.getsource(_home).splitlines()[1:-1]  # no def, no return
    assert textwrap.dedent("\n".join(body)).strip() == _doc_block(
        mm_mxfp8.__doc__, "from flashinfer import cake_locality"
    )
    assert host.HOMED_CUT == 25165824 == 12 * 2 * 1024 * 1024


def test_homed_routes_are_the_tested_cells():
    homed = {
        key: program
        for key, program in host._CAKE_MXFP8_DECODE_ROUTES.items()
        if key[2] == "homed"
    }
    dies = {key[3] for key in homed}
    assert dies <= {"even", "uneven"} and dies
    for die in dies:
        assert {
            (key[6], program) for key, program in homed.items() if key[3] == die
        } == set(HOMED)
    assert all(key[4:6] == host.HOMED_SHAPE for key in homed)
    # no cell needs a homed weight: every homed cell is a plain cell too
    plain = {key[4:] for key in host._CAKE_MXFP8_DECODE_ROUTES if key[2] == "plain"}
    assert {key[4:] for key in homed} <= plain
    for twin, whole in host.TWIN_OF.items():
        assert host.GEOMETRY[twin] == host.GEOMETRY[whole]
    assert not hasattr(host, "localize_weights")


homed_gpu = pytest.mark.skipif(
    not _serves()
    or gate.cake_locality.sm_table(torch.cuda.current_device()) is None
    or not gate.cake_locality.memory_at_full_clock(torch.cuda.current_device()),
    reason="needs an SM table and the memory at its full clock",
)


@pytest.fixture(scope="module")
def homed_weight():
    a, w, a_sf, w_sf, _ = _problem(1, 7168, 7168, seed=4)
    homed = _home(w)
    return w, w_sf, homed


@homed_gpu
def test_documented_homing_routes_the_twin(monkeypatch, homed_weight):
    """A caller that follows the docstring: the copy is homed, a parameter over
    it stays homed, and auto runs the twin with the whole program's bits."""
    monkeypatch.delenv(KILL, raising=False)
    w, w_sf, homed = homed_weight
    index = torch.cuda.current_device()
    assert homed is not w and torch.equal(homed.view(torch.uint8), w.view(torch.uint8))
    assert host.weight_homed(homed.t(), index)
    assert not host.weight_homed(w.t(), index)
    p = torch.nn.Parameter(homed, requires_grad=False)
    assert host.weight_homed(p.t(), index)
    assert not host.weight_homed(homed.clone().t(), index)  # a copy is ordinary
    a, _, a_sf, _, _ = _problem(8, 7168, 7168, seed=8)
    whole = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    seen = []
    real = host._launch_twin
    monkeypatch.setattr(
        host, "_launch_twin", lambda p, *args: (seen.append(p), real(p, *args))
    )
    out = mm_mxfp8(a, p.t(), a_sf, w_sf, out_dtype=F16)
    assert seen == ["T16_K3_S17_DOMAIN"]
    assert torch.equal(out, whole)


@homed_gpu
def test_other_placements_are_ordinary_weights(monkeypatch, homed_weight):
    """A weight split at another cut is an ordinary weight: auto and cake run
    the whole programs on it (no cell needs a homed weight, so nothing raises)."""
    monkeypatch.delenv(KILL, raising=False)
    w, w_sf, _ = homed_weight
    index = torch.cuda.current_device()
    unit = gate.cake_locality.granularity(index)
    other = gate.cake_locality.split_empty(w.shape, w.dtype, 11 * unit, index)
    other.copy_(w)
    assert not host.weight_homed(other.t(), index)
    a, _, a_sf, _, _ = _problem(16, 7168, 7168, seed=9)
    whole = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    seen = []
    real = host._PROGRAMS.entry
    monkeypatch.setattr(
        host._PROGRAMS,
        "entry",
        lambda p, **kw: (seen.append(p), real(p, **kw))[1],
    )
    auto = mm_mxfp8(a, other.t(), a_sf, w_sf, out_dtype=F16)
    explicit = mm_mxfp8(a, other.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    assert seen == ["T16_K3_S17", "T16_K3_S17"]
    assert torch.equal(auto, whole) and torch.equal(explicit, whole)


@homed_gpu
@pytest.mark.parametrize("m,program", HOMED)
def test_homed_cells(monkeypatch, homed_weight, m, program):
    """Auto on a homed weight runs the listed program; the twin's output is the
    same bits as the whole program's on an ordinary weight."""
    monkeypatch.delenv(KILL, raising=False)
    w, w_sf, homed = homed_weight
    g = torch.Generator(device="cuda").manual_seed(m)
    a = (torch.randn(m, 7168, device="cuda", generator=g) * 0.5).to(E4M3)
    sfa = (127 + torch.randint(-2, 3, (m, 224), device="cuda", generator=g)).to(
        torch.uint8
    )
    a_sf = _swizzle_128x4(sfa)
    whole = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    seen = []
    real_entry = host._PROGRAMS.entry
    monkeypatch.setattr(
        host._PROGRAMS,
        "entry",
        lambda p, **kw: (seen.append(p), real_entry(p, **kw))[1],
    )
    out = mm_mxfp8(a, homed.t(), a_sf, w_sf, out_dtype=F16)
    assert seen == [program]
    assert torch.equal(out, whole)
    explicit = mm_mxfp8(a, homed.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    assert torch.equal(explicit, whole)


@homed_gpu
def test_homed_twin_cell_reads_the_sm_table_once(monkeypatch, homed_weight):
    """Auto on a homed weight reads the SM table once for a twin cell (its
    launch), never for a whole-program cell, and never under the kill switch."""
    monkeypatch.delenv(KILL, raising=False)
    w, w_sf, homed = homed_weight
    probes = []
    real = gate.cake_locality.sm_table
    monkeypatch.setattr(
        gate.cake_locality, "sm_table", lambda i=None: (probes.append(i), real(i))[1]
    )
    for m, expect in ((8, 1), (96, 0), (8, -1)):
        if expect < 0:
            monkeypatch.setenv(KILL, "1")
        probes.clear()
        a, _, a_sf, _, _ = _problem(m, 7168, 7168, seed=9)
        mm_mxfp8(a, homed.t(), a_sf, w_sf, out_dtype=F16)
        assert len(probes) == max(expect, 0), (m, probes)


@homed_gpu
def test_homed_off_cells_keep_the_other_backends(monkeypatch, homed_weight):
    monkeypatch.delenv(KILL, raising=False)
    w, w_sf, homed = homed_weight
    seen = []
    monkeypatch.setattr(host, "_launch", lambda *a: seen.append(a))
    monkeypatch.setattr(host, "_launch_twin", lambda *a: seen.append(a))
    for m in (3, 100, 256):
        a, _, a_sf, _, ref = _problem(m, 7168, 7168, seed=5)
        mm_mxfp8(a, homed.t(), a_sf, w_sf, out_dtype=F16)
    for m in (16, 112, 128):
        a, _, a_sf, _, ref = _problem(m, 7168, 7168, seed=5)
        mm_mxfp8(a, homed.t(), a_sf, w_sf)  # bfloat16
    assert seen == []


@homed_gpu
def test_twin_counters_streams_and_graphs(monkeypatch, homed_weight):
    """Back-to-back twin launches on one stream, on two streams and in a replayed
    CUDA graph give the first launch's bits, and leave the claim counters zero."""
    monkeypatch.delenv(KILL, raising=False)
    w, w_sf, homed = homed_weight
    a, _, a_sf, _, _ = _problem(16, 7168, 7168, seed=6)
    first = mm_mxfp8(a, homed.t(), a_sf, w_sf, out_dtype=F16)
    outs = [mm_mxfp8(a, homed.t(), a_sf, w_sf, out_dtype=F16) for _ in range(200)]
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    side = []
    for i in range(50):
        with torch.cuda.stream(s1 if i % 2 else s2):
            side.append(mm_mxfp8(a, homed.t(), a_sf, w_sf, out_dtype=F16))
    torch.cuda.synchronize()
    assert all(torch.equal(o, first) for o in outs + side)
    out = _nan_out(16, 7168)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mm_mxfp8(a, homed.t(), a_sf, w_sf, out=out, out_dtype=F16)
    for _ in range(50):
        out.fill_(float("nan"))
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)
    index = torch.cuda.current_device()
    c0, c1 = gate.cake_locality.launch_counters(host.COUNTER_WORDS, index)
    torch.cuda.synchronize()
    assert int(c0.abs().sum()) == 0 and int(c1.abs().sum()) == 0


@homed_gpu
@pytest.mark.parametrize("n0", [3584, 3328, 256, 6912])
def test_twin_bits_at_any_cut(monkeypatch, n0):
    """The twin's output is the whole program's bits for any 256-row cut of the
    weight that leaves each die a shard, homed or not (the cut moves work
    between the dies, not values)."""
    a, w, a_sf, w_sf, _ = _problem(16, 7168, 7168, seed=7)
    whole = mm_mxfp8(a, w.t(), a_sf, w_sf, out_dtype=F16, backend="cake")
    monkeypatch.setattr(host, "TWIN_N0", n0)
    index = torch.cuda.current_device()
    table = gate.cake_locality.sm_table(index)
    entry = host._PROGRAMS.entry("T16_K3_S17_DOMAIN", explicit=True)
    out = _nan_out(16, 7168)
    host._launch_twin("T16_K3_S17_DOMAIN", a, w.t(), a_sf, w_sf, out, entry, table)
    torch.cuda.synchronize()
    assert torch.equal(out, whole)
