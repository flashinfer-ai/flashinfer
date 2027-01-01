"""Tests for the generated sm_107a BF16 lm_head program of
``mm_bf16(backend="cake")`` and of its ``auto`` route on a weight homed as
``mm_bf16``'s docstring describes (``_home`` below is that example, line for
line).

The program is one launch over both dies' halves of a ``(20480, 7168)`` weight;
``auto`` runs it at 1, 2, 4, 8 and 16 tokens on a homed weight only, and
``backend="cake"`` on a weight that is not homed raises.  The GPU tests (a
212-SM sm_107a device with an SM table, a CUDA 13.5 toolkit and the memory at
its full clock) check it against an FP64 reference, no less accurate than
``mm_bf16``'s cuDNN backend on the same inputs.
"""

import inspect
import math
import textwrap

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


def test_requirement_admits_explicit_cake_only():
    assert _cake_mm_bf16_requirement(None, None, backend="cake") is True
    assert _cake_mm_bf16_requirement(None, None, backend="auto") is False
    assert {(n, 20480) for n in TOKENS} == host.CELL_OUTPUTS


# The homing of mm_bf16's docstring ("cake" notes), line for line
# (test_home_is_the_documented_example): the only homing the program serves.
def _home(w):
    from flashinfer import cake_locality

    dev = w.device  # w: the contiguous (20480, 7168) bfloat16 weight
    ok = cake_locality.sm_table(dev) is not None
    if ok and cake_locality.memory_at_full_clock(dev):
        w_homed = cake_locality.split_empty(w.shape, w.dtype, 146800640, dev)
        w_homed.copy_(w)
        cake_locality.reserve_launch_counters(2, dev)
        w = w_homed  # pass w.t() as b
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
        mm_bf16.__doc__, "from flashinfer import cake_locality"
    )
    assert host.HOMED_CUT == 146800640 == 70 * 2 * 1024 * 1024
    assert not hasattr(host, "localize_weights")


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
    return w, _home(w)


def _errors(out, ref):
    d = out.double() - ref
    return float(d.norm() / ref.norm()), float(d.abs().max() / ref.abs().max())


def _ulp(x, dtype):
    return 2.0 ** math.floor(math.log2(abs(x))) * torch.finfo(dtype).eps


@gpu
def test_documented_homing(weights):
    w, homed = weights
    index = torch.cuda.current_device()
    assert homed is not w and torch.equal(homed, w)
    assert host.weight_homed(homed.t(), index) and not host.weight_homed(w.t(), index)
    p = torch.nn.Parameter(homed, requires_grad=False)
    assert host.weight_homed(p.t(), index)
    assert not host.weight_homed(homed.clone().t(), index)  # a copy is not homed


@gpu
def test_explicit_cake_needs_the_documented_homing(monkeypatch, weights):
    """A caller that did not home W: explicit cake raises the documented error
    (an ordinary W, a W split at another cut), auto keeps the other backends."""
    monkeypatch.delenv(KILL, raising=False)
    w, _ = weights
    index = torch.cuda.current_device()
    unit = gate.cake_locality.granularity(index)
    other = gate.cake_locality.split_empty(w.shape, w.dtype, 69 * unit, index)
    other.copy_(w)
    assert not host.weight_homed(other.t(), index)
    seen = []
    real = host._PROGRAMS.entry
    monkeypatch.setattr(
        host._PROGRAMS,
        "entry",
        lambda p, **kw: (seen.append(p), real(p, **kw))[1],
    )
    a = torch.randn(4, 7168, device="cuda").to(BF16)
    for unhomed in (w, other):
        with pytest.raises(NotImplementedError) as error:
            mm_bf16(a, unhomed.t(), backend="cake")
        message = str(error.value)
        assert "homed" in message and "mm_bf16's docstring" in message
        assert "must not pass backend='cake'" in message
        auto = mm_bf16(a, unhomed.t(), backend="auto")
        torch.testing.assert_close(auto, mm_bf16(a, w.t(), backend="cudnn"))
    assert seen == []


@pytest.mark.parametrize("k_tiles", [1, 16, 17])
def test_pipeline_tail(k_tiles):
    """Exercise a short ring, a full ring and the first slot reuse directly."""
    if not torch.cuda.is_available() or not gate.is_sm107(torch.device("cuda")):
        pytest.skip("requires SM107")
    if not gate._toolkit_supported():
        pytest.skip("requires CUDA 13.5 or newer")
    import tvm_ffi

    index = torch.cuda.current_device()
    table = gate.cake_locality.sm_table(index)
    if table is None:
        pytest.skip("requires an SM table")

    # Use the generated binding so we can vary K independently of public routing.
    m, n, k = 2048, 4, 64 * k_tiles
    m0 = m // 2
    g = torch.Generator(device="cuda").manual_seed(k_tiles)
    a = torch.randint(-1, 2, (1, n, k), generator=g, device="cuda", dtype=BF16)
    w = torch.randint(-1, 2, (1, m, k), generator=g, device="cuda", dtype=BF16)
    out = torch.full((1, n, m), float("nan"), device="cuda", dtype=BF16)
    counters = [
        torch.zeros(host.COUNTER_WORDS, device="cuda", dtype=torch.int32)
        for _ in range(2)
    ]
    entry = host._PROGRAMS.entry(host.PROGRAM, explicit=True, device_index=index)
    with tvm_ffi.use_torch_stream():
        entry(
            a,
            out,
            m,
            n,
            k,
            1,
            m0,
            w[:, :m0],
            counters[0],
            w[:, m0:],
            counters[1],
            table.entries,
            *host.launch_grid(host.PROGRAM, m, n, 1, m0),
        )
    ref = (a.float() @ w.float().transpose(1, 2)).to(BF16)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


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
    with monkeypatch.context() as patched:
        # the bits do not depend on the placement: the program on an ordinary W
        patched.setattr(host, "weight_homed", lambda b, index: True)
        plain = mm_bf16(a, w.t(), backend="cake")
    assert torch.equal(plain, out), "the same bits on an ordinary weight"
    seen = []
    real = host._PROGRAMS.entry
    monkeypatch.setattr(
        host._PROGRAMS,
        "entry",
        lambda p, **kw: (seen.append(p), real(p, **kw))[1],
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
        lambda p, **kw: (seen.append(p), real(p, **kw))[1],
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
