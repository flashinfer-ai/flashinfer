import threading

import pytest
import torch
import torch.nn.functional as F

from flashinfer import autotune
from flashinfer.autotuner import AutoTuner
from flashinfer.gemm import linear_swiglu
from flashinfer.gemm.gemm_base import _check_cudnn_plan_build_not_capturing
from flashinfer.utils import BackendSupportedError, get_compute_capability

import flashinfer.gemm.gated_mlp as ls


def _cc() -> int:
    major, minor = get_compute_capability(torch.device("cuda"))
    return major * 10 + minor


def _cudnn_ok() -> bool:
    return (
        ls.CUDNN_AVAILABLE
        and linear_swiglu.is_backend_supported("cudnn", _cc())
        and ls.cudnn.backend_version() >= ls._CUDNN_MIN_BACKEND_VERSION
    )


def _skip_unless(backend: str) -> None:
    if backend == "cudnn" and not _cudnn_ok():
        pytest.skip("cuDNN linear_swiglu needs SM100/SM103 and cuDNN >= 9.14")


@pytest.fixture(autouse=True)
def _clean_tuner():
    AutoTuner.get().clear_cache()
    ls._CUDNN_DECLINED.clear()
    yield
    AutoTuner.get().clear_cache()
    ls._CUDNN_DECLINED.clear()


class _StopBeforeLaunch(Exception):
    pass


def _record_runners(monkeypatch, pick=None, stop_at=None):
    """Record the runner classes each choose_one sees; optionally force a pick,
    or raise _StopBeforeLaunch at the stop_at-th selection (1-based)."""
    calls = []
    choose_one = AutoTuner.choose_one

    def recording(self, op, runners, *args, **kwargs):
        calls.append([type(r).__name__ for r in runners])
        if len(calls) == stop_at:
            raise _StopBeforeLaunch
        if pick is not None:
            names = [type(r).__name__ for r in runners]
            return runners[names.index(pick)], -1
        return choose_one(self, op, runners, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", recording)
    return calls


def _inputs(m, h, i, bias=False, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(2 * i, h, device="cuda", dtype=torch.bfloat16, generator=g) / h**0.5
    b = (
        torch.randn(2 * i, device="cuda", dtype=torch.bfloat16, generator=g)
        if bias
        else None
    )
    return x, w, b


def _reference(x, w, b):
    y = x.float() @ w.float().t()
    if b is not None:
        y = y + b.float()
    i = y.shape[1] // 2
    return F.silu(y[:, :i]) * y[:, i:]


def _check(out, ref):
    # bf16 output rounding plus, for "torch", the bf16 round trip of x @ W^T.
    rel = ((out.float() - ref).norm() / ref.norm().clamp_min(1e-6)).item()
    assert rel < 1e-2, rel
    torch.testing.assert_close(out.float(), ref, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("backend", ["auto", "cudnn", "torch"])
@pytest.mark.parametrize("m", [1, 7, 128, 4096])
@pytest.mark.parametrize("h,i", [(1024, 1536), (2048, 2816), (1000, 1004)])
def test_linear_swiglu_numerics(backend, m, h, i):
    _skip_unless(backend)
    x, w, _ = _inputs(m, h, i)
    out = linear_swiglu(x, w, backend=backend)
    assert out.shape == (m, i) and out.dtype == torch.bfloat16
    _check(out, _reference(x, w, None))


@pytest.mark.parametrize("backend", ["auto", "cudnn", "torch"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
def test_linear_swiglu_bias_out_dtype(backend, out_dtype, bias):
    _skip_unless(backend)
    x, w, b = _inputs(96, 1024, 1536, bias=bias)
    out = torch.empty(96, 1536, device="cuda", dtype=out_dtype)
    res = linear_swiglu(x, w, b, out=out, out_dtype=out_dtype, backend=backend)
    assert res is out
    _check(out, _reference(x, w, b))


def test_linear_swiglu_cudnn_matches_fp32_closer_than_unfused():
    # The fused graph keeps gate/up in fp32; only the output is rounded.
    _skip_unless("cudnn")
    x, w, _ = _inputs(256, 2048, 2816)
    ref = _reference(x, w, None)
    err = {
        be: ((linear_swiglu(x, w, backend=be).float() - ref).norm() / ref.norm()).item()
        for be in ("cudnn", "torch")
    }
    assert err["cudnn"] < err["torch"], err


@pytest.mark.parametrize("large", [False, True])
def test_linear_swiglu_auto_order_untuned(large):
    m = ls._UNTUNED_CUDNN_MIN_TOKENS if large else 32
    x, w, _ = _inputs(m, 1024, 1536)
    _check(linear_swiglu(x, w), _reference(x, w, None))
    expected = ["torch"]
    if _cudnn_ok():
        expected = ["cudnn", "torch"] if large else ["torch", "cudnn"]
    assert linear_swiglu.suitable_auto_backends == expected


def test_linear_swiglu_non_contiguous_weight():
    x, w, _ = _inputs(64, 1024, 1536)
    w_strided = torch.empty(2 * 1536, 2048, device="cuda", dtype=torch.bfloat16)[
        :, :1024
    ].copy_(w)
    ref = _reference(x, w, None)
    _check(linear_swiglu(x, w_strided, backend="torch"), ref)
    _check(linear_swiglu(x, w_strided), ref)
    if _cudnn_ok():
        assert linear_swiglu.suitable_auto_backends == ["torch"]
        with pytest.raises(ValueError, match="contiguous w_gate_up"):
            linear_swiglu(x, w_strided, backend="cudnn")


def test_linear_swiglu_cudnn_declines_old_backend(monkeypatch):
    _skip_unless("cudnn")
    monkeypatch.setattr(ls.cudnn, "backend_version", lambda: 91200)
    x, w, _ = _inputs(16, 1024, 1536)
    with pytest.raises(ValueError, match="cuDNN >= 9.14"):
        linear_swiglu(x, w, backend="cudnn")
    _check(linear_swiglu(x, w), _reference(x, w, None))
    assert linear_swiglu.suitable_auto_backends == ["torch"]


def test_linear_swiglu_cudnn_unsupported_arch_raises():
    if not ls.CUDNN_AVAILABLE or linear_swiglu.is_backend_supported("cudnn", _cc()):
        pytest.skip("needs cuDNN on an architecture the cuDNN backend does not serve")
    x, w, _ = _inputs(16, 1024, 1536)
    with pytest.raises(BackendSupportedError):
        linear_swiglu(x, w, backend="cudnn")
    _check(linear_swiglu(x, w), _reference(x, w, None))


def test_linear_swiglu_runtime_decline_falls_back(monkeypatch):
    _skip_unless("cudnn")

    def declined(**kwargs):
        raise ls.cudnn.cudnnGraphNotSupportedError("declined for the test")

    monkeypatch.setattr(ls, "_build_cudnn_linear_swiglu_graph", declined)
    x, w, _ = _inputs(ls._UNTUNED_CUDNN_MIN_TOKENS, 1024, 1536)
    _check(linear_swiglu(x, w), _reference(x, w, None))
    with pytest.raises(ls.cudnn.cudnnGraphNotSupportedError):
        linear_swiglu(x, w, backend="cudnn")


def test_linear_swiglu_bad_inputs():
    x, w, _ = _inputs(16, 1024, 1536)
    with pytest.raises(ValueError, match=r"\[2I, H\]"):
        linear_swiglu(x, w[:, :512])
    with pytest.raises(ValueError, match="bfloat16"):
        linear_swiglu(x.half(), w.half())
    with pytest.raises(ValueError, match="bias"):
        linear_swiglu(x, w, torch.zeros(1536, device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="out"):
        linear_swiglu(x, w, out=torch.empty(16, 1536, device="cuda"))


def test_linear_swiglu_empty_m():
    x, w, _ = _inputs(0, 1024, 1536)
    assert linear_swiglu(x, w).shape == (0, 1536)


@pytest.mark.parametrize("backend", ["auto", "cudnn"])
def test_linear_swiglu_autotune_round_trip(backend):
    _skip_unless(backend)
    x, w, b = _inputs(200, 1024, 1536, bias=True)
    ref = _reference(x, w, b)
    with autotune(True):
        tuned = linear_swiglu(x, w, b, backend=backend)
    _check(tuned, ref)
    # Later calls in the same and another M bucket reuse or fall back cleanly.
    _check(linear_swiglu(x, w, b, backend=backend), ref)
    x2, _, _ = _inputs(3000, 1024, 1536, seed=1)
    _check(linear_swiglu(x2, w, b, backend=backend), _reference(x2, w, b))


@pytest.mark.parametrize("backend", ["auto", "cudnn", "torch"])
@pytest.mark.parametrize("tuned", [False, True])
def test_linear_swiglu_cuda_graph_replay(backend, tuned):
    _skip_unless(backend)
    x, w, b = _inputs(48, 1024, 1536, bias=True)
    out = torch.empty(48, 1536, device="cuda", dtype=torch.bfloat16)
    with autotune(tuned):
        linear_swiglu(x, w, b, out=out, backend=backend)  # warm-up builds the plan
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        linear_swiglu(x, w, b, out=out, backend=backend)
    for seed in (1, 2):
        x_new, _, _ = _inputs(48, 1024, 1536, seed=seed)
        x.copy_(x_new)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _check(out, _reference(x, w, b))


def test_linear_swiglu_capture_without_warmup_refuses():
    _skip_unless("cudnn")
    x, w, _ = _inputs(40, 1032, 1544)
    out = torch.empty(40, 1544, device="cuda", dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(ls.CudnnCaptureUnsafeError), torch.cuda.graph(graph):
        linear_swiglu(x, w, out=out, backend="cudnn")


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m", [2, 1024])
@pytest.mark.parametrize("layout", ["padded", "misaligned"])
def test_linear_swiglu_out_view_keeps_neighbours(layout, m, out_dtype):
    h, i = 256, 128
    x, w, _ = _inputs(m, h, i)
    ref = _reference(x, w, None)
    sentinel = 7.0
    for backend in ["auto", "torch", "cudnn"]:
        if backend == "cudnn" and not _cudnn_ok():
            continue
        if layout == "padded":
            buf = torch.full((m, 2 * i), sentinel, device="cuda", dtype=out_dtype)
            out = buf[:, :i]
        else:
            buf = torch.full((m * i + 1,), sentinel, device="cuda", dtype=out_dtype)
            out = buf[1:].view(m, i)
        if backend == "cudnn":
            with pytest.raises(ValueError, match="contiguous out|aligned out"):
                linear_swiglu(x, w, out=out, out_dtype=out_dtype, backend=backend)
            continue
        linear_swiglu(x, w, out=out, out_dtype=out_dtype, backend=backend)
        _check(out, ref)
        if layout == "padded":
            assert (buf[:, i:] == sentinel).all()
        else:
            assert buf[0].item() == sentinel


@pytest.mark.parametrize("backend", ["auto", "cudnn", "torch"])
def test_linear_swiglu_zero_width(backend):
    _skip_unless(backend)
    x = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    assert linear_swiglu(x, w, backend=backend).shape == (2, 0)
    # H = 0: the product is 0, so the output is silu(b_gate) * b_up.
    x0 = torch.empty(4, 0, device="cuda", dtype=torch.bfloat16)
    w0 = torch.empty(2 * 64, 0, device="cuda", dtype=torch.bfloat16)
    b0 = torch.randn(2 * 64, device="cuda", dtype=torch.bfloat16)
    if backend == "cudnn":
        with pytest.raises(ValueError, match="H > 0"):
            linear_swiglu(x0, w0, b0, backend=backend)
        return
    _check(linear_swiglu(x0, w0, b0, backend=backend), _reference(x0, w0, b0))


def test_linear_swiglu_auto_choice_is_per_call(monkeypatch):
    """A concurrent call that rewrites the decorator's shared backend list
    while this call allocates its output must not change this call's
    backends. The selection is recorded and nothing is launched for it."""
    _skip_unless("cudnn")
    m, h, i = ls._UNTUNED_CUDNN_MIN_TOKENS, 1024, 1536
    x, w, _ = _inputs(m, h, i)
    w_padded = torch.zeros(2 * i, 2 * h, device="cuda", dtype=torch.bfloat16)
    w_padded[:, :h] = w
    w_padded = w_padded[:, :h]  # row pitch 2H: cuDNN declines it
    calls = _record_runners(monkeypatch, stop_at=2)
    empty = torch.empty
    interleaved = []

    def other_call_first(*args, **kwargs):
        if not interleaved:
            interleaved.append(True)
            linear_swiglu(x, w)  # contiguous: puts cuDNN first
            assert linear_swiglu.suitable_auto_backends == ["cudnn", "torch"]
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", other_call_first)
    with pytest.raises(_StopBeforeLaunch):
        linear_swiglu(x, w_padded)  # allocates out: the interleaving point
    assert interleaved
    assert calls == [
        ["_CudnnLinearSwigluRunner", "_TorchLinearSwigluRunner"],
        ["_TorchLinearSwigluRunner"],
    ]


def test_linear_swiglu_decline_falls_back_when_cudnn_is_second(monkeypatch):
    _skip_unless("cudnn")

    def declined(**kwargs):
        raise ls.cudnn.cudnnGraphNotSupportedError("declined for the test")

    monkeypatch.setattr(ls, "_build_cudnn_linear_swiglu_graph", declined)
    # Small M lists torch first; a tuned cuDNN winner is the second runner.
    calls = _record_runners(monkeypatch, pick="_CudnnLinearSwigluRunner")
    x, w, _ = _inputs(16, 1024, 1536)
    _check(linear_swiglu(x, w), _reference(x, w, None))
    assert calls == [["_TorchLinearSwigluRunner", "_CudnnLinearSwigluRunner"]]


def test_linear_swiglu_decline_then_capture(monkeypatch):
    _skip_unless("cudnn")

    def declined(**kwargs):
        # Like the real build: refuse under capture before cuDNN can decline.
        _check_cudnn_plan_build_not_capturing("GEMM")
        raise ls.cudnn.cudnnGraphNotSupportedError("declined for the test")

    monkeypatch.setattr(ls, "_build_cudnn_linear_swiglu_graph", declined)
    m = ls._UNTUNED_CUDNN_MIN_TOKENS
    x, w, _ = _inputs(m, 1024, 1536)
    out = torch.empty(m, 1536, device="cuda", dtype=torch.bfloat16)
    linear_swiglu(x, w, out=out)  # warm-up: cuDNN declines, torch runs
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        linear_swiglu(x, w, out=out)
    x.copy_(_inputs(m, 1024, 1536, seed=3)[0])
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    _check(out, _reference(x, w, None))


def test_linear_swiglu_runner_cache_keys_separate_dtypes():
    x, w, b = _inputs(8, 1024, 1536, bias=True)
    ws = torch.empty(1, device="cuda", dtype=torch.uint8)
    for runner in (ls._torch_runner(False), ls._cudnn_runner(False)):
        keys = {
            runner.get_cache_key_extras(
                [x, w, bias, torch.empty(8, 1536, device="cuda", dtype=dt), ws]
            )
            for dt in (torch.bfloat16, torch.float32)
            for bias in (None, b)
        }
        assert len(keys) == 4


class _RecordingGraph:
    """Delegates to a cuDNN graph, recording the stream each execute runs on."""

    def __init__(self, graph, seen):
        self._graph, self._seen = graph, seen

    def __getattr__(self, name):
        return getattr(self._graph, name)

    def _record(self, handle):
        self._seen[threading.current_thread().name] = ls.cudnn.get_stream(handle)

    def execute(self, *args, handle, **kwargs):
        self._record(handle)
        return self._graph.execute(*args, handle=handle, **kwargs)

    def execute_plan_at_index(self, *args, handle, **kwargs):
        self._record(handle)
        return self._graph.execute_plan_at_index(*args, handle=handle, **kwargs)


def test_linear_swiglu_cudnn_launches_on_callers_stream(monkeypatch):
    """A second thread binding its stream between this call's plan lookup and
    execute must not move this call's launch to that stream."""
    _skip_unless("cudnn")
    x, w, _ = _inputs(256, 1024, 1536)
    ref = _reference(x, w, None)
    linear_swiglu(x, w, backend="cudnn")  # build the plan outside the race
    torch.cuda.synchronize()

    seen = {}
    get_graph = ls._get_cudnn_override_graph
    monkeypatch.setattr(
        ls,
        "_get_cudnn_override_graph",
        lambda *a, **k: _RecordingGraph(get_graph(*a, **k), seen),
    )
    at_lookup, b_done = threading.Event(), threading.Event()
    lookup = ls._get_cudnn_plan_index_for_tactic

    def pausing_lookup(*args, **kwargs):
        index = lookup(*args, **kwargs)
        if threading.current_thread().name == "A":
            at_lookup.set()
            assert b_done.wait(60), "thread B did not finish"
        return index

    monkeypatch.setattr(ls, "_get_cudnn_plan_index_for_tactic", pausing_lookup)
    streams = {"A": torch.cuda.Stream(), "B": torch.cuda.Stream()}
    outs, errors = {}, []

    def call(name):
        try:
            if name == "B":
                assert at_lookup.wait(60), "thread A did not reach the plan lookup"
            with torch.cuda.stream(streams[name]):
                outs[name] = linear_swiglu(x, w, backend="cudnn")
        except BaseException as exc:  # surfaced below
            errors.append(exc)
        finally:
            if name == "B":
                b_done.set()

    threads = [threading.Thread(target=call, args=(n,), name=n) for n in "AB"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    torch.cuda.synchronize()
    assert not errors, errors
    assert seen == {n: s.cuda_stream for n, s in streams.items()}
    for out in outs.values():
        _check(out, ref)


def test_linear_swiglu_cudnn_checks_up_half_alignment():
    _skip_unless("cudnn")
    # Bias up half at byte 2 * 1004 = 2008, 8 bytes off a 16-byte boundary.
    x, w, b = _inputs(64, 1000, 1004, bias=True)
    with pytest.raises(ValueError, match="aligned up half of bias"):
        linear_swiglu(x, w, b, backend="cudnn")
    _check(linear_swiglu(x, w, b), _reference(x, w, b))
    # w_gate_up up half at byte 2 * 1001 * 1001, 2 bytes off.
    x, w, _ = _inputs(64, 1001, 1001)
    with pytest.raises(ValueError, match="aligned up half of w_gate_up"):
        linear_swiglu(x, w, backend="cudnn")
    _check(linear_swiglu(x, w), _reference(x, w, None))


def test_linear_swiglu_cold_build_keeps_concurrent_gemm_stream(monkeypatch):
    """Building an unseen graph on stream B must not rebind the shared GEMM
    handle that a concurrent mm_bf16 on stream A has bound but not launched."""
    _skip_unless("cudnn")
    import flashinfer.gemm.gemm_base as gemm_base
    from flashinfer import mm_bf16

    g = torch.Generator(device="cuda").manual_seed(5)
    a = torch.randn(128, 1024, device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16, generator=g).t()
    mm_bf16(a, b, backend="cudnn")  # warm: A only binds, looks up and launches
    x, w, _ = _inputs(48, 1040, 1552)  # a shape no other test builds
    ls._build_cudnn_linear_swiglu_graph.cache_clear()
    torch.cuda.synchronize()

    at_lookup, b_done = threading.Event(), threading.Event()
    seen = {}
    lookup = gemm_base._get_cudnn_plan_index_for_tactic

    def pausing_lookup(*args, **kwargs):
        if threading.current_thread().name == "A":
            at_lookup.set()
            assert b_done.wait(60), "thread B did not finish"
            handle = gemm_base._cudnn_handles[a.device.index]
            seen["A"] = ls.cudnn.get_stream(handle)
        return lookup(*args, **kwargs)

    monkeypatch.setattr(gemm_base, "_get_cudnn_plan_index_for_tactic", pausing_lookup)
    streams = {"A": torch.cuda.Stream(), "B": torch.cuda.Stream()}
    outs, errors = {}, []

    def call(name):
        try:
            if name == "B":
                assert at_lookup.wait(60), "thread A did not reach the plan lookup"
            with torch.cuda.stream(streams[name]):
                if name == "A":
                    outs[name] = mm_bf16(a, b, backend="cudnn")
                else:
                    outs[name] = linear_swiglu(x, w, backend="cudnn")
        except BaseException as exc:  # surfaced below
            errors.append(exc)
        finally:
            if name == "B":
                b_done.set()

    threads = [threading.Thread(target=call, args=(n,), name=n) for n in "AB"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    torch.cuda.synchronize()
    assert not errors, errors
    assert seen == {"A": streams["A"].cuda_stream}
    torch.testing.assert_close(
        outs["A"].float(), a.float() @ b.float(), atol=0.5, rtol=2e-2
    )
    _check(outs["B"], _reference(x, w, None))
