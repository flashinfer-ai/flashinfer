"""Host-only contracts for backend and capability decorators."""

import asyncio
import contextvars
import copy
import inspect
import pickle
import threading

import pytest

import flashinfer
import flashinfer.api_logging as api_logging
from flashinfer.utils import (
    BackendSupportedError,
    supported_compute_capability,
    backend_requirement,
    experimental_backend,
)


@pytest.mark.cpu_only
def test_supported_compute_capability():
    """Test the supported_compute_capability decorator."""

    @supported_compute_capability([80, 86, 89, 90])
    def my_function(x, y):
        return x + y

    # Check attributes
    assert hasattr(my_function, "_supported_ccs"), "Missing _supported_ccs attribute"
    assert my_function._supported_ccs == {80, 86, 89, 90}, "Incorrect _supported_ccs"

    # Check method
    assert hasattr(my_function, "is_compute_capability_supported"), "Missing method"
    assert my_function.is_compute_capability_supported(80) is True
    assert my_function.is_compute_capability_supported(75) is False

    # Check function still works
    result = my_function(5, 10)
    assert result == 15, "Function doesn't work correctly"


@pytest.mark.cpu_only
def test_input_validation():
    """Test that the decorator validates input correctly."""

    # Test rejection of non-iterable
    with pytest.raises(TypeError, match="must be an iterable"):

        @supported_compute_capability(80)
        def func1():
            pass

    # Test rejection of string values
    with pytest.raises(TypeError, match="must be an integer"):

        @supported_compute_capability(["80", "86"])
        def func2():
            pass

    # Test rejection of float values
    with pytest.raises(TypeError, match="must be an integer"):

        @supported_compute_capability([80.0, 86])
        def func3():
            pass

    # Test rejection of bool values
    with pytest.raises(TypeError, match="got bool"):

        @supported_compute_capability([True, False])
        def func4():
            pass

    # Test acceptance of valid integers
    @supported_compute_capability([75, 80, 86, 89, 90, 100, 103, 110, 120])
    def func5():
        pass

    assert func5._supported_ccs == {75, 80, 86, 89, 90, 100, 103, 110, 120}


@pytest.mark.cpu_only
def test_backend_requirement_support_checks():
    """Test the backend_requirement decorator support checks."""

    @supported_compute_capability([80, 86, 89, 90])
    def _cudnn_check_my_kernel(x, backend):
        return True

    @supported_compute_capability([75, 80, 86, 89, 90])
    def _cutlass_check_my_kernel(x, backend):
        return True

    def _common_check(x, backend):
        # Common requirement: must be 2D
        return x.dim() == 2

    @backend_requirement(
        {"cudnn": _cudnn_check_my_kernel, "cutlass": _cutlass_check_my_kernel},
        common_check=_common_check,
    )
    def my_kernel(x, backend="cudnn"):
        return x * 2

    # Check methods added
    assert hasattr(my_kernel, "is_backend_supported"), "Missing is_backend_supported"
    assert hasattr(my_kernel, "is_compute_capability_supported"), (
        "Missing is_compute_capability_supported"
    )

    # Check backend support
    assert my_kernel.is_backend_supported("cutlass") is True
    assert my_kernel.is_backend_supported("cudnn") is True
    assert my_kernel.is_backend_supported("trtllm") is False

    # Check compute capability support
    assert my_kernel.is_backend_supported("cutlass", 80) is True
    assert my_kernel.is_backend_supported("cutlass", 75) is True  # cutlass supports 75
    assert (
        my_kernel.is_backend_supported("cudnn", 75) is False
    )  # cudnn does NOT support 75
    assert my_kernel.is_backend_supported("cudnn", 80) is True

    # Check cross-backend compute capability
    assert my_kernel.is_compute_capability_supported(75) is True  # cutlass has it
    assert my_kernel.is_compute_capability_supported(80) is True  # both have it
    assert my_kernel.is_compute_capability_supported(70) is False  # neither has it


@pytest.mark.cpu_only
def test_has_backend():
    """Test the has_backend method."""

    @backend_requirement({"cudnn": lambda x: True, "cutlass": lambda x: True})
    def my_kernel(x, backend="cudnn"):
        return x * 2

    assert my_kernel.has_backend("cudnn") is True
    assert my_kernel.has_backend("cutlass") is True
    assert my_kernel.has_backend("random_backend") is False


@pytest.mark.cpu_only
def test_has_backend_choices():
    """Test the has_backend_choices method."""

    @backend_requirement({"cudnn": lambda x: True, "cutlass": lambda x: True})
    def my_kernel(x, backend="cudnn"):
        return x * 2

    @backend_requirement({})
    def my_kernel_no_backend(x):
        return x * 2

    assert my_kernel.has_backend_choices() is True
    assert my_kernel_no_backend.has_backend_choices() is False


@pytest.mark.cpu_only
def test_functools_wraps_preserves_metadata():
    """Test that backend_requirement preserves function metadata with functools.wraps."""

    @supported_compute_capability([80, 86, 89, 90])
    def _check(x, backend):
        return True

    @backend_requirement({"backend": _check})
    def my_documented_function(x, backend="backend"):
        """This is my function's docstring."""
        return x * 2

    # Verify that function metadata is preserved
    assert my_documented_function.__name__ == "my_documented_function"
    assert my_documented_function.__doc__ == "This is my function's docstring."

    # Verify that added methods still exist
    assert hasattr(my_documented_function, "is_backend_supported")
    assert hasattr(my_documented_function, "is_compute_capability_supported")


@pytest.mark.cpu_only
def test_experimental_backend_excluded_from_auto_unless_allowed(monkeypatch):
    """@experimental_backend checkers stay out of backend="auto" without the opt-in."""
    monkeypatch.delenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", raising=False)
    # The once-per-(api, backend) registry is module state that outlives a test.
    # pytest.warns below needs the pair unseen, so start from an empty set rather
    # than depending on this module never being collected twice in one process.
    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())

    def _check_stable(x, backend="auto"):
        return True

    @experimental_backend
    def _check_risky(x, backend="auto"):
        return True

    # No tensor inputs here, so capability is None; accept it explicitly.
    for checker in (_check_stable, _check_risky):
        checker.is_compute_capability_supported = lambda cc: True

    def _prefer_risky(backends, *args, **kwargs):
        return [b for b in ("risky", "stable") if b in backends]

    @backend_requirement(
        {"stable": _check_stable, "risky": _check_risky}, heuristic_func=_prefer_risky
    )
    def my_kernel(x, backend="auto"):
        return my_kernel.suitable_auto_backends[0] if backend == "auto" else backend

    assert my_kernel.experimental_backends == frozenset({"risky"})
    assert my_kernel(1) == "stable"  # gate off: experimental skipped

    # Explicit selection is always allowed; the first use of the pair warns once.
    with pytest.warns(UserWarning, match="risky"):
        assert my_kernel(1, backend="risky") == "risky"

    monkeypatch.setenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", "1")
    assert my_kernel(1) == "risky"  # gate on: heuristic may pick it


@pytest.mark.cpu_only
def test_bypass_skips_backend_selection_and_checks():
    """A call the ``bypass`` predicate claims runs the function directly: no requirement check, no heuristic, no
    capability lookup. Every other call keeps the full selection."""
    calls = []

    def _check_a(x, backend="auto", own_mode=False):
        calls.append("check_a")
        return True

    def _common(x, backend="auto", own_mode=False):
        calls.append("common")
        return True

    _check_a.is_compute_capability_supported = lambda cc: True

    def _heuristic(backends, *args, **kwargs):
        calls.append("heuristic")
        return backends

    @backend_requirement(
        {"a": _check_a},
        common_check=_common,
        heuristic_func=_heuristic,
        bypass=lambda *args, **kwargs: kwargs.get("own_mode", False),
    )
    def my_kernel(x, backend="auto", *, own_mode=False):
        return "own" if own_mode else my_kernel.suitable_auto_backends[0]

    assert my_kernel(1, own_mode=True) == "own"
    assert calls == []
    # also with an explicit backend and skip_check: the predicate decides before either is looked at
    assert my_kernel(1, backend="b", own_mode=True, skip_check=True) == "own"
    assert calls == []

    assert my_kernel(1) == "a"
    assert calls == ["common", "check_a", "heuristic"]


def _make_sign_dispatch_kernel(body=None):
    def _check_a(x, backend="auto"):
        return x > 0

    def _check_b(x, backend="auto"):
        return x < 0

    for checker in (_check_a, _check_b):
        checker.is_compute_capability_supported = lambda cc: True

    @backend_requirement(
        {"a": _check_a, "b": _check_b},
        heuristic_func=lambda backends, x, backend="auto": list(backends),
    )
    def kernel(x, backend="auto"):
        if body is not None:
            return body(kernel, x, backend)
        return kernel.get_suitable_auto_backends() if backend == "auto" else [backend]

    return kernel


@pytest.mark.cpu_only
def test_auto_backends_isolated_across_threads():
    """Concurrent auto calls must not read each other's backend selection."""
    paused = threading.Event()
    proceed = threading.Event()

    def _body(kernel, x, backend):
        if x > 0:
            paused.set()
            assert proceed.wait(timeout=5)
        return kernel.get_suitable_auto_backends()

    kernel = _make_sign_dispatch_kernel(_body)
    results = {}
    errors = []

    def _run_positive():
        try:
            results["pos"] = kernel(1)
            results["pos_after_accessor"] = kernel.get_suitable_auto_backends()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run_positive)
    thread.start()
    assert paused.wait(timeout=5)
    results["neg"] = kernel(-1)
    proceed.set()
    thread.join(timeout=5)

    assert not errors
    assert results == {"pos": ["a"], "neg": ["b"], "pos_after_accessor": []}
    assert kernel.get_suitable_auto_backends() == []
    assert kernel.suitable_auto_backends == ["b"]


@pytest.mark.cpu_only
def test_auto_backends_isolated_across_asyncio_tasks():
    """Concurrent asyncio tasks must keep independent auto backend selections."""
    kernel = _make_sign_dispatch_kernel()
    a_selected = asyncio.Event()
    b_selected = asyncio.Event()

    async def _task(x, mine, other):
        seen_active = kernel(x)
        mine.set()
        await asyncio.wait_for(other.wait(), timeout=5)
        return (seen_active, kernel.get_suitable_auto_backends())

    async def _main():
        return await asyncio.gather(
            _task(1, a_selected, b_selected),
            _task(-1, b_selected, a_selected),
        )

    res_a, res_b = asyncio.run(_main())
    assert res_a == (["a"], [])
    assert res_b == (["b"], [])
    assert kernel.suitable_auto_backends == ["b"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("inner_fails", [False, True])
def test_auto_backends_nested_call_restores_outer(inner_fails):
    """Nested auto calls must restore the outer selection on return or error."""
    seen = {}

    def _body(kernel, x, backend):
        if x > 0:
            seen["outer_before"] = kernel.get_suitable_auto_backends()
            if inner_fails:
                with pytest.raises(RuntimeError, match="inner boom"):
                    kernel(-1)
            else:
                seen["inner"] = kernel(-1)
            seen["outer_after"] = kernel.get_suitable_auto_backends()
        else:
            seen["inner_active"] = kernel.get_suitable_auto_backends()
            if inner_fails:
                raise RuntimeError("inner boom")
        return kernel.get_suitable_auto_backends()

    kernel = _make_sign_dispatch_kernel(_body)
    assert kernel(1) == ["a"]
    assert seen["outer_before"] == ["a"]
    assert seen["inner_active"] == ["b"]
    assert seen["outer_after"] == ["a"]
    assert kernel.get_suitable_auto_backends() == []
    assert kernel.suitable_auto_backends == ["b"]


@pytest.mark.cpu_only
def test_auto_backends_exception_resets_and_last_call_record():
    """Exceptions reset the ContextVar and returned lists are fresh copies."""

    def _body(kernel, x, backend):
        active = kernel.get_suitable_auto_backends()
        assert active == ["a"]
        active.append("tampered")
        assert kernel.get_suitable_auto_backends() == ["a"]
        raise RuntimeError("boom")

    kernel = _make_sign_dispatch_kernel(_body)
    assert kernel.get_suitable_auto_backends() == []
    assert kernel.suitable_auto_backends == []

    with pytest.raises(RuntimeError, match="boom"):
        kernel(1)
    assert kernel.get_suitable_auto_backends() == []
    assert kernel.suitable_auto_backends == ["a"]

    # A failed selection must not clobber the previous completed last-call value.
    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        kernel(0)
    assert kernel.get_suitable_auto_backends() == []
    assert kernel.suitable_auto_backends == ["a"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("form", ["keyword", "positional", "default"])
def test_auto_backends_skip_check_selects_and_isolates(form):
    """skip_check=True still selects per call for keyword, positional, and default auto."""
    paused = threading.Event()
    proceed = threading.Event()

    def _call(kernel, x):
        if form == "keyword":
            return kernel(x, backend="auto", skip_check=True)
        if form == "positional":
            return kernel(x, "auto", skip_check=True)
        return kernel(x, skip_check=True)

    def _body(kernel, x, backend):
        if x > 0:
            paused.set()
            assert proceed.wait(timeout=5)
        return kernel.get_suitable_auto_backends()

    kernel = _make_sign_dispatch_kernel(_body)
    results = {}
    errors = []

    def _run_pos():
        try:
            results["pos"] = _call(kernel, 1)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run_pos)
    thread.start()
    assert paused.wait(timeout=5)
    results["neg"] = _call(kernel, -1)
    proceed.set()
    thread.join(timeout=5)

    assert not errors
    assert results == {"pos": ["a"], "neg": ["b"]}

    with pytest.raises(BackendSupportedError, match="No suitable auto backends"):
        _call(kernel, 0)

    # Explicit backend with skip_check=True bypasses selection and leaves accessor empty.
    assert kernel(0, backend="a", skip_check=True) == []
    assert kernel.get_suitable_auto_backends() == []


@pytest.mark.cpu_only
def test_backend_requirement_binds_methods():
    """The plain function wrapper must bind cleanly when decorating a method."""

    def _check_a(self, x, backend="auto"):
        return x > 0

    _check_a.is_compute_capability_supported = lambda cc: True

    class Runner:
        @backend_requirement(
            {"a": _check_a},
            heuristic_func=lambda backends, self, x, backend="auto": list(backends),
        )
        def run(self, x, backend="auto"):
            return self.run.get_suitable_auto_backends()

    runner = Runner()
    assert runner.run(1) == ["a"]


@pytest.mark.cpu_only
def test_auto_backends_child_task_and_copied_context():
    """Copied contexts and child tasks use their own selection on auto calls."""
    parent_done = None
    child_task = None
    observed = {}

    async def _child(kernel):
        await parent_done.wait()
        observed["child_before"] = kernel.get_suitable_auto_backends()
        observed["child_call"] = kernel(-1, backend="auto")
        observed["child_after"] = kernel.get_suitable_auto_backends()
        observed["child_alias"] = kernel.suitable_auto_backends

    def _body(kernel, x, backend):
        nonlocal child_task
        if x > 0:
            child_task = asyncio.create_task(_child(kernel))
        return kernel.get_suitable_auto_backends()

    kernel = _make_sign_dispatch_kernel(_body)

    async def _run():
        nonlocal parent_done
        parent_done = asyncio.Event()
        observed["parent_call"] = kernel(1, backend="auto")
        parent_done.set()
        await child_task

    asyncio.run(_run())
    assert observed == {
        "parent_call": ["a"],
        "child_before": [],
        "child_call": ["b"],
        "child_after": [],
        "child_alias": ["b"],
    }

    # A copied-context worker that outlives its parent still records its own
    # selection as the plain last-call record instead of keeping the parent's.
    captured_ctx = {}
    ctx_ready = threading.Event()
    worker_started = threading.Event()
    parent_exited = threading.Event()
    worker_out = {}
    worker_errors = []

    def _ctx_body(fn, x, backend):
        if x > 0:
            captured_ctx["ctx"] = contextvars.copy_context()
            ctx_ready.set()
            assert worker_started.wait(timeout=5)
        else:
            worker_started.set()
            assert parent_exited.wait(timeout=5)
        return fn.get_suitable_auto_backends()

    ctx_kernel = _make_sign_dispatch_kernel(_ctx_body)

    def _run_parent():
        worker_out["parent"] = ctx_kernel(1, backend="auto")
        parent_exited.set()

    parent_thread = threading.Thread(target=_run_parent)
    parent_thread.start()
    assert ctx_ready.wait(timeout=5)

    def _run_worker():
        try:
            worker_out["worker"] = captured_ctx["ctx"].run(
                ctx_kernel, -1, backend="auto"
            )
            worker_out["worker_after"] = captured_ctx["ctx"].run(
                ctx_kernel.get_suitable_auto_backends
            )
        except BaseException as exc:
            worker_errors.append(exc)

    worker_thread = threading.Thread(target=_run_worker)
    worker_thread.start()
    parent_thread.join(timeout=5)
    worker_thread.join(timeout=5)

    assert not worker_errors
    assert worker_out == {"parent": ["a"], "worker": ["b"], "worker_after": []}
    assert ctx_kernel.get_suitable_auto_backends() == []
    assert ctx_kernel.suitable_auto_backends == ["b"]


def _picklable_check_a(x, backend="auto"):
    return True


_picklable_check_a.is_compute_capability_supported = lambda cc: True


def _picklable_heuristic(backends, x, backend="auto"):
    return list(backends)


@backend_requirement(
    {"a": _picklable_check_a},
    heuristic_func=_picklable_heuristic,
)
def _picklable_kernel(x, backend="auto"):
    return _picklable_kernel.get_suitable_auto_backends()


class _ApiHolder:
    def __init__(self, fn):
        self.fn = fn


@pytest.mark.cpu_only
def test_backend_requirement_pickle_and_deepcopy():
    """@backend_requirement must keep decorated APIs as plain picklable functions."""
    assert inspect.isfunction(_picklable_kernel)
    assert pickle.loads(pickle.dumps(_picklable_kernel)) is _picklable_kernel
    assert copy.deepcopy(_ApiHolder(_picklable_kernel)).fn is _picklable_kernel
    assert _picklable_kernel(1) == ["a"]

    assert inspect.isfunction(flashinfer.mm_fp4)
    assert pickle.loads(pickle.dumps(flashinfer.mm_fp4)) is flashinfer.mm_fp4
    assert copy.deepcopy(_ApiHolder(flashinfer.mm_fp4)).fn is flashinfer.mm_fp4


@pytest.mark.cpu_only
def test_auto_backends_dropped_experimental_hint_isolated_across_threads(monkeypatch):
    """Concurrent failures must report only their own dropped experimental backends."""
    monkeypatch.delenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", raising=False)
    paused = threading.Event()
    proceed = threading.Event()

    def _common(x, backend="auto"):
        return x != 0

    @experimental_backend
    def _check_risky(x, backend="auto"):
        return x > 0

    _check_risky.is_compute_capability_supported = lambda cc: True

    def _heuristic(backends, x, backend="auto"):
        if x > 0:
            paused.set()
            assert proceed.wait(timeout=5)
        return list(backends)

    @backend_requirement(
        {"risky": _check_risky},
        common_check=_common,
        heuristic_func=_heuristic,
    )
    def kernel(x, backend="auto"):
        return kernel.get_suitable_auto_backends()

    errors = {}

    def _run_experimental_only():
        try:
            kernel(1)
        except BaseException as exc:
            errors["experimental"] = exc

    thread = threading.Thread(target=_run_experimental_only)
    thread.start()
    assert paused.wait(timeout=5)

    try:
        kernel(0)
    except BaseException as exc:
        errors["common_fail"] = exc
    finally:
        proceed.set()
        thread.join(timeout=5)

    exp_msg = str(errors["experimental"])
    common_msg = str(errors["common_fail"])
    assert "FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS" in exp_msg
    assert "['risky']" in exp_msg
    assert "FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS" not in common_msg
