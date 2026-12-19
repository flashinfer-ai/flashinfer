"""Host-only contracts for backend and capability decorators."""

import pytest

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


def _skip_check_kernel(default_backend="auto"):
    """Backends "a" (0 < x < 50), "b" (x < 0) and experimental "exp" (never
    suitable); the kernel returns the selection it reads, or its explicit backend."""

    def _check_a(x, backend="auto"):
        return 0 < x < 50

    def _check_b(x, backend="auto"):
        return x < 0

    @experimental_backend
    def _check_exp(x, backend="auto"):
        return False

    for checker in (_check_a, _check_b, _check_exp):
        checker.is_compute_capability_supported = lambda cc: True

    @backend_requirement(
        {"a": _check_a, "b": _check_b, "exp": _check_exp},
        heuristic_func=lambda backends, x, backend="auto": list(backends),
    )
    def my_kernel(x, backend=default_backend):
        return list(my_kernel.suitable_auto_backends) if backend == "auto" else backend

    return my_kernel


@pytest.mark.cpu_only
def test_skip_check_auto_selects_for_every_way_of_passing_backend():
    """skip_check=True does not skip the auto selection: a default, positional or
    keyword "auto" selects the backends for this call, also on the first call."""
    # First call of each kernel: no earlier selection to fall back on.
    assert _skip_check_kernel()(1, skip_check=True) == ["a"]
    assert _skip_check_kernel(default_backend="b")(1, "auto", skip_check=True) == ["a"]
    assert _skip_check_kernel()(-1, backend="auto", skip_check=True) == ["b"]

    # After a checked call selected "a", a call only "b" fits selects again.
    my_kernel = _skip_check_kernel()
    assert my_kernel(1) == ["a"]
    assert my_kernel(-1, skip_check=True) == ["b"]
    assert my_kernel(1, "auto", skip_check=True) == ["a"]


@pytest.mark.cpu_only
def test_skip_check_auto_raises_when_no_backend_fits():
    """With no suitable backend, skip_check=True raises as a checked call does instead
    of running the backends an earlier call selected."""
    my_kernel = _skip_check_kernel()
    assert my_kernel(1) == ["a"]
    for call in (
        lambda: my_kernel(0, skip_check=True),
        lambda: my_kernel(0, "auto", skip_check=True),
        lambda: my_kernel(0, backend="auto", skip_check=True),
    ):
        with pytest.raises(BackendSupportedError):
            call()


@pytest.mark.cpu_only
def test_skip_check_auto_binds_arguments_like_a_checked_call():
    """The skip_check=True selection binds the arguments with defaults, as a checked
    call does: a checker taking two positional parameters gets no third one, and the
    heuristic gets the same arguments as for a checked call."""
    seen = {}

    def _check(a, b, **_):
        return True

    _check.is_compute_capability_supported = lambda cc: True

    def _heuristic(backends, a, b, alpha=None, scale=1.0, backend="f"):
        seen.update(alpha=alpha, scale=scale)
        return list(backends)

    @backend_requirement({"f": _check}, heuristic_func=_heuristic)
    def my_gemm(a, b, alpha=None, scale=1.0, backend="f"):
        return my_gemm.suitable_auto_backends[0] if backend == "auto" else backend

    assert my_gemm(2, 3, 0.5, backend="auto", skip_check=True) == "f"
    skipped = dict(seen)
    seen.clear()
    assert my_gemm(2, 3, 0.5, backend="auto") == "f"
    assert skipped == seen


@pytest.mark.cpu_only
def test_skip_check_explicit_backend_runs_no_check(monkeypatch):
    """An explicit backend under skip_check=True still runs no checker; a positional
    experimental backend warns."""
    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())
    calls = []

    def _check_a(x, backend="auto"):
        calls.append("a")
        return False

    @experimental_backend
    def _check_exp(x, backend="auto"):
        calls.append("exp")
        return False

    for checker in (_check_a, _check_exp):
        checker.is_compute_capability_supported = lambda cc: False

    @backend_requirement(
        {"a": _check_a, "exp": _check_exp},
        heuristic_func=lambda backends, x, backend="auto": list(backends),
    )
    def my_kernel(x, backend="auto"):
        return backend

    assert my_kernel(1, backend="a", skip_check=True) == "a"
    assert my_kernel(1, "a", skip_check=True) == "a"
    with pytest.warns(api_logging.ExperimentalWarning):
        assert my_kernel(1, "exp", skip_check=True) == "exp"
    assert calls == []
