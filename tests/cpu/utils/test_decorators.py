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


@pytest.mark.cpu_only
def test_skip_check_auto_backend_cold_call_default_positional_and_kwonly():
    """skip_check=True resolves backend='auto' on a cold call regardless of how backend is passed."""

    def _check_a(x, backend="auto"):
        return True

    _check_a.is_compute_capability_supported = lambda cc: True

    def _heuristic(backends, x, backend="auto"):
        return list(backends)

    @backend_requirement({"a": _check_a}, heuristic_func=_heuristic)
    def default_auto(x, backend="auto"):
        return default_auto.suitable_auto_backends[0] if backend == "auto" else backend

    @backend_requirement({"a": _check_a}, heuristic_func=_heuristic)
    def positional_auto(x, backend="a"):
        return (
            positional_auto.suitable_auto_backends[0] if backend == "auto" else backend
        )

    @backend_requirement({"a": _check_a}, heuristic_func=_heuristic)
    def kwonly_auto(x, *, backend="auto"):
        return kwonly_auto.suitable_auto_backends[0] if backend == "auto" else backend

    # Each function is called cold with skip_check=True (never populated before).
    assert default_auto(1, skip_check=True) == "a"
    assert positional_auto(1, "auto", skip_check=True) == "a"
    assert kwonly_auto(1, skip_check=True) == "a"


@pytest.mark.cpu_only
def test_skip_check_auto_backend_binds_positional_args_and_defaults():
    """skip_check=True with backend='auto' binds positional args and defaults before calling checkers/heuristic.

    Mirrors APIs such as mm_fp8 whose checkers accept fewer positional parameters
    plus ``**_`` and rely on keyword-bound arguments from the wrapper signature.
    """
    seen = {}

    def _check_two_pos(a, b, **_):
        return a > 0 and b > 0

    _check_two_pos.is_compute_capability_supported = lambda cc: True

    def _heuristic(backends, a, b, alpha=None, scale=1.0, backend="auto"):
        seen["alpha"] = alpha
        seen["scale"] = scale
        seen["backend"] = backend
        return list(backends)

    @backend_requirement({"fast": _check_two_pos}, heuristic_func=_heuristic)
    def my_gemm(a, b, alpha=None, scale=1.0, backend="fast"):
        return my_gemm.suitable_auto_backends[0] if backend == "auto" else backend

    # 3 positional args would raise TypeError on _check_two_pos(a, b, **_) if
    # raw *args were forwarded instead of bound kwargs.
    assert my_gemm(2, 3, 0.5, backend="auto", skip_check=True) == "fast"
    assert seen == {"alpha": 0.5, "scale": 1.0, "backend": "auto"}

    # Positional "auto" binds all arguments identically.
    seen.clear()
    assert my_gemm(2, 3, 0.25, 4.0, "auto", skip_check=True) == "fast"
    assert seen == {"alpha": 0.25, "scale": 4.0, "backend": "auto"}


@pytest.mark.cpu_only
def test_skip_check_auto_backend_avoids_stale_dispatch_and_raises_when_empty(
    monkeypatch,
):
    """skip_check=True refreshes auto selection per call and raises BackendSupportedError if none match."""
    monkeypatch.delenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", raising=False)

    def _check_a(x, backend="auto"):
        return 0 < x < 50

    def _check_b(x, backend="auto"):
        return x < 0

    @experimental_backend
    def _check_exp(x, backend="auto"):
        return x == 99

    for checker in (_check_a, _check_b, _check_exp):
        checker.is_compute_capability_supported = lambda cc: True

    @backend_requirement(
        {"a": _check_a, "b": _check_b, "exp": _check_exp},
        heuristic_func=lambda backends, x, backend="auto": list(backends),
    )
    def my_kernel(x, backend="auto"):
        return (
            list(my_kernel.suitable_auto_backends) if backend == "auto" else [backend]
        )

    # Seed suitable_auto_backends via a normal call.
    assert my_kernel(1) == ["a"]

    # Default backend="auto" and positional "auto" must recompute instead of reusing ["a"].
    assert my_kernel(-1, skip_check=True) == ["b"]
    assert my_kernel(1, "auto", skip_check=True) == ["a"]

    # No eligible backend must raise BackendSupportedError rather than falling through with stale ["a"].
    with pytest.raises(
        BackendSupportedError, match="No suitable auto backends found for my_kernel"
    ):
        my_kernel(0, skip_check=True)

    with pytest.raises(
        BackendSupportedError, match="No suitable auto backends found for my_kernel"
    ):
        my_kernel(0, backend="auto", skip_check=True)

    # When only an experimental backend matches, include the opt-in hint just like skip_check=False.
    with pytest.raises(
        BackendSupportedError, match="FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1"
    ):
        my_kernel(99, skip_check=True)


@pytest.mark.cpu_only
def test_skip_check_explicit_backend_skips_checks_and_warns_experimental(monkeypatch):
    """Explicit non-auto skip_check=True bypasses checkers/heuristics and still warns on experimental backends."""
    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())
    calls = []

    def _common(x, backend="auto"):
        calls.append("common")
        return False

    def _check_stable(x, backend="auto"):
        calls.append("stable")
        return False

    @experimental_backend
    def _check_risky(x, backend="auto"):
        calls.append("risky")
        return False

    for checker in (_check_stable, _check_risky):
        checker.is_compute_capability_supported = lambda cc: False

    def _heuristic(backends, x, backend="auto"):
        calls.append("heuristic")
        return list(backends)

    @backend_requirement(
        {"stable": _check_stable, "risky": _check_risky},
        common_check=_common,
        heuristic_func=_heuristic,
    )
    def my_kernel(x, backend="auto"):
        return backend

    @backend_requirement(
        {"risky": _check_risky},
        common_check=_common,
    )
    def default_experimental(x, backend="risky"):
        return backend

    @backend_requirement({}, common_check=lambda x: calls.append("no_choices") or False)
    def no_choices(x):
        return x

    # Explicit non-auto (keyword, positional, None) and empty backend_checks skip all checkers.
    assert my_kernel(1, backend="stable", skip_check=True) == "stable"
    assert my_kernel(1, "stable", skip_check=True) == "stable"
    assert my_kernel(1, backend=None, skip_check=True) is None
    assert no_choices(42, skip_check=True) == 42
    assert calls == []

    # Positional experimental backend with skip_check=True still emits ExperimentalWarning once.
    with pytest.warns(UserWarning, match="risky"):
        assert my_kernel(1, "risky", skip_check=True) == "risky"
    assert calls == []

    # Default experimental backend with skip_check=True also emits ExperimentalWarning once.
    with pytest.warns(UserWarning, match="risky"):
        assert default_experimental(1, skip_check=True) == "risky"
    assert calls == []
