"""CPU regression tests for ``flashinfer.api_logging._compare_results``."""

import pytest
import torch

from flashinfer.api_logging import _compare_results


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("actual", "expected", "should_match"),
    [
        (
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([0, 1, 2], dtype=torch.int32),
            True,
        ),
        (
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([0, 1, 3], dtype=torch.int32),
            False,
        ),
        # Large int64 token IDs differing by 1 must not collide under float tolerance.
        (
            torch.tensor([100_000_000], dtype=torch.int64),
            torch.tensor([100_000_001], dtype=torch.int64),
            False,
        ),
        (
            torch.tensor([True, False, True], dtype=torch.bool),
            torch.tensor([True, False, True], dtype=torch.bool),
            True,
        ),
        (
            torch.tensor([True, False], dtype=torch.bool),
            torch.tensor([True, True], dtype=torch.bool),
            False,
        ),
        (
            torch.tensor([1, 2], dtype=torch.uint8),
            torch.tensor([1, 3], dtype=torch.uint8),
            False,
        ),
    ],
)
def test_compare_results_discrete_tensors_use_exact_equality(
    actual, expected, should_match
):
    """Integer, boolean, and uint8 tensors must compare exactly without crashing."""
    assert _compare_results(actual, expected) is should_match


@pytest.mark.cpu_only
def test_compare_results_empty_tensors_do_not_crash_on_mismatch(monkeypatch):
    """Empty tensors must return False cleanly if comparison reports a mismatch."""
    import flashinfer.api_logging as api_logging

    actual = torch.empty((0, 4), dtype=torch.float32)
    expected = torch.empty((0, 4), dtype=torch.float32)
    assert _compare_results(actual, expected) is True

    monkeypatch.setattr(api_logging.torch, "allclose", lambda *_a, **_kw: False)
    assert _compare_results(actual, expected) is False


@pytest.mark.cpu_only
def test_compare_results_preserves_float_tolerance_and_shape_dtype_checks():
    """Floating-point tensors keep rtol/atol tolerance and shape/dtype checks."""
    assert (
        _compare_results(
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.0005, 2.0]),
            rtol=1e-3,
            atol=1e-3,
        )
        is True
    )
    assert (
        _compare_results(
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.5, 2.0]),
            rtol=1e-3,
            atol=1e-3,
        )
        is False
    )
    assert _compare_results(torch.zeros(2, 3), torch.zeros(3, 2)) is False
    assert (
        _compare_results(
            torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.int32)
        )
        is False
    )


@pytest.mark.cpu_only
def test_compare_results_nested_structures_with_discrete_tensors():
    """Nested tuples/dicts containing sampling outputs and validity masks compare cleanly."""
    actual = (torch.tensor([42, 7], dtype=torch.int32), torch.tensor([True, False]))
    expected_same = (
        torch.tensor([42, 7], dtype=torch.int32),
        torch.tensor([True, False]),
    )
    expected_diff = (
        torch.tensor([42, 8], dtype=torch.int32),
        torch.tensor([True, False]),
    )
    assert _compare_results(actual, expected_same) is True
    assert _compare_results(actual, expected_diff) is False
