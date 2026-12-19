"""Numerical acceptance of exported GEMM and sampling trace checks."""

import pytest
import torch

from flashinfer import mm_mxfp8
from flashinfer.trace import default_check
from flashinfer.trace.templates.sampling import top_k_mask_logits_trace

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def mxfp8_trace_check():
    # One MX block per row with scale 1.0 (E8M0 code 127).
    a = torch.ones((2, 32)).to(torch.float8_e4m3fn)
    b = torch.ones((2, 32)).to(torch.float8_e4m3fn).T
    scales = torch.full((128 * 4,), 127, dtype=torch.uint8)
    definition = mm_mxfp8.fi_trace(a=a, b=b, a_descale=scales, b_descale=scales)
    namespace = {}
    exec(definition["reference"], namespace)  # noqa: S102
    exec(definition["check"], namespace)  # noqa: S102
    ref = namespace["_mm_mxfp8_reference"](a, b, scales, scales)
    return namespace["_mxfp8_gemm_check"], ref


@pytest.mark.parametrize(
    "invalid, count",
    [(float("nan"), 4), (float("nan"), 1), (float("inf"), 1)],
    ids=["all-nan", "one-nan", "one-inf"],
)
def test_exported_mxfp8_check_rejects_nonfinite_output(
    mxfp8_trace_check, invalid, count
):
    check, reference = mxfp8_trace_check
    actual = reference.clone()
    actual.flatten()[:count] = invalid
    assert not check(reference, actual)


def test_exported_mxfp8_check_retains_finite_cosine_gate(mxfp8_trace_check):
    check, reference = mxfp8_trace_check
    assert check(reference, reference.clone())
    assert check(reference, reference * 2)
    assert not check(reference, -reference)


@pytest.mark.parametrize(
    "replacement", [float("-inf"), float("inf"), float("nan"), 0.0]
)
def test_masked_logits_check_requires_matching_infinity(replacement):
    reference = top_k_mask_logits_trace.reference(torch.tensor([[1.0, 2.0]]), top_k=1)
    actual = reference.clone()
    actual[0, 0] = replacement
    assert top_k_mask_logits_trace.check(
        reference, actual, max_mismatch_pct=100.0, min_cos_sim=None
    ) == (replacement == float("-inf"))


def test_default_check_rejects_paired_nan_with_mismatch_budget():
    values = torch.tensor([1.0, float("nan")])
    assert not default_check(values, values, max_mismatch_pct=100.0)


def test_default_check_distinguishes_large_finite_double_from_infinity():
    reference = torch.tensor([1e100], dtype=torch.float64)
    actual = torch.tensor([float("inf")], dtype=torch.float64)
    assert default_check(reference, reference, min_cos_sim=None)
    assert not default_check(reference, actual, min_cos_sim=None)


@pytest.mark.parametrize(
    "dtype, magnitude",
    [
        (torch.float32, 1e30),
        (torch.float64, 1e250),
        (torch.float32, 1e-30),
        (torch.float64, 1e-250),
        (torch.float32, 1e-40),
        (torch.float64, 1e-320),
    ],
    ids=[
        "fp32-large",
        "fp64-large",
        "fp32-small",
        "fp64-small",
        "fp32-subnormal",
        "fp64-subnormal",
    ],
)
@pytest.mark.parametrize("factor, passes", [(2.0, True), (-1.0, False)])
def test_default_check_cosine_at_extreme_magnitudes(dtype, magnitude, factor, passes):
    reference = torch.tensor([magnitude, -magnitude / 2], dtype=dtype)
    assert (
        default_check(
            reference, reference * factor, max_mismatch_pct=100.0, min_cos_sim=0.99
        )
        is passes
    )


@pytest.mark.parametrize(
    "dtype, large, small",
    [(torch.float32, 1e30, 1e-30), (torch.float64, 1e250, 1e-250)],
)
def test_default_check_cosine_scales_each_operand_independently(dtype, large, small):
    reference = torch.tensor([large, -large / 2], dtype=dtype)
    actual = torch.tensor([small, -small / 2], dtype=dtype)
    assert default_check(reference, actual, max_mismatch_pct=100.0, min_cos_sim=0.99)


def test_default_check_cosine_preserves_zero_vector_policy():
    zero = torch.zeros(2)
    tiny = torch.tensor([1e-30, -1e-30])
    thresholds = dict(max_mismatch_pct=100.0, min_cos_sim=0.99)

    assert default_check(zero, zero, **thresholds)
    assert not default_check(zero, tiny, **thresholds)
    assert not default_check(tiny, zero, **thresholds)


@pytest.mark.parametrize("finite", [[], [2.0, -1.0]], ids=["all-inf", "mixed"])
def test_default_check_cosine_accepts_matching_signed_infinities(finite):
    reference = torch.tensor([float("inf"), float("-inf"), *finite])
    actual = reference.clone()
    actual[2:] *= 2
    assert default_check(reference, actual, max_mismatch_pct=100.0, min_cos_sim=0.99)
