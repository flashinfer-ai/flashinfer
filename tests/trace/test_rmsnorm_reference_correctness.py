"""Reference correctness test for the rmsnorm trace API."""

import importlib.util

import pytest
import torch

from tests.trace.reference_utils import (
    _assert_finite,
    _check,
)


@pytest.mark.parametrize(
    "shape_kwargs",
    [dict(batch_size=8, hidden_size=256), dict(batch_size=3, hidden_size=320)],
)
def test_rmsnorm_reference_correctness(shape_kwargs):
    """flashinfer.rmsnorm kernel vs reference."""
    import flashinfer
    from flashinfer.trace.templates.norm import rmsnorm_trace

    inputs = rmsnorm_trace.init(**shape_kwargs)
    _assert_finite(inputs["input"], inputs["weight"])
    api = flashinfer.rmsnorm(inputs["input"], inputs["weight"], eps=1e-6)
    ref = rmsnorm_trace.reference(inputs["input"], inputs["weight"])
    _assert_finite(api, ref)
    _check(rmsnorm_trace, ref, api, atol=1e-3, rtol=1e-3)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _batch_invariant_class_runs_here() -> bool:
    """The class's prerequisites: an SM100 / SM103 / SM107 device and a cuDNN Frontend with the engine."""
    if not torch.cuda.is_available():
        return False
    from flashinfer.norm.batch_invariant.api import ARCHS
    from flashinfer.utils import get_compute_capability

    if get_compute_capability(torch.device("cuda")) not in ARCHS:
        return False
    try:
        import cudnn
    except ModuleNotFoundError:
        return False
    return (
        hasattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT")
        and importlib.util.find_spec("cudnn.norm.batch_invariant") is not None
    )


@pytest.mark.skipif(
    not _batch_invariant_class_runs_here(),
    reason="the batch-invariant RMSNorm class runs on SM100 / SM103 / SM107 with nvidia-cudnn-frontend >= 1.34",
)
@pytest.mark.parametrize(
    "shape_kwargs",
    [
        dict(batch_size=8, hidden_size=256),
        dict(batch_size=3, hidden_size=320),
        dict(batch_size=37, hidden_size=4096),
    ],
)
def test_rmsnorm_batch_invariant_reference_correctness(shape_kwargs):
    """``rmsnorm(batch_invariant=True)`` against the template's reference, at the regular kernel's tolerance."""
    import flashinfer
    from flashinfer.trace.templates.norm import rmsnorm_trace

    inputs = rmsnorm_trace.init(**shape_kwargs)
    _assert_finite(inputs["input"], inputs["weight"])
    api = flashinfer.rmsnorm(
        inputs["input"], inputs["weight"], eps=1e-6, batch_invariant=True
    )
    ref = rmsnorm_trace.reference(inputs["input"], inputs["weight"])
    _assert_finite(api, ref)
    _check(rmsnorm_trace, ref, api, atol=1e-3, rtol=1e-3)
    torch.cuda.synchronize()
