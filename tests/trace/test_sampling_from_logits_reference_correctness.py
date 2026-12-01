"""Reference correctness test for the sampling_from_logits trace API."""

import torch
import pytest

from tests.trace.reference_utils import (
    _check,
)


@pytest.mark.parametrize(
    "shape_kwargs",
    [dict(batch_size=4, vocab_size=64), dict(batch_size=4, vocab_size=96)],
)
def test_sampling_from_logits_reference_correctness(shape_kwargs):
    import flashinfer
    from flashinfer.trace.templates.sampling import sampling_from_logits_trace

    inputs = sampling_from_logits_trace.init(**shape_kwargs)
    # Near-one-hot logits so both deterministic kernel and argmax reference agree.
    logits = inputs["logits"]
    logits.fill_(-1e4)
    target = torch.tensor([3, 17, 42, 0], dtype=torch.long, device="cuda")
    logits[torch.arange(4), target] = 10.0
    api_out = flashinfer.sampling_from_logits(logits, deterministic=True)
    ref_out = sampling_from_logits_trace.reference(logits)
    _check(
        sampling_from_logits_trace, ref_out, api_out.to(torch.int32), atol=0.0, rtol=0.0
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@pytest.mark.parametrize("indices", [None, [2, 0, 2]])
def test_sampling_from_logits_logprob_reference(indices):
    import flashinfer
    from flashinfer.trace.templates.sampling import sampling_from_logits_trace

    inputs = sampling_from_logits_trace.init(
        batch_size=4, vocab_size=33, return_logprob=True
    )
    logits = inputs["logits"]
    logits.fill_(-torch.inf)
    logits[:, -1] = 0.0
    idx = (
        None
        if indices is None
        else torch.tensor(indices, device="cuda", dtype=torch.int32)
    )
    actual = flashinfer.sampling_from_logits(logits, indices=idx, return_logprob=True)
    expected = sampling_from_logits_trace.reference(
        logits, indices=idx, return_logprob=True
    )
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


@pytest.mark.parametrize("return_logprob", [False, True])
def test_sampling_from_logits_serialized_reference(return_logprob):
    import flashinfer
    from flashinfer.trace.templates.sampling import sampling_from_logits_trace

    logits = torch.tensor([[1.0, -2.0, 3.0], [-1.0, 0.0, 2.0]])
    indices = torch.tensor([1, 0, 1], dtype=torch.int32)
    definition = flashinfer.sampling_from_logits.fi_trace(
        logits=logits, indices=indices, return_logprob=return_logprob
    )
    namespace = {}
    exec(definition["reference"], namespace)
    actual = namespace["_sampling_from_logits_reference"](
        logits, indices=indices, return_logprob=return_logprob
    )
    expected = sampling_from_logits_trace.reference(
        logits, indices=indices, return_logprob=return_logprob
    )
    torch.testing.assert_close(actual, expected)
