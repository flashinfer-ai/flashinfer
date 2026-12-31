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


@pytest.mark.parametrize("dtype", [None, torch.int32, torch.int64])
def test_sampling_from_logits_logprob_reference(dtype):
    import flashinfer
    from flashinfer.trace.templates.sampling import (
        sampling_from_logits_with_logprob_trace,
    )

    inputs = flashinfer.sampling_from_logits.fi_init(
        batch_size=4, vocab_size=33, return_logprob=True
    )
    logits = inputs["logits"]
    logits.fill_(-torch.inf)
    logits[:, -1] = 0.0
    idx = None if dtype is None else torch.tensor([2, 0, 2], device="cuda", dtype=dtype)
    actual = flashinfer.sampling_from_logits(logits, indices=idx, return_logprob=True)
    expected = sampling_from_logits_with_logprob_trace.reference(logits, indices=idx)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)

    # With random logits the sampled token can differ from the trace's argmax.
    logits.normal_()
    samples, scores = flashinfer.sampling_from_logits(
        logits, indices=idx, seed=42, offset=0, return_logprob=True
    )
    rows = logits if idx is None else logits[idx.long()]
    expected_scores = rows.float().log_softmax(-1).gather(1, samples.long()[:, None])
    torch.testing.assert_close(scores, expected_scores.squeeze(1), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_scored_trace_replays_indexed_rows(dtype):
    import flashinfer

    logits = torch.randn(4, 33)
    indices = torch.tensor([2, 0, 2], dtype=dtype)
    definition = flashinfer.sampling_from_logits.fi_trace(
        logits=logits, indices=indices, return_logprob=True
    )
    outputs = definition["outputs"]
    assert outputs["samples"]["dtype"] == definition["inputs"]["indices"]["dtype"]
    assert (
        outputs["samples"]["shape"] == outputs["logprobs"]["shape"] == ["num_indices"]
    )
    namespace = {}
    exec(definition["init"], namespace)
    inputs = namespace["_sampling_from_logits_with_logprob_init"](
        batch_size=4, num_indices=3, device="cpu"
    )
    assert inputs["indices"].shape == (3,)
    assert inputs["indices"].dtype == dtype
    assert inputs["logits"].shape == (4, 33)
    assert inputs["return_logprob"]


@pytest.mark.parametrize("return_logprob", [False, True])
def test_sampling_from_logits_serialized_reference(return_logprob):
    import flashinfer
    from flashinfer.trace.templates.sampling import sampling_from_logits_trace_dispatch

    logits = torch.tensor([[1.0, -2.0, 3.0], [-1.0, 0.0, 2.0]])
    indices = torch.tensor([1, 0, 1], dtype=torch.int32)
    definition = flashinfer.sampling_from_logits.fi_trace(
        logits=logits, indices=indices, return_logprob=return_logprob
    )
    template = sampling_from_logits_trace_dispatch(
        indices=indices, return_logprob=return_logprob
    )
    namespace = {}
    exec(definition["init"], namespace)
    inputs = namespace[template.init.__name__](batch_size=2, vocab_size=3, device="cpu")
    assert inputs.get("return_logprob", False) is return_logprob
    exec(definition["reference"], namespace)
    actual = namespace[template.reference.__name__](logits, indices=indices)
    expected = template.reference(logits, indices=indices)
    torch.testing.assert_close(actual, expected)
