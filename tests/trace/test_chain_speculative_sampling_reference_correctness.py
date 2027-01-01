"""Reference correctness test for the chain_speculative_sampling trace API."""

import torch
import pytest

from tests.trace.reference_utils import (
    _check,
)


@pytest.mark.parametrize(
    "shape_kwargs",
    [
        dict(batch_size=3, num_speculative=4, vocab_size=128),
        dict(batch_size=2, num_speculative=3, vocab_size=96),
    ],
)
@pytest.mark.parametrize("reject", [False, True])
def test_chain_speculative_sampling_reference_correctness(shape_kwargs, reject):
    """Chain speculative sampling kernel vs reference.

    The all-accepted case has a fixed bonus token. The rejection case has
    a single possible correction, so both paths have deterministic outputs.
    """
    import flashinfer
    from flashinfer.trace.templates.sampling import chain_speculative_sampling_trace

    inputs = chain_speculative_sampling_trace.init(**shape_kwargs)
    draft_ids = inputs["draft_token_ids"]
    B, S = draft_ids.shape
    V = inputs["draft_probs"].shape[-1]
    bonus_ids = torch.randint(0, V, (B,), dtype=torch.int64, device="cuda")
    # One-hot draft probs: shape [B, S, V]
    draft_probs = inputs["draft_probs"]
    draft_probs.zero_()
    draft_probs.scatter_(2, draft_ids.to(torch.int64).unsqueeze(-1), 1.0)
    # One-hot target probs: shape [B, S+1, V]; matches draft for first S slots.
    target_ids = torch.cat([draft_ids.to(torch.int64), bonus_ids.unsqueeze(-1)], dim=1)
    target_probs = inputs["target_probs"]
    target_probs.zero_()
    target_probs.scatter_(2, target_ids.unsqueeze(-1), 1.0)
    if reject:
        # Force rejection at the second step. Token 1 has the largest
        # target probability but zero residual, so only token 2 can win.
        draft_ids[:, 1] = 0
        draft_probs[:, 1].zero_()
        draft_probs[:, 1, 0] = 0.25
        draft_probs[:, 1, 1] = 0.75
        target_probs[:, 1].zero_()
        target_probs[:, 1, 1] = 0.75
        target_probs[:, 1, 2] = 0.25
    accepted_num = torch.zeros(B, dtype=torch.int32, device="cuda")
    emitted_num = torch.zeros(B, dtype=torch.int32, device="cuda")
    api_out, _, _ = flashinfer.chain_speculative_sampling(
        draft_probs,
        draft_ids,
        target_probs,
        accepted_num,
        emitted_num,
        deterministic=True,
    )
    ref_out = chain_speculative_sampling_trace.reference(
        draft_probs, draft_ids, target_probs
    )
    _check(
        chain_speculative_sampling_trace,
        ref_out,
        api_out.to(torch.int32),
        atol=0.0,
        rtol=0.0,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
