"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest
import torch


def _probs(batch_size, vocab_size, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(batch_size, vocab_size, generator=gen), dim=-1)


def _expected_top_k_mask(x, ks):
    mask = torch.zeros_like(x, dtype=torch.bool)
    for row, k in enumerate(ks):
        k = min(max(int(k), 0), x.shape[-1])
        mask[row, torch.argsort(x[row], descending=True)[:k]] = True
    return mask


@pytest.mark.cpu_only
def test_top_k_renorm_probs_reference_honors_per_row_top_k():
    from flashinfer.trace.templates.sampling import top_k_renorm_probs_trace

    probs = _probs(4, 64)
    top_k = torch.tensor([1, 5, 17, 64], dtype=torch.int32)
    out = top_k_renorm_probs_trace.reference(probs, top_k)

    keep = _expected_top_k_mask(probs, top_k.tolist())
    assert torch.equal(out > 0, keep)
    assert ((out > 0).sum(dim=-1) == top_k).all()
    expected = torch.where(keep, probs, torch.zeros_like(probs))
    expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(out, expected)


@pytest.mark.cpu_only
def test_top_k_mask_logits_reference_honors_per_row_top_k():
    from flashinfer.trace.templates.sampling import top_k_mask_logits_trace

    logits = torch.randn(3, 32, generator=torch.Generator().manual_seed(1))
    top_k = torch.tensor([2, 9, 32], dtype=torch.int32)
    out = top_k_mask_logits_trace.reference(logits, top_k)

    keep = _expected_top_k_mask(logits, top_k.tolist())
    assert torch.equal(torch.isfinite(out), keep)
    torch.testing.assert_close(out[keep], logits[keep])


@pytest.mark.cpu_only
@pytest.mark.parametrize("top_k", [7, torch.tensor([7, 7, 7], dtype=torch.int32)])
def test_top_k_references_match_for_scalar_and_uniform_tensor(top_k):
    from flashinfer.trace.templates.sampling import (
        top_k_mask_logits_trace,
        top_k_renorm_probs_trace,
    )

    probs = _probs(3, 40, seed=2)
    keep = _expected_top_k_mask(probs, [7, 7, 7])
    assert torch.equal(top_k_renorm_probs_trace.reference(probs, top_k) > 0, keep)
    logits = probs.log()
    assert torch.equal(
        torch.isfinite(top_k_mask_logits_trace.reference(logits, top_k)), keep
    )


@pytest.mark.cpu_only
def test_top_k_references_keep_whole_row_when_k_reaches_vocab():
    from flashinfer.trace.templates.sampling import (
        top_k_mask_logits_trace,
        top_k_renorm_probs_trace,
    )

    probs = _probs(2, 16, seed=3)
    torch.testing.assert_close(top_k_renorm_probs_trace.reference(probs, 16), probs)
    torch.testing.assert_close(top_k_renorm_probs_trace.reference(probs, 20), probs)
    logits = probs.log()
    torch.testing.assert_close(top_k_mask_logits_trace.reference(logits, 20), logits)
