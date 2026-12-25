"""Regression tests for boundary-tie set stability in multi-CTA RadixTopK."""

# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

import flashinfer

VOCAB_SIZE = 152064
NUM_LAUNCHES = 64


def _make_boundary_tie_input(k: int, dtype: torch.dtype) -> torch.Tensor:
    """Exact issue #11278 input: 16 ties at 5.0 straddling the k-th position."""
    torch.manual_seed(11278)
    x = torch.randn(1, VOCAB_SIZE, device="cuda", dtype=torch.float32).clamp_(max=4.0)
    x[0, : k - 4] = 10 + torch.linspace(0.5, 0.01, k - 4, device="cuda")
    x[0, k - 4 : k + 12] = 5.0
    return x.to(dtype)


def _make_distributed_boundary_tie_input(k: int, dtype: torch.dtype) -> torch.Tensor:
    """Distribute >pivot winners and 16 pivot ties across the full row so multiple CTAs emit ties."""
    torch.manual_seed(11278)
    x = torch.randn(1, VOCAB_SIZE, device="cuda", dtype=torch.float32).clamp_(max=4.0)
    gt_idx = torch.arange(k - 4, device="cuda") * (VOCAB_SIZE // k)
    eq_idx = (torch.arange(16, device="cuda") * (VOCAB_SIZE // 16) + 137) % VOCAB_SIZE
    x[0, gt_idx] = 10 + torch.linspace(0.5, 0.01, k - 4, device="cuda")
    x[0, eq_idx] = 5.0
    return x.to(dtype)


def _assert_valid_boundary_set(indices: torch.Tensor, x: torch.Tensor, k: int) -> None:
    row = x[0].float()
    pivot = torch.kthvalue(row, VOCAB_SIZE - k + 1).values
    idx_gt = (row > pivot).nonzero(as_tuple=False).flatten()
    idx_eq = (row == pivot).nonzero(as_tuple=False).flatten()

    assert indices.numel() == k
    assert torch.unique(indices).numel() == k
    assert indices.min().item() >= 0
    assert indices.max().item() < VOCAB_SIZE

    selected = set(indices.tolist())
    assert all(i in selected for i in idx_gt.tolist())
    eq_taken = sum(1 for i in idx_eq.tolist() if i in selected)
    assert eq_taken == k - idx_gt.numel()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [64, 512])
def test_multicta_radix_topk_boundary_tie_sets(monkeypatch, dtype, k):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("FLASHINFER_TOPK_ALGO", "multi_cta")
    x = _make_boundary_tie_input(k, dtype)

    # Warm up so JIT compilation does not overlap with launch consistency checks.
    flashinfer.top_k(x, k, deterministic=False)
    torch.cuda.synchronize()

    nondet_sorted_sets = []
    for _ in range(NUM_LAUNCHES):
        _, indices = flashinfer.top_k(x, k, deterministic=False)
        sorted_indices = torch.sort(indices[0]).values
        _assert_valid_boundary_set(sorted_indices, x, k)
        nondet_sorted_sets.append(sorted_indices)
    for candidate in nondet_sorted_sets[1:]:
        assert torch.equal(candidate, nondet_sorted_sets[0])

    det_indices = []
    for _ in range(NUM_LAUNCHES):
        _, indices = flashinfer.top_k(x, k, deterministic=True)
        _assert_valid_boundary_set(indices[0], x, k)
        det_indices.append(indices[0])
    for candidate in det_indices[1:]:
        assert torch.equal(candidate, det_indices[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [64, 512])
def test_multicta_radix_topk_distributed_boundary_ties(monkeypatch, dtype, k):
    """Ensure nonzero eq_prefix tie emission stays set-stable across launches."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("FLASHINFER_TOPK_ALGO", "multi_cta")
    x = _make_distributed_boundary_tie_input(k, dtype)

    flashinfer.top_k(x, k, deterministic=False)
    torch.cuda.synchronize()

    nondet_sorted_sets = []
    for _ in range(NUM_LAUNCHES):
        _, indices = flashinfer.top_k(x, k, deterministic=False)
        sorted_indices = torch.sort(indices[0]).values
        _assert_valid_boundary_set(sorted_indices, x, k)
        nondet_sorted_sets.append(sorted_indices)
    for candidate in nondet_sorted_sets[1:]:
        assert torch.equal(candidate, nondet_sorted_sets[0])
