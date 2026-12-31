"""
Copyright (c) 2024 by FlashInfer team.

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

import numpy as np
import pytest
import torch

import flashinfer.sparse


@pytest.mark.parametrize("c", [16, 64])
@pytest.mark.parametrize("noncanonical", [False, True])
def test_plan_bsr_mask_matches_fallback(monkeypatch, c, noncanonical):
    ptr = torch.tensor([0, 0, 2, 2, 3, 3], device="cuda", dtype=torch.int32)
    indices = torch.tensor([0, 2, 1], device="cuda", dtype=torch.int32)
    mask = torch.rand(3, 16, c, device="cuda") > 0.5
    if noncanonical:
        mask = (mask.to(torch.uint8) * 255).view(torch.bool)
    wrapper = flashinfer.sparse.BlockSparseAttentionWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), backend="fa2"
    )
    args = (ptr, indices, 80, 3 * c, 16, c, 4, 2, 128)
    assert flashinfer.sparse._can_pack_bsr_mask(mask, ptr, 80, 16, c)
    wrapper.plan(*args, mask=mask)
    packed = wrapper._packed_mask_buf.clone()
    offsets = wrapper._mask_indptr_buf.clone()

    monkeypatch.setattr(flashinfer.sparse, "_can_pack_bsr_mask", lambda *args: False)
    # The fallback expects true bytes to be 1.
    reference = mask.view(torch.uint8) != 0 if noncanonical else mask
    wrapper.plan(*args, mask=reference)
    assert torch.equal(packed, wrapper._packed_mask_buf)
    assert torch.equal(offsets, wrapper._mask_indptr_buf)


@pytest.mark.parametrize(
    "ptr, error",
    [
        ([1, 2], r"indptr\[0\]"),
        ([0, 1], r"indptr\[-1\]"),
        ([0, 3], r"indptr\[-1\]"),
    ],
)
def test_plan_bsr_mask_invalid_indptr(ptr, error):
    wrapper = flashinfer.sparse.BlockSparseAttentionWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), backend="fa2"
    )
    ptr = torch.tensor(ptr, device="cuda", dtype=torch.int32)
    indices = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    mask = torch.ones(2, 16, 16, device="cuda", dtype=torch.bool)
    with pytest.raises(ValueError, match=error):
        wrapper.plan(ptr, indices, 16, 32, 16, 16, 4, 2, 128, mask=mask)


@pytest.mark.parametrize("r,c", [(1, 8), (3, 24), (16, 16), (64, 64), (128, 128)])
@pytest.mark.parametrize("widths", [[1], [0, 1, 0, 5, 2, 0], [1, 83]])
def test_pack_bsr_mask(r, c, widths):
    ptr = torch.tensor([0] + widths, device="cuda").cumsum(0, dtype=torch.int32)
    mask = torch.rand(sum(widths), r, c, device="cuda") > 0.5
    assert flashinfer.sparse._can_pack_bsr_mask(mask, ptr, len(widths) * r, r, c)
    packed, offsets = flashinfer.sparse._pack_bsr_mask(mask, ptr)
    expected = torch.cat(
        [part.transpose(0, 1).flatten() for part in mask.split(widths)]
    )
    ref = np.packbits(expected.cpu().numpy(), bitorder="little")
    np.testing.assert_array_equal(packed.cpu().numpy(), ref)
    assert torch.equal(offsets, ptr * (r * c // 8))


def test_pack_bsr_mask_fallback():
    ptr = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    mask = torch.ones(2, 4, 8, device="cuda", dtype=torch.bool)
    eligible = flashinfer.sparse._can_pack_bsr_mask
    shifted = torch.ones(65, device="cuda", dtype=torch.bool)[1:].view_as(mask)
    assert not eligible(shifted, ptr, 4, 4, 8)
    assert not eligible(mask, ptr, 3, 4, 8)
    assert not eligible(mask, ptr.long(), 4, 4, 8)
    assert not eligible(mask[:, :, :5].contiguous(), ptr, 4, 4, 5)
    assert not eligible(mask.transpose(0, 1), ptr, 2, 2, 8)


def test_pack_bsr_all_byte_values():
    values = torch.arange(256, device="cuda", dtype=torch.int32)
    bits = (values[:, None] >> torch.arange(8, device="cuda")) & 1
    mask = (bits * 255).to(torch.uint8).view(torch.bool).reshape(1, 256, 8)
    ptr = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    out, _ = flashinfer.sparse._pack_bsr_mask(mask, ptr)
    assert torch.equal(out, values.to(torch.uint8))
