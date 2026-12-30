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
