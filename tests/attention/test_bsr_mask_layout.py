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


@pytest.mark.parametrize("r,c", [(16, 16), (16, 64), (3, 24), (1, 8)])
@pytest.mark.parametrize("noncanonical", [False, True])
def test_plan_bsr_mask_matches_fallback(monkeypatch, r, c, noncanonical):
    ptr = torch.tensor([0, 0, 2, 2, 3, 3], device="cuda", dtype=torch.int32)
    if r == 3:
        # plan() normalizes strided pointers before dispatch.
        ptr = ptr.repeat_interleave(2)[::2]
    indices = torch.tensor([0, 2, 1], device="cuda", dtype=torch.int32)
    mask = torch.rand(3, r, c, device="cuda") > 0.5
    if noncanonical:
        mask = (mask.to(torch.uint8) * 255).view(torch.bool)
    wrapper = flashinfer.sparse.BlockSparseAttentionWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), backend="fa2"
    )
    args = (ptr, indices, 5 * r, 3 * c, r, c, 4, 2, 128)
    assert flashinfer.sparse._can_pack_bsr_mask(mask, ptr.contiguous(), 5 * r, r, c)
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
        ([1, 4], r"indptr\[0\]"),
        ([0, 3], r"indptr\[-1\]"),
        ([0, 5], r"indptr\[-1\]"),
        ([0, 2000000000, -2000000000, 4], "non-decreasing"),
        ([0, 16777216, 4], "non-decreasing"),
        ([0, 33554433, 4], "non-decreasing"),
        ([0, 3, 1, 4], "non-decreasing"),
        ([0, -1, 4], "non-decreasing"),
        ([0, 4, 3, 4], "non-decreasing"),
        ([0, -2147483648, 2147483647, 4], "non-decreasing"),
    ],
)
@pytest.mark.parametrize("force_fallback", [False, True])
def test_plan_bsr_mask_invalid_indptr(monkeypatch, ptr, error, force_fallback):
    wrapper = flashinfer.sparse.BlockSparseAttentionWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), backend="fa2"
    )
    m = (len(ptr) - 1) * 16
    ptr = torch.tensor(ptr, device="cuda", dtype=torch.int32)
    indices = torch.arange(4, device="cuda", dtype=torch.int32)
    mask = torch.ones(4, 16, 64, device="cuda", dtype=torch.bool)
    valid_ptr = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    wrapper.plan(valid_ptr, indices, 16, 256, 16, 64, 4, 2, 128, mask=mask)
    packed = wrapper._packed_mask_buf
    offsets = wrapper._mask_indptr_buf
    packed_before = packed.clone()
    offsets_before = offsets.clone()

    assert flashinfer.sparse._can_pack_bsr_mask(mask, ptr, m, 16, 64)
    if force_fallback:
        monkeypatch.setattr(
            flashinfer.sparse, "_can_pack_bsr_mask", lambda *args: False
        )

    def unexpected_packing(*args, **kwargs):
        pytest.fail("invalid indptr reached mask packing")

    for name in (
        "_pack_bsr_mask",
        "_compute_page_mask_indptr",
        "convert_bsr_mask_layout",
        "segment_packbits",
    ):
        monkeypatch.setattr(flashinfer.sparse, name, unexpected_packing)
    with pytest.raises(ValueError, match=error):
        wrapper.plan(ptr, indices, m, 256, 16, 64, 4, 2, 128, mask=mask)
    assert wrapper._packed_mask_buf is packed
    assert wrapper._mask_indptr_buf is offsets
    assert torch.equal(packed, packed_before)
    assert torch.equal(offsets, offsets_before)


@pytest.mark.parametrize(
    "case, error",
    [
        ("empty_ptr", "non-empty 1D"),
        ("scalar_ptr", "non-empty 1D"),
        ("matrix_ptr", "non-empty 1D"),
        ("float_ptr", "requires int32"),
        ("int64_ptr", "requires int32"),
        ("int64_indices", "requires int32"),
        ("wrong_rows", "number of block rows"),
        ("short_indices", "indices must have shape"),
        ("long_indices", "indices must have shape"),
        ("wrong_mask_shape", "mask must have shape"),
    ],
)
def test_plan_bsr_mask_invalid_metadata(case, error):
    wrapper = flashinfer.sparse.BlockSparseAttentionWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), backend="fa2"
    )
    ptr = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    indices = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    mask = torch.ones(2, 16, 64, device="cuda", dtype=torch.bool)
    m = 16
    if case == "empty_ptr":
        ptr = ptr[:0]
    elif case == "scalar_ptr":
        ptr = ptr[0]
    elif case == "matrix_ptr":
        ptr = ptr.unsqueeze(1)
    elif case == "float_ptr":
        ptr = torch.tensor([0.0, float("nan"), 2.0], device="cuda")
        m = 32
    elif case == "int64_ptr":
        ptr = ptr.long()
        indices = indices.long()
    elif case == "int64_indices":
        indices = indices.long()
    elif case == "wrong_rows":
        m = 32
    elif case == "short_indices":
        indices = indices[:1]
    elif case == "long_indices":
        indices = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    elif case == "wrong_mask_shape":
        mask = mask[:, :, :32]
    with pytest.raises(ValueError, match=error):
        wrapper.plan(ptr, indices, m, 192, 16, 64, 4, 2, 128, mask=mask)
    assert wrapper._packed_mask_buf is None
    assert wrapper._mask_indptr_buf is None


@pytest.mark.parametrize("ptr", [[-1, 0], [5, 6], [3, 1], [0, 5], [-1, -1], [5, 5]])
def test_pack_bsr_invalid_range_does_not_write(ptr):
    mask = torch.ones(4, 16, 64, device="cuda", dtype=torch.bool)
    ptr = torch.tensor(ptr, device="cuda", dtype=torch.int32)
    packed = torch.full((512,), 42, device="cuda", dtype=torch.uint8)
    offsets = torch.full((2,), -1, device="cuda", dtype=torch.int32)
    flashinfer.sparse._get_bsr_packbits_module().bsr_packbits(
        mask, ptr, packed, offsets
    )
    assert torch.all(packed == 42)
    assert torch.all(offsets == -1)


def test_plan_bsr_mask_all_empty():
    wrapper = flashinfer.sparse.BlockSparseAttentionWrapper(
        torch.empty(128 << 20, dtype=torch.uint8, device="cuda"), backend="fa2"
    )
    ptr = torch.zeros(4, device="cuda", dtype=torch.int32)
    indices = torch.empty(0, device="cuda", dtype=torch.int32)
    mask = torch.empty(0, 16, 64, device="cuda", dtype=torch.bool)
    wrapper.plan(ptr, indices, 48, 64, 16, 64, 4, 2, 128, mask=mask)
    assert wrapper._packed_mask_buf.numel() == 0
    assert torch.equal(wrapper._mask_indptr_buf, ptr)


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
