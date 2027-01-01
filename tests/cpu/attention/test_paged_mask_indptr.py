# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flashinfer.prefill import _compute_page_mask_indptr


@pytest.mark.parametrize(
    "qo, pages, last, expected",
    [
        (
            [0, 1, 1025, 1041],
            [0, 1025, 1025, 1089],
            [1, 0, 16],
            [0, 16385, 16385, 32769],
        ),
        ([0, 2, 5, 9, 10], [0, 0, 2, 2, 2], [0, 5, 0, 0], [0, 0, 63, 63, 63]),
        ([0, 3, 5, 5], [0, 1, 3, 4], [7, 2, 16], [0, 21, 57, 57]),
        ([0, 2, 5], [0, 0, 0], [0, 0], [0, 0, 0]),
    ],
    ids=["empty-middle", "empty-first-and-last", "nonempty-pages", "all-empty"],
)
def test_page_mask_indptr(qo, pages, last, expected):
    qo, pages, last, expected = [
        torch.tensor(values, dtype=torch.int32)
        for values in (qo, pages, last, expected)
    ]
    actual = _compute_page_mask_indptr(qo, pages, last, 16)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("page_size", [1, 7, 16])
@pytest.mark.parametrize("full_last", [False, True], ids=["paged", "bsr"])
def test_consecutive_empty_rows(page_size, full_last):
    qo = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32)
    pages = torch.tensor([0, 1, 1, 1, 3], dtype=torch.int32)
    empty = page_size if full_last else 0
    last = torch.tensor([page_size, empty, empty, page_size], dtype=torch.int32)
    expected = torch.tensor([0, 3, 3, 3, 9], dtype=torch.int32) * page_size
    torch.testing.assert_close(
        _compute_page_mask_indptr(qo, pages, last, page_size), expected
    )
