# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flashinfer.experimental.cake_nvfp4_per_token.support import cake_mm_fp4_requirement


def test_cake_fp4_scale_layout():
    a = torch.empty(8, 256, dtype=torch.uint8)
    b = torch.empty(256, 256, dtype=torch.uint8).T
    sa = torch.empty(128, 32, dtype=torch.uint8)
    sb = torch.empty(256, 32, dtype=torch.uint8)
    alpha = torch.ones(8)

    assert cake_mm_fp4_requirement(a, b, sa, sb.T, alpha)
    assert cake_mm_fp4_requirement(a, b, sa.flatten(), sb.flatten(), alpha)
    for x, y in (
        (sa[:-1], sb.T),
        (sa, sb.T.unsqueeze(0)),
        (sa.T.contiguous(), sb.T),
        (sa.T.contiguous().unsqueeze(0), sb.T),
        (sa, sb.T.contiguous()),
        (sa, sb.T.contiguous().T),
    ):
        assert not cake_mm_fp4_requirement(a, b, x, y, alpha)
        with pytest.raises(ValueError, match="descale"):
            cake_mm_fp4_requirement(a, b, x, y, alpha, backend="cake")


def test_cake_accepts_square_scale_matrices():
    # K = 2048 gives 128 scale columns, equal to the padded row count.
    a = torch.empty(8, 1024, dtype=torch.uint8)
    b = torch.empty(128, 1024, dtype=torch.uint8).T
    sa = torch.empty(128, 128, dtype=torch.uint8)
    sb = torch.empty_like(sa)
    assert cake_mm_fp4_requirement(a, b, sa, sb.T, torch.ones(8), backend="cake")
