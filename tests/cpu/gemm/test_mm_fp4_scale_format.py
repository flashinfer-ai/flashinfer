# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flashinfer.gemm.gemm_base import _check_mm_fp4_problem_size


@pytest.mark.cpu_only
def test_mm_fp4_scale_dtypes():
    a = torch.empty(8, 256, dtype=torch.uint8)
    b = torch.empty(256, 256, dtype=torch.uint8).T
    sa = torch.empty(128, 32, dtype=torch.uint8)
    sb = torch.empty(256, 32, dtype=torch.uint8).T
    e4m3 = torch.float8_e4m3fn

    def check_mx(x, y):
        return _check_mm_fp4_problem_size(a, b, x, y, block_size=32, use_nvfp4=False)

    assert _check_mm_fp4_problem_size(a, b, sa.view(e4m3), sb.view(e4m3))
    # An oversized uint8 workspace can hold either encoding.
    assert check_mx(sa, sb)
    with pytest.raises(ValueError, match="MXFP4 UE8M0"):
        check_mx(sa.view(e4m3), sb)
    with pytest.raises(ValueError, match="MXFP4 UE8M0"):
        check_mx(sa, sb.view(e4m3))
