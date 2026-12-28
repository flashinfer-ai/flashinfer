# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU check that add_rmsnorm_fp4quant rejects a non-finite weight_bias."""

import pytest
import torch

pytest.importorskip("cutlass", reason="requires nvidia-cutlass-dsl")

from flashinfer.cute_dsl.add_rmsnorm_fp4quant import add_rmsnorm_fp4quant


@pytest.mark.cpu_only
@pytest.mark.parametrize("weight_bias", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_weight_bias_is_rejected(weight_bias: float) -> None:
    x = torch.zeros(4, 64, dtype=torch.bfloat16)
    r = torch.zeros(4, 64, dtype=torch.bfloat16)
    weight = torch.zeros(64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="weight_bias must be finite"):
        add_rmsnorm_fp4quant(x, r, weight, weight_bias=weight_bias)
