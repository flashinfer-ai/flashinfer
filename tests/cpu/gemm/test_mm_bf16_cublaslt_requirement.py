# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Alignment eligibility of the mm_bf16 cuBLASLt backend; no GPU execution."""

import pytest
import torch

from flashinfer.gemm.gemm_base import (
    _cublaslt_mm_bf16_requirement,
    _require_cublaslt_bf16_n_alignment,
)


@pytest.mark.cpu_only
def test_cublaslt_n_alignment_uses_fp32_compute_buffer_for_fp16_output():
    """BF16 output rows follow the output dtype; FP16 writes an FP32 buffer."""
    with pytest.raises(
        ValueError, match=r"N divisible by 8 for torch.bfloat16 output, got N=12"
    ):
        _require_cublaslt_bf16_n_alignment(12, torch.bfloat16)
    _require_cublaslt_bf16_n_alignment(8, torch.bfloat16)
    _require_cublaslt_bf16_n_alignment(12, torch.float16)
    with pytest.raises(
        ValueError, match=r"N divisible by 4 for torch.float16 output, got N=2"
    ):
        _require_cublaslt_bf16_n_alignment(2, torch.float16)


@pytest.mark.cpu_only
def test_cublaslt_requirement_allows_fp16_n12_and_rejects_bf16_n12():
    a = torch.empty((4, 512), dtype=torch.bfloat16)
    b = torch.empty((12, 512), dtype=torch.bfloat16).T
    out_fp16 = torch.empty((4, 12), dtype=torch.float16)
    assert (
        _cublaslt_mm_bf16_requirement(
            a, b, out=out_fp16, out_dtype=torch.float16, backend="cublaslt"
        )
        is True
    )
    with pytest.raises(ValueError, match="N divisible by 8"):
        _cublaslt_mm_bf16_requirement(
            a, b, out_dtype=torch.bfloat16, backend="cublaslt"
        )
