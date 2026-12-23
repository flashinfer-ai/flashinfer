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

import pytest
import torch

from flashinfer import bmm_bf16
from flashinfer.gemm.gemm_base import _check_bmm_bf16_problem_size

pytestmark = pytest.mark.cpu_only


def _matrix(cols=16, offset=0):
    storage = torch.empty(2 * 8 * cols + offset, dtype=torch.bfloat16)
    return storage[offset:].view(2, 8, cols)


@pytest.mark.parametrize("backend", ["cudnn", "auto", "cutlass", "cake"])
@pytest.mark.parametrize("operand", ["A", "B", "out"])
def test_rejects_misaligned_operand(monkeypatch, backend, operand):
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (10, 0))
    a = _matrix(offset=int(operand == "A"))
    b = _matrix(offset=int(operand == "B")).transpose(-1, -2)
    out = _matrix(cols=8, offset=int(operand == "out"))

    with pytest.raises(ValueError, match=f"16-byte aligned {operand}"):
        bmm_bf16(a, b, out=out, backend=backend)


@pytest.mark.parametrize("backend", ["cudnn", "auto", "cutlass", "cake"])
@pytest.mark.parametrize("layout", ["column_stride", "row_padding"])
def test_rejects_strided_output(monkeypatch, backend, layout):
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (10, 0))
    a = _matrix()
    b = _matrix().transpose(-1, -2)
    out = _matrix()[..., ::2] if layout == "column_stride" else _matrix()[..., :8]
    with pytest.raises(ValueError, match="contiguous out"):
        bmm_bf16(a, b, out=out, backend=backend)


@pytest.mark.parametrize("backend", ["cudnn", "auto", "cutlass", "cake"])
def test_accepts_aligned_offset_views(backend):
    a = _matrix(offset=8)
    b = _matrix(offset=8).transpose(-1, -2)
    out = _matrix(cols=8, offset=8)
    assert _check_bmm_bf16_problem_size(a, b, out=out, backend=backend)
    assert _check_bmm_bf16_problem_size(a, b, backend=backend)
