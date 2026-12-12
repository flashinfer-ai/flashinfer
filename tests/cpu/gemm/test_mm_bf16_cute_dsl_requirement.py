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

"""Shape eligibility of the mm_bf16 cute-dsl backend; no GPU execution."""

import pytest
import torch

import flashinfer
from flashinfer.gemm.gemm_base import _cute_dsl_mm_bf16_requirement


@pytest.fixture
def sm100_with_cute_dsl(monkeypatch):
    """Report an SM100 device with the CuTe DSL installed."""
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (10, 0))
    monkeypatch.setattr("flashinfer.gemm.gemm_base.is_sm100a_supported", lambda _: True)
    monkeypatch.setattr(
        "flashinfer.cute_dsl.availability.is_cute_dsl_available", lambda: True
    )


def _operands(m, k, n=10240):
    a = torch.empty((m, k), dtype=torch.bfloat16)
    b = torch.empty((n, k), dtype=torch.bfloat16)
    return a, b.T


@pytest.mark.cpu_only
@pytest.mark.parametrize("m,k", [(1, 320), (32, 320), (8, 0), (8, 192)])
def test_low_m_rejects_k_not_divisible_by_128(sm100_with_cute_dsl, m, k):
    """M <= 32 rejects K % 128 != 0 with a ValueError that names K."""
    a, b = _operands(m, k)
    with pytest.raises(
        ValueError,
        match=rf"requires K to be a positive multiple of 128 for M <= 32, got K={k}\.",
    ):
        flashinfer.mm_bf16(a, b, backend="cute-dsl")


@pytest.mark.cpu_only
def test_m_above_32_accepts_k_not_divisible_by_128(sm100_with_cute_dsl):
    """Under backend="auto", K is not checked above M = 32."""
    a, b = _operands(33, 320)
    assert _cute_dsl_mm_bf16_requirement(a, b, backend="auto")


@pytest.fixture
def sm120_with_cute_dsl(monkeypatch):
    """Report an SM120 device (99 KB SMEM per CTA) with the CuTe DSL installed."""
    pytest.importorskip("cutlass")
    import contextlib
    import types

    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp

    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (12, 0))
    monkeypatch.setattr(
        "flashinfer.gemm.gemm_base.is_sm100a_supported", lambda _: False
    )
    monkeypatch.setattr("flashinfer.gemm.gemm_base.is_sm120a_supported", lambda _: True)
    monkeypatch.setattr(
        "flashinfer.cute_dsl.availability.is_cute_dsl_available", lambda: True
    )
    monkeypatch.setattr(
        "flashinfer.cute_dsl.availability.is_cute_dsl_experimental_available",
        lambda: True,
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: types.SimpleNamespace(multi_processor_count=188),
    )
    warp._smem_capacity_of.cache_clear()
    yield
    warp._smem_capacity_of.cache_clear()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "m,n,k,bias",
    [
        (8, 1024, 2048, True),  # warp Split-K
        (32, 4096, 16384, False),  # warp Split-K at its 64 K-tile limit
        (2, 1000, 2048, False),  # direct only: N % 16 != 0, M <= 3
    ],
)
def test_sm120_accepts_shapes_a_runner_serves(sm120_with_cute_dsl, m, n, k, bias):
    a, b = _operands(m, k, n)
    bias_t = torch.empty(n, dtype=torch.bfloat16) if bias else None
    assert _cute_dsl_mm_bf16_requirement(a, b, bias=bias_t, backend="cute-dsl")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "m,n,k,bias",
    [
        (8, 1000, 2048, False),  # not warp (N % 16), outside the direct M x N region
        (2, 1000, 2048, True),  # direct has no bias epilogue
        (32, 256, 32768, False),  # 256 K tiles for warp, outside the direct region
        (8, 768, 8320, False),  # 65 K tiles for warp, no direct K tiling
    ],
)
def test_sm120_rejects_shapes_no_runner_serves(sm120_with_cute_dsl, m, n, k, bias):
    a, b = _operands(m, k, n)
    bias_t = torch.empty(n, dtype=torch.bfloat16) if bias else None
    with pytest.raises(ValueError, match="on SM120"):
        _cute_dsl_mm_bf16_requirement(a, b, bias=bias_t, backend="cute-dsl")
