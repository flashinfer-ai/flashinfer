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

"""CPU contract tests for SM90 support in ``gemm_fp8_nt_groupwise``,
``gemm_fp8_nt_blockscaled``, and ``fp8_blockscale_gemm_sm90``.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from flashinfer.gemm import gemm_base
from flashinfer.gemm.gemm_base import (
    _adapt_scales_for_deepgemm_sm90,
    _deepgemm_gemm_fp8_nt_groupwise_requirement,
    _ensure_sm90_scales_a_layout,
    fp8_blockscale_gemm_sm90,
    gemm_fp8_nt_blockscaled,
    gemm_fp8_nt_groupwise,
)
from flashinfer.utils import BackendSupportedError

pytestmark = pytest.mark.cpu_only


def _mock_sm90(monkeypatch):
    monkeypatch.setattr("flashinfer.utils.get_compute_capability", lambda _: (9, 0))
    monkeypatch.setattr(gemm_base, "get_compute_capability", lambda _: (9, 0))
    monkeypatch.setattr(gemm_base, "is_sm12x_supported", lambda _: False)
    monkeypatch.setattr(
        gemm_base._groupwise_specialized_impl(), "_is_sm120_exactly", lambda _: False
    )


def _make_groupwise_cpu_operands(
    m: int,
    n: int,
    k: int,
    granularity=(1, 128, 128),
    scale_major_mode: str = "MN",
):
    m_g = granularity[0]
    k_scales = k // 128
    m_scales = math.ceil(m / m_g) if m > 0 else 0
    n_scales = math.ceil(n / 128)
    a = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
    b = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
    if scale_major_mode == "MN":
        a_scale = torch.arange(1, k_scales * m_scales + 1, dtype=torch.float32).reshape(
            k_scales, m_scales
        )
        b_scale = torch.arange(1, k_scales * n_scales + 1, dtype=torch.float32).reshape(
            k_scales, n_scales
        )
    else:
        a_scale = torch.arange(1, m_scales * k_scales + 1, dtype=torch.float32).reshape(
            m_scales, k_scales
        )
        b_scale = torch.arange(1, n_scales * k_scales + 1, dtype=torch.float32).reshape(
            n_scales, k_scales
        )
    return a, b, a_scale, b_scale


def test_capability_and_backend_registration():
    assert gemm_fp8_nt_groupwise.is_compute_capability_supported(90)
    assert gemm_fp8_nt_groupwise.is_backend_supported("deepgemm", 90)
    assert not gemm_fp8_nt_groupwise.is_backend_supported("deepgemm", 89)
    assert not gemm_fp8_nt_groupwise.is_backend_supported("deepgemm", 100)
    assert not gemm_fp8_nt_groupwise.is_backend_supported("deepgemm", 120)
    assert not gemm_fp8_nt_groupwise.is_backend_supported("cutlass", 90)

    assert gemm_fp8_nt_blockscaled.is_compute_capability_supported(89)
    assert gemm_fp8_nt_blockscaled.is_compute_capability_supported(90)
    assert gemm_fp8_nt_blockscaled.is_compute_capability_supported(100)
    assert gemm_fp8_nt_blockscaled.is_compute_capability_supported(120)
    assert not gemm_fp8_nt_blockscaled.is_compute_capability_supported(75)


@pytest.mark.parametrize("m", [1, 3, 4, 5, 17, 32, 128, 129, 256])
@pytest.mark.parametrize("n", [64, 128, 192, 256])
@pytest.mark.parametrize("k", [128, 256, 512])
@pytest.mark.parametrize("granularity", [(1, 128, 128), (128, 128, 128)])
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_adapt_scales_values_layout_and_zero_copy(
    m, n, k, granularity, scale_major_mode
):
    _, _, a_scale, b_scale = _make_groupwise_cpu_operands(
        m, n, k, granularity=granularity, scale_major_mode=scale_major_mode
    )
    a_dg, b_dg = _adapt_scales_for_deepgemm_sm90(
        a_scale, b_scale, m, n, k, granularity, scale_major_mode
    )

    k_scales = k // 128
    align4_m = ((m + 3) // 4) * 4
    n_scales = math.ceil(n / 128)

    assert a_dg.shape == (k_scales, align4_m)
    assert a_dg.dtype == torch.float32
    assert a_dg.is_contiguous()
    assert a_dg.data_ptr() % 16 == 0

    assert b_dg.shape == (n_scales, k_scales)
    assert b_dg.dtype == torch.float32
    assert b_dg.is_contiguous()

    # Zero-copy guarantees
    if (
        granularity == (1, 128, 128)
        and scale_major_mode == "MN"
        and m % 4 == 0
        and a_scale.is_contiguous()
        and a_scale.data_ptr() % 16 == 0
    ):
        assert a_dg is a_scale
    if scale_major_mode == "K" and b_scale.is_contiguous():
        assert b_dg is b_scale

    # Exact values for all valid rows [0, m) and blocks [0, n_scales)
    m_g = granularity[0]
    for kb in range(k_scales):
        for row in range(m):
            expected_a = (
                a_scale[kb, row // m_g]
                if scale_major_mode == "MN"
                else a_scale[row // m_g, kb]
            )
            assert a_dg[kb, row].item() == expected_a.item()
        for nb in range(n_scales):
            expected_b = (
                b_scale[kb, nb] if scale_major_mode == "MN" else b_scale[nb, kb]
            )
            assert b_dg[nb, kb].item() == expected_b.item()


def test_ensure_sm90_scales_a_layout_alignment_and_padded_views():
    # Contiguous but misaligned by 4 bytes -> must clone to 16-byte aligned buffer
    buf = torch.arange(1, 1 + 4 * 16 + 4, dtype=torch.float32)
    misaligned = buf[1 : 1 + 4 * 16].view(4, 16)
    assert misaligned.is_contiguous()
    assert misaligned.data_ptr() % 16 != 0
    fixed = _ensure_sm90_scales_a_layout(misaligned, 16, 4)
    assert fixed is not misaligned
    assert fixed.data_ptr() % 16 == 0
    assert torch.equal(fixed, misaligned)

    # Pre-padded slice torch.zeros(k_scales, align4(m))[:, :m] -> zero-copy
    backing = torch.arange(1, 1 + 4 * 8, dtype=torch.float32).reshape(4, 8)
    padded_slice = backing[:, :7]
    assert padded_slice.shape == (4, 7)
    assert padded_slice.stride() == (8, 1)
    assert _ensure_sm90_scales_a_layout(padded_slice, 7, 4) is padded_slice

    # Unpadded contiguous (4, 7) -> padded to (4, 8) with zero tail
    unpadded = torch.arange(1, 1 + 4 * 7, dtype=torch.float32).reshape(4, 7)
    out = _ensure_sm90_scales_a_layout(unpadded, 7, 4)
    assert out.shape == (4, 8)
    assert out.is_contiguous()
    assert out.data_ptr() % 16 == 0
    assert torch.equal(out[:, :7], unpadded)
    assert torch.equal(out[:, 7:], torch.zeros(4, 1))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"out_dtype": torch.float16}, "bfloat16"),
        ({"scale_granularity_mnk": (1, 64, 128)}, "scale_granularity_mnk"),
        ({"scale_major_mode": None}, "scale_major_mode"),
    ],
)
def test_deepgemm_requirement_rejects_invalid_args(kwargs, match):
    a, b, a_scale, b_scale = _make_groupwise_cpu_operands(16, 128, 256)
    call_kwargs = {
        "scale_major_mode": "MN",
        "scale_granularity_mnk": (1, 128, 128),
        "out_dtype": torch.bfloat16,
    }
    call_kwargs.update(kwargs)
    with pytest.raises(ValueError, match=match):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale, b_scale, **call_kwargs
        )


def test_deepgemm_requirement_rejects_bad_dtypes_shapes_and_contiguity():
    a, b, a_scale, b_scale = _make_groupwise_cpu_operands(16, 128, 256)

    # e5m2 rejected
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a.to(torch.float8_e5m2), b, a_scale, b_scale, "MN"
        )

    # non-float32 scale rejected
    with pytest.raises(ValueError, match="float32"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale.to(torch.bfloat16), b_scale, "MN"
        )

    # N % 64 != 0 rejected
    b_bad_n = torch.zeros((80, 256), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="multiple of 64"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(a, b_bad_n, a_scale, b_scale, "MN")

    # K % 128 != 0 rejected
    a_bad_k = torch.zeros((16, 192), dtype=torch.float8_e4m3fn)
    b_bad_k = torch.zeros((128, 192), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="multiple of 128"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a_bad_k, b_bad_k, a_scale, b_scale, "MN"
        )

    # Wrong a_scale shape rejected
    with pytest.raises(ValueError, match="a_scale shape mismatch"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale.T.contiguous(), b_scale, "MN"
        )

    # Non-contiguous out rejected
    out_strided = torch.empty((16, 256), dtype=torch.bfloat16)[:, :128]
    with pytest.raises(ValueError, match="contiguous out"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale, b_scale, "MN", out=out_strided
        )

    # Valid M=0 accepted
    a0, b0, as0, bs0 = _make_groupwise_cpu_operands(0, 64, 128)
    assert _deepgemm_gemm_fp8_nt_groupwise_requirement(a0, b0, as0, bs0, "MN")


@pytest.mark.parametrize("backend", ["auto", "deepgemm"])
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_sm90_groupwise_and_blockscaled_dispatch_cpu(
    monkeypatch, backend, scale_major_mode
):
    _mock_sm90(monkeypatch)
    recorded = []

    def fake_run_gemm(inp, wt, out, sa, sb):
        recorded.append((inp.shape, wt.shape, out.shape, sa.shape, sb.shape))
        out.fill_(1.0)

    monkeypatch.setattr(
        gemm_base,
        "get_fp8_blockscale_gemm_runner_sm90",
        lambda: SimpleNamespace(run_gemm=fake_run_gemm),
    )

    # Groupwise with M % 4 != 0 and N = 192 (N % 64 == 0, N % 128 != 0)
    a, b, a_scale, b_scale = _make_groupwise_cpu_operands(
        17, 192, 256, granularity=(1, 128, 128), scale_major_mode=scale_major_mode
    )
    out = gemm_fp8_nt_groupwise(
        a, b, a_scale, b_scale, scale_major_mode, backend=backend
    )
    assert out.shape == (17, 192) and out.dtype == torch.bfloat16
    assert recorded[-1] == ((17, 256), (192, 256), (17, 192), (2, 20), (2, 2))
    if backend == "auto":
        assert gemm_fp8_nt_groupwise.suitable_auto_backends == ["deepgemm"]

    # Blockscaled with M % 128 != 0 and M % 4 != 0
    a_bs, b_bs, as_bs, bs_bs = _make_groupwise_cpu_operands(
        129, 192, 256, granularity=(128, 128, 128), scale_major_mode=scale_major_mode
    )
    out_bs = gemm_fp8_nt_blockscaled(a_bs, b_bs, as_bs, bs_bs, scale_major_mode)
    assert out_bs.shape == (129, 192) and out_bs.dtype == torch.bfloat16
    assert recorded[-1] == ((129, 256), (192, 256), (129, 192), (2, 132), (2, 2))

    # M == 0 returns empty output without launching the runner
    calls_before = len(recorded)
    a0, b0, as0, bs0 = _make_groupwise_cpu_operands(
        0, 64, 128, granularity=(1, 128, 128), scale_major_mode=scale_major_mode
    )
    out0 = gemm_fp8_nt_groupwise(a0, b0, as0, bs0, scale_major_mode, backend=backend)
    assert out0.shape == (0, 64) and out0.dtype == torch.bfloat16
    assert len(recorded) == calls_before


def test_sm90_auto_and_fp8_blockscale_reject_float16(monkeypatch):
    _mock_sm90(monkeypatch)
    a, b, a_scale, b_scale = _make_groupwise_cpu_operands(16, 128, 256)
    with pytest.raises(BackendSupportedError):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", out_dtype=torch.float16, backend="auto"
        )
    with pytest.raises(ValueError, match="bfloat16"):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", out_dtype=torch.float16, backend="deepgemm"
        )

    x_bf16 = torch.zeros((16, 256), dtype=torch.bfloat16)
    w_bf16 = torch.zeros((128, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="bfloat16"):
        fp8_blockscale_gemm_sm90(x_bf16, w_bf16, out_dtype=torch.float16)
    out_fp16 = torch.empty((16, 128), dtype=torch.float16)
    with pytest.raises(ValueError, match="bfloat16"):
        fp8_blockscale_gemm_sm90(x_bf16, w_bf16, out=out_fp16)
