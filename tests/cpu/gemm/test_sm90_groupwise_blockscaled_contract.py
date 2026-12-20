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
from flashinfer.trace.templates.gemm import (
    _fp8_blockscale_gemm_sm90_init,
    _fp8_blockscale_gemm_sm90_reference,
    fp8_blockscale_gemm_sm90_trace,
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


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 64, 128),
        (3, 192, 256),
        (4, 128, 256),
        (5, 256, 512),
        (128, 192, 256),
        (129, 256, 256),
    ],
)
@pytest.mark.parametrize("granularity", [(1, 128, 128), (128, 128, 128)])
@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_adapt_scales_values_layout_and_zero_copy(
    m, n, k, granularity, scale_major_mode
):
    _, _, a_scale, b_scale = _make_groupwise_cpu_operands(
        m, n, k, granularity=granularity, scale_major_mode=scale_major_mode
    )
    a_dg, b_dg = _adapt_scales_for_deepgemm_sm90(
        a_scale, b_scale, m, k, granularity, scale_major_mode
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

    a_expected = a_scale if scale_major_mode == "MN" else a_scale.T
    if granularity[0] == 128:
        a_expected = a_expected.repeat_interleave(128, dim=1)[:, :m]
    assert torch.equal(a_dg[:, :m], a_expected)

    b_expected = b_scale if scale_major_mode == "K" else b_scale.T
    assert torch.equal(b_dg, b_expected)


@pytest.mark.parametrize("scale_major_mode", ["MN", "K"])
def test_adapt_scales_blockscaled_exact_multi_block(scale_major_mode):
    m, n, k = 256, 128, 256
    _, _, a_scale, b_scale = _make_groupwise_cpu_operands(
        m, n, k, granularity=(128, 128, 128), scale_major_mode=scale_major_mode
    )
    a_dg, b_dg = _adapt_scales_for_deepgemm_sm90(
        a_scale, b_scale, m, k, (128, 128, 128), scale_major_mode
    )
    a_expected = (a_scale if scale_major_mode == "MN" else a_scale.T).repeat_interleave(
        128, dim=1
    )
    b_expected = b_scale if scale_major_mode == "K" else b_scale.T
    assert a_dg.shape == (2, 256) and a_dg.is_contiguous()
    assert torch.equal(a_dg, a_expected)
    assert torch.equal(b_dg, b_expected)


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

    # Pre-padded slice with backing storage covering k_scales * align4(m) -> zero-copy
    backing = torch.arange(1, 1 + 4 * 8, dtype=torch.float32).reshape(4, 8)
    padded_slice = backing[:, :7]
    assert padded_slice.shape == (4, 7)
    assert padded_slice.stride() == (8, 1)
    assert _ensure_sm90_scales_a_layout(padded_slice, 7, 4) is padded_slice

    # Stride == align4(m) but backing storage stops before the final padded element -> must pad
    short_backing = torch.arange(1, 4 * 8, dtype=torch.float32)
    short_view = short_backing.as_strided((4, 7), (8, 1))
    padded_short = _ensure_sm90_scales_a_layout(short_view, 7, 4)
    assert padded_short is not short_view
    assert padded_short.shape == (4, 8)
    assert torch.equal(padded_short[:, :7], short_view)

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
        ({"batch_invariant": True}, "batch_invariant"),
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

    with pytest.raises(ValueError, match="float8_e4m3fn"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a.to(torch.float8_e5m2), b, a_scale, b_scale, "MN"
        )

    with pytest.raises(ValueError, match="float32"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale.to(torch.bfloat16), b_scale, "MN"
        )

    b_bad_n = torch.zeros((80, 256), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="multiple of 64"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(a, b_bad_n, a_scale, b_scale, "MN")

    a_bad_k = torch.zeros((16, 192), dtype=torch.float8_e4m3fn)
    b_bad_k = torch.zeros((128, 192), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="multiple of 128"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a_bad_k, b_bad_k, a_scale, b_scale, "MN"
        )

    with pytest.raises(ValueError, match="a_scale shape mismatch"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale.T.contiguous(), b_scale, "MN"
        )

    out_strided = torch.empty((16, 256), dtype=torch.bfloat16)[:, :128]
    with pytest.raises(ValueError, match="contiguous out"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale, b_scale, "MN", out=out_strided
        )

    a0, b0, as0, bs0 = _make_groupwise_cpu_operands(0, 64, 128)
    assert _deepgemm_gemm_fp8_nt_groupwise_requirement(a0, b0, as0, bs0, "MN")


def test_deepgemm_requirement_rejects_out_aliasing():
    m, n, k = 128, 128, 256
    a, b, a_scale, b_scale = _make_groupwise_cpu_operands(m, n, k)

    with pytest.raises(ValueError, match="aliasing"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale, b_scale, "MN", out=a.view(torch.bfloat16)
        )

    with pytest.raises(ValueError, match="aliasing"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale, b_scale, "MN", out=b.view(torch.bfloat16)
        )

    out_bytes = m * n * 2
    shared = torch.empty(out_bytes + 4096, dtype=torch.uint8)
    out_shared = shared[:out_bytes].view(torch.bfloat16).view(m, n)
    a_scale_overlap = (
        shared[16 : 16 + a_scale.numel() * 4].view(torch.float32).view(a_scale.shape)
    )
    b_scale_overlap = (
        shared[32 : 32 + b_scale.numel() * 4].view(torch.float32).view(b_scale.shape)
    )
    with pytest.raises(ValueError, match="aliasing"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale_overlap, b_scale, "MN", out=out_shared
        )
    with pytest.raises(ValueError, match="aliasing"):
        _deepgemm_gemm_fp8_nt_groupwise_requirement(
            a, b, a_scale, b_scale_overlap, "MN", out=out_shared
        )

    # Disjoint slice from the same storage stays valid
    a_scale_disjoint = (
        shared[out_bytes : out_bytes + a_scale.numel() * 4]
        .view(torch.float32)
        .view(a_scale.shape)
    )
    assert _deepgemm_gemm_fp8_nt_groupwise_requirement(
        a, b, a_scale_disjoint, b_scale, "MN", out=out_shared
    )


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

    a_bs, b_bs, as_bs, bs_bs = _make_groupwise_cpu_operands(
        129, 192, 256, granularity=(128, 128, 128), scale_major_mode=scale_major_mode
    )
    out_bs = gemm_fp8_nt_blockscaled(a_bs, b_bs, as_bs, bs_bs, scale_major_mode)
    assert out_bs.shape == (129, 192) and out_bs.dtype == torch.bfloat16
    assert recorded[-1] == ((129, 256), (192, 256), (129, 192), (2, 132), (2, 2))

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


def test_sm90_deepgemm_rejects_batch_invariant(monkeypatch):
    _mock_sm90(monkeypatch)
    a, b, a_scale, b_scale = _make_groupwise_cpu_operands(16, 128, 256)
    with pytest.raises(ValueError, match="batch_invariant"):
        gemm_fp8_nt_groupwise(
            a, b, a_scale, b_scale, "MN", backend="deepgemm", batch_invariant=True
        )


def test_fp8_blockscale_sm90_trace_and_device_checks(monkeypatch):
    _mock_sm90(monkeypatch)
    monkeypatch.setattr(gemm_base, "_match_sm_version", lambda _dev, _vers: True)
    recorded = []

    def fake_run_gemm(inp, wt, out, sa, sb):
        recorded.append((inp.shape, wt.shape, out.shape, sa.shape, sb.shape))
        out.zero_()

    monkeypatch.setattr(
        gemm_base,
        "get_fp8_blockscale_gemm_runner_sm90",
        lambda: SimpleNamespace(run_gemm=fake_run_gemm),
    )

    assert fp8_blockscale_gemm_sm90_trace.inputs["input_scale"].dim_names == [
        "K_div_128",
        "M",
    ]
    init_inputs = _fp8_blockscale_gemm_sm90_init(
        M=7, N=256, K=512, device="cpu", seed=0
    )
    assert init_inputs["input_scale"].shape == (4, 7)
    assert init_inputs["weight_scale"].shape == (2, 4)

    out = fp8_blockscale_gemm_sm90(**init_inputs, backend="deepgemm")
    assert out.shape == (7, 256) and out.dtype == torch.bfloat16
    assert recorded[-1] == ((7, 512), (256, 512), (7, 256), (4, 8), (2, 4))

    ref = _fp8_blockscale_gemm_sm90_reference(**init_inputs)
    expected_a = (
        init_inputs["input"].float().view(7, 4, 128)
        * init_inputs["input_scale"].T.unsqueeze(-1)
    ).view(7, 512)
    expected_w = init_inputs["weight"].float() * init_inputs[
        "weight_scale"
    ].repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    expected = (expected_a @ expected_w.T).to(torch.bfloat16)
    assert torch.equal(ref, expected)

    with pytest.raises(ValueError, match="Weight device mismatch"):
        fp8_blockscale_gemm_sm90(
            init_inputs["input"],
            torch.empty((256, 512), dtype=torch.float8_e4m3fn, device="meta"),
            init_inputs["input_scale"],
            init_inputs["weight_scale"],
            backend="deepgemm",
        )
    with pytest.raises(ValueError, match="weight_scale device mismatch"):
        fp8_blockscale_gemm_sm90(
            init_inputs["input"],
            init_inputs["weight"],
            init_inputs["input_scale"],
            torch.empty((2, 4), dtype=torch.float32, device="meta"),
            backend="deepgemm",
        )
