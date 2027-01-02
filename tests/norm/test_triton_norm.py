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
"""Unit tests for flashinfer.triton.norm (rms_norm and rms_norm_add_residual)."""

import pytest
import torch

from flashinfer.triton.norm import rms_norm, rms_norm_add_residual


def _ref_rms_norm_f32(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rms * weight.float()


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _ref_rms_norm_f32(x, weight, eps).to(x.dtype)


def _skip_if_fp8_unsupported(device: torch.device) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("FP8 E4M3FN unavailable")
    if torch.cuda.get_device_capability(device) < (8, 9):
        pytest.skip("FP8 E4M3FN requires SM89+")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "layout", ["contiguous", "step2_last", "transposed", "stride0_weight"]
)
def test_triton_rms_norm_strided_inputs_and_output(
    dtype: torch.dtype, layout: str
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    b, n = 16, 64
    eps = 1e-6

    x_base = torch.randn((b, n), dtype=dtype, device=device)
    w_base = torch.randn((n,), dtype=dtype, device=device)

    if layout == "contiguous":
        x = x_base.clone()
        w = w_base.clone()
        out = torch.empty_like(x_base)
        out_backing = None
        sentinel = None
    elif layout == "stride0_weight":
        # Keep x and out contiguous so only weight.stride(0) == 0 triggers the
        # strided kernel; sentinel entries catch any erroneous linear indexing.
        x = x_base.clone()
        w_buf = torch.full((n,), -9.25, dtype=dtype, device=device)
        w_buf[0] = 1.5
        w = w_buf[:1].expand(n)
        assert w.stride(0) == 0
        out = torch.empty_like(x_base)
        out_backing = None
        sentinel = None
    elif layout == "step2_last":
        # Non-contiguous views with stride 2 along the last dimension and distinct
        # sentinel values in the interleaved holes.
        x_buf = torch.full((b, 2 * n), 7.5, dtype=dtype, device=device)
        x_buf[:, ::2] = x_base
        x = x_buf[:, ::2]

        w_buf = torch.full((n, 2), -9.25, dtype=dtype, device=device)
        w_buf[:, 0] = w_base
        w = w_buf[:, 0]

        sentinel = torch.full((b, n), 13.5, dtype=dtype, device=device)
        out_backing = torch.empty((b, 2 * n), dtype=dtype, device=device)
        out_backing[:, ::2] = 0
        out_backing[:, 1::2] = sentinel
        out = out_backing[:, ::2]
    else:  # transposed
        x = x_base.t().contiguous().t()
        w_buf = torch.full((n, 3), -4.5, dtype=dtype, device=device)
        w_buf[:, 0] = w_base
        w = w_buf[:, 0]

        sentinel = torch.full((n, b), 11.25, dtype=dtype, device=device)
        out_backing = torch.empty((n, 2 * b), dtype=dtype, device=device)
        out_backing[:, :b] = 0
        out_backing[:, b:] = sentinel
        out = out_backing[:, :b].t()

    ref = _ref_rms_norm(x_base, w, eps)
    rms_norm(x, w, out, eps)

    atol = 1e-2 if dtype != torch.float32 else 1e-5
    rtol = 1e-2 if dtype != torch.float32 else 1e-5
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

    if layout == "step2_last":
        assert torch.equal(out_backing[:, 1::2], sentinel)
    elif layout == "transposed":
        assert torch.equal(out_backing[:, b:], sentinel)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_x_out", [False, True])
def test_triton_rms_norm_add_residual_strided(
    dtype: torch.dtype, with_x_out: bool
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    b, n = 16, 64
    eps = 1e-6

    x_base = torch.randn((b, n), dtype=dtype, device=device)
    r_base = torch.randn((b, n), dtype=dtype, device=device)
    w_base = torch.randn((n,), dtype=dtype, device=device)

    ref_sum = x_base.float() + r_base.float()
    ref_r = ref_sum.to(dtype)
    ref_rms = torch.rsqrt(ref_sum.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_x = (ref_r.float() * ref_rms * w_base.float()).to(dtype)

    # Use distinct inner strides (x: 2, residual: 3) with matching row stride
    # 6 * n so x_col_stride / r_col_stride mixups cannot pass accidentally.
    x_buf = torch.full((b, 6 * n), -6.5, dtype=dtype, device=device)
    x_buf[:, : 2 * n : 2] = x_base
    x_holes_before = x_buf.clone()
    x = x_buf[:, : 2 * n : 2]

    r_buf = torch.full((b, 6 * n), 8.25, dtype=dtype, device=device)
    r_buf[:, : 3 * n : 3] = r_base
    r_holes_before = r_buf.clone()
    r = r_buf[:, : 3 * n : 3]

    w_buf = torch.full((n, 2), -5.75, dtype=dtype, device=device)
    w_buf[:, 0] = w_base
    w = w_buf[:, 0]

    if with_x_out:
        out_sentinel = torch.full((b, n), 14.5, dtype=dtype, device=device)
        out_buf = torch.empty((b, 2 * n), dtype=dtype, device=device)
        out_buf[:, ::2] = 0
        out_buf[:, 1::2] = out_sentinel
        x_out = out_buf[:, ::2]
    else:
        out_sentinel = None
        out_buf = None
        x_out = None

    rms_norm_add_residual(x, r, w, eps, x_out=x_out)

    atol = 1e-2 if dtype != torch.float32 else 1e-5
    rtol = 1e-2 if dtype != torch.float32 else 1e-5
    target_out = x_out if with_x_out else x
    torch.testing.assert_close(r, ref_r, atol=atol, rtol=rtol)
    torch.testing.assert_close(target_out, ref_x, atol=atol, rtol=rtol)

    # Verify entries outside output/residual views were never overwritten.
    r_mask = torch.ones((6 * n,), dtype=torch.bool, device=device)
    r_mask[: 3 * n : 3] = False
    assert torch.equal(r_buf[:, r_mask], r_holes_before[:, r_mask])
    if with_x_out:
        assert torch.equal(x_buf, x_holes_before)
        assert torch.equal(out_buf[:, 1::2], out_sentinel)
    else:
        x_mask = torch.ones((6 * n,), dtype=torch.bool, device=device)
        x_mask[: 2 * n : 2] = False
        assert torch.equal(x_buf[:, x_mask], x_holes_before[:, x_mask])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_x_out", [False, True])
def test_triton_rms_norm_add_residual_stride0_weight(
    dtype: torch.dtype, with_x_out: bool
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    b, n = 16, 64
    eps = 1e-6

    # Keep x, residual, and x_out contiguous so only weight.stride(0) == 0
    # triggers the strided kernel path in rms_norm_add_residual.
    x = torch.randn((b, n), dtype=dtype, device=device)
    r = torch.randn((b, n), dtype=dtype, device=device)
    w_buf = torch.full((n,), -9.25, dtype=dtype, device=device)
    w_buf[0] = 1.5
    w = w_buf[:1].expand(n)
    assert w.stride(0) == 0

    ref_sum = x.float() + r.float()
    ref_r = ref_sum.to(dtype)
    ref_rms = torch.rsqrt(ref_sum.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_x = (ref_r.float() * ref_rms * w.float()).to(dtype)

    x_out = torch.empty_like(x) if with_x_out else None
    rms_norm_add_residual(x, r, w, eps, x_out=x_out)

    atol = 1e-2 if dtype != torch.float32 else 1e-5
    rtol = 1e-2 if dtype != torch.float32 else 1e-5
    target_out = x_out if with_x_out else x
    torch.testing.assert_close(r, ref_r, atol=atol, rtol=rtol)
    torch.testing.assert_close(target_out, ref_x, atol=atol, rtol=rtol)


@pytest.mark.parametrize("in_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "step2_out"])
def test_triton_rms_norm_out_scale_fp8(in_dtype: torch.dtype, layout: str) -> None:
    device = torch.device("cuda")
    _skip_if_fp8_unsupported(device)

    torch.manual_seed(0)
    b, n = 16, 64
    eps = 1e-6
    fp8_dtype = torch.float8_e4m3fn

    # Keep x and w contiguous so step2_out isolates the o_col_stride dispatch
    # check; columns 0 and 1 deterministically saturate to +448 and -448.
    x = torch.randn((b, n), dtype=in_dtype, device=device)
    x[:, 0] = 1.0
    x[:, 1] = 1.0
    w = torch.linspace(0.5, 1.5, n, dtype=in_dtype, device=device)
    w[0] = 512.0
    w[1] = -512.0
    out_scale = torch.tensor(2.0, dtype=torch.float32, device=device)

    ref_f32 = _ref_rms_norm_f32(x, w, eps)
    ref = (ref_f32 * out_scale.float()).clamp(-448.0, 448.0).to(fp8_dtype)
    assert (ref.float() == 448.0).any()
    assert (ref.float() == -448.0).any()

    if layout == "contiguous":
        out_backing = None
        holes_before = None
        out = torch.zeros((b, n), dtype=torch.float32, device=device).to(fp8_dtype)
    else:
        out_backing_f32 = torch.full(
            (b, 2 * n), 3.0, dtype=torch.float32, device=device
        )
        out_backing = out_backing_f32.to(fp8_dtype)
        out_backing[:, ::2] = 0
        holes_before = out_backing.view(torch.uint8)[:, 1::2].clone()
        out = out_backing[:, ::2]
        assert out.stride(1) == 2

    rms_norm(x, w, out, eps, out_scale=out_scale)

    torch.testing.assert_close(out.float(), ref.float(), atol=2**-9, rtol=0.125)
    sat_mask = ref.float().abs() == 448.0
    assert torch.equal(out.float()[sat_mask], ref.float()[sat_mask])

    if layout == "step2_out":
        assert torch.equal(out_backing.view(torch.uint8)[:, 1::2], holes_before)


@pytest.mark.parametrize("in_dtype", [torch.float16, torch.bfloat16])
def test_triton_rms_norm_add_residual_out_scale_fp8(in_dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    _skip_if_fp8_unsupported(device)

    torch.manual_seed(0)
    b, n = 16, 64
    eps = 1e-6
    fp8_dtype = torch.float8_e4m3fn

    # Keep x, residual, and w contiguous so only the strided FP8 x_out triggers
    # the strided kernel path in rms_norm_add_residual.
    x = torch.randn((b, n), dtype=in_dtype, device=device)
    r = torch.randn((b, n), dtype=in_dtype, device=device)
    x[:, 0] = 0.5
    r[:, 0] = 0.5
    x[:, 1] = 0.5
    r[:, 1] = 0.5
    w = torch.linspace(0.5, 1.5, n, dtype=in_dtype, device=device)
    w[0] = 512.0
    w[1] = -512.0
    out_scale = torch.tensor(2.0, dtype=torch.float32, device=device)

    ref_sum = x.float() + r.float()
    ref_r = ref_sum.to(in_dtype)
    ref_rms = torch.rsqrt(ref_sum.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_f32 = ref_r.float() * ref_rms * w.float()
    ref_out = (ref_f32 * out_scale.float()).clamp(-448.0, 448.0).to(fp8_dtype)
    assert (ref_out.float() == 448.0).any()
    assert (ref_out.float() == -448.0).any()

    out_backing_f32 = torch.full((b, 2 * n), 3.0, dtype=torch.float32, device=device)
    out_backing = out_backing_f32.to(fp8_dtype)
    out_backing[:, ::2] = 0
    holes_before = out_backing.view(torch.uint8)[:, 1::2].clone()
    x_out = out_backing[:, ::2]
    assert x_out.stride(1) == 2

    rms_norm_add_residual(x, r, w, eps, x_out=x_out, x_out_scale=out_scale)

    torch.testing.assert_close(r, ref_r, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(x_out.float(), ref_out.float(), atol=2**-9, rtol=0.125)
    sat_mask = ref_out.float().abs() == 448.0
    assert torch.equal(x_out.float()[sat_mask], ref_out.float()[sat_mask])
    assert torch.equal(out_backing.view(torch.uint8)[:, 1::2], holes_before)
