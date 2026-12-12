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


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * weight.float()).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "step2_last", "transposed"])
def test_triton_rms_norm_strided_inputs_and_output(
    dtype: torch.dtype, layout: str
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    b, n = 16, 64
    eps = 1e-6

    x_base = torch.randn((b, n), dtype=dtype, device=device)
    w_base = torch.randn((n,), dtype=dtype, device=device)
    ref = _ref_rms_norm(x_base, w_base, eps)

    if layout == "contiguous":
        x = x_base.clone()
        w = w_base.clone()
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

    ref_r = (x_base.float() + r_base.float()).to(dtype)
    ref_x = _ref_rms_norm(ref_r, w_base, eps)

    x_sentinel = torch.full((b, n), -6.5, dtype=dtype, device=device)
    x_buf = torch.empty((b, 2 * n), dtype=dtype, device=device)
    x_buf[:, ::2] = x_base
    x_buf[:, 1::2] = x_sentinel
    x = x_buf[:, ::2]

    r_sentinel = torch.full((b, n), 8.25, dtype=dtype, device=device)
    r_buf = torch.empty((b, 2 * n), dtype=dtype, device=device)
    r_buf[:, ::2] = r_base
    r_buf[:, 1::2] = r_sentinel
    r = r_buf[:, ::2]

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

    # Verify interleaved holes outside output/residual views were never overwritten.
    assert torch.equal(r_buf[:, 1::2], r_sentinel)
    assert torch.equal(x_buf[:, 1::2], x_sentinel)
    if with_x_out:
        assert torch.equal(out_buf[:, 1::2], out_sentinel)
