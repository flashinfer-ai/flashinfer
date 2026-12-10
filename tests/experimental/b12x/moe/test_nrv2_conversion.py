"""Exact NRV2 native and fallback conversions, including signed zeros."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import pytest
import torch

from b12x._lib.intrinsics import bfloat2_mul
from b12x.moe._shared.kernels.w4a16.kernel import W4A16GemmKernel
from b12x.testing.reference.helpers import require_b12x


class _DecodeNRV2:
    def __init__(self, native):
        self.consumer = W4A16GemmKernel(
            size_m=1,
            size_n=128,
            size_k=128,
            num_experts=1,
            top_k=1,
            mul_topk_weights=False,
            tile_n=64,
            tile_k=128,
            moe_block_size=8,
            max_m_blocks=1,
            weight_layout="nrv2",
            scale_format="nrv2_g128",
        )
        supported = (cutlass.CUDA_VERSION.major, cutlass.CUDA_VERSION.minor) >= (13, 2)
        assert self.consumer.nrv2_native_bf16_cvt == supported
        original_key = self.consumer.__cache_key__
        self.consumer.nrv2_native_bf16_cvt = native
        if native != supported:
            assert self.consumer.__cache_key__ != original_key

    @cute.jit
    def __call__(
        self,
        values: cute.Tensor,
        scales: cute.Tensor,
        result: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(values, scales, result).launch(
            grid=((values.shape[0] + 127) // 128, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, values: cute.Tensor, scales: cute.Tensor, result: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        row = block * 128 + tid
        if row < values.shape[0]:
            value = self.consumer._nrv2_e2m1_pair(values[row])
            scale = self.consumer._nrv2_scale_pair(scales[row])
            result[row, 0] = value
            result[row, 1] = scale
            result[row, 2] = bfloat2_mul(value, scale)


@pytest.mark.parametrize("native", [False, True])
def test_all_nrv2_value_pairs_and_finite_scales_are_bit_exact(native):
    device = require_b12x()
    if native and (cutlass.CUDA_VERSION.major, cutlass.CUDA_VERSION.minor) < (13, 2):
        pytest.skip("native BF16 conversion requires CUDA 13.2")
    finite = torch.arange(256, dtype=torch.int64)
    finite = finite[(finite & 127) != 127]
    value_codes = torch.arange(256, dtype=torch.int64).repeat_interleave(finite.numel())
    scale_codes = finite.repeat(256)
    codebook = torch.tensor(
        [0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    expected_values = codebook[
        torch.stack((value_codes & 15, value_codes >> 4), -1)
    ].bfloat16()
    expected_scales = (
        scale_codes.to(torch.uint8)
        .view(torch.float8_e4m3fn)
        .bfloat16()[:, None]
        .expand(-1, 2)
    )
    expected = torch.stack(
        (expected_values, expected_scales, expected_values * expected_scales), dim=1
    )
    # Production shifts leave higher bytes present. Both paths must ignore them.
    values = (value_codes | 0x5A3CFF00).to(device=device, dtype=torch.uint32)
    scales = (scale_codes | 0x5A3CFF00).to(device=device, dtype=torch.uint32)
    result = torch.empty((value_codes.numel(), 3), device=device, dtype=torch.uint32)
    args = (
        from_dlpack(values),
        from_dlpack(scales),
        from_dlpack(result),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    launch = cute.compile(_DecodeNRV2(native), *args)
    launch(*args)
    actual_bits = result.view(torch.int16).cpu().reshape(-1, 3, 2)
    assert torch.equal(actual_bits, expected.view(torch.int16))
