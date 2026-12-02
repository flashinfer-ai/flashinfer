# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
from typing import Tuple

import torch

from ..api_logging import flashinfer_api
from ..jit.gemm.core import gen_fp4_gemm_gelu_quantize_sm120_module
from ..trace.templates.gemm import mm_fp4_gelu_quantize_trace
from ..utils import get_native_fp4_dtype, is_sm12x_supported, round_up


@functools.cache
def _get_module():
    return gen_fp4_gemm_gelu_quantize_sm120_module().build_and_load()


def _allocate_outputs(a, b):
    m, n = a.size(0), b.size(1)
    return a.new_empty((m, n // 2), dtype=torch.uint8), a.new_empty(
        (round_up(m, 128), n // 16), dtype=torch.uint8
    )


@torch.library.custom_op("flashinfer::mm_fp4_gelu_quantize", mutates_args=())
def _mm_fp4_gelu_quantize(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    output_global_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if a.device.type != "cuda" or not is_sm12x_supported(a.device):
        raise ValueError("mm_fp4_gelu_quantize requires an SM12x CUDA device")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be two-dimensional")
    m, packed_k = a.shape
    n = b.size(1)
    k = packed_k * 2
    if b.size(0) != packed_k:
        raise ValueError("a and b must have the same packed K dimension")
    if min(m, n, k) <= 0 or n % 64 or k % 64 or max(m, n, k) >= 2**31:
        raise ValueError(
            "M, N, and K must fit in positive int32; N and K must be multiples of 64"
        )

    k_blocks = k // 16
    if a_descale.shape != (round_up(m, 128), k_blocks) or b_descale.shape != (
        k_blocks,
        round_up(n, 128),
    ):
        raise ValueError("block scales must have the padded 128x4 storage shapes")

    b_row, b_scale_row = b.T, b_descale.T
    inputs = (a, b_row, a_descale, b_scale_row, alpha, bias, output_global_scale)
    if any(t.device != a.device or not t.is_contiguous() for t in inputs):
        raise ValueError(
            "inputs must be on the same CUDA device; b and b_descale must be "
            "column-major and all other inputs must be contiguous"
        )
    if any(t.data_ptr() % 16 for t in (a, b_row, a_descale, b_scale_row, bias)):
        raise ValueError(
            "packed operands, block scales, and bias must be 16-byte aligned"
        )
    fp4_dtypes = (torch.uint8, get_native_fp4_dtype())
    if a.dtype not in fp4_dtypes or b.dtype not in fp4_dtypes:
        raise ValueError("a and b must contain packed FP4 values")
    scale_dtypes = (torch.uint8, torch.float8_e4m3fn)
    if a_descale.dtype not in scale_dtypes or b_descale.dtype not in scale_dtypes:
        raise ValueError("block scales must contain E4M3 values")
    if any(
        scale.dtype != torch.float32 or scale.shape != (1,)
        for scale in (alpha, output_global_scale)
    ):
        raise ValueError(
            "alpha and output_global_scale must be float32 tensors of shape (1,)"
        )
    if bias.shape != (n,) or bias.dtype != torch.bfloat16:
        raise ValueError("bias must be a bfloat16 vector with N elements")

    out, out_scale = _allocate_outputs(a, b)
    _get_module().fp4_gemm_gelu_quantize(
        a.view(torch.uint8),
        b_row.view(torch.uint8),
        a_descale.view(torch.uint8),
        b_scale_row.view(torch.uint8),
        alpha,
        bias,
        output_global_scale,
        out,
        out_scale,
    )
    return out, out_scale


@_mm_fp4_gelu_quantize.register_fake
def _mm_fp4_gelu_quantize_fake(
    a, b, a_descale, b_descale, alpha, bias, output_global_scale
):
    return _allocate_outputs(a, b)


@flashinfer_api(trace=mm_fp4_gelu_quantize_trace)
def mm_fp4_gelu_quantize(
    a: torch.Tensor,
    b: torch.Tensor,
    a_descale: torch.Tensor,
    b_descale: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    output_global_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multiply dense NVFP4 operands, add bias, apply tanh-GELU, and emit NVFP4.

    Requires an SM120 or SM121 GPU with NVFP4 support. Runtime validation was
    performed on SM120. SM121 was validated by cross-compilation only.
    M is positive and N and K are positive multiples of 64.
    All tensors are on the same device.
    The packed operands, block scales, and bias must be 16-byte aligned.

    Parameters
    ----------
    a : torch.Tensor
        Contiguous packed E2M1 input of shape ``(M, K // 2)``.
    b : torch.Tensor
        Column-major packed E2M1 weight of shape ``(K // 2, N)``.
    a_descale : torch.Tensor
        Contiguous E4M3 scales in the 128x4 layout, stored as
        ``(round_up(M, 128), K // 16)``.
    b_descale : torch.Tensor
        Transpose of the contiguous 128x4 E4M3 scale buffer for the weight,
        of shape ``(K // 16, round_up(N, 128))``.
    alpha : torch.Tensor
        Float32 tensor of shape (1,) multiplying the accumulator before bias and GELU.
        For per-tensor NVFP4 quantization, use the reciprocal of the product of
        the input and weight global scales.
    bias : torch.Tensor
        Contiguous bfloat16 vector of shape ``(N,)``.
    output_global_scale : torch.Tensor
        Positive, finite float32 tensor of shape (1,) with the same meaning as
        ``a_global_sf`` in :func:`flashinfer.nvfp4_quantize` with
        ``per_token_activation=False``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Packed uint8 values of shape ``(M, N // 2)`` and uint8 E4M3 block
        scales of shape ``(round_up(M, 128), N // 16)`` in the 128x4 layout.
        Use both directly as the A operand of :func:`flashinfer.mm_fp4`.

    Notes
    -----
    When feeding the output to a second per-tensor NVFP4 GEMM (FC2), pass
    ``alpha=(output_global_scale * fc2_weight_global_scale).reciprocal()`` to
    :func:`flashinfer.mm_fp4`, where ``fc2_weight_global_scale`` is the global
    scale used when quantizing the FC2 weights.

    The fused epilogue keeps the biased accumulator and GELU output in FP32,
    so the packed result can differ from a composition with BF16 staging.
    CUTLASS uses the hardware fast tanh approximation, which can also differ
    at the bit level from PyTorch's ``gelu(approximate="tanh")``. A partial
    128-row tile uses a follow-up kernel to zero the scale padding.
    """
    return _mm_fp4_gelu_quantize(
        a, b, a_descale, b_descale, alpha, bias, output_global_scale
    )
