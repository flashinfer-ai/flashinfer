# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the native CUDA per-token-group 8-bit quantization backend."""

import pytest
import torch

from flashinfer.cutile import is_cuda_tile_available
from flashinfer.quantization import fp8_quantization, per_token_group_quant_8bit
from flashinfer.utils import get_compute_capability


def _reference(
    x: torch.Tensor, dst_dtype: torch.dtype, ue8m0: bool = False, eps: float = 1e-10
):
    grouped = x.reshape(-1, 128).float()
    qmax = 127.0 if dst_dtype == torch.int8 else torch.finfo(dst_dtype).max
    qmin = -128.0 if dst_dtype == torch.int8 else torch.finfo(dst_dtype).min
    absmax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    # Divide by a device tensor: for a CUDA tensor divided by a Python scalar
    # PyTorch multiplies by the reciprocal, which is not the IEEE quotient the
    # kernel (and the cuda.tile backend) produce.
    qmax_t = torch.tensor(qmax, device=x.device, dtype=torch.float32)
    scale = absmax / qmax_t
    if ue8m0:
        scale = torch.exp2(torch.ceil(torch.log2(scale.abs().clamp(min=1e-10))))
    scaled = (grouped / scale).clamp(qmin, qmax)
    if dst_dtype == torch.int8:
        # Round half up, the convention shared with the cuda.tile backend.
        scaled = torch.floor(scaled + 0.5)
    quantized = scaled.to(dst_dtype).reshape(x.shape)
    scales = scale.reshape(x.shape[:-1] + (x.shape[-1] // 128,)).float()
    return quantized, scales


@pytest.mark.parametrize("shape", [(1, 128), (333, 128), (128, 2048)])
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "dst_dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.int8]
)
def test_cuda_matches_reference(shape, input_dtype, dst_dtype):
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=input_dtype)

    actual_q, actual_s = per_token_group_quant_8bit(
        x, 128, dst_dtype=dst_dtype, backend="cuda"
    )
    expected_q, expected_s = _reference(x, dst_dtype)

    torch.testing.assert_close(actual_s, expected_s, rtol=0, atol=0)
    torch.testing.assert_close(actual_q.float(), expected_q.float(), rtol=0, atol=0)


@pytest.mark.parametrize("ue8m0", [False, True])
def test_cuda_int8_rounds_half_up(ue8m0):
    # absmax 254 gives the scale 254 / 127 = 2 exactly; with UE8M0, absmax 200
    # gives 200 / 127 = 1.57..., rounded up to the power of two 2. Either way
    # the inputs 1, 3, 5 land exactly on the ties 0.5, 1.5, 2.5, where
    # round-half-up (the cuda.tile convention) gives 1, 2, 3 while
    # round-to-nearest-even would give 0, 2, 2. The negative ties -0.5, -1.5,
    # -2.5 go to 0, -1, -2 (nearest-even: 0, -2, -2).
    absmax = 200.0 if ue8m0 else 254.0
    x = torch.zeros((4, 128), device="cuda", dtype=torch.float16)
    x[:, 0] = absmax
    x[:, 1:7] = torch.tensor([1.0, 3.0, 5.0, -1.0, -3.0, -5.0], device="cuda")

    actual_q, actual_s = per_token_group_quant_8bit(
        x,
        128,
        dst_dtype=torch.int8,
        column_major_scales=ue8m0,
        scale_ue8m0=ue8m0,
        backend="cuda",
    )

    expected_q = torch.zeros_like(x, dtype=torch.int8)
    expected_q[:, 0] = 100 if ue8m0 else 127
    expected_q[:, 1:7] = torch.tensor(
        [1, 2, 3, 0, -1, -2], device="cuda", dtype=torch.int8
    )
    torch.testing.assert_close(actual_s, torch.full_like(actual_s, 2.0), rtol=0, atol=0)
    torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=0)

    ref_q, ref_s = _reference(x, torch.int8, ue8m0)
    torch.testing.assert_close(actual_s, ref_s, rtol=0, atol=0)
    torch.testing.assert_close(actual_q, ref_q, rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [1, 130])
@pytest.mark.parametrize("tma_aligned", [False, True])
@pytest.mark.parametrize("ue8m0", [False, True])
def test_cuda_column_major_scales(num_tokens, tma_aligned, ue8m0):
    torch.manual_seed(7)
    x = torch.randn((num_tokens, 2048), device="cuda", dtype=torch.bfloat16)

    actual_q, actual_s = per_token_group_quant_8bit(
        x,
        128,
        dst_dtype=torch.float8_e4m3fn,
        column_major_scales=True,
        scale_tma_aligned=tma_aligned,
        scale_ue8m0=ue8m0,
        backend="cuda",
    )
    expected_q, expected_s = _reference(x, torch.float8_e4m3fn, ue8m0)

    expected_stride = ((num_tokens + 3) // 4) * 4 if tma_aligned else num_tokens
    assert actual_s.shape == expected_s.shape
    assert actual_s.stride() == (1, expected_stride)
    torch.testing.assert_close(actual_s, expected_s, rtol=0, atol=0)
    torch.testing.assert_close(actual_q.float(), expected_q.float(), rtol=0, atol=0)


def test_cuda_rejects_unsupported_group_size():
    x = torch.randn((4, 128), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="group_size=128"):
        per_token_group_quant_8bit(x, 64, backend="cuda")


def test_cuda_unaligned_contiguous_input():
    torch.manual_seed(11)
    storage = torch.randn(4 * 128 + 1, device="cuda", dtype=torch.float16)
    x = storage[1:].view(4, 128)
    assert x.is_contiguous()
    assert x.data_ptr() % 16 != 0

    actual_q, actual_s = per_token_group_quant_8bit(
        x, 128, dst_dtype=torch.float8_e4m3fn, backend="cuda"
    )
    expected_q, expected_s = _reference(x, torch.float8_e4m3fn)

    torch.testing.assert_close(actual_s, expected_s, rtol=0, atol=0)
    torch.testing.assert_close(actual_q.float(), expected_q.float(), rtol=0, atol=0)


@pytest.mark.parametrize("column_major", [False, True])
def test_cuda_empty_input(column_major):
    x = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    actual_q, actual_s = per_token_group_quant_8bit(
        x, 128, column_major_scales=column_major, backend="cuda"
    )

    assert actual_q.shape == x.shape
    assert actual_s.shape == (0, 1)


def _tiny_bf16_groups() -> torch.Tensor:
    """BF16 groups covering subnormal float32 scales and subnormal inputs."""
    max_bf16_subnormal = torch.tensor(0x007F, dtype=torch.int16).view(torch.bfloat16)
    x = torch.zeros((4, 128), device="cuda", dtype=torch.bfloat16)
    # Normal BF16 values whose absmax / qmax is a float32 subnormal.
    x[0, 0] = 1e-36
    x[0, 1] = 5e-37
    x[0, 2] = -2.5e-37
    x[0, 3] = 2.0**-133
    # Smallest positive BF16 subnormal (2^-133): scale stays subnormal even for E5M2.
    x[1, 0] = 2.0**-133
    # Normal float32 scale paired with subnormal BF16 elements (dropped under FTZ).
    x[2, 0] = 1e-33
    x[2, 1] = max_bf16_subnormal
    x[2, 2] = -max_bf16_subnormal
    # Second subnormal-scale group to exercise multiple subgroups per block.
    x[3, 0] = -1e-36
    x[3, 1] = 2.5e-37
    return x


@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize(
    "dst_dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.int8]
)
@pytest.mark.parametrize("eps", [0.0, 1e-36])
def test_cuda_subnormal_scales(dst_dtype, column_major, eps):
    x = _tiny_bf16_groups()
    actual_q, actual_s = per_token_group_quant_8bit(
        x,
        128,
        eps=eps,
        dst_dtype=dst_dtype,
        column_major_scales=column_major,
        backend="cuda",
    )
    expected_q, expected_s = _reference(x, dst_dtype, eps=eps)

    assert (actual_s > 0).all()
    torch.testing.assert_close(actual_s, expected_s, rtol=0, atol=0)
    torch.testing.assert_close(actual_q.float(), expected_q.float(), rtol=0, atol=0)


sm120_only = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) != (12, 0),
    reason="auto selects the CUDA backend on SM120 only",
)


@pytest.fixture
def cuda_calls(monkeypatch):
    """Records the calls that reach the CUDA backend."""
    calls = []
    cuda_backend = fp8_quantization._per_token_group_quant_8bit_cuda
    monkeypatch.setattr(
        fp8_quantization,
        "_per_token_group_quant_8bit_cuda",
        lambda *args: calls.append(args) or cuda_backend(*args),
    )
    return calls


@sm120_only
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "dst_dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.int8]
)
def test_auto_uses_cuda_on_sm120(cuda_calls, input_dtype, dst_dtype, column_major):
    torch.manual_seed(42)
    x = torch.randn((128, 2048), device="cuda", dtype=input_dtype)

    actual_q, actual_s = per_token_group_quant_8bit(
        x, 128, dst_dtype=dst_dtype, column_major_scales=column_major
    )
    expected_q, expected_s = _reference(x, dst_dtype)

    assert len(cuda_calls) == 1
    torch.testing.assert_close(actual_s, expected_s, rtol=0, atol=0)
    torch.testing.assert_close(actual_q.float(), expected_q.float(), rtol=0, atol=0)

    if input_dtype == torch.bfloat16:
        tiny = _tiny_bf16_groups()
        tiny_q, tiny_s = per_token_group_quant_8bit(
            tiny,
            128,
            eps=0.0,
            dst_dtype=dst_dtype,
            column_major_scales=column_major,
        )
        ref_q, ref_s = _reference(tiny, dst_dtype, eps=0.0)
        assert len(cuda_calls) == 2
        assert (tiny_s > 0).all()
        torch.testing.assert_close(tiny_s, ref_s, rtol=0, atol=0)
        torch.testing.assert_close(tiny_q.float(), ref_q.float(), rtol=0, atol=0)


@sm120_only
def test_auto_keeps_cutile_for_other_calls_on_sm120(cuda_calls):
    if not is_cuda_tile_available():
        pytest.skip("cuda.tile not available")
    x = torch.randn((8, 1024), device="cuda", dtype=torch.bfloat16)

    per_token_group_quant_8bit(x, 64)
    per_token_group_quant_8bit(x.float(), 128)
    # Invalid calls raise the same errors as before.
    with pytest.raises(AssertionError, match="contiguous"):
        per_token_group_quant_8bit(x[::2], 128)
    with pytest.raises(AssertionError, match="divisible"):
        per_token_group_quant_8bit(x[:, :1000].contiguous(), 128)
    with pytest.raises(AssertionError, match="column_major_scales"):
        per_token_group_quant_8bit(x, 128, scale_ue8m0=True)
    assert len(cuda_calls) == 0
