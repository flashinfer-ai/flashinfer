# Copyright (c) 2025 by FlashInfer team.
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
"""
Unit tests for Fused RMSNorm + FP4 Quantization using CuTe-DSL backend.
"""

import pytest
import torch

from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)

from flashinfer.cute_dsl.utils import is_cute_dsl_arch_supported

pytestmark = pytest.mark.skipif(
    torch.cuda.is_available()
    and not is_cute_dsl_arch_supported(*torch.cuda.get_device_capability(0)),
    reason="installed CuTe DSL does not support this GPU architecture",
)

from flashinfer.cute_dsl.utils import is_cute_dsl_available
from tests.quantization.test_helpers.utils_fp4 import (
    E2M1_TO_FLOAT32,
    cast_from_fp4,
    pack_fp4_values,
    ref_fp4_quant,
)


def get_cc():
    """Get CUDA compute capability."""
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def llama_rms_norm(x, w, eps=1e-6):
    """Reference RMSNorm implementation (LLaMA style)."""
    orig_dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    x = x * w.float()
    x = x.to(orig_dtype)
    return x


def dequantize_fp4_output(
    y_fp4: torch.Tensor,
    block_scale: torch.Tensor,
    block_size: int,
    global_scale: torch.Tensor | None = None,
):
    """
    Dequantize packed FP4 tensor using the associated block scales.

    Handles both 2D inputs shaped [B, H/2] and 3D inputs shaped [B, S, H/2].

    If global_scale is provided, the dequantized values are divided by global_scale
    to reverse the scaling applied during quantization.
    """
    # View as uint8 for bitwise operations in cast_from_fp4
    # (float4_e2m1fn_x2 and uint8 have the same memory layout)
    y_fp4_float = cast_from_fp4(y_fp4.view(torch.uint8))
    if y_fp4_float.dim() == 2:
        b, hidden_size = y_fp4_float.shape
        assert hidden_size % block_size == 0
        y_fp4_float = y_fp4_float.view(b, hidden_size // block_size, block_size)
        # Handle different scale dtype (E4M3 vs UE8M0)
        if block_scale.dtype == torch.uint8:
            # UE8M0: scale = 2^(ue8m0 - 127)
            scales = torch.pow(2.0, block_scale.int() - 127).unsqueeze(-1)
        else:
            scales = block_scale.float().unsqueeze(-1)
        result = (y_fp4_float * scales).reshape(b, hidden_size)
    elif y_fp4_float.dim() == 3:
        b, s, hidden_size = y_fp4_float.shape
        assert hidden_size % block_size == 0
        y_fp4_float = y_fp4_float.view(b, s, hidden_size // block_size, block_size)
        if block_scale.dtype == torch.uint8:
            scales = torch.pow(2.0, block_scale.int() - 127).unsqueeze(-1)
        else:
            scales = block_scale.float().unsqueeze(-1)
        result = (y_fp4_float * scales).reshape(b, s, hidden_size)
    else:
        raise ValueError(f"Unsupported FP4 output rank: {y_fp4_float.dim()}")

    # Reverse global scale if it was applied during quantization
    # During quantization: block_scale includes global_scale
    #   block_scale = global_scale * max_abs / FP4_MAX
    # During dequantization: y = (fp4_value * block_scale) / global_scale
    if global_scale is not None:
        result = result / global_scale.item()

    return result


def compute_global_scale(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute global scale for NVFP4 quantization.

    global_scale = (FP8_E4M3_MAX * FP4_E2M1_MAX) / max_abs(rmsnorm_output)

    This ensures the dynamic range of the RMSNorm output fits within the FP4 range.
    """
    FLOAT4_E2M1_MAX = 6.0
    FLOAT8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)

    # Compute reference RMSNorm output
    ref_rmsnorm = llama_rms_norm(x, weight, eps=eps)
    tensor_amax = torch.abs(ref_rmsnorm).max().to(torch.float32)
    global_scale = torch.tensor(
        [FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / tensor_amax.item()],
        dtype=torch.float32,
        device=x.device,
    )
    return global_scale


def assert_close_with_tiered_tolerance(
    actual: torch.Tensor,
    expected: torch.Tensor,
    tight_rtol: float = 0.1,
    tight_atol: float = 0.1,
    loose_rtol: float = 0.5,
    loose_atol: float = 2.0,
    tight_pct: float = 0.99,
    msg: str = "",
):
    """
    Two-tiered tolerance check for quantized outputs.

    - tight_pct (e.g., 99%) of elements must be within tight tolerance
    - 100% of elements must be within loose tolerance

    This handles the expected quantization noise where most elements match closely
    but a few outliers may differ more due to rounding boundary effects.
    """
    diff = (actual - expected).abs()
    rel_diff = diff / (expected.abs() + 1e-8)

    # Check 1: tight_pct of elements within tight tolerance
    within_tight = (diff <= tight_atol) | (rel_diff <= tight_rtol)
    tight_pct_actual = within_tight.float().mean().item()
    assert tight_pct_actual >= tight_pct, (
        f"{msg}: Only {tight_pct_actual * 100:.1f}% of elements within tight tolerance "
        f"(rtol={tight_rtol}, atol={tight_atol}), expected {tight_pct * 100:.0f}%"
    )

    # Check 2: 100% of elements within loose tolerance
    within_loose = (diff <= loose_atol) | (rel_diff <= loose_rtol)
    if not within_loose.all():
        max_diff = diff.max().item()
        max_rel = rel_diff.max().item()
        raise AssertionError(
            f"{msg}: Max diff {max_diff:.4f} (rel: {max_rel:.4f}) exceeds loose tolerance "
            f"(rtol={loose_rtol}, atol={loose_atol})"
        )


def requires_cute_dsl():
    """Check if CuTe-DSL is available."""
    return is_cute_dsl_available()


def requires_hopper_or_later():
    """Check if running on Hopper (SM90+) or later GPU."""
    return get_cc() >= 90


def requires_blackwell():
    """Check if running on Blackwell GPU."""
    return get_cc() >= 100


# Skip conditions
cute_dsl_available = pytest.mark.skipif(
    not requires_cute_dsl(), reason="CuTe-DSL not available"
)

hopper_required = pytest.mark.skipif(
    not requires_hopper_or_later(),
    reason="CuTe-DSL kernel requires Hopper (SM90+) or later GPU",
)

blackwell_required = pytest.mark.skipif(
    not requires_blackwell(),
    reason="FP4 quantization requires Blackwell GPU (SM100+)",
)


@cute_dsl_available
@blackwell_required
class TestRMSNormFP4QuantCuteDSL:
    """Tests for CuTe-DSL RMSNorm + FP4 Quantization."""

    def test_nvfp4_bf16_packed_values_avoid_product_rounding(self):
        """Check signed FP4 bytes across value boundaries with unchanged E4M3 scales."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        x = torch.full((1, 64), 129 / 128, device="cuda", dtype=torch.bfloat16)
        weight = torch.full((64,), 0.75, device="cuda", dtype=torch.bfloat16)
        weight[1::2] = -0.75
        weight[::16] = 6.0
        weight[16::32] = -6.0
        eps = 1e-4
        global_scale = torch.ones(1, device=x.device, dtype=torch.float32)
        rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        reference = x.float() * rstd * weight.float()
        rounded_product = (x * weight).float() * rstd
        assert reference[0, 2] < 0.75 < rounded_product[0, 2]
        assert rounded_product[0, 1] < -0.75 < reference[0, 1]

        reference_values, reference_scales = ref_fp4_quant(reference, global_scale, 16)
        _, rounded_scales = ref_fp4_quant(rounded_product, global_scale, 16)
        assert torch.all(reference_scales == 1.0)
        torch.testing.assert_close(rounded_scales, reference_scales, rtol=0, atol=0)
        levels = torch.tensor(E2M1_TO_FLOAT32[:8], device=x.device)
        codes = torch.searchsorted(levels, reference_values.abs()).to(torch.uint8)
        codes |= torch.signbit(reference_values).to(torch.uint8) << 3
        expected_bytes = codes[:, 0::2] | (codes[:, 1::2] << 4)

        actual_fp4, actual_scales = rmsnorm_fp4quant(
            x, weight, global_scale=global_scale, eps=eps, block_size=16
        )
        assert actual_scales.dtype == torch.float8_e4m3fn
        torch.testing.assert_close(
            actual_scales.float(), reference_scales, rtol=0, atol=0
        )
        torch.testing.assert_close(
            actual_fp4.view(torch.uint8), expected_bytes, rtol=0, atol=0
        )

    def test_nvfp4_bf16_scale_reduction_avoids_product_rounding(self):
        """Keep a BF16 product-rounding error from crossing an E4M3 midpoint."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        x = torch.full((1, 64), 65 / 64, device="cuda", dtype=torch.bfloat16)
        weight = torch.full((64,), 65 / 64, device="cuda", dtype=torch.bfloat16)
        eps = 1e-6
        rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        reference = x.float() * rstd * weight.float()
        rounded_product = (x * weight).float() * rstd
        # Place the E4M3 midpoint (1.0625) between the two scale reductions.
        global_scale = (
            6.0 * 1.0625 / ((reference.amax() + rounded_product.amax()) / 2)
        ).reshape(1)
        expected_scale = (
            global_scale * reference.view(1, 4, 16).abs().amax(dim=-1) / 6.0
        ).to(torch.float8_e4m3fn)
        rounded_scale = (
            global_scale * rounded_product.view(1, 4, 16).abs().amax(dim=-1) / 6.0
        ).to(torch.float8_e4m3fn)
        assert torch.all(expected_scale.float() == 1.125)
        assert torch.all(rounded_scale.float() == 1.0)

        _, actual_scale = rmsnorm_fp4quant(
            x, weight, global_scale=global_scale, eps=eps, block_size=16
        )
        torch.testing.assert_close(
            actual_scale.float(), expected_scale.float(), rtol=0, atol=0
        )

    @parametrize_product(
        {
            "eps": [1e-5, 1e-6],
            "dtype": [torch.float16, torch.bfloat16],
            "hidden_size": [64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192],
            "batch_size": [1, 4, 16, 32, 7, 13, 33, 100, 128, 8192, 16384],
        },
        regular=pairwise_product_cases,
    )
    def test_rmsnorm_fp4quant_2d(self, batch_size, hidden_size, dtype, eps):
        """Test fused RMSNorm + FP4 quantization with 2D input (NVFP4 with global_scale)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4

        # Create input tensors
        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Allocate output tensors
        y_fp4 = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )

        # Run fused kernel with global_scale (NVFP4)
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4,
            block_scale,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, hidden_size // 2)
        assert block_scale.shape == (batch_size, hidden_size // block_size)

        # Verify output dtypes
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.float8_e4m3fn

        # Reference computation
        ref_rmsnorm = llama_rms_norm(x, weight, eps=eps)

        # Dequantize FP4 output for value-level comparison
        # Pass global_scale to reverse the scaling applied during quantization
        y_dequant = dequantize_fp4_output(y_fp4, block_scale, block_size, global_scale)
        assert_close_with_tiered_tolerance(
            y_dequant,
            ref_rmsnorm.float(),
            tight_rtol=0.3,
            tight_atol=0.5,
            loose_rtol=0.5,
            loose_atol=2.0,
            tight_pct=0.99,
        )

    @parametrize_product(
        {
            "dtype": [torch.float16, torch.bfloat16],
            "hidden_size": [128, 256, 1536, 4096, 8192],
            "seq_len": [16, 64, 128, 37, 99],
            "batch_size": [1, 4, 3, 7, 128],
        },
        regular=pairwise_product_cases,
    )
    def test_rmsnorm_fp4quant_3d(self, batch_size, seq_len, hidden_size, dtype):
        """Test fused RMSNorm + FP4 quantization with 3D input (NVFP4 with global_scale)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-5

        # Create input tensors
        x = torch.randn(batch_size, seq_len, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Allocate output tensors
        y_fp4 = torch.empty(
            batch_size,
            seq_len,
            hidden_size // 2,
            device="cuda",
            dtype=torch.float4_e2m1fn_x2,
        )
        block_scale = torch.empty(
            batch_size,
            seq_len,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )

        # Run fused kernel with global_scale (NVFP4)
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4,
            block_scale,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, seq_len, hidden_size // 2)
        assert block_scale.shape == (batch_size, seq_len, hidden_size // block_size)

        # Verify output dtypes
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.float8_e4m3fn

        # Reference computation
        ref_rmsnorm = llama_rms_norm(x, weight, eps=eps)

        # Dequantize FP4 output for value-level comparison
        # Pass global_scale to reverse the scaling applied during quantization
        y_dequant = dequantize_fp4_output(y_fp4, block_scale, block_size, global_scale)
        assert_close_with_tiered_tolerance(
            y_dequant,
            ref_rmsnorm.float(),
            tight_rtol=0.3,
            tight_atol=0.5,
            loose_rtol=0.5,
            loose_atol=2.0,
            tight_pct=0.99,
        )

    @pytest.mark.parametrize(
        "batch_size,hidden_size",
        [
            (512, 4096),
            (1024, 4096),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16])
    def test_large_batch(self, batch_size, hidden_size, dtype):
        """Test with large batch sizes (NVFP4 with global_scale)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        y_fp4 = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )

        # Should complete without error
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4,
            block_scale,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
        )

        # Reference computation (sample first 10 rows for speed)
        ref_rmsnorm = llama_rms_norm(x[:10], weight, eps=eps)
        y_dequant = dequantize_fp4_output(
            y_fp4[:10], block_scale[:10], block_size, global_scale
        )

        torch.testing.assert_close(
            y_dequant,
            ref_rmsnorm.float(),
            rtol=0.3,
            atol=0.5,
        )


@cute_dsl_available
@blackwell_required
class TestRMSNormFP4QuantMXFP4:
    """Tests for MXFP4 format (block_size=32, UE8M0 scales)."""

    def test_mxfp4_bf16_packed_values_avoid_product_rounding(self):
        """Check exact FP4 bytes across a value boundary with unchanged scales."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        x = torch.full((1, 64), 129 / 128, device="cuda", dtype=torch.bfloat16)
        weight = torch.full((64,), 0.75, device="cuda", dtype=torch.bfloat16)
        weight[::32] = 4.0
        eps = 1e-4
        rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        reference = x.float() * rstd * weight.float()
        rounded_product = (x * weight).float() * rstd
        assert reference[0, 1] < 0.75 < rounded_product[0, 1]

        # Both versions have block maxima in (3, 6), so UE8M0 scale is 1.
        # Preserve the FP32 oracle: rounding it to BF16 would erase the
        # value-boundary distinction this regression is intended to detect.
        for values in (reference, rounded_product):
            block_max = values.view(1, 2, 32).abs().amax(dim=-1)
            assert torch.all((block_max > 3.0) & (block_max < 6.0))
        assert torch.all((reference[:, ::32] > 3.5) & (reference[:, ::32] < 5.0))
        assert torch.all((reference[:, 1:32] > 0.25) & (reference[:, 1:32] < 0.75))
        # Positive E2M1 codes: 4 -> 0x6 at each block's anchor, 0.5 -> 0x1
        # elsewhere. The first element occupies the low nibble of each byte.
        expected_bytes = torch.full((1, 32), 0x11, device=x.device, dtype=torch.uint8)
        expected_bytes[:, ::16] = 0x16
        expected_scales = torch.full((1, 2), 127, device=x.device, dtype=torch.uint8)

        actual_fp4, actual_scales = rmsnorm_fp4quant(
            x, weight, eps=eps, block_size=32, scale_format="ue8m0"
        )
        torch.testing.assert_close(actual_scales, expected_scales, rtol=0, atol=0)
        torch.testing.assert_close(
            actual_fp4.view(torch.uint8), expected_bytes, rtol=0, atol=0
        )

    def test_mxfp4_bf16_scale_reduction_avoids_product_rounding(self):
        """Keep BF16 product rounding from crossing the UE8M0 scale boundary."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        x = torch.full((1, 64), 99 / 128, device="cuda", dtype=torch.bfloat16)
        x[0, 0] = 0.75
        weight = torch.full((64,), 6.0, device="cuda", dtype=torch.bfloat16)
        eps = 1e-6
        rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        reference = x.float() * rstd * weight.float()
        rounded_product = (x * weight).float() * rstd
        reference_max = reference.view(1, 2, 32).abs().amax(dim=-1)
        rounded_max = rounded_product.view(1, 2, 32).abs().amax(dim=-1)
        # A maximum above 6 needs scale 2 (encoded 128), rather than scale 1.
        assert torch.all(reference_max > 6.0)
        assert torch.all(rounded_max < 6.0)
        expected_scale = torch.full((1, 2), 128, device="cuda", dtype=torch.uint8)

        _, actual_scale = rmsnorm_fp4quant(
            x, weight, eps=eps, block_size=32, scale_format="ue8m0"
        )
        torch.testing.assert_close(actual_scale, expected_scale, rtol=0, atol=0)

    @parametrize_product(
        {
            "dtype": [torch.float16, torch.bfloat16],
            "hidden_size": [128, 256, 512, 1536, 2048, 4096],
            "batch_size": [1, 4, 16, 7, 25, 128, 8192],
        },
        regular=pairwise_product_cases,
    )
    def test_mxfp4_basic(self, batch_size, hidden_size, dtype):
        """Test MXFP4 format (block_size=32, UE8M0 scales)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 32  # MXFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        y_fp4 = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        # UE8M0 scale factors are returned as uint8
        block_scale = torch.empty(
            batch_size, hidden_size // block_size, device="cuda", dtype=torch.uint8
        )

        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4,
            block_scale,
            eps=eps,
            block_size=block_size,
            scale_format="ue8m0",
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, hidden_size // 2)
        assert block_scale.shape == (batch_size, hidden_size // block_size)
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.uint8

        # Reference computation
        ref_rmsnorm = llama_rms_norm(x, weight, eps=eps)

        # Dequantize FP4 output
        # MXFP4 uses power-of-2 scales which can introduce more quantization error
        y_dequant = dequantize_fp4_output(y_fp4, block_scale, block_size)
        torch.testing.assert_close(
            y_dequant,
            ref_rmsnorm.float(),
            rtol=0.3,
            atol=0.7,
        )


@cute_dsl_available
@blackwell_required
class TestSeparateFlashInferComparison:
    """Tests comparing CuTe-DSL fused kernel output against reference RMSNorm."""

    @pytest.mark.parametrize("batch_size", [4, 16, 128, 512, 8192])
    @pytest.mark.parametrize("hidden_size", [256, 512, 1024, 1536, 4096, 8192])
    @pytest.mark.parametrize("dtype", [torch.float16])
    def test_fused_vs_separate(self, batch_size, hidden_size, dtype):
        """
        Compare CuTe-DSL fused output with reference RMSNorm (NVFP4 with global_scale).

        We compare the dequantized output against the reference RMSNorm,
        rather than comparing bitwise with separate fp4_quantize (which uses
        different scaling approaches).
        """
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant
        from flashinfer.norm import rmsnorm

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Fused CuTe-DSL kernel
        y_fp4_fused = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_fused = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_fused,
            block_scale_fused,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
        )

        # Reference: RMSNorm only
        y_ref = rmsnorm(x, weight, eps=eps)

        # Verify output shapes
        assert y_fp4_fused.shape == (batch_size, hidden_size // 2)
        assert block_scale_fused.shape == (batch_size, hidden_size // block_size)

        # Dequantize fused output and compare to reference
        y_fused_dequant = dequantize_fp4_output(
            y_fp4_fused, block_scale_fused, block_size, global_scale
        )

        # Value-level comparison against reference RMSNorm output
        assert_close_with_tiered_tolerance(
            y_fused_dequant,
            y_ref.float(),
            tight_rtol=0.3,
            tight_atol=0.5,
            loose_rtol=0.5,
            loose_atol=2.0,
            tight_pct=0.99,
        )


@cute_dsl_available
@blackwell_required
class TestFusedVsSeparateFP4Quantize:
    """
    Tests comparing fused RMSNorm+FP4Quant against separate RMSNorm + fp4_quantize.

    This validates that the fused kernel applies global_scale identically to the
    standalone fp4_quantize function. BF16 uses an FP32 quantization reference
    because the fused kernel does not round the normalized values back to BF16.
    """

    @parametrize_product(
        {
            "dtype": [torch.float16, torch.bfloat16],
            "hidden_size": [64, 256, 512, 1024, 2048, 4096],
            "batch_size": [1, 4, 16, 128],
        },
        regular=pairwise_product_cases,
    )
    def test_nvfp4_fused_matches_separate(self, batch_size, hidden_size, dtype):
        """
        Compare fused kernel against separate RMSNorm + fp4_quantize for NVFP4.

        This test verifies that the fused kernel applies global_scale identically
        to the standalone fp4_quantize function, by comparing:
        1. The packed FP4 output bytes
        2. The block scale factors
        """
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant
        from flashinfer import fp4_quantize

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # === Fused kernel path ===
        y_fp4_fused = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_fused = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_fused,
            block_scale_fused,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
            is_sf_swizzled_layout=False,  # Use unswizzled for easier comparison
        )

        if dtype == torch.bfloat16:
            # Match the fused FP32 intermediate for bytes, scales and dequantization.
            y_rmsnorm_f32 = llama_rms_norm(x.float(), weight, eps=eps)
            reference_values, block_scale_reference = ref_fp4_quant(
                y_rmsnorm_f32, global_scale, block_size
            )
            y_fp4_reference = pack_fp4_values(reference_values)
        else:
            y_rmsnorm = llama_rms_norm(x, weight, eps=eps)
            y_fp4_reference, block_scale_reference = fp4_quantize(
                y_rmsnorm,
                global_scale,
                sf_vec_size=block_size,
                sf_use_ue8m0=False,  # E4M3 for NVFP4
                is_sf_swizzled_layout=False,
            )
            block_scale_reference = block_scale_reference.view(
                torch.float8_e4m3fn
            ).view(batch_size, -1)

        # === Compare FP4 packed outputs ===
        # View as uint8 for comparison (float4_e2m1fn_x2 doesn't support == operator)
        fp4_match = (
            (y_fp4_fused.view(torch.uint8) == y_fp4_reference.view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        assert fp4_match > 0.95, (
            f"FP4 output mismatch: only {fp4_match * 100:.1f}% of bytes match"
        )

        # === Compare block scales ===
        # Cast to float for comparison
        scale_fused = block_scale_fused.to(torch.float32)
        scale_reference = block_scale_reference.float()
        scale_match = (scale_fused == scale_reference).float().mean().item()
        assert scale_match > 0.90, (
            f"Block scale mismatch: only {scale_match * 100:.1f}% match the reference"
        )

        # === Also verify dequantized values are close ===
        y_fused_dequant = dequantize_fp4_output(
            y_fp4_fused, block_scale_fused, block_size, global_scale
        )
        y_reference_dequant = dequantize_fp4_output(
            y_fp4_reference,
            block_scale_reference,
            block_size,
            global_scale,
        )

        # Two-tiered tolerance: 99% within tight tolerance, 100% within loose tolerance
        assert_close_with_tiered_tolerance(
            y_fused_dequant,
            y_reference_dequant,
            tight_rtol=0.3,
            tight_atol=0.5,
            loose_rtol=0.5,
            loose_atol=2.0,
            tight_pct=0.99,
            msg="Dequantized fused output should match the quantization reference",
        )

    @parametrize_product(
        {
            "dtype": [torch.float16, torch.bfloat16],
            "hidden_size": [128, 256, 512, 1024, 2048, 4096],
            "batch_size": [1, 4, 16, 128],
        },
        regular=pairwise_product_cases,
    )
    def test_mxfp4_fused_matches_separate(self, batch_size, hidden_size, dtype):
        """
        Compare fused kernel against separate RMSNorm + fp4_quantize for MXFP4.

        MXFP4 uses block_size=32, UE8M0 scales, and no global_scale (global_scale=1.0).
        """
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant
        from flashinfer import fp4_quantize

        torch.manual_seed(42)
        block_size = 32  # MXFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # MXFP4 uses global_scale=1.0
        global_scale_val = torch.tensor(1.0, dtype=torch.float32, device="cuda")

        # === Fused kernel path ===
        y_fp4_fused = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_fused = torch.empty(
            batch_size, hidden_size // block_size, device="cuda", dtype=torch.uint8
        )
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_fused,
            block_scale_fused,
            eps=eps,
            block_size=block_size,
            scale_format="ue8m0",
            is_sf_swizzled_layout=False,
        )

        if dtype == torch.bfloat16:
            # Match the fused FP32 intermediate for bytes, scales and dequantization.
            y_rmsnorm_f32 = llama_rms_norm(x.float(), weight, eps=eps)
            reference_values, reference_scales = ref_fp4_quant(
                y_rmsnorm_f32, global_scale_val, block_size, sf_use_ue8m0=True
            )
            y_fp4_reference = pack_fp4_values(reference_values)
            # The reference returns power-of-two FP32 scales; encode their exponents.
            block_scale_reference = (reference_scales.view(torch.int32) >> 23).to(
                torch.uint8
            )
        else:
            y_rmsnorm = llama_rms_norm(x, weight, eps=eps)
            y_fp4_reference, block_scale_reference = fp4_quantize(
                y_rmsnorm,
                global_scale_val,
                sf_vec_size=block_size,
                sf_use_ue8m0=True,  # UE8M0 for MXFP4
                is_sf_swizzled_layout=False,
            )
            block_scale_reference = block_scale_reference.view(batch_size, -1)

        # === Compare FP4 packed outputs ===
        # View as uint8 for comparison (float4_e2m1fn_x2 doesn't support == operator)
        fp4_match = (
            (y_fp4_fused.view(torch.uint8) == y_fp4_reference.view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        assert fp4_match > 0.95, (
            f"FP4 output mismatch: only {fp4_match * 100:.1f}% of bytes match"
        )

        # === Compare block scales ===
        scale_fused = block_scale_fused
        scale_match = (scale_fused == block_scale_reference).float().mean().item()
        assert scale_match > 0.90, (
            f"Block scale mismatch: only {scale_match * 100:.1f}% of scales match"
        )

        # === Also verify dequantized values are close ===
        # MXFP4 has larger errors due to power-of-2 scale constraints
        # A few outlier values can differ by up to 2.0 due to quantization noise
        y_fused_dequant = dequantize_fp4_output(
            y_fp4_fused, block_scale_fused, block_size
        )
        y_reference_dequant = dequantize_fp4_output(
            y_fp4_reference, block_scale_reference, block_size
        )

        # Two-tiered tolerance: 99% within tight tolerance, 100% within loose tolerance
        assert_close_with_tiered_tolerance(
            y_fused_dequant,
            y_reference_dequant,
            tight_rtol=0.3,
            tight_atol=0.5,
            loose_rtol=0.5,
            loose_atol=2.0,
            tight_pct=0.99,
            msg="Dequantized fused output should match the quantization reference",
        )

    @pytest.mark.parametrize("batch_size", [1, 16, 64])
    @pytest.mark.parametrize("hidden_size", [256, 1024, 4096])
    def test_global_scale_value_consistency(self, batch_size, hidden_size):
        """
        Verify that the global_scale value correctly scales the block scales.

        When global_scale is applied:
        - block_scale_with_gs = global_scale * max_abs / FP4_MAX
        - This should be approximately global_scale times larger than without global_scale
          (when using the same input data)
        """
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6
        dtype = torch.float16

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Run with computed global_scale
        global_scale = compute_global_scale(x, weight, eps=eps)

        y_fp4_gs, block_scale_gs = rmsnorm_fp4quant(
            x,
            weight,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
            is_sf_swizzled_layout=False,
        )

        # Run without global_scale (global_scale=1.0)
        global_scale_one = torch.tensor([1.0], dtype=torch.float32, device="cuda")

        y_fp4_no_gs, block_scale_no_gs = rmsnorm_fp4quant(
            x,
            weight,
            global_scale=global_scale_one,
            eps=eps,
            block_size=block_size,
            is_sf_swizzled_layout=False,
        )

        # The block scales with global_scale should be approximately global_scale times
        # larger than without (since block_scale = global_scale * max_abs / FP4_MAX)
        scale_gs = block_scale_gs.to(torch.float32)
        scale_no_gs = block_scale_no_gs.to(torch.float32)

        # Compute ratio where both are non-zero
        non_zero_mask = (scale_no_gs > 0) & (scale_gs > 0)
        if non_zero_mask.sum() > 0:
            ratio = (scale_gs[non_zero_mask] / scale_no_gs[non_zero_mask]).mean().item()
            expected_ratio = global_scale.item()

            # Allow some tolerance due to FP8 quantization
            assert abs(ratio - expected_ratio) / expected_ratio < 0.2, (
                f"Block scale ratio {ratio:.2f} doesn't match expected global_scale {expected_ratio:.2f}"
            )


@cute_dsl_available
@blackwell_required
class TestLargeHiddenSize:
    """Tests for large hidden sizes (16K, 32K) that use cluster synchronization.

    These hidden sizes trigger the cluster sync code path in the CuTe-DSL kernel.
    Uses fewer batch sizes to keep test time reasonable, and samples rows for
    value comparison since full dequantization is slow for large tensors.
    """

    @pytest.mark.parametrize("batch_size", [1, 16, 128, 1024])
    @pytest.mark.parametrize("hidden_size", [16384, 32768])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_large_hidden_nvfp4(self, batch_size, hidden_size, dtype):
        """Test NVFP4 format with large hidden sizes (cluster sync path, with global_scale)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        y_fp4 = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )

        # Run kernel with global_scale
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4,
            block_scale,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, hidden_size // 2)
        assert block_scale.shape == (batch_size, hidden_size // block_size)
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.float8_e4m3fn

        # Sample first few rows for value comparison (full dequant is slow)
        num_check = min(10, batch_size)
        ref_rmsnorm = llama_rms_norm(x[:num_check], weight, eps=eps)
        y_dequant = dequantize_fp4_output(
            y_fp4[:num_check], block_scale[:num_check], block_size, global_scale
        )

        torch.testing.assert_close(
            y_dequant,
            ref_rmsnorm.float(),
            rtol=0.3,
            atol=0.5,
        )

    @pytest.mark.parametrize("batch_size", [1, 16, 128, 1024])
    @pytest.mark.parametrize("hidden_size", [16384, 32768])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_large_hidden_mxfp4(self, batch_size, hidden_size, dtype):
        """Test MXFP4 format with large hidden sizes (cluster sync path)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 32  # MXFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        y_fp4 = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale = torch.empty(
            batch_size, hidden_size // block_size, device="cuda", dtype=torch.uint8
        )

        # Run kernel
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4,
            block_scale,
            eps=eps,
            block_size=block_size,
            scale_format="ue8m0",
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, hidden_size // 2)
        assert block_scale.shape == (batch_size, hidden_size // block_size)
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.uint8

        # Sample first few rows for value comparison (full dequant is slow)
        num_check = min(10, batch_size)
        ref_rmsnorm = llama_rms_norm(x[:num_check], weight, eps=eps)
        y_dequant = dequantize_fp4_output(
            y_fp4[:num_check], block_scale[:num_check], block_size
        )

        torch.testing.assert_close(
            y_dequant,
            ref_rmsnorm.float(),
            rtol=0.3,
            atol=0.7,
        )


def unswizzle_sf(
    sf: torch.Tensor, row: int, col: int, scaling_vector_size: int = 16
) -> torch.Tensor:
    """
    Unswizzle scale factors from 128x4 tile swizzled layout to row-major layout.

    The swizzle pattern uses 128x4 tiles where scales are arranged as:
    [m_tile][k_tile][outer_m (32)][inner_m (4)][inner_k (4)]

    Parameters
    ----------
    sf : torch.Tensor
        Swizzled scale factor tensor.
    row : int
        Number of rows (batch_size).
    col : int
        Number of columns (hidden_size).
    scaling_vector_size : int
        Block size for quantization (16 for NVFP4, 32 for MXFP4).

    Returns
    -------
    torch.Tensor
        Unswizzled scale factors in row-major layout, shape (row, col // scaling_vector_size).
    """
    factor = scaling_vector_size * 4
    num_m_tiles = (row + 128 - 1) // 128
    num_k_tiles = (col + factor - 1) // factor
    # SF layout [num_m_tiles, num_k_tiles, 32 (m_tile column major), 4 (m_tile column major), 4(k_tile)]
    sf_reshaped = sf.view(num_m_tiles, num_k_tiles, 32, 4, 4)
    sf_unswizzle = sf_reshaped.transpose(1, 3)
    sf_unswizzle = sf_unswizzle.reshape(num_m_tiles * 32 * 4, num_k_tiles * 4)
    sf_unswizzle_sliced = sf_unswizzle[:row, : (col // scaling_vector_size)]
    return sf_unswizzle_sliced.contiguous()


@cute_dsl_available
@blackwell_required
@pytest.mark.parametrize("hidden_size", [64, 80, 528, 4112, 7168])
@pytest.mark.parametrize("batch_size", [3, 7])
@pytest.mark.parametrize("swizzled", [False, True])
def test_bf16_padded_rows_graph_replay(hidden_size, batch_size, swizzled):
    """Exercise partial row tiles and padding with changing graph inputs/scales."""
    from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

    torch.manual_seed(73)
    x = torch.randn(batch_size, hidden_size, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(hidden_size, device="cuda", dtype=torch.bfloat16)
    global_scale = torch.tensor([32.0], device="cuda")
    kwargs = dict(global_scale=global_scale, is_sf_swizzled_layout=swizzled)
    q, scales = rmsnorm_fp4quant(x, weight, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rmsnorm_fp4quant(x, weight, q, scales, **kwargs)
    for scale_value in (1.0, 32.0):
        global_scale.fill_(scale_value)
        x.normal_()
        # Zero and constant rows expose uninitialized padding and wrong ownership.
        x[0].zero_()
        x[1].fill_(1.0)
        graph.replay()
        sf = unswizzle_sf(scales, batch_size, hidden_size) if swizzled else scales
        actual = dequantize_fp4_output(q, sf, 16, global_scale)
        reference = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + 1e-6
        )
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], reference[1], rtol=0.04, atol=0.01)
        assert (actual - reference).norm() / reference.norm() < 0.15


@pytest.mark.skipif(not is_cute_dsl_available(), reason="CuTe-DSL not available")
@pytest.mark.skipif(get_cc() < 100, reason="Requires SM100+")
class TestSwizzledScaleFactors:
    """Tests for swizzled scale factor output layout."""

    @parametrize_product(
        {
            "dtype": [torch.float16, torch.bfloat16],
            "hidden_size": [512, 1024, 2048, 4096],
            "batch_size": [1, 16, 128, 256],
        },
        regular=pairwise_product_cases,
    )
    def test_nvfp4_swizzled_vs_unswizzled(self, batch_size, hidden_size, dtype):
        """
        Test that swizzled output, when unswizzled, matches the non-swizzled output.
        Uses NVFP4 format (block_size=16, E4M3 scales) with global_scale.
        """
        from flashinfer.cute_dsl import rmsnorm_fp4quant

        block_size = 16  # NVFP4
        eps = 1e-6
        torch.manual_seed(42)

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Non-swizzled output
        y_fp4_ref = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_ref = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )

        # Swizzled output - allocate padded buffer for swizzle
        factor = block_size * 4
        num_m_tiles = (batch_size + 128 - 1) // 128
        num_k_tiles = (hidden_size + factor - 1) // factor
        swizzled_size = num_m_tiles * num_k_tiles * 32 * 4 * 4  # 128x4 tile pattern
        y_fp4_swizzled = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_swizzled = torch.empty(
            swizzled_size, device="cuda", dtype=torch.float8_e4m3fn
        )

        # Run kernels with global_scale
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_ref,
            block_scale_ref,
            global_scale=global_scale,
            block_size=block_size,
            is_sf_swizzled_layout=False,
        )
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_swizzled,
            block_scale_swizzled,
            global_scale=global_scale,
            block_size=block_size,
            is_sf_swizzled_layout=True,
        )

        # Unswizzle and compare
        block_scale_unswizzled = unswizzle_sf(
            block_scale_swizzled.view(torch.uint8), batch_size, hidden_size, block_size
        ).view(torch.float8_e4m3fn)

        # FP4 values should be identical (view as uint8 for comparison)
        torch.testing.assert_close(
            y_fp4_swizzled.view(torch.uint8), y_fp4_ref.view(torch.uint8)
        )

        # Scale factors should match after unswizzling
        torch.testing.assert_close(
            block_scale_unswizzled.view(torch.uint8), block_scale_ref.view(torch.uint8)
        )

    @parametrize_product(
        {
            "dtype": [torch.float16, torch.bfloat16],
            "hidden_size": [512, 1024, 2048, 4096],
            "batch_size": [1, 16, 128, 256],
        },
        regular=pairwise_product_cases,
    )
    def test_mxfp4_swizzled_vs_unswizzled(self, batch_size, hidden_size, dtype):
        """
        Test that swizzled output, when unswizzled, matches the non-swizzled output.
        Uses MXFP4 format (block_size=32, UE8M0 scales).
        """
        from flashinfer.cute_dsl import rmsnorm_fp4quant

        block_size = 32
        torch.manual_seed(42)

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Non-swizzled output
        y_fp4_ref = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_ref = torch.empty(
            batch_size, hidden_size // block_size, device="cuda", dtype=torch.uint8
        )

        # Swizzled output - allocate padded buffer for swizzle
        factor = block_size * 4
        num_m_tiles = (batch_size + 128 - 1) // 128
        num_k_tiles = (hidden_size + factor - 1) // factor
        swizzled_size = num_m_tiles * num_k_tiles * 32 * 4 * 4  # 128x4 tile pattern
        y_fp4_swizzled = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_swizzled = torch.empty(
            swizzled_size, device="cuda", dtype=torch.uint8
        )

        # Run kernels
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_ref,
            block_scale_ref,
            block_size=block_size,
            is_sf_swizzled_layout=False,
        )
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_swizzled,
            block_scale_swizzled,
            block_size=block_size,
            is_sf_swizzled_layout=True,
        )

        # Unswizzle and compare
        block_scale_unswizzled = unswizzle_sf(
            block_scale_swizzled, batch_size, hidden_size, block_size
        )

        # FP4 values should be identical (view as uint8 for comparison)
        torch.testing.assert_close(
            y_fp4_swizzled.view(torch.uint8), y_fp4_ref.view(torch.uint8)
        )

        # Scale factors should match after unswizzling
        torch.testing.assert_close(block_scale_unswizzled, block_scale_ref)


@cute_dsl_available
@blackwell_required
class TestAutoAllocation:
    """Tests for automatic output tensor allocation when y_fp4 and block_scale are None."""

    @pytest.mark.parametrize("batch_size", [1, 16, 128])
    @pytest.mark.parametrize("hidden_size", [256, 1024, 4096])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_auto_allocation_2d_nvfp4(self, batch_size, hidden_size, dtype):
        """Test auto-allocation with 2D input and NVFP4 format (with global_scale)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Call without providing y_fp4 and block_scale, but with global_scale
        y_fp4, block_scale = rmsnorm_fp4quant(
            x, weight, global_scale=global_scale, eps=eps, block_size=block_size
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, hidden_size // 2)
        assert block_scale.shape == (batch_size, hidden_size // block_size)

        # Verify output dtypes
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.float8_e4m3fn

        # Reference computation
        ref_rmsnorm = llama_rms_norm(x, weight, eps=eps)

        # Dequantize and verify values
        y_dequant = dequantize_fp4_output(y_fp4, block_scale, block_size, global_scale)
        torch.testing.assert_close(
            y_dequant,
            ref_rmsnorm.float(),
            rtol=0.3,
            atol=0.5,
        )

    @pytest.mark.parametrize("batch_size", [1, 4, 16])
    @pytest.mark.parametrize("seq_len", [16, 64])
    @pytest.mark.parametrize("hidden_size", [256, 1024])
    @pytest.mark.parametrize("dtype", [torch.float16])
    def test_auto_allocation_3d_nvfp4(self, batch_size, seq_len, hidden_size, dtype):
        """Test auto-allocation with 3D input and NVFP4 format (with global_scale)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6

        x = torch.randn(batch_size, seq_len, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Call without providing y_fp4 and block_scale, but with global_scale
        y_fp4, block_scale = rmsnorm_fp4quant(
            x, weight, global_scale=global_scale, eps=eps, block_size=block_size
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, seq_len, hidden_size // 2)
        assert block_scale.shape == (batch_size, seq_len, hidden_size // block_size)

        # Verify output dtypes
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.float8_e4m3fn

        # Reference computation
        ref_rmsnorm = llama_rms_norm(x, weight, eps=eps)

        # Dequantize and verify values
        y_dequant = dequantize_fp4_output(y_fp4, block_scale, block_size, global_scale)
        torch.testing.assert_close(
            y_dequant,
            ref_rmsnorm.float(),
            rtol=0.3,
            atol=0.5,
        )

    @pytest.mark.parametrize("batch_size", [1, 16, 128])
    @pytest.mark.parametrize("hidden_size", [256, 1024])
    @pytest.mark.parametrize("dtype", [torch.float16])
    def test_auto_allocation_mxfp4(self, batch_size, hidden_size, dtype):
        """Test auto-allocation with MXFP4 format (block_size=32, UE8M0 scales)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 32
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Call without providing y_fp4 and block_scale
        y_fp4, block_scale = rmsnorm_fp4quant(
            x, weight, eps=eps, block_size=block_size, scale_format="ue8m0"
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, hidden_size // 2)
        assert block_scale.shape == (batch_size, hidden_size // block_size)

        # Verify output dtypes
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.uint8  # UE8M0 uses uint8

        # Reference computation
        ref_rmsnorm = llama_rms_norm(x, weight, eps=eps)

        # Dequantize and verify values
        y_dequant = dequantize_fp4_output(y_fp4, block_scale, block_size)
        torch.testing.assert_close(
            y_dequant,
            ref_rmsnorm.float(),
            rtol=0.3,
            atol=0.7,
        )

    @pytest.mark.parametrize("batch_size", [16, 128])
    @pytest.mark.parametrize("hidden_size", [512, 1024])
    @pytest.mark.parametrize("dtype", [torch.float16])
    def test_auto_allocation_swizzled(self, batch_size, hidden_size, dtype):
        """Test auto-allocation with swizzled scale factor layout (NVFP4 with global_scale)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Call without providing y_fp4 and block_scale, with swizzled layout
        y_fp4, block_scale = rmsnorm_fp4quant(
            x,
            weight,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
            is_sf_swizzled_layout=True,
        )

        # Verify output shapes
        assert y_fp4.shape == (batch_size, hidden_size // 2)
        # Swizzled layout has different shape
        factor = block_size * 4
        num_m_tiles = (batch_size + 127) // 128
        num_k_tiles = (hidden_size + factor - 1) // factor
        expected_swizzled_size = num_m_tiles * num_k_tiles * 32 * 4 * 4
        assert block_scale.shape == (expected_swizzled_size,)

        # Verify output dtypes
        assert y_fp4.dtype == torch.float4_e2m1fn_x2
        assert block_scale.dtype == torch.float8_e4m3fn

        # Unswizzle and compare with non-swizzled version
        y_fp4_ref = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_ref = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_ref,
            block_scale_ref,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
        )

        # FP4 values should be identical (view as uint8 for comparison)
        torch.testing.assert_close(y_fp4.view(torch.uint8), y_fp4_ref.view(torch.uint8))

        # Unswizzle and compare scales
        block_scale_unswizzled = unswizzle_sf(
            block_scale.view(torch.uint8), batch_size, hidden_size, block_size
        ).view(torch.float8_e4m3fn)
        torch.testing.assert_close(
            block_scale_unswizzled.view(torch.uint8), block_scale_ref.view(torch.uint8)
        )

    @pytest.mark.parametrize("batch_size", [16, 128])
    @pytest.mark.parametrize("hidden_size", [512, 1024])
    def test_auto_allocation_matches_preallocated(self, batch_size, hidden_size):
        """Test that auto-allocation produces same results as pre-allocated tensors (NVFP4)."""
        from flashinfer.cute_dsl.rmsnorm_fp4quant import rmsnorm_fp4quant

        torch.manual_seed(42)
        block_size = 16  # NVFP4
        eps = 1e-6
        dtype = torch.float16

        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        weight = torch.randn(hidden_size, device="cuda", dtype=dtype)

        # Compute global_scale for NVFP4
        global_scale = compute_global_scale(x, weight, eps=eps)

        # Pre-allocated version
        y_fp4_pre = torch.empty(
            batch_size, hidden_size // 2, device="cuda", dtype=torch.float4_e2m1fn_x2
        )
        block_scale_pre = torch.empty(
            batch_size,
            hidden_size // block_size,
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        rmsnorm_fp4quant(
            x,
            weight,
            y_fp4_pre,
            block_scale_pre,
            global_scale=global_scale,
            eps=eps,
            block_size=block_size,
        )

        # Auto-allocated version
        y_fp4_auto, block_scale_auto = rmsnorm_fp4quant(
            x, weight, global_scale=global_scale, eps=eps, block_size=block_size
        )

        # Results should be identical (view as uint8 for comparison)
        torch.testing.assert_close(
            y_fp4_auto.view(torch.uint8), y_fp4_pre.view(torch.uint8)
        )
        torch.testing.assert_close(
            block_scale_auto.view(torch.uint8), block_scale_pre.view(torch.uint8)
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
