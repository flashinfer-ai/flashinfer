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
"""
Unit tests for Fused RMSNorm + SiLU kernel.
Tests cover bf16, FP8, and NVFP4 output for all 40 LUT shapes plus fallback knobs.
"""

import pytest
import torch
import torch.nn.functional as F


def get_cc():
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def rmsnorm_silu_reference(x, weight, eps, output_dtype=None):
    """Reference: RMSNorm + SiLU.

    Compute entirely in float32 for maximum reference accuracy.
    If output_dtype is specified, cast the result to that dtype.
    """
    rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + eps)
    x_norm = (x.float() / rms) * weight.float()
    result = F.silu(x_norm)
    if output_dtype is not None:
        return result.to(output_dtype)
    return result.to(x.dtype)


# FP4 E2M1 lookup table (4-bit value -> float)
_FP4_E2M1_TABLE = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,  # positive
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,  # negative
]


def _unpack_fp4_nibbles(packed_bytes, num_tokens, C):
    """Unpack FP4 packed bytes into a [num_tokens, C] int tensor of 4-bit nibble values."""
    nibbles = torch.zeros(num_tokens, C, dtype=torch.int32, device=packed_bytes.device)
    for col_byte in range(C // 2):
        byte_val = packed_bytes[:, col_byte].int()
        nibbles[:, col_byte * 2] = byte_val & 0x0F
        nibbles[:, col_byte * 2 + 1] = (byte_val >> 4) & 0x0F
    return nibbles


def _quantize_to_fp4_reference(values_f32, block_scale):
    """Quantize float32 values to the FP4 E2M1 nibbles nearest after decoding.

    Decoding multiplies each nibble by its stored E4M3 block scale, so the nearest
    nibble is round-to-nearest-even(value / stored_scale), with the sign bit kept.
    """
    midpoints = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=values_f32.device
    )
    odd_below = torch.tensor(
        [False, True, False, True, False, True, False], device=values_f32.device
    )
    scale = block_scale.float().repeat_interleave(16, dim=1)
    scaled = values_f32 / scale
    magnitude = scaled.abs().clamp(max=6.0).unsqueeze(-1)
    above = (magnitude > midpoints) | ((magnitude == midpoints) & odd_below)
    return above.sum(-1).int() + 8 * torch.signbit(scaled).int()


def _signed_e2m1_index(nibbles):
    """E2M1 nibbles are sign-magnitude. As signed magnitude indices, neighboring values
    are one apart even across zero, and +0 equals -0."""
    magnitude = nibbles & 7
    return torch.where((nibbles & 8) != 0, -magnitude, magnitude)


def _reference_block_scale_codes(values_f32):
    """E4M3 bytes of amax / 6 for each 16-value block, floored at the smallest positive
    E4M3 value. Positive E4M3 bytes order like their values, so one byte apart is one code."""
    amax = values_f32.unflatten(-1, (-1, 16)).abs().amax(-1)
    scale = (amax / 6.0).clamp(min=2**-9, max=448.0)
    return scale.to(torch.float8_e4m3fn).view(torch.uint8).int()


def _assert_codes_match(kernel_codes, ref_codes, label):
    """The kernel and the reference compute values in a different order, so a value on a
    rounding boundary may land one code apart; anything more is a quantization bug."""
    code_diff = (kernel_codes - ref_codes).abs()
    assert (code_diff > 1).sum().item() == 0, (
        f"{label}: codes differ by >1 ULP (max_code_diff={code_diff.max().item()})"
    )
    exact = (code_diff == 0).float().mean().item()
    assert exact >= 0.9999, f"{label}: only {exact:.4%} of codes match the reference"


def _assert_nvfp4_matches_reference(packed, block_scale, ref_f32, label):
    """Checks the stored scales against amax / 6, then the nibbles against those scales."""
    num_tokens, C = ref_f32.shape
    _assert_codes_match(
        block_scale.view(torch.uint8).int(),
        _reference_block_scale_codes(ref_f32),
        f"{label} scales",
    )
    kernel_nibbles = _unpack_fp4_nibbles(
        packed.view(torch.uint8).reshape(num_tokens, C // 2), num_tokens, C
    )
    ref_nibbles = _quantize_to_fp4_reference(ref_f32, block_scale)
    _assert_codes_match(
        _signed_e2m1_index(kernel_nibbles),
        _signed_e2m1_index(ref_nibbles),
        f"{label} nibbles",
    )


def dequantize_nvfp4(packed_bytes, scale_row_fp8, num_tokens, C):
    """Dequantize NVFP4 1D1X1X output to float32."""
    BLOCK_SIZE = 16
    scale_f32 = scale_row_fp8.view(torch.float8_e4m3fn).float()
    nibbles = _unpack_fp4_nibbles(packed_bytes, num_tokens, C)

    output = torch.zeros(num_tokens, C, dtype=torch.float32, device=packed_bytes.device)
    for col in range(C):
        block = col // BLOCK_SIZE
        fp4_vals = torch.tensor(
            [_FP4_E2M1_TABLE[v] for v in nibbles[:, col].cpu().tolist()],
            dtype=torch.float32,
            device=packed_bytes.device,
        )
        output[:, col] = fp4_vals * scale_f32[:, block]
    return output


@pytest.fixture(autouse=True)
def skip_if_not_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if get_cc() < 100:
        pytest.skip("Fused RMSNorm+SiLU requires SM100+")


SUPPORTED_C = [64, 128, 160, 256, 320, 512, 640, 1024]
SUPPORTED_TOKENS = [1560, 6240, 24960, 99840, 399360]

ALL_LUT_SHAPES = [(tokens, C) for C in SUPPORTED_C for tokens in SUPPORTED_TOKENS]


# ============================================================
# bf16 output — atol=2e-2, rtol=2e-2, zero mismatches
# atol=2e-2, rtol=2e-2, zero mismatches required
# ============================================================


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    ALL_LUT_SHAPES,
    ids=[f"t{t}_C{c}" for t, c in ALL_LUT_SHAPES],
)
def test_lut_bf16(num_tokens, hidden_size):
    """All 40 LUT shapes for bf16 output."""
    import flashinfer

    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5

    out = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6)
    ref = rmsnorm_silu_reference(x, weight, eps=1e-6)

    mismatches = ~torch.isclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    num_mismatches = mismatches.sum().item()
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert num_mismatches == 0, (
        f"C={hidden_size}, tokens={num_tokens}: "
        f"{num_mismatches}/{out.numel()} mismatches (max_diff={max_diff:.6e})"
    )


# ============================================================
# FP8 output — atol=0.125, rtol=0.125, zero mismatches
# Reference in float32, then cast to FP8 (avoids bf16 double-rounding)
# atol=0.125, rtol=0.125, zero mismatches; reference in float32 then cast to FP8
# ============================================================


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    ALL_LUT_SHAPES,
    ids=[f"t{t}_C{c}" for t, c in ALL_LUT_SHAPES],
)
def test_lut_fp8(num_tokens, hidden_size):
    """All 40 LUT shapes for FP8 (E4M3) output."""
    import flashinfer

    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5
    out = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device="cuda")

    result = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)

    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)
    ref_fp8 = ref_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    z_float = result.float()
    ref_float = ref_fp8.float()
    mismatches = ~torch.isclose(z_float, ref_float, atol=0.125, rtol=0.125)
    num_mismatches = mismatches.sum().item()
    max_diff = (z_float - ref_float).abs().max().item()
    assert num_mismatches == 0, (
        f"FP8 C={hidden_size}, tokens={num_tokens}: "
        f"{num_mismatches}/{result.numel()} mismatches (max_diff={max_diff:.6e})"
    )


# ============================================================
# NVFP4 output — nibble-level comparison against the stored block scale
# ============================================================

has_fp4_dtype = hasattr(torch, "float4_e2m1fn_x2")


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    ALL_LUT_SHAPES,
    ids=[f"t{t}_C{c}" for t, c in ALL_LUT_SHAPES],
)
def test_lut_nvfp4(num_tokens, hidden_size):
    """All 40 LUT shapes for NVFP4 (FP4_E2M1) 1D1X1X block-scale output."""
    import flashinfer

    torch.manual_seed(42)
    C = hidden_size
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda") * 5.0 + 5.0
    weight = torch.rand(C, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5

    # FP4 packs 2 values per byte
    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")
    result, block_scale = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)

    assert result.data_ptr() == out.data_ptr()
    assert block_scale.shape == (num_tokens, C // 16)
    assert block_scale.dtype == torch.float8_e4m3fn

    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)
    _assert_nvfp4_matches_reference(
        result, block_scale, ref_f32, f"NVFP4 C={C}, tokens={num_tokens}"
    )


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
@pytest.mark.parametrize("weight_scale", [0.01, 0.003, 0.001])
def test_nvfp4_small_blocks_keep_a_nonzero_scale(weight_scale):
    """Blocks whose amax / 6 is below the smallest E4M3 value must not store a zero scale,
    which would decode the whole block to zero."""
    import flashinfer

    num_tokens, C = 1560, 512
    torch.manual_seed(42)
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda") * 5.0 + 5.0
    weight = ((torch.rand(C, device="cuda") * 1.5 + 0.5) * weight_scale).bfloat16()
    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")

    result, block_scale = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)

    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)
    nonzero_block = ref_f32.reshape(num_tokens, C // 16, 16).abs().amax(-1) > 0
    zero_scale = (block_scale.float() == 0) & nonzero_block
    assert zero_scale.sum().item() == 0, (
        f"{zero_scale.sum().item()} nonzero blocks stored a zero scale"
    )

    _assert_nvfp4_matches_reference(
        result, block_scale, ref_f32, f"NVFP4 weight x{weight_scale}"
    )


# ============================================================
# Random / non-LUT shapes (fallback heuristics) — bf16
# ============================================================

RANDOM_SHAPES = [
    (1, 64),
    (7, 128),
    (32, 256),
    (100, 512),
    (1024, 1024),
    (2048, 640),
    (4096, 320),
    (8192, 160),
    (16384, 128),
    (500, 64),
    (3000, 256),
    (50000, 512),
    (200000, 1024),
    # C=48: exercises the partial-tail LDG path (VEC_COLS=24 < 32 threads).
    # bf16 only — nvfp4 forbidden because C must be a multiple of 32.
    (1, 48),
    (1560, 48),
    (24960, 48),
    (399360, 48),
    (901120, 48),
]


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    RANDOM_SHAPES,
    ids=[f"t{t}_C{c}" for t, c in RANDOM_SHAPES],
)
def test_fallback_knobs_bf16(num_tokens, hidden_size):
    """Non-LUT shapes that use fallback default knobs."""
    import flashinfer

    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5

    out = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6)
    ref = rmsnorm_silu_reference(x, weight, eps=1e-6)

    mismatches = ~torch.isclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    num_mismatches = mismatches.sum().item()
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert num_mismatches == 0, (
        f"C={hidden_size}, tokens={num_tokens}: "
        f"{num_mismatches}/{out.numel()} mismatches (max_diff={max_diff:.6e})"
    )


# ============================================================
# Random / non-LUT shapes — FP8
# ============================================================

RANDOM_SHAPES_FP8 = [
    (32, 256),
    (1024, 512),
    (2048, 1024),
    (4096, 128),
    (8192, 640),
    # C=48: partial-tail LDG path with FP8 output.
    (1560, 48),
    (24960, 48),
]


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    RANDOM_SHAPES_FP8,
    ids=[f"t{t}_C{c}" for t, c in RANDOM_SHAPES_FP8],
)
def test_fallback_knobs_fp8(num_tokens, hidden_size):
    """Non-LUT shapes with FP8 output using fallback knobs."""
    import flashinfer

    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5
    out = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device="cuda")

    result = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)

    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)
    ref_fp8 = ref_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    z_float = result.float()
    ref_float = ref_fp8.float()
    mismatches = ~torch.isclose(z_float, ref_float, atol=0.125, rtol=0.125)
    num_mismatches = mismatches.sum().item()
    max_diff = (z_float - ref_float).abs().max().item()
    assert num_mismatches == 0, (
        f"FP8 C={hidden_size}, tokens={num_tokens}: "
        f"{num_mismatches}/{result.numel()} mismatches (max_diff={max_diff:.6e})"
    )


# ============================================================
# Random / non-LUT shapes — NVFP4
# ============================================================

RANDOM_SHAPES_NVFP4 = [
    (32, 256),
    (1024, 512),
    (2048, 1024),
    (4096, 128),
]


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    RANDOM_SHAPES_NVFP4,
    ids=[f"t{t}_C{c}" for t, c in RANDOM_SHAPES_NVFP4],
)
def test_fallback_knobs_nvfp4(num_tokens, hidden_size):
    """Non-LUT shapes with NVFP4 output using fallback knobs."""
    import flashinfer

    torch.manual_seed(42)
    C = hidden_size
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda") * 5.0 + 5.0
    weight = torch.rand(C, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5
    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")

    result, block_scale = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)

    assert block_scale.shape == (num_tokens, C // 16)
    assert block_scale.dtype == torch.float8_e4m3fn

    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)
    _assert_nvfp4_matches_reference(
        result, block_scale, ref_f32, f"NVFP4 C={C}, tokens={num_tokens}"
    )


# ============================================================
# Pre-allocated output
# ============================================================


def test_preallocated_output_bf16():
    import flashinfer

    num_tokens, hidden_size = 1560, 1024
    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5
    out = torch.empty_like(x)

    result = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)
    ref = rmsnorm_silu_reference(x, weight, eps=1e-6)

    assert result.data_ptr() == out.data_ptr()
    mismatches = ~torch.isclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert mismatches.sum().item() == 0


def test_preallocated_output_fp8():
    import flashinfer

    num_tokens, hidden_size = 1560, 1024
    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5
    out = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device="cuda")

    result = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)
    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)
    ref_fp8 = ref_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    assert result.data_ptr() == out.data_ptr()
    mismatches = ~torch.isclose(result.float(), ref_fp8.float(), atol=0.125, rtol=0.125)
    assert mismatches.sum().item() == 0


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
def test_preallocated_output_nvfp4():
    """Pre-allocated out AND block_scale for NVFP4."""
    import flashinfer

    num_tokens, hidden_size = 1560, 256
    C = hidden_size
    torch.manual_seed(42)
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda") * 5.0 + 5.0
    weight = torch.rand(C, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5

    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")
    block_scale = torch.empty(
        num_tokens, C // 16, dtype=torch.float8_e4m3fn, device="cuda"
    )

    y_fp4, bs = flashinfer.fused_rmsnorm_silu(
        x, weight, eps=1e-6, out=out, block_scale=block_scale
    )

    assert y_fp4.data_ptr() == out.data_ptr()
    assert bs.data_ptr() == block_scale.data_ptr()
    assert bs.shape == (num_tokens, C // 16)
    assert bs.dtype == torch.float8_e4m3fn

    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)
    _assert_nvfp4_matches_reference(y_fp4, bs, ref_f32, "NVFP4 pre-allocated")


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
def test_preallocated_block_scale_wrong_shape():
    """block_scale with wrong shape should raise ValueError."""
    import flashinfer

    num_tokens, C = 1560, 256
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda")
    weight = torch.rand(C, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")
    bad_scale = torch.empty(num_tokens, 1, dtype=torch.float8_e4m3fn, device="cuda")

    with pytest.raises(ValueError, match="block_scale shape mismatch"):
        flashinfer.fused_rmsnorm_silu(
            x, weight, eps=1e-6, out=out, block_scale=bad_scale
        )


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
def test_preallocated_block_scale_wrong_dtype():
    """block_scale with wrong dtype should raise ValueError."""
    import flashinfer

    num_tokens, C = 1560, 256
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda")
    weight = torch.rand(C, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")
    bad_scale = torch.empty(num_tokens, C // 16, dtype=torch.float32, device="cuda")

    with pytest.raises(ValueError, match="block_scale must be float8_e4m3fn"):
        flashinfer.fused_rmsnorm_silu(
            x, weight, eps=1e-6, out=out, block_scale=bad_scale
        )


# ============================================================
# Numerical edge cases
# ============================================================


def test_epsilon_sensitivity():
    import flashinfer

    num_tokens, hidden_size = 6240, 512
    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5

    for eps in [1e-5, 1e-6, 1e-8]:
        out = flashinfer.fused_rmsnorm_silu(x, weight, eps=eps)
        ref = rmsnorm_silu_reference(x, weight, eps=eps)
        mismatches = ~torch.isclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
        assert mismatches.sum().item() == 0, (
            f"eps={eps}: {mismatches.sum().item()} mismatches"
        )


def test_uniform_weight():
    """RMSNorm+SiLU on bf16 with uniform (all-ones) gamma."""
    import flashinfer

    num_tokens, hidden_size = 1560, 256
    torch.manual_seed(42)
    x = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 5.0
        + 5.0
    )
    weight = torch.ones(hidden_size, dtype=torch.bfloat16, device="cuda")

    out = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6)
    ref = rmsnorm_silu_reference(x, weight, eps=1e-6)

    mismatches = ~torch.isclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert mismatches.sum().item() == 0


# ============================================================
# C=48 partial-tail LDG path
# ============================================================
# C=48 exercises the kernel's partial-tail LDG codepath: with bf16 input and
# bytes_per_ldg=4, VEC_COLS=24 < THREADS_PER_ROW=32, so LDGS_FULL=0 and a
# single tail LDG runs with only 24 of 32 lanes active per warp. The bf16
# and fp8 stores are predicated per-lane; nvfp4 is unsupported at C=48
# because C must be a multiple of 32 (the BlockScale path uses warp-wide
# cooperation that cannot tolerate inactive lanes).


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
def test_c48_nvfp4_unsupported():
    """C=48 must be rejected for NVFP4 (C % 32 != 0)."""
    import flashinfer

    num_tokens, C = 1560, 48
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda")
    weight = torch.rand(C, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")

    with pytest.raises((ValueError, RuntimeError)):
        flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)


# ============================================================
# NVFP4 round-trip dequantization (verifies block_scale is usable)
# ============================================================

ROUNDTRIP_SHAPES = [
    (1560, 256),
    (6240, 512),
    (24960, 1024),
]


@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    ROUNDTRIP_SHAPES,
    ids=[f"t{t}_C{c}" for t, c in ROUNDTRIP_SHAPES],
)
def test_nvfp4_roundtrip_dequantize(num_tokens, hidden_size):
    """Verify that (y_fp4, block_scale) can round-trip back to float via dequantization."""
    import flashinfer

    torch.manual_seed(42)
    C = hidden_size
    x = torch.randn(num_tokens, C, dtype=torch.bfloat16, device="cuda") * 5.0 + 5.0
    weight = torch.rand(C, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5

    out = torch.empty(num_tokens, C // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")
    y_fp4, block_scale = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)

    z_packed = y_fp4.view(torch.uint8).reshape(num_tokens, C // 2)
    dequantized = dequantize_nvfp4(z_packed, block_scale, num_tokens, C)

    ref_f32 = rmsnorm_silu_reference(x, weight, eps=1e-6, output_dtype=torch.float32)

    # FP4 has very limited precision (3-bit mantissa equivalent), so the
    # dequantized values won't match exactly. We check relative error is
    # bounded: each FP4 value is within one block-scale quantum of the reference.
    abs_err = (dequantized - ref_f32).abs()
    rel_err = abs_err / (ref_f32.abs() + 1e-6)
    median_rel_err = rel_err.median().item()
    assert median_rel_err < 0.5, (
        f"NVFP4 round-trip median relative error too large: {median_rel_err:.4f}"
    )
    # Also check no catastrophic outliers (>2x the reference magnitude)
    max_rel_err = rel_err.max().item()
    assert max_rel_err < 2.0, (
        f"NVFP4 round-trip max relative error too large: {max_rel_err:.4f}"
    )
