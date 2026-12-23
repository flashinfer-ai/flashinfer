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


def _quantize_to_fp4_reference(values_f32, C):
    """Quantize float32 values to FP4 E2M1 nibbles matching the kernel's algorithm.

    Matches the kernel's block-scale quantization:
      1. amax = max(|block of 16 elements|)
      2. scale = max(amax / 6.0, FLT_MIN)
      3. quantized = nv_fp4x2_e2m1(value / scale)
    """
    BLOCK_SIZE = 16
    FP4_MAX = 6.0
    FLT_MIN = 1.17549435082228750796873653722224568e-38
    num_tokens = values_f32.shape[0]
    num_blocks = C // BLOCK_SIZE

    fp4_positive = torch.tensor(_FP4_E2M1_TABLE[:8], dtype=torch.float32)
    nibbles = torch.zeros(num_tokens, C, dtype=torch.int32, device=values_f32.device)

    for b in range(num_blocks):
        col_start = b * BLOCK_SIZE
        col_end = col_start + BLOCK_SIZE
        block_vals = values_f32[:, col_start:col_end].cpu().float()

        amax = block_vals.abs().max(dim=1, keepdim=True).values
        scale = torch.clamp(amax / FP4_MAX, min=FLT_MIN)

        scaled = block_vals / scale
        magnitudes = scaled.abs()
        signs = (scaled < 0).int()

        diffs = (magnitudes.unsqueeze(2) - fp4_positive.unsqueeze(0).unsqueeze(0)).abs()
        mag_nibbles = diffs.argmin(dim=2)

        block_nibbles = mag_nibbles + signs * 8
        nibbles[:, col_start:col_end] = block_nibbles.to(values_f32.device)

    return nibbles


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
def skip_if_not_sm80():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if get_cc() < 80:
        pytest.skip("Fused RMSNorm+SiLU requires SM80+")


@pytest.fixture
def require_sm89():
    if get_cc() < 89:
        pytest.skip("FP8 output requires SM89+")


@pytest.fixture
def require_sm100():
    if get_cc() < 100:
        pytest.skip("Fused RMSNorm+SiLU SM100+ test")


SUPPORTED_C = [64, 128, 160, 256, 320, 512, 640, 1024]
SUPPORTED_TOKENS = [1560, 6240, 24960, 99840, 399360]

ALL_LUT_SHAPES = [(tokens, C) for C in SUPPORTED_C for tokens in SUPPORTED_TOKENS]


# ============================================================
# bf16 output — atol=2e-2, rtol=2e-2, zero mismatches
# atol=2e-2, rtol=2e-2, zero mismatches required
# ============================================================


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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
# NVFP4 output — nibble-level comparison, <=1 ULP allowed
# Nibble-level comparison, <=1 ULP allowed
# ============================================================

has_fp4_dtype = hasattr(torch, "float4_e2m1fn_x2")


@pytest.mark.usefixtures("require_sm100")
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

    # Unpack kernel output nibbles
    z_packed = result.view(torch.uint8).reshape(num_tokens, C // 2)
    kernel_nibbles = _unpack_fp4_nibbles(z_packed, num_tokens, C)

    # Quantize reference using the same FP4 algorithm
    ref_nibbles = _quantize_to_fp4_reference(ref_f32, C)

    # Allow <=1 nibble index difference (1 FP4 ULP)
    nibble_diff = (kernel_nibbles - ref_nibbles).abs()
    mismatches = nibble_diff > 1
    num_mismatches = mismatches.sum().item()
    max_nibble_diff = nibble_diff.max().item()
    assert num_mismatches == 0, (
        f"NVFP4 C={C}, tokens={num_tokens}: "
        f"{num_mismatches}/{num_tokens * C} nibbles differ by >{1} ULP "
        f"(max_nibble_diff={max_nibble_diff})"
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


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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

    z_packed = result.view(torch.uint8).reshape(num_tokens, C // 2)
    kernel_nibbles = _unpack_fp4_nibbles(z_packed, num_tokens, C)
    ref_nibbles = _quantize_to_fp4_reference(ref_f32, C)

    nibble_diff = (kernel_nibbles - ref_nibbles).abs()
    mismatches = nibble_diff > 1
    num_mismatches = mismatches.sum().item()
    assert num_mismatches == 0, (
        f"NVFP4 C={C}, tokens={num_tokens}: "
        f"{num_mismatches}/{num_tokens * C} nibbles differ by >1 ULP"
    )


# ============================================================
# Pre-allocated output
# ============================================================


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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
    z_packed = y_fp4.view(torch.uint8).reshape(num_tokens, C // 2)
    kernel_nibbles = _unpack_fp4_nibbles(z_packed, num_tokens, C)
    ref_nibbles = _quantize_to_fp4_reference(ref_f32, C)
    nibble_diff = (kernel_nibbles - ref_nibbles).abs()
    assert (nibble_diff > 1).sum().item() == 0


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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


@pytest.mark.usefixtures("require_sm100")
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


# ============================================================
# Layout, row-stride, and alignment tests (SM80+ / SM89+ / SM100+)
# ============================================================


@pytest.mark.parametrize(
    "rows,cols,pad",
    [
        (17, 160, 13),  # odd row stride (173), partial/default bpl=4
        (17, 160, 16),  # aligned row stride (176)
        (17, 48, 13),  # partial tail LDG + odd row stride
        (33, 192, 11),  # SM90 LUT shape + odd row stride
        (33, 256, 13),  # wider hidden size + odd row stride
        (33, 384, 16),  # SM90 LUT shape + aligned row stride
        (3000, 192, 7),  # SM90 LUT cfg=2 (GAMMA_ON_DEMAND) + odd row stride
        (6000, 192, 7),  # SM90 LUT cfg=0 + odd row stride
    ],
)
def test_row_strided_input_bf16(rows, cols, pad):
    """Row-strided input with sentinel-filled padding gap must not leak gap values."""
    import flashinfer

    torch.manual_seed(0)
    backing = torch.full((rows, cols + pad), 7.0, device="cuda", dtype=torch.bfloat16)
    backing[:, :cols] = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    x_strided = backing[:, :cols]
    x_contig = x_strided.contiguous()
    w = torch.randn(cols, device="cuda", dtype=torch.bfloat16)

    out_contig = flashinfer.fused_rmsnorm_silu(x_contig, w, eps=1e-6)
    out_strided = flashinfer.fused_rmsnorm_silu(x_strided, w, eps=1e-6)
    torch.cuda.synchronize()

    assert out_strided.is_contiguous()
    assert out_strided.stride() == (cols, 1)
    assert torch.equal(out_strided, out_contig)

    ref = rmsnorm_silu_reference(x_contig, w, eps=1e-6)
    mismatches = ~torch.isclose(out_strided.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert mismatches.sum().item() == 0


def test_broadcasted_row_strided_input_bf16():
    """Broadcasted (stride(0) == 0) input view reads row 0 cleanly."""
    import flashinfer

    torch.manual_seed(1)
    rows, cols = 17, 160
    row0 = torch.randn(1, cols, device="cuda", dtype=torch.bfloat16)
    x_bcast = row0.expand(rows, cols)
    assert x_bcast.stride() == (0, 1)
    w = torch.randn(cols, device="cuda", dtype=torch.bfloat16)

    out_bcast = flashinfer.fused_rmsnorm_silu(x_bcast, w, eps=1e-6)
    out_contig = flashinfer.fused_rmsnorm_silu(x_bcast.contiguous(), w, eps=1e-6)
    torch.cuda.synchronize()
    assert torch.equal(out_bcast, out_contig)


@pytest.mark.parametrize(
    "rows,cols,pad,strided_input",
    [
        (17, 160, 13, False),
        (17, 160, 13, True),
        (17, 160, 16, False),
        (17, 48, 13, True),
        (33, 256, 13, True),
        (33, 384, 15, True),
    ],
)
def test_row_strided_out_preserves_gap_bf16(rows, cols, pad, strided_input):
    """Row-strided out= must match reference and leave padding gap untouched."""
    import flashinfer

    torch.manual_seed(0)
    if strided_input:
        in_backing = torch.full(
            (rows, cols + pad), 7.0, device="cuda", dtype=torch.bfloat16
        )
        in_backing[:, :cols] = torch.randn(
            rows, cols, device="cuda", dtype=torch.bfloat16
        )
        x = in_backing[:, :cols]
    else:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    x_contig = x.contiguous()
    w = torch.randn(cols, device="cuda", dtype=torch.bfloat16)

    out_contig = flashinfer.fused_rmsnorm_silu(x_contig, w, eps=1e-6)

    sentinel = 42.0
    out_backing = torch.full(
        (rows, cols + pad), sentinel, device="cuda", dtype=torch.bfloat16
    )
    out_view = out_backing[:, :cols]
    res = flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_view)
    torch.cuda.synchronize()

    assert res.data_ptr() == out_view.data_ptr()
    assert torch.equal(out_view, out_contig)
    assert (out_backing[:, cols:] == sentinel).all()


@pytest.mark.usefixtures("require_sm89")
@pytest.mark.parametrize(
    "rows,cols,pad",
    [
        (17, 160, 13),
        (17, 160, 16),
        (17, 48, 13),
        (33, 256, 15),
    ],
)
def test_row_strided_fp8(rows, cols, pad):
    """Row-strided input and row-strided FP8 out= preserve padding gaps."""
    import flashinfer

    torch.manual_seed(0)
    in_backing = torch.full(
        (rows, cols + pad), 7.0, device="cuda", dtype=torch.bfloat16
    )
    in_backing[:, :cols] = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    x_strided = in_backing[:, :cols]
    x_contig = x_strided.contiguous()
    w = torch.randn(cols, device="cuda", dtype=torch.bfloat16)

    out_ctrl = torch.empty(rows, cols, device="cuda", dtype=torch.float8_e4m3fn)
    flashinfer.fused_rmsnorm_silu(x_contig, w, eps=1e-6, out=out_ctrl)

    sentinel_fp8 = torch.tensor(42.0, device="cuda", dtype=torch.float8_e4m3fn)
    out_backing = torch.empty(
        rows, cols + pad, device="cuda", dtype=torch.float8_e4m3fn
    )
    out_backing.fill_(sentinel_fp8)
    out_view = out_backing[:, :cols]

    res = flashinfer.fused_rmsnorm_silu(x_strided, w, eps=1e-6, out=out_view)
    torch.cuda.synchronize()

    assert res.data_ptr() == out_view.data_ptr()
    assert torch.equal(out_view.view(torch.uint8), out_ctrl.view(torch.uint8))
    assert (
        out_backing[:, cols:].view(torch.uint8) == sentinel_fp8.view(torch.uint8)
    ).all()


@pytest.mark.parametrize("cols", [48, 160, 256, 384])
@pytest.mark.parametrize("offset", [1, 2, 3, 4])
def test_unaligned_contiguous_bf16(cols, offset):
    """Unaligned contiguous bf16 views for input, weight, and out= must not fault."""
    import flashinfer

    torch.manual_seed(0)
    rows = 17
    x_contig = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    w_contig = torch.randn(cols, device="cuda", dtype=torch.bfloat16)
    out_contig = flashinfer.fused_rmsnorm_silu(x_contig, w_contig, eps=1e-6)

    in_buf = torch.empty(rows * cols + offset, device="cuda", dtype=torch.bfloat16)
    in_buf[offset:].copy_(x_contig.reshape(-1))
    x_unaligned = in_buf[offset:].view(rows, cols)
    assert x_unaligned.is_contiguous()

    w_buf = torch.empty(cols + offset, device="cuda", dtype=torch.bfloat16)
    w_buf[offset:].copy_(w_contig)
    w_unaligned = w_buf[offset:]
    assert w_unaligned.is_contiguous()

    out_buf = torch.empty(rows * cols + offset, device="cuda", dtype=torch.bfloat16)
    out_unaligned = out_buf[offset:].view(rows, cols)
    assert out_unaligned.is_contiguous()

    # Unaligned input only
    res_in = flashinfer.fused_rmsnorm_silu(x_unaligned, w_contig, eps=1e-6)
    torch.cuda.synchronize()
    assert torch.equal(res_in, out_contig)

    # Unaligned weight only
    res_weight = flashinfer.fused_rmsnorm_silu(x_contig, w_unaligned, eps=1e-6)
    assert torch.equal(res_weight, out_contig)

    # Unaligned input + unaligned weight + unaligned out=
    res_all = flashinfer.fused_rmsnorm_silu(
        x_unaligned, w_unaligned, eps=1e-6, out=out_unaligned
    )
    torch.cuda.synchronize()
    assert res_all.data_ptr() == out_unaligned.data_ptr()
    assert torch.equal(out_unaligned, out_contig)


@pytest.mark.usefixtures("require_sm89")
@pytest.mark.parametrize("cols", [48, 160, 256])
@pytest.mark.parametrize("fp8_offset", [1, 2, 3])
def test_unaligned_contiguous_fp8(cols, fp8_offset):
    """Unaligned contiguous FP8 out= (including odd-byte pointers) must not fault."""
    import flashinfer

    torch.manual_seed(0)
    rows = 17
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(cols, device="cuda", dtype=torch.bfloat16)
    out_ctrl = torch.empty(rows, cols, device="cuda", dtype=torch.float8_e4m3fn)
    flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_ctrl)

    in_buf = torch.empty(rows * cols + 1, device="cuda", dtype=torch.bfloat16)
    in_buf[1:].copy_(x.reshape(-1))
    x_unaligned = in_buf[1:].view(rows, cols)

    out_buf = torch.empty(rows * cols + fp8_offset, device="cuda", dtype=torch.uint8)
    out_unaligned = out_buf[fp8_offset:].view(torch.float8_e4m3fn).view(rows, cols)
    assert out_unaligned.is_contiguous()

    res = flashinfer.fused_rmsnorm_silu(x_unaligned, w, eps=1e-6, out=out_unaligned)
    torch.cuda.synchronize()
    assert res.data_ptr() == out_unaligned.data_ptr()
    assert torch.equal(out_unaligned.view(torch.uint8), out_ctrl.view(torch.uint8))


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    [
        (16, 48),
        (32, 96),
        (32, 192),
        (3000, 192),  # SM90 LUT cfg=2
        (10000, 192),  # SM90 LUT cfg=1 (USE_GAMMA_SMEM)
        (16, 384),  # SM90 LUT cfg=1
        (4000, 384),  # SM90 LUT cfg=2
        (17, 160),
        (64, 256),
        (64, 512),
    ],
)
def test_aligned_fast_path_matches_reference(num_tokens, hidden_size):
    """Aligned contiguous tensors match PyTorch reference across SM90 LUT and fallback shapes."""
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
    assert mismatches.sum().item() == 0


@pytest.mark.usefixtures("require_sm100")
@pytest.mark.skipif(not has_fp4_dtype, reason="torch.float4_e2m1fn_x2 not available")
def test_row_strided_and_unaligned_nvfp4():
    """NVFP4 supports row-strided/unaligned input, out=, and block_scale= without gap corruption."""
    import flashinfer

    torch.manual_seed(0)
    rows, cols, pad = 17, 256, 7
    in_backing = torch.full(
        (rows, cols + pad), 7.0, device="cuda", dtype=torch.bfloat16
    )
    in_backing[:, :cols] = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    x_strided = in_backing[:, :cols]
    x_contig = x_strided.contiguous()
    w = torch.rand(cols, device="cuda", dtype=torch.bfloat16) * 1.5 + 0.5

    out_ctrl, bs_ctrl = flashinfer.fused_rmsnorm_silu(
        x_contig,
        w,
        eps=1e-6,
        out=torch.empty(rows, cols // 2, device="cuda", dtype=torch.float4_e2m1fn_x2),
    )

    out_backing = torch.full(
        (rows, cols // 2 + pad), 0x5A, device="cuda", dtype=torch.uint8
    )
    out_view = out_backing[:, : cols // 2].view(torch.float4_e2m1fn_x2)
    bs_backing = torch.full(
        (rows, cols // 16 + pad), 0x3C, device="cuda", dtype=torch.uint8
    )
    bs_view = bs_backing[:, : cols // 16].view(torch.float8_e4m3fn)

    # Only the scale rows have an odd stride.
    y, _ = flashinfer.fused_rmsnorm_silu(
        x_contig, w, eps=1e-6, out=torch.empty_like(out_ctrl), block_scale=bs_view
    )
    assert torch.equal(y.view(torch.uint8), out_ctrl.view(torch.uint8))
    assert torch.equal(bs_view.view(torch.uint8), bs_ctrl.view(torch.uint8))
    assert (bs_backing[:, cols // 16 :] == 0x3C).all()
    bs_backing.fill_(0x3C)

    with pytest.raises(ValueError, match="block_scale rows must not overlap"):
        flashinfer.fused_rmsnorm_silu(
            x_contig, w, out=out_view, block_scale=bs_view[:1].expand_as(bs_view)
        )

    y_fp4, bs = flashinfer.fused_rmsnorm_silu(
        x_strided, w, eps=1e-6, out=out_view, block_scale=bs_view
    )
    torch.cuda.synchronize()
    assert y_fp4.data_ptr() == out_view.data_ptr()
    assert bs.data_ptr() == bs_view.data_ptr()
    assert torch.equal(out_view.view(torch.uint8), out_ctrl.view(torch.uint8))
    assert torch.equal(bs_view.view(torch.uint8), bs_ctrl.view(torch.uint8))
    assert (out_backing[:, cols // 2 :] == 0x5A).all()
    assert (bs_backing[:, cols // 16 :] == 0x3C).all()


def test_empty_batch_and_invalid_last_dim_strides():
    """Empty 0-row tensors succeed and non-unit last-dim strides raise ValueError."""
    import flashinfer

    cols = 160
    x_empty = torch.empty(0, cols, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(cols, device="cuda", dtype=torch.bfloat16)
    out_empty = flashinfer.fused_rmsnorm_silu(x_empty, w, eps=1e-6)
    assert out_empty.shape == (0, cols)

    x_bad = torch.randn(cols, 17, device="cuda", dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="last dimension"):
        flashinfer.fused_rmsnorm_silu(x_bad, w, eps=1e-6)

    x_ok = torch.randn(17, cols, device="cuda", dtype=torch.bfloat16)
    w_bad = torch.randn(cols, 2, device="cuda", dtype=torch.bfloat16)[:, 0]
    with pytest.raises(ValueError, match="weight must be contiguous"):
        flashinfer.fused_rmsnorm_silu(x_ok, w_bad, eps=1e-6)

    out_bad = torch.empty(cols, 17, device="cuda", dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="last dimension"):
        flashinfer.fused_rmsnorm_silu(x_ok, w, eps=1e-6, out=out_bad)

    for stride in (0, cols - 1):
        overlapping = torch.empty_like(x_ok).as_strided(x_ok.shape, (stride, 1))
        with pytest.raises(ValueError, match="out rows must not overlap"):
            flashinfer.fused_rmsnorm_silu(x_ok, w, out=overlapping)
