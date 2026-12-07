"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Common utilities for quantization kernels using CuTe-DSL.

This module contains shared PTX intrinsics and helper functions for MXFP8
and MXFP4 quantization kernels.
"""

import cutlass
import cutlass.cute as cute
from typing import Tuple

from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ..cute_dsl.fp4_common import habs2, hmax2, bfloat2_habs2, bfloat2_hmax2
from .nvfp4_quantization_utils import NVFP44Over6Config, NVFP44Over6ErrMode


# =============================================================================
# MXFP8 Constants
# =============================================================================

# Scale factor vector size: each scale factor covers 32 elements
SF_VEC_SIZE = 32

# Inverse of max representable value in FP8 E4M3 format (1/448)
INV_FLOAT8_E4M3_MAX = 1.0 / 448.0

# Thread organization constants
WARP_SIZE = 32

# Default: optimized 2-thread-per-SF configuration for large problems
ELTS_PER_THREAD = 16  # Each thread handles 16 FP16 elements (2 × 128-bit loads)
THREADS_PER_SF = SF_VEC_SIZE // ELTS_PER_THREAD  # 32 / 16 = 2 threads per SF block
SF_BLOCKS_PER_WARP = WARP_SIZE // THREADS_PER_SF  # 32 / 2 = 16 SF blocks per warp

# Legacy: 4-thread-per-SF configuration for small problems (better grid occupancy)
ELTS_PER_THREAD_SMALL = 8
THREADS_PER_SF_SMALL = SF_VEC_SIZE // ELTS_PER_THREAD_SMALL  # 32 / 8 = 4
SF_BLOCKS_PER_WARP_SMALL = WARP_SIZE // THREADS_PER_SF_SMALL  # 32 / 4 = 8

# Threshold: use 2T/SF when total_sf_blocks >= this value (M*K >= 2M elements)
MXFP8_2T_SF_THRESHOLD = 65536

# Row tiling for swizzled layout (128x4 pattern)
ROW_TILE_SIZE = 128


# =============================================================================
# NVFP4 Constants
# =============================================================================

# Scale factor vector size for NVFP4: each scale factor covers 16 elements
NVFP4_SF_VEC_SIZE = 16


FLOAT32_MAX = 3.4028234663852886e38

# =============================================================================
# MXFP4 Constants
# =============================================================================

# Scale factor vector size for MXFP4: each scale factor covers 32 elements
MXFP4_SF_VEC_SIZE = 32

# Elements per thread for MXFP4: each thread handles 32 elements (one full SF block)
MXFP4_ELTS_PER_THREAD = 32

# Inverse of max representable value in FP4 E2M1 format (1/6)
INV_FLOAT4_E2M1_MAX = 1.0 / 6.0

# Global scale factor for MXFP4: 448 * 6 = 2688
MXFP4_GLOBAL_SCALE_FACTOR = 448.0 * 6.0


# =============================================================================
# Half2 SIMD Intrinsics for Max Reduction
# =============================================================================


@dsl_user_op
def hmax_reduce_to_f32(x: Uint32, *, loc=None, ip=None) -> Float32:
    """Extract max of 2 FP16 values in a Half2 as Float32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 h0, h1;
                .reg .f32 f0, f1;
                mov.b32 {h0, h1}, $1;
                cvt.f32.f16 f0, h0;
                cvt.f32.f16 f1, h1;
                max.f32 $0, f0, f1;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bfloat2_hmax_reduce_to_f32(x: Uint32, *, loc=None, ip=None) -> Float32:
    """Extract max of 2 BF16 values as Float32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(x).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 lo, hi;
                .reg .f32 f0, f1;
                and.b32 lo, $1, 0xFFFF;
                shr.b32 hi, $1, 16;
                shl.b32 lo, lo, 16;
                shl.b32 hi, hi, 16;
                mov.b32 f0, lo;
                mov.b32 f1, hi;
                max.f32 $0, f0, f1;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# Fast UE8M0 Conversion
# =============================================================================


@dsl_user_op
def float_to_ue8m0_fast(value: Float32, *, loc=None, ip=None) -> Uint32:
    """
    Convert float to UE8M0 format using exact IEEE 754 bit manipulation.

    Matches the hardware __nv_cvt_float_to_e8m0(value, __NV_SATFINITE, cudaRoundPosInf):
    - Extract biased exponent from IEEE 754 float
    - If mantissa is nonzero, add 1 (round towards +inf / ceil behavior)
    - Clamp to [0, 254] (255 = NaN in E8M0)
    - Return 0 for zero/negative input
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf;
                .reg .u32 bits, exp_biased, mantissa, bump, result;

                setp.le.f32 p_zero, $1, 0f00000000;

                mov.b32 bits, $1;
                shr.b32 exp_biased, bits, 23;
                and.b32 exp_biased, exp_biased, 255;
                and.b32 mantissa, bits, 0x7FFFFF;

                setp.ne.u32 p_has_mant, mantissa, 0;
                selp.u32 bump, 1, 0, p_has_mant;
                setp.eq.u32 p_exp_zero, exp_biased, 0;
                setp.le.u32 p_tiny_sub, mantissa, 0x400000;
                and.pred p_tiny_sub, p_exp_zero, p_tiny_sub;
                @p_tiny_sub mov.u32 bump, 0;
                add.u32 result, exp_biased, bump;

                setp.gt.u32 p_ovf, result, 254;
                selp.u32 result, 254, result, p_ovf;
                selp.u32 $0, 0, result, p_zero;
            }
            """,
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ue8m0_to_inv_scale_fast(ue8m0_val: Uint32, *, loc=None, ip=None) -> Float32:
    """
    Convert UE8M0 to inverse scale using integer bit construction.

    Constructs a float32 with exponent = (254 - ue8m0) and zero mantissa,
    which is exactly 2^(127 - ue8m0). No SFU dependency.
    Returns 0 for ue8m0 == 0.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(ue8m0_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .s32 new_exp;
                .reg .b32 float_bits;
                .reg .pred p_zero;

                setp.eq.u32 p_zero, $1, 0;
                sub.s32 new_exp, 254, $1;
                max.s32 new_exp, new_exp, 0;
                shl.b32 float_bits, new_exp, 23;
                mov.b32 $0, float_bits;
                @p_zero mov.b32 $0, 0;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# FP8 Conversion with Scaling
# =============================================================================


@dsl_user_op
def half2_to_fp8x2_scaled(
    h2: Uint32, inv_scale: Float32, *, loc=None, ip=None
) -> Uint32:
    """Convert Half2 to 2 FP8 E4M3 values with scaling."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(h2).ir_value(loc=loc, ip=ip),
                Float32(inv_scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 h0, h1;
                .reg .f32 f0, f1;
                .reg .b16 fp8_pair;

                mov.b32 {h0, h1}, $1;
                cvt.f32.f16 f0, h0;
                cvt.f32.f16 f1, h1;
                mul.f32 f0, f0, $2;
                mul.f32 f1, f1, $2;
                // Saturate to +/-448 (E4M3 max) so inf/overflow -> max finite,
                // not NaN, matching torch's saturating float8_e4m3fn cast.
                min.f32 f0, f0, 0f43E00000;
                max.f32 f0, f0, 0fC3E00000;
                min.f32 f1, f1, 0f43E00000;
                max.f32 f1, f1, 0fC3E00000;
                cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;
                cvt.u32.u16 $0, fp8_pair;
            }
            """,
            "=r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bfloat2_to_fp8x2_scaled(
    bf2: Uint32, inv_scale: Float32, *, loc=None, ip=None
) -> Uint32:
    """Convert BFloat16x2 to 2 FP8 E4M3 values with scaling."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(bf2).ir_value(loc=loc, ip=ip),
                Float32(inv_scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo, hi;
                .reg .f32 f0, f1;
                .reg .b16 fp8_pair;

                and.b32 lo, $1, 0xFFFF;
                shr.b32 hi, $1, 16;
                shl.b32 lo, lo, 16;
                shl.b32 hi, hi, 16;
                mov.b32 f0, lo;
                mov.b32 f1, hi;
                mul.f32 f0, f0, $2;
                mul.f32 f1, f1, $2;
                // Saturate to +/-448 (E4M3 max) so inf/overflow -> max finite,
                // not NaN, matching torch's saturating float8_e4m3fn cast.
                min.f32 f0, f0, 0f43E00000;
                max.f32 f0, f0, 0fC3E00000;
                min.f32 f1, f1, 0f43E00000;
                max.f32 f1, f1, 0fC3E00000;
                cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;
                cvt.u32.u16 $0, fp8_pair;
            }
            """,
            "=r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def float2_to_fp8x2_scaled(
    f0_bits: Uint32, f1_bits: Uint32, inv_scale: Float32, *, loc=None, ip=None
) -> Uint32:
    """Convert 2 FP32 values (u32 bit patterns) to 2 FP8 E4M3 with scaling."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(f0_bits).ir_value(loc=loc, ip=ip),
                Uint32(f1_bits).ir_value(loc=loc, ip=ip),
                Float32(inv_scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 f0, f1;
                .reg .b16 fp8_pair;

                mov.b32 f0, $1;
                mov.b32 f1, $2;
                mul.f32 f0, f0, $3;
                mul.f32 f1, f1, $3;
                // Saturate to +/-448 (E4M3 max) so inf/overflow -> max finite,
                // not NaN, matching torch's saturating float8_e4m3fn cast.
                min.f32 f0, f0, 0f43E00000;
                max.f32 f0, f0, 0fC3E00000;
                min.f32 f1, f1, 0f43E00000;
                max.f32 f1, f1, 0fC3E00000;
                cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;
                cvt.u32.u16 $0, fp8_pair;
            }
            """,
            "=r,r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_fp8x8_to_u64(
    fp8_01: Uint32, fp8_23: Uint32, fp8_45: Uint32, fp8_67: Uint32, *, loc=None, ip=None
) -> Uint64:
    """Pack 8 FP8 values into a 64-bit value for vectorized store."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Uint32(fp8_01).ir_value(loc=loc, ip=ip),
                Uint32(fp8_23).ir_value(loc=loc, ip=ip),
                Uint32(fp8_45).ir_value(loc=loc, ip=ip),
                Uint32(fp8_67).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo, hi;
                .reg .b32 t01, t23, t45, t67;

                and.b32 t01, $1, 0xFFFF;
                and.b32 t23, $2, 0xFFFF;
                and.b32 t45, $3, 0xFFFF;
                and.b32 t67, $4, 0xFFFF;

                shl.b32 t23, t23, 16;
                or.b32 lo, t01, t23;

                shl.b32 t67, t67, 16;
                or.b32 hi, t45, t67;

                mov.b64 $0, {lo, hi};
            }
            """,
            "=l,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# E2M1 (FP4) Conversion for MXFP4
# =============================================================================


@dsl_user_op
def half2_to_float2_scaled(
    h2: Uint32, scale: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Convert Half2 to Float2 AND multiply by scale."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(h2).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            .reg .f32 f0, f1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.f32 $0, f0, $3;
            mul.f32 $1, f1, $3;
        }
        """,
        "=f,=f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )

    f0 = llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)
    f1 = llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)

    return Float32(f0), Float32(f1)


@dsl_user_op
def bfloat2_to_float2_scaled(
    bf2: Uint32, scale: Float32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Convert BFloat16x2 to Float2 AND multiply by scale."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip), Float32(scale).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            .reg .f32 f0, f1;
            and.b32 lo, $2, 0xFFFF;
            shr.b32 hi, $2, 16;
            shl.b32 lo, lo, 16;
            shl.b32 hi, hi, 16;
            mov.b32 f0, lo;
            mov.b32 f1, hi;
            mul.f32 $0, f0, $3;
            mul.f32 $1, f1, $3;
        }
        """,
        "=f,=f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )

    f0 = llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)
    f1 = llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)

    return Float32(f0), Float32(f1)


@dsl_user_op
def cvt_e2m1x8_f32(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """
    Convert eight float32 values to eight E2M1 (4-bit) values packed into uint32.

    Uses cvt.rn.satfinite.e2m1x2.f32 PTX instruction to convert pairs of f32
    to pairs of 4-bit E2M1 values, then packs all 8 values into a single u32.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
                Float32(v4).ir_value(loc=loc, ip=ip),
                Float32(v5).ir_value(loc=loc, ip=ip),
                Float32(v6).ir_value(loc=loc, ip=ip),
                Float32(v7).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b8 byte0, byte1, byte2, byte3;
                cvt.rn.satfinite.e2m1x2.f32 byte0, $2, $1;
                cvt.rn.satfinite.e2m1x2.f32 byte1, $4, $3;
                cvt.rn.satfinite.e2m1x2.f32 byte2, $6, $5;
                cvt.rn.satfinite.e2m1x2.f32 byte3, $8, $7;
                mov.b32 $0, {byte0, byte1, byte2, byte3};
            }
            """,
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


# =============================================================================
# Warp Shuffle for 4-Thread Reduction
# =============================================================================


@cute.jit
def shuffle_xor_f32(val: Float32, offset: int) -> Float32:
    """XOR shuffle for float32 values."""
    return cute.arch.shuffle_sync_bfly(val, offset=offset)


@cute.jit
def reduce_max_2threads(val: Float32) -> Float32:
    """Reduce max across 2 consecutive threads using 1 XOR shuffle."""
    from ..cute_dsl.fp4_common import fmax_f32

    other = shuffle_xor_f32(val, 1)
    val = fmax_f32(val, other)
    return val


@cute.jit
def reduce_max_4threads(val: Float32) -> Float32:
    """Reduce max across 4 consecutive threads using 2 XOR shuffles.

    Kept for backward compatibility with MXFP4 kernels.
    """
    from ..cute_dsl.fp4_common import fmax_f32

    other = shuffle_xor_f32(val, 1)
    val = fmax_f32(val, other)
    other = shuffle_xor_f32(val, 2)
    val = fmax_f32(val, other)
    return val


# =============================================================================
# Swizzled Index Computation (GPU-side)
# =============================================================================


@cute.jit
def compute_sf_index_swizzled_128x4_gpu(
    row_idx: Int32,
    col_idx: Int32,
    padded_cols: Int32,
) -> Int32:
    """Compute swizzled 128x4 scale factor index on GPU."""
    kColumnGroup0Size = Int32(4)
    kRowGroup0Size = Int32(32)
    kRowGroup1Size = Int32(128)

    columnIdxInGroup0 = col_idx % kColumnGroup0Size
    columnGroupIdx = col_idx // kColumnGroup0Size
    columnGroupStride = Int32(512)

    rowIdxInGroup0 = row_idx % kRowGroup0Size
    rowIdxInGroup1 = (row_idx % kRowGroup1Size) // kRowGroup0Size
    rowGroupIdx = row_idx // kRowGroup1Size

    rowGroup1Stride = Int32(4)
    rowGroup0Stride = Int32(16)
    rowGroupStride = kRowGroup1Size * padded_cols

    offset = (
        columnIdxInGroup0
        + columnGroupIdx * columnGroupStride
        + rowIdxInGroup0 * rowGroup0Stride
        + rowIdxInGroup1 * rowGroup1Stride
        + rowGroupIdx * rowGroupStride
    )

    return offset


@cute.jit
def compute_sf_index_swizzled_8x4_gpu(
    row_idx: Int32,
    col_idx: Int32,
    padded_cols: Int32,
) -> Int32:
    """Compute swizzled 8x4 scale factor index on GPU.

    Layout: [numMTiles, numKTiles, 8 (mTile), 4 (kTile)]
    Tile size: 32 elements (8 rows x 4 cols).
    """
    kMTileSize = Int32(8)
    kKTileSize = Int32(4)
    kTileElements = Int32(32)

    innerKIdx = col_idx % kKTileSize
    innerMIdx = row_idx % kMTileSize
    kTileIdx = col_idx // kKTileSize
    mTileIdx = row_idx // kMTileSize

    numKTiles = (padded_cols + kKTileSize - Int32(1)) // kKTileSize

    offset = (
        mTileIdx * (numKTiles * kTileElements)
        + kTileIdx * kTileElements
        + innerMIdx * kKTileSize
        + innerKIdx
    )

    return offset


@cute.jit
def compute_sf_index_linear_gpu(
    row_idx: Int32,
    col_idx: Int32,
    num_cols: Int32,
) -> Int32:
    """Compute linear (row-major) scale factor index on GPU."""
    return row_idx * num_cols + col_idx


# =============================================================================
# High-Level Helper Functions for MXFP8 Quantization
# =============================================================================


@cute.jit
def half2_max_abs_4(v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32) -> Uint32:
    """
    Compute max absolute value across 4 half2 values (8 FP16 elements).

    Uses tree reduction: 4 -> 2 -> 1 half2 values.
    Returns a half2 containing the max absolute value in both lanes.
    """
    abs0 = habs2(v0)
    abs1 = habs2(v1)
    abs2 = habs2(v2)
    abs3 = habs2(v3)
    max01 = hmax2(abs0, abs1)
    max23 = hmax2(abs2, abs3)
    return hmax2(max01, max23)


@cute.jit
def bfloat2_max_abs_4(v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32) -> Uint32:
    """
    Compute max absolute value across 4 bfloat2 values (8 BF16 elements).

    Uses tree reduction: 4 -> 2 -> 1 bfloat2 values.
    Returns a bfloat2 containing the max absolute value in both lanes.
    """
    abs0 = bfloat2_habs2(v0)
    abs1 = bfloat2_habs2(v1)
    abs2 = bfloat2_habs2(v2)
    abs3 = bfloat2_habs2(v3)
    max01 = bfloat2_hmax2(abs0, abs1)
    max23 = bfloat2_hmax2(abs2, abs3)
    return bfloat2_hmax2(max01, max23)


@cute.jit
def half2x4_to_fp8x8_packed(
    v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, inv_scale: Float32
) -> Uint64:
    """
    Convert 4 half2 values (8 FP16) to 8 FP8 E4M3 and pack into u64.

    Each half2 is converted to 2 FP8 values using the inverse scale,
    then all 8 FP8 values are packed into a single 64-bit value for
    efficient vectorized store.
    """
    fp8_01 = half2_to_fp8x2_scaled(v0, inv_scale)
    fp8_23 = half2_to_fp8x2_scaled(v1, inv_scale)
    fp8_45 = half2_to_fp8x2_scaled(v2, inv_scale)
    fp8_67 = half2_to_fp8x2_scaled(v3, inv_scale)
    return pack_fp8x8_to_u64(fp8_01, fp8_23, fp8_45, fp8_67)


@cute.jit
def bfloat2x4_to_fp8x8_packed(
    v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, inv_scale: Float32
) -> Uint64:
    """
    Convert 4 bfloat2 values (8 BF16) to 8 FP8 E4M3 and pack into u64.

    Each bfloat2 is converted to 2 FP8 values using the inverse scale,
    then all 8 FP8 values are packed into a single 64-bit value for
    efficient vectorized store.
    """
    fp8_01 = bfloat2_to_fp8x2_scaled(v0, inv_scale)
    fp8_23 = bfloat2_to_fp8x2_scaled(v1, inv_scale)
    fp8_45 = bfloat2_to_fp8x2_scaled(v2, inv_scale)
    fp8_67 = bfloat2_to_fp8x2_scaled(v3, inv_scale)
    return pack_fp8x8_to_u64(fp8_01, fp8_23, fp8_45, fp8_67)


@dsl_user_op
def ld_global_v8_u32(
    base_ptr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """Load 256 bits (8 x uint32) from global memory (sm_100+, 32B-aligned)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal(
            [T.i32(), T.i32(), T.i32(), T.i32(), T.i32(), T.i32(), T.i32(), T.i32()]
        ),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    vals = [llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip) for i in range(8)]
    return tuple(Uint32(v) for v in vals)


@dsl_user_op
def float4_max_abs_to_f32(
    v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
) -> Float32:
    """Max absolute value of 4 FP32 values given as u32 bit patterns."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(v0).ir_value(loc=loc, ip=ip),
                Uint32(v1).ir_value(loc=loc, ip=ip),
                Uint32(v2).ir_value(loc=loc, ip=ip),
                Uint32(v3).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 f0, f1, f2, f3;
                mov.b32 f0, $1;
                mov.b32 f1, $2;
                mov.b32 f2, $3;
                mov.b32 f3, $4;
                abs.f32 f0, f0;
                abs.f32 f1, f1;
                abs.f32 f2, f2;
                abs.f32 f3, f3;
                max.f32 f0, f0, f1;
                max.f32 f2, f2, f3;
                max.f32 $0, f0, f2;
            }
            """,
            "=f,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def float_max_abs_8(
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    v4: Uint32,
    v5: Uint32,
    v6: Uint32,
    v7: Uint32,
) -> Float32:
    """
    Compute max absolute value across 8 FP32 values (as u32 bit patterns).

    Unlike the half/bfloat16 variants there is no packed lane type, so the
    result is returned directly as Float32 (no *_reduce_to_f32 step needed).
    """
    from ..cute_dsl.fp4_common import fmax_f32

    max0123 = float4_max_abs_to_f32(v0, v1, v2, v3)
    max4567 = float4_max_abs_to_f32(v4, v5, v6, v7)
    return fmax_f32(max0123, max4567)


@cute.jit
def floatx8_to_fp8x8_packed(
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    v4: Uint32,
    v5: Uint32,
    v6: Uint32,
    v7: Uint32,
    inv_scale: Float32,
) -> Uint64:
    """
    Convert 8 FP32 values (as u32 bit patterns) to 8 FP8 E4M3 and pack into u64.

    Each pair is converted to 2 FP8 values using the inverse scale, then all
    8 FP8 values are packed into a single 64-bit value for vectorized store.
    """
    fp8_01 = float2_to_fp8x2_scaled(v0, v1, inv_scale)
    fp8_23 = float2_to_fp8x2_scaled(v2, v3, inv_scale)
    fp8_45 = float2_to_fp8x2_scaled(v4, v5, inv_scale)
    fp8_67 = float2_to_fp8x2_scaled(v6, v7, inv_scale)
    return pack_fp8x8_to_u64(fp8_01, fp8_23, fp8_45, fp8_67)


# =============================================================================
# MXFP4 High-Level Helper Functions
# =============================================================================


@cute.jit
def half2_max_abs_8(
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    v4: Uint32,
    v5: Uint32,
    v6: Uint32,
    v7: Uint32,
) -> Uint32:
    """
    Compute max absolute value across 8 half2 values (16 FP16 elements).

    Uses tree reduction: 8 -> 4 -> 2 -> 1 half2 values.
    Returns a half2 containing the max absolute value in both lanes.
    """
    abs0 = habs2(v0)
    abs1 = habs2(v1)
    abs2 = habs2(v2)
    abs3 = habs2(v3)
    abs4 = habs2(v4)
    abs5 = habs2(v5)
    abs6 = habs2(v6)
    abs7 = habs2(v7)

    max01 = hmax2(abs0, abs1)
    max23 = hmax2(abs2, abs3)
    max45 = hmax2(abs4, abs5)
    max67 = hmax2(abs6, abs7)

    max0123 = hmax2(max01, max23)
    max4567 = hmax2(max45, max67)

    return hmax2(max0123, max4567)


@cute.jit
def bfloat2_max_abs_8(
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    v4: Uint32,
    v5: Uint32,
    v6: Uint32,
    v7: Uint32,
) -> Uint32:
    """
    Compute max absolute value across 8 bfloat2 values (16 BF16 elements).

    Uses tree reduction: 8 -> 4 -> 2 -> 1 bfloat2 values.
    Returns a bfloat2 containing the max absolute value in both lanes.
    """
    abs0 = bfloat2_habs2(v0)
    abs1 = bfloat2_habs2(v1)
    abs2 = bfloat2_habs2(v2)
    abs3 = bfloat2_habs2(v3)
    abs4 = bfloat2_habs2(v4)
    abs5 = bfloat2_habs2(v5)
    abs6 = bfloat2_habs2(v6)
    abs7 = bfloat2_habs2(v7)

    max01 = bfloat2_hmax2(abs0, abs1)
    max23 = bfloat2_hmax2(abs2, abs3)
    max45 = bfloat2_hmax2(abs4, abs5)
    max67 = bfloat2_hmax2(abs6, abs7)

    max0123 = bfloat2_hmax2(max01, max23)
    max4567 = bfloat2_hmax2(max45, max67)

    return bfloat2_hmax2(max0123, max4567)


@cute.jit
def process_mxfp4_block_half(row_tensor, elem_base: Int32) -> tuple:
    """
    Process a 32-element MXFP4 block for half precision input.

    Loads 32 FP16 elements, computes the UE8M0 scale factor, converts to E2M1,
    and packs the result into two u64 values.

    Args:
        row_tensor: Row tensor slice (mInput[row_idx, None])
        elem_base: Starting element index

    Returns:
        (scale_ue8m0_u32, scale_ue8m0_u8, packed64_0, packed64_1):
        - scale_ue8m0_u32: Scale factor as Uint32 (for inv_scale computation)
        - scale_ue8m0_u8: Scale factor as Uint8 (for storage)
        - packed64_0, packed64_1: Two Uint64 containing 16 E2M1 values each
    """
    from cutlass import Uint8

    from ..cute_dsl.fp4_common import (
        get_ptr_as_int64,
        hmax2,
        ld_global_v4_u32,
        rcp_approx_ftz,
    )

    # Load 32 elements (4 x 128-bit = 16 half2 values)
    ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))
    ptr2 = get_ptr_as_int64(row_tensor, elem_base + Int32(16))
    ptr3 = get_ptr_as_int64(row_tensor, elem_base + Int32(24))

    h0, h1, h2, h3 = ld_global_v4_u32(ptr0)
    h4, h5, h6, h7 = ld_global_v4_u32(ptr1)
    h8, h9, h10, h11 = ld_global_v4_u32(ptr2)
    h12, h13, h14, h15 = ld_global_v4_u32(ptr3)

    # Compute max absolute value across 32 elements
    max_first = half2_max_abs_8(h0, h1, h2, h3, h4, h5, h6, h7)
    max_second = half2_max_abs_8(h8, h9, h10, h11, h12, h13, h14, h15)
    block_max_h2 = hmax2(max_first, max_second)
    block_max = hmax_reduce_to_f32(block_max_h2)

    # Compute UE8M0 scale factor (rcp_approx matches CUDA's rcp.approx.ftz(6.0f))
    normalized_max = block_max * rcp_approx_ftz(Float32(6.0))
    scale_ue8m0_u32 = float_to_ue8m0_fast(normalized_max)
    scale_ue8m0_u8 = scale_ue8m0_u32.to(Uint8)

    # Compute inverse scale and convert to E2M1 packed format
    inv_scale = ue8m0_to_inv_scale_fast(scale_ue8m0_u32)
    packed64_0, packed64_1 = half2x16_to_e2m1x32_packed(
        h0,
        h1,
        h2,
        h3,
        h4,
        h5,
        h6,
        h7,
        h8,
        h9,
        h10,
        h11,
        h12,
        h13,
        h14,
        h15,
        inv_scale,
    )

    return scale_ue8m0_u32, scale_ue8m0_u8, packed64_0, packed64_1


@cute.jit
def process_mxfp4_block_bfloat(row_tensor, elem_base: Int32) -> tuple:
    """
    Process a 32-element MXFP4 block for bfloat16 precision input.

    Loads 32 BF16 elements, computes the UE8M0 scale factor, converts to E2M1,
    and packs the result into two u64 values.

    Args:
        row_tensor: Row tensor slice (mInput[row_idx, None])
        elem_base: Starting element index

    Returns:
        (scale_ue8m0_u32, scale_ue8m0_u8, packed64_0, packed64_1):
        - scale_ue8m0_u32: Scale factor as Uint32 (for inv_scale computation)
        - scale_ue8m0_u8: Scale factor as Uint8 (for storage)
        - packed64_0, packed64_1: Two Uint64 containing 16 E2M1 values each
    """
    from cutlass import Uint8

    from ..cute_dsl.fp4_common import (
        bfloat2_hmax2,
        get_ptr_as_int64,
        ld_global_v4_u32,
        rcp_approx_ftz,
    )

    # Load 32 elements (4 x 128-bit = 16 bfloat2 values)
    ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))
    ptr2 = get_ptr_as_int64(row_tensor, elem_base + Int32(16))
    ptr3 = get_ptr_as_int64(row_tensor, elem_base + Int32(24))

    h0, h1, h2, h3 = ld_global_v4_u32(ptr0)
    h4, h5, h6, h7 = ld_global_v4_u32(ptr1)
    h8, h9, h10, h11 = ld_global_v4_u32(ptr2)
    h12, h13, h14, h15 = ld_global_v4_u32(ptr3)

    # Compute max absolute value across 32 elements
    max_first = bfloat2_max_abs_8(h0, h1, h2, h3, h4, h5, h6, h7)
    max_second = bfloat2_max_abs_8(h8, h9, h10, h11, h12, h13, h14, h15)
    block_max_h2 = bfloat2_hmax2(max_first, max_second)
    block_max = bfloat2_hmax_reduce_to_f32(block_max_h2)

    # Compute UE8M0 scale factor (rcp_approx matches CUDA's rcp.approx.ftz(6.0f))
    normalized_max = block_max * rcp_approx_ftz(Float32(6.0))
    scale_ue8m0_u32 = float_to_ue8m0_fast(normalized_max)
    scale_ue8m0_u8 = scale_ue8m0_u32.to(Uint8)

    # Compute inverse scale and convert to E2M1 packed format
    inv_scale = ue8m0_to_inv_scale_fast(scale_ue8m0_u32)
    packed64_0, packed64_1 = bfloat2x16_to_e2m1x32_packed(
        h0,
        h1,
        h2,
        h3,
        h4,
        h5,
        h6,
        h7,
        h8,
        h9,
        h10,
        h11,
        h12,
        h13,
        h14,
        h15,
        inv_scale,
    )

    return scale_ue8m0_u32, scale_ue8m0_u8, packed64_0, packed64_1


@cute.jit
def ld_32_elements(row_tensor, elem_base: Int32) -> tuple:
    """
    Load 32 elements (16 half2/bfloat2 values) from a row tensor.

    This loads 4 x 128-bit vectors (4 x v4_u32) starting at elem_base.

    Args:
        row_tensor: Row tensor slice (mInput[row_idx, None])
        elem_base: Starting element index

    Returns:
        Tuple of 16 Uint32 values (h0-h15), each containing 2 fp16/bf16 elements
    """
    from ..cute_dsl.fp4_common import get_ptr_as_int64, ld_global_v4_u32

    ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))
    ptr2 = get_ptr_as_int64(row_tensor, elem_base + Int32(16))
    ptr3 = get_ptr_as_int64(row_tensor, elem_base + Int32(24))

    h0, h1, h2, h3 = ld_global_v4_u32(ptr0)  # Elements 0-7
    h4, h5, h6, h7 = ld_global_v4_u32(ptr1)  # Elements 8-15
    h8, h9, h10, h11 = ld_global_v4_u32(ptr2)  # Elements 16-23
    h12, h13, h14, h15 = ld_global_v4_u32(ptr3)  # Elements 24-31

    return h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15


@cute.jit
def half2x16_to_e2m1x32_packed(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    h8: Uint32,
    h9: Uint32,
    h10: Uint32,
    h11: Uint32,
    h12: Uint32,
    h13: Uint32,
    h14: Uint32,
    h15: Uint32,
    inv_scale: Float32,
) -> tuple:
    """
    Convert 16 half2 values (32 FP16) to 32 E2M1 and pack into two u64.

    Each half2 is converted to 2 float32 values using inv_scale,
    then groups of 8 floats are converted to 8 E2M1 values packed into u32,
    and finally combined into two u64 values for vectorized store.

    Returns:
        (packed64_0, packed64_1): Two Uint64 containing 16 E2M1 values each
    """
    # Scale and convert each half2 to 2 float32
    s0, s1 = half2_to_float2_scaled(h0, inv_scale)
    s2, s3 = half2_to_float2_scaled(h1, inv_scale)
    s4, s5 = half2_to_float2_scaled(h2, inv_scale)
    s6, s7 = half2_to_float2_scaled(h3, inv_scale)
    s8, s9 = half2_to_float2_scaled(h4, inv_scale)
    s10, s11 = half2_to_float2_scaled(h5, inv_scale)
    s12, s13 = half2_to_float2_scaled(h6, inv_scale)
    s14, s15 = half2_to_float2_scaled(h7, inv_scale)
    s16, s17 = half2_to_float2_scaled(h8, inv_scale)
    s18, s19 = half2_to_float2_scaled(h9, inv_scale)
    s20, s21 = half2_to_float2_scaled(h10, inv_scale)
    s22, s23 = half2_to_float2_scaled(h11, inv_scale)
    s24, s25 = half2_to_float2_scaled(h12, inv_scale)
    s26, s27 = half2_to_float2_scaled(h13, inv_scale)
    s28, s29 = half2_to_float2_scaled(h14, inv_scale)
    s30, s31 = half2_to_float2_scaled(h15, inv_scale)

    # Convert to E2M1 (4 x 8 floats -> 4 x uint32)
    packed0 = cvt_e2m1x8_f32(s0, s1, s2, s3, s4, s5, s6, s7)
    packed1 = cvt_e2m1x8_f32(s8, s9, s10, s11, s12, s13, s14, s15)
    packed2 = cvt_e2m1x8_f32(s16, s17, s18, s19, s20, s21, s22, s23)
    packed3 = cvt_e2m1x8_f32(s24, s25, s26, s27, s28, s29, s30, s31)

    # Pack into 2 x 64-bit values
    packed64_0 = (Uint64(packed1) << Uint64(32)) | Uint64(packed0)
    packed64_1 = (Uint64(packed3) << Uint64(32)) | Uint64(packed2)

    return packed64_0, packed64_1


@cute.jit
def bfloat2x16_to_e2m1x32_packed(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    h8: Uint32,
    h9: Uint32,
    h10: Uint32,
    h11: Uint32,
    h12: Uint32,
    h13: Uint32,
    h14: Uint32,
    h15: Uint32,
    inv_scale: Float32,
) -> tuple:
    """
    Convert 16 bfloat2 values (32 BF16) to 32 E2M1 and pack into two u64.

    Each bfloat2 is converted to 2 float32 values using inv_scale,
    then groups of 8 floats are converted to 8 E2M1 values packed into u32,
    and finally combined into two u64 values for vectorized store.

    Returns:
        (packed64_0, packed64_1): Two Uint64 containing 16 E2M1 values each
    """
    # Scale and convert each bfloat2 to 2 float32
    s0, s1 = bfloat2_to_float2_scaled(h0, inv_scale)
    s2, s3 = bfloat2_to_float2_scaled(h1, inv_scale)
    s4, s5 = bfloat2_to_float2_scaled(h2, inv_scale)
    s6, s7 = bfloat2_to_float2_scaled(h3, inv_scale)
    s8, s9 = bfloat2_to_float2_scaled(h4, inv_scale)
    s10, s11 = bfloat2_to_float2_scaled(h5, inv_scale)
    s12, s13 = bfloat2_to_float2_scaled(h6, inv_scale)
    s14, s15 = bfloat2_to_float2_scaled(h7, inv_scale)
    s16, s17 = bfloat2_to_float2_scaled(h8, inv_scale)
    s18, s19 = bfloat2_to_float2_scaled(h9, inv_scale)
    s20, s21 = bfloat2_to_float2_scaled(h10, inv_scale)
    s22, s23 = bfloat2_to_float2_scaled(h11, inv_scale)
    s24, s25 = bfloat2_to_float2_scaled(h12, inv_scale)
    s26, s27 = bfloat2_to_float2_scaled(h13, inv_scale)
    s28, s29 = bfloat2_to_float2_scaled(h14, inv_scale)
    s30, s31 = bfloat2_to_float2_scaled(h15, inv_scale)

    # Convert to E2M1 (4 x 8 floats -> 4 x uint32)
    packed0 = cvt_e2m1x8_f32(s0, s1, s2, s3, s4, s5, s6, s7)
    packed1 = cvt_e2m1x8_f32(s8, s9, s10, s11, s12, s13, s14, s15)
    packed2 = cvt_e2m1x8_f32(s16, s17, s18, s19, s20, s21, s22, s23)
    packed3 = cvt_e2m1x8_f32(s24, s25, s26, s27, s28, s29, s30, s31)

    # Pack into 2 x 64-bit values
    packed64_0 = (Uint64(packed1) << Uint64(32)) | Uint64(packed0)
    packed64_1 = (Uint64(packed3) << Uint64(32)) | Uint64(packed2)

    return packed64_0, packed64_1


# =============================================================================
# NVFP4 High-Level Helper Functions (sf_vec_size=16, E4M3 scale factors)
# =============================================================================


@cute.jit
def half2x8_to_e2m1x16_packed(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    inv_scale: Float32,
) -> Uint64:
    """
    Convert 8 half2 values (16 FP16) to 16 E2M1 and pack into u64.

    Returns:
        Uint64 containing 16 E2M1 values (8 bytes)
    """
    s0, s1 = half2_to_float2_scaled(h0, inv_scale)
    s2, s3 = half2_to_float2_scaled(h1, inv_scale)
    s4, s5 = half2_to_float2_scaled(h2, inv_scale)
    s6, s7 = half2_to_float2_scaled(h3, inv_scale)
    s8, s9 = half2_to_float2_scaled(h4, inv_scale)
    s10, s11 = half2_to_float2_scaled(h5, inv_scale)
    s12, s13 = half2_to_float2_scaled(h6, inv_scale)
    s14, s15 = half2_to_float2_scaled(h7, inv_scale)

    packed_lo = cvt_e2m1x8_f32(s0, s1, s2, s3, s4, s5, s6, s7)
    packed_hi = cvt_e2m1x8_f32(s8, s9, s10, s11, s12, s13, s14, s15)

    return (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)


@cute.jit
def bfloat2x8_to_e2m1x16_packed(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    inv_scale: Float32,
) -> Uint64:
    """
    Convert 8 bfloat2 values (16 BF16) to 16 E2M1 and pack into u64.

    Returns:
        Uint64 containing 16 E2M1 values (8 bytes)
    """
    s0, s1 = bfloat2_to_float2_scaled(h0, inv_scale)
    s2, s3 = bfloat2_to_float2_scaled(h1, inv_scale)
    s4, s5 = bfloat2_to_float2_scaled(h2, inv_scale)
    s6, s7 = bfloat2_to_float2_scaled(h3, inv_scale)
    s8, s9 = bfloat2_to_float2_scaled(h4, inv_scale)
    s10, s11 = bfloat2_to_float2_scaled(h5, inv_scale)
    s12, s13 = bfloat2_to_float2_scaled(h6, inv_scale)
    s14, s15 = bfloat2_to_float2_scaled(h7, inv_scale)

    packed_lo = cvt_e2m1x8_f32(s0, s1, s2, s3, s4, s5, s6, s7)
    packed_hi = cvt_e2m1x8_f32(s8, s9, s10, s11, s12, s13, s14, s15)

    return (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)


@cute.jit
def _half2x8_to_f32x16(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
) -> tuple:
    one = Float32(1.0)
    x0, x1 = half2_to_float2_scaled(h0, one)
    x2, x3 = half2_to_float2_scaled(h1, one)
    x4, x5 = half2_to_float2_scaled(h2, one)
    x6, x7 = half2_to_float2_scaled(h3, one)
    x8, x9 = half2_to_float2_scaled(h4, one)
    x10, x11 = half2_to_float2_scaled(h5, one)
    x12, x13 = half2_to_float2_scaled(h6, one)
    x14, x15 = half2_to_float2_scaled(h7, one)
    return (
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
    )


@dsl_user_op
def _bfloat2_to_f32x2(bf2: Uint32, *, loc=None, ip=None) -> tuple:
    """Convert BFloat16x2 to Float32x2 without a redundant scale multiply."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _bfloat2x8_to_f32x16(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
) -> tuple:
    x0, x1 = _bfloat2_to_f32x2(h0)
    x2, x3 = _bfloat2_to_f32x2(h1)
    x4, x5 = _bfloat2_to_f32x2(h2)
    x6, x7 = _bfloat2_to_f32x2(h3)
    x8, x9 = _bfloat2_to_f32x2(h4)
    x10, x11 = _bfloat2_to_f32x2(h5)
    x12, x13 = _bfloat2_to_f32x2(h6)
    x14, x15 = _bfloat2_to_f32x2(h7)
    return (
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        x6,
        x7,
        x8,
        x9,
        x10,
        x11,
        x12,
        x13,
        x14,
        x15,
    )


@cute.jit
def _scale_f32x16(
    values: tuple,
    scale: Float32,
    disable_fp4_quant_fast_math: bool,
    use_f32x2: bool = False,
) -> tuple:
    from ..cute_dsl.fp4_common import fmul_rn

    if cutlass.const_expr(use_f32x2):
        s2 = (scale, scale)
        out = []
        for i in cutlass.range_constexpr(0, 16, 2):
            p0, p1 = cute.arch.mul_packed_f32x2(
                (values[i], values[i + 1]), s2, rnd="rn"
            )
            out.append(p0)
            out.append(p1)
        return tuple(out)
    if cutlass.const_expr(disable_fp4_quant_fast_math):
        return (
            fmul_rn(values[0], scale),
            fmul_rn(values[1], scale),
            fmul_rn(values[2], scale),
            fmul_rn(values[3], scale),
            fmul_rn(values[4], scale),
            fmul_rn(values[5], scale),
            fmul_rn(values[6], scale),
            fmul_rn(values[7], scale),
            fmul_rn(values[8], scale),
            fmul_rn(values[9], scale),
            fmul_rn(values[10], scale),
            fmul_rn(values[11], scale),
            fmul_rn(values[12], scale),
            fmul_rn(values[13], scale),
            fmul_rn(values[14], scale),
            fmul_rn(values[15], scale),
        )
    else:
        return (
            values[0] * scale,
            values[1] * scale,
            values[2] * scale,
            values[3] * scale,
            values[4] * scale,
            values[5] * scale,
            values[6] * scale,
            values[7] * scale,
            values[8] * scale,
            values[9] * scale,
            values[10] * scale,
            values[11] * scale,
            values[12] * scale,
            values[13] * scale,
            values[14] * scale,
            values[15] * scale,
        )


@cute.jit
def _pack_f32x16_to_e2m1(values: tuple) -> tuple:
    packed_lo = cvt_e2m1x8_f32(
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
    )
    packed_hi = cvt_e2m1x8_f32(
        values[8],
        values[9],
        values[10],
        values[11],
        values[12],
        values[13],
        values[14],
        values[15],
    )
    packed64 = (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)
    return packed_lo, packed_hi, packed64


@dsl_user_op
def _e2m1x2_to_f32x2(byte_val: Uint32, *, loc=None, ip=None) -> tuple:
    """Decode one packed E2M1x2 byte to FP32 values."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(byte_val).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b8 byte0, byte1, byte2, byte3;
            .reg .b32 h2;
            .reg .b16 lo, hi;
            .reg .b32 code_lo, code_hi;
            .reg .b32 bits_lo, bits_hi;
            .reg .f32 f_lo, f_hi;
            .reg .pred negzero_lo, negzero_hi;

            mov.b32 {byte0, byte1, byte2, byte3}, $2;
            cvt.rn.f16x2.e2m1x2 h2, byte0;
            mov.b32 {lo, hi}, h2;
            cvt.f32.f16 f_lo, lo;
            cvt.f32.f16 f_hi, hi;
            mov.b32 bits_lo, f_lo;
            mov.b32 bits_hi, f_hi;

            and.b32 code_lo, $2, 0xF;
            shr.u32 code_hi, $2, 4;
            and.b32 code_hi, code_hi, 0xF;
            setp.eq.u32 negzero_lo, code_lo, 0x8;
            setp.eq.u32 negzero_hi, code_hi, 0x8;
            selp.u32 bits_lo, 0x80000000, bits_lo, negzero_lo;
            selp.u32 bits_hi, 0x80000000, bits_hi, negzero_hi;

            mov.b32 $0, bits_lo;
            mov.b32 $1, bits_hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _decode_e2m1x16_to_f32(packed_lo: Uint32, packed_hi: Uint32) -> tuple:
    q0, q1 = _e2m1x2_to_f32x2(packed_lo)
    q2, q3 = _e2m1x2_to_f32x2(packed_lo >> Uint32(8))
    q4, q5 = _e2m1x2_to_f32x2(packed_lo >> Uint32(16))
    q6, q7 = _e2m1x2_to_f32x2(packed_lo >> Uint32(24))
    q8, q9 = _e2m1x2_to_f32x2(packed_hi)
    q10, q11 = _e2m1x2_to_f32x2(packed_hi >> Uint32(8))
    q12, q13 = _e2m1x2_to_f32x2(packed_hi >> Uint32(16))
    q14, q15 = _e2m1x2_to_f32x2(packed_hi >> Uint32(24))
    return (
        q0,
        q1,
        q2,
        q3,
        q4,
        q5,
        q6,
        q7,
        q8,
        q9,
        q10,
        q11,
        q12,
        q13,
        q14,
        q15,
    )


@cute.jit
def _e2m1_code_at(packed_lo: Uint32, packed_hi: Uint32, idx: int) -> Uint32:
    if cutlass.const_expr(idx < 8):
        code = packed_lo >> Uint32(4 * idx)
    else:
        code = packed_hi >> Uint32(4 * (idx - 8))
    return code & Uint32(0xF)


@cute.jit
def _nvfp4_4over6_dequant_abs_value(
    value: Float32,
    scale: Float32,
    row_amax: Float32,
    denom: Float32,
    global_decode_scale: Float32,
) -> Float32:
    from ..cute_dsl.fp4_common import fdiv_rn, fmul_rn

    dequant = fmul_rn(fmul_rn(value, scale), global_decode_scale)
    if row_amax > Float32(0.0):
        dequant = fdiv_rn(fmul_rn(fmul_rn(value, scale), row_amax), denom)
    return dequant


@cute.jit
def _nvfp4_4over6_dequant_abs_values(
    scale: Float32,
    row_amax: Float32,
    denom: Float32,
    global_decode_scale: Float32,
) -> tuple:
    return (
        Float32(0.0),
        _nvfp4_4over6_dequant_abs_value(
            Float32(0.5), scale, row_amax, denom, global_decode_scale
        ),
        _nvfp4_4over6_dequant_abs_value(
            Float32(1.0), scale, row_amax, denom, global_decode_scale
        ),
        _nvfp4_4over6_dequant_abs_value(
            Float32(1.5), scale, row_amax, denom, global_decode_scale
        ),
        _nvfp4_4over6_dequant_abs_value(
            Float32(2.0), scale, row_amax, denom, global_decode_scale
        ),
        _nvfp4_4over6_dequant_abs_value(
            Float32(3.0), scale, row_amax, denom, global_decode_scale
        ),
        _nvfp4_4over6_dequant_abs_value(
            Float32(4.0), scale, row_amax, denom, global_decode_scale
        ),
        _nvfp4_4over6_dequant_abs_value(
            Float32(6.0), scale, row_amax, denom, global_decode_scale
        ),
    )


@cute.jit
def _nvfp4_4over6_dequant_from_code(code: Uint32, dequant_abs: tuple) -> Float32:
    magnitude = code & Uint32(0x7)
    dequant = Float32(0.0)
    if magnitude == Uint32(1):
        dequant = dequant_abs[1]
    elif magnitude == Uint32(2):
        dequant = dequant_abs[2]
    elif magnitude == Uint32(3):
        dequant = dequant_abs[3]
    elif magnitude == Uint32(4):
        dequant = dequant_abs[4]
    elif magnitude == Uint32(5):
        dequant = dequant_abs[5]
    elif magnitude == Uint32(6):
        dequant = dequant_abs[6]
    elif magnitude == Uint32(7):
        dequant = dequant_abs[7]

    if (code & Uint32(0x8)) != Uint32(0):
        dequant = -dequant
    return dequant


@cute.jit
def _nvfp4_4over6_error_strict_from_packed(
    original: tuple,
    packed_lo: Uint32,
    packed_hi: Uint32,
    scale: Float32,
    row_amax: Float32,
    global_decode_scale: Float32,
    nvfp4_4over6_config: NVFP44Over6Config,
) -> Float32:
    from ..cute_dsl.fp4_common import (
        fadd_rn,
        fabs_f32,
        fmul_rn,
        fsub_rn,
    )

    err = Float32(0.0)
    denom = Float32(6.0 * nvfp4_4over6_config.e4m3_max)
    dequant_abs = _nvfp4_4over6_dequant_abs_values(
        scale, row_amax, denom, global_decode_scale
    )
    for i in cutlass.range_constexpr(16):
        code = _e2m1_code_at(packed_lo, packed_hi, i)
        dequant = _nvfp4_4over6_dequant_from_code(code, dequant_abs)
        diff = fsub_rn(dequant, original[i])
        if cutlass.const_expr(nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MSE):
            term = fmul_rn(diff, diff)
        elif cutlass.const_expr(nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MAE):
            term = fabs_f32(diff)
        else:
            raise ValueError("Unsupported NVFP4 4over6 error mode.")
        err = fadd_rn(err, term)
    return err


@cute.jit
def _nvfp4_standard_quant_from_amax(
    block_max: Float32, global_scale: Float32, disable_fp4_quant_fast_math: bool
) -> tuple:
    from cutlass import Uint8

    from ..cute_dsl.fp4_common import (
        cvt_f32_to_e4m3,
        nvfp4_compute_output_scale,
        nvfp4_compute_output_scale_rn,
        nvfp4_scale_from_amax_rn,
        rcp_approx_ftz,
    )

    if cutlass.const_expr(disable_fp4_quant_fast_math):
        scale_float = nvfp4_scale_from_amax_rn(block_max, global_scale)
    else:
        fp4_max_rcp = rcp_approx_ftz(Float32(6.0))
        scale_float = global_scale * (block_max * fp4_max_rcp)
    scale_fp8_u32 = cvt_f32_to_e4m3(scale_float)
    scale_fp8 = Uint8(scale_fp8_u32 & Uint32(0xFF))

    if cutlass.const_expr(disable_fp4_quant_fast_math):
        output_scale = nvfp4_compute_output_scale_rn(
            scale_fp8_u32, global_scale, block_max
        )
    else:
        output_scale = nvfp4_compute_output_scale(scale_fp8_u32, global_scale)
    return scale_fp8, output_scale


@dsl_user_op
def _e4m3_to_f32_and_scale_h2(scale_fp8: Uint32, *, loc=None, ip=None) -> tuple:
    """Decode one E4M3 scale byte to both FP32 and broadcasted FP16x2."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.i32()]),
        [Uint32(scale_fp8).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 fp8_pair, scale_h, unused_h;
            .reg .b32 scale_h2;
            cvt.u16.u32 fp8_pair, $2;
            cvt.rn.f16x2.e4m3x2 scale_h2, fp8_pair;
            mov.b32 {scale_h, unused_h}, scale_h2;
            cvt.f32.f16 $0, scale_h;
            mov.b32 $1, {scale_h, scale_h};
        }
        """,
        "=f,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _decode_e2m1x8_with_scale_h2_to_f32x8(
    packed_word: Uint32, scale_h2: Uint32, *, loc=None, ip=None
) -> tuple:
    """Decode 8 packed E2M1 values multiplied by a broadcasted FP16x2 scale."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [
            Uint32(packed_word).ir_value(loc=loc, ip=ip),
            Uint32(scale_h2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 q0, q1, q2, q3;
            .reg .b32 p0, p1, p2, p3;
            .reg .b16 l0, h0, l1, h1, l2, h2, l3, h3;

            mov.b32 {b0, b1, b2, b3}, $8;
            cvt.rn.f16x2.e2m1x2 q0, b0;
            cvt.rn.f16x2.e2m1x2 q1, b1;
            cvt.rn.f16x2.e2m1x2 q2, b2;
            cvt.rn.f16x2.e2m1x2 q3, b3;
            mul.rn.f16x2 p0, q0, $9;
            mul.rn.f16x2 p1, q1, $9;
            mul.rn.f16x2 p2, q2, $9;
            mul.rn.f16x2 p3, q3, $9;
            mov.b32 {l0, h0}, p0;
            mov.b32 {l1, h1}, p1;
            mov.b32 {l2, h2}, p2;
            mov.b32 {l3, h3}, p3;
            cvt.f32.f16 $0, l0;
            cvt.f32.f16 $1, h0;
            cvt.f32.f16 $2, l1;
            cvt.f32.f16 $3, h1;
            cvt.f32.f16 $4, l2;
            cvt.f32.f16 $5, h2;
            cvt.f32.f16 $6, l3;
            cvt.f32.f16 $7, h3;
        }
        """,
        "=f,=f,=f,=f,=f,=f,=f,=f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@cute.jit
def _nvfp4_4over6_fp16_errors_interleaved(
    values: tuple,
    global_scale: Float32,
    packed4_lo: Uint32,
    packed4_hi: Uint32,
    scale4_h2: Uint32,
    packed6_lo: Uint32,
    packed6_hi: Uint32,
    scale6_h2: Uint32,
    nvfp4_4over6_config: NVFP44Over6Config,
    use_f32x2: bool = False,
) -> tuple:
    """Compute 4over6 candidate errors in exact IEEE-754 order with low register pressure."""
    from ..cute_dsl.fp4_common import (
        fadd_rn,
        fabs_f32,
        fmul_rn,
        fsub_rn,
    )

    err4 = Float32(0.0)
    err6 = Float32(0.0)
    if cutlass.const_expr(use_f32x2):
        # Compute -orig once per pair via SM100 packed f32x2 so d = c + (-orig)
        # uses add.rn.f32x2, and evaluate candidate 4 before candidate 6 to
        # halve live decoded FP32 registers (16 vs 32).
        neg_gs = -global_scale
        neg_gs2 = (neg_gs, neg_gs)
        neg_orig = []
        for i in cutlass.range_constexpr(0, 16, 2):
            n0, n1 = cute.arch.mul_packed_f32x2(
                (values[i], values[i + 1]), neg_gs2, rnd="rn"
            )
            neg_orig.append(n0)
            neg_orig.append(n1)
        for cand in cutlass.range_constexpr(2):
            p_lo = packed4_lo if cand == 0 else packed6_lo
            p_hi = packed4_hi if cand == 0 else packed6_hi
            s_h2 = scale4_h2 if cand == 0 else scale6_h2
            err = Float32(0.0)
            for half in cutlass.range_constexpr(2):
                c = _decode_e2m1x8_with_scale_h2_to_f32x8(
                    p_lo if half == 0 else p_hi, s_h2
                )
                base = half * 8
                for i in cutlass.range_constexpr(0, 8, 2):
                    d0, d1 = cute.arch.add_packed_f32x2(
                        (c[i], c[i + 1]),
                        (neg_orig[base + i], neg_orig[base + i + 1]),
                        rnd="rn",
                    )
                    if cutlass.const_expr(
                        nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MSE
                    ):
                        t0, t1 = cute.arch.mul_packed_f32x2(
                            (d0, d1), (d0, d1), rnd="rn"
                        )
                    elif cutlass.const_expr(
                        nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MAE
                    ):
                        t0 = fabs_f32(d0)
                        t1 = fabs_f32(d1)
                    else:
                        raise ValueError("Unsupported NVFP4 4over6 fp16 error mode.")
                    err = fadd_rn(err, t0)
                    err = fadd_rn(err, t1)
            if cutlass.const_expr(cand == 0):
                err4 = err
            else:
                err6 = err
        return err4, err6
    c4_lo = _decode_e2m1x8_with_scale_h2_to_f32x8(packed4_lo, scale4_h2)
    c6_lo = _decode_e2m1x8_with_scale_h2_to_f32x8(packed6_lo, scale6_h2)
    for i in cutlass.range_constexpr(8):
        orig = fmul_rn(values[i], global_scale)
        d4 = fsub_rn(c4_lo[i], orig)
        d6 = fsub_rn(c6_lo[i], orig)
        if cutlass.const_expr(nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MSE):
            t4 = fmul_rn(d4, d4)
            t6 = fmul_rn(d6, d6)
        elif cutlass.const_expr(nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MAE):
            t4 = fabs_f32(d4)
            t6 = fabs_f32(d6)
        else:
            raise ValueError("Unsupported NVFP4 4over6 fp16 error mode.")
        err4 = fadd_rn(err4, t4)
        err6 = fadd_rn(err6, t6)
    c4_hi = _decode_e2m1x8_with_scale_h2_to_f32x8(packed4_hi, scale4_h2)
    c6_hi = _decode_e2m1x8_with_scale_h2_to_f32x8(packed6_hi, scale6_h2)
    for i in cutlass.range_constexpr(8):
        orig = fmul_rn(values[8 + i], global_scale)
        d4 = fsub_rn(c4_hi[i], orig)
        d6 = fsub_rn(c6_hi[i], orig)
        if cutlass.const_expr(nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MSE):
            t4 = fmul_rn(d4, d4)
            t6 = fmul_rn(d6, d6)
        elif cutlass.const_expr(nvfp4_4over6_config.err_mode == NVFP44Over6ErrMode.MAE):
            t4 = fabs_f32(d4)
            t6 = fabs_f32(d6)
        else:
            raise ValueError("Unsupported NVFP4 4over6 fp16 error mode.")
        err4 = fadd_rn(err4, t4)
        err6 = fadd_rn(err6, t6)
    return err4, err6


@cute.jit
def _nvfp4_4over6_quant_from_values(
    values: tuple,
    block_max: Float32,
    global_scale: Float32,
    row_amax: Float32,
    disable_fp4_quant_fast_math: bool,
    nvfp4_4over6_config: NVFP44Over6Config,
    global_decode_scale: Float32 | None = None,
    use_f32x2: bool = False,
) -> tuple:
    from cutlass import Uint8

    from ..cute_dsl.fp4_common import (
        cvt_f32_to_e4m3,
        fdiv_rn,
        fmin_f32,
        fmul_rn,
        rcp_approx_ftz,
    )

    scale_fp8 = Uint8(0)
    packed64 = Uint64(0)
    if block_max != Float32(0.0):
        if cutlass.const_expr(disable_fp4_quant_fast_math):
            sf6_high_precision = fmul_rn(fdiv_rn(block_max, Float32(6.0)), global_scale)
            sf4_high_precision = fmul_rn(sf6_high_precision, Float32(1.5))
        else:
            sf6_high_precision = global_scale * (
                block_max * rcp_approx_ftz(Float32(6.0))
            )
            sf4_high_precision = sf6_high_precision * Float32(1.5)

        scale4_u32 = cvt_f32_to_e4m3(sf4_high_precision)
        scale6_u32 = cvt_f32_to_e4m3(sf6_high_precision)
        scale4, scale4_h2 = _e4m3_to_f32_and_scale_h2(scale4_u32)
        scale6, scale6_h2 = _e4m3_to_f32_and_scale_h2(scale6_u32)

        if cutlass.const_expr(disable_fp4_quant_fast_math):
            if cutlass.const_expr(global_decode_scale is not None):
                output_global_decode_scale = global_decode_scale
            else:
                output_global_decode_scale = fdiv_rn(Float32(1.0), global_scale)
            output_scale4 = fmin_f32(
                fdiv_rn(Float32(1.0), fmul_rn(scale4, output_global_decode_scale)),
                Float32(FLOAT32_MAX),
            )
            output_scale6 = fmin_f32(
                fdiv_rn(Float32(1.0), fmul_rn(scale6, output_global_decode_scale)),
                Float32(FLOAT32_MAX),
            )
        else:
            if cutlass.const_expr(global_decode_scale is not None):
                output_global_decode_scale = global_decode_scale
            else:
                output_global_decode_scale = rcp_approx_ftz(global_scale)
            output_scale4 = rcp_approx_ftz(scale4 * output_global_decode_scale)
            output_scale6 = rcp_approx_ftz(scale6 * output_global_decode_scale)

        scaled4 = _scale_f32x16(
            values, output_scale4, disable_fp4_quant_fast_math, use_f32x2=use_f32x2
        )
        packed4_lo, packed4_hi, packed4 = _pack_f32x16_to_e2m1(scaled4)
        scaled6 = _scale_f32x16(
            values, output_scale6, disable_fp4_quant_fast_math, use_f32x2=use_f32x2
        )
        packed6_lo, packed6_hi, packed6 = _pack_f32x16_to_e2m1(scaled6)

        if cutlass.const_expr(nvfp4_4over6_config.err_use_fast_math):
            err4, err6 = _nvfp4_4over6_fp16_errors_interleaved(
                values,
                global_scale,
                packed4_lo,
                packed4_hi,
                scale4_h2,
                packed6_lo,
                packed6_hi,
                scale6_h2,
                nvfp4_4over6_config,
                use_f32x2=use_f32x2,
            )
        else:
            err4 = _nvfp4_4over6_error_strict_from_packed(
                values,
                packed4_lo,
                packed4_hi,
                scale4,
                row_amax,
                output_global_decode_scale,
                nvfp4_4over6_config,
            )
            err6 = _nvfp4_4over6_error_strict_from_packed(
                values,
                packed6_lo,
                packed6_hi,
                scale6,
                row_amax,
                output_global_decode_scale,
                nvfp4_4over6_config,
            )

        scale_fp8 = Uint8(scale6_u32 & Uint32(0xFF))
        packed64 = packed6
        if err4 < err6:
            scale_fp8 = Uint8(scale4_u32 & Uint32(0xFF))
            packed64 = packed4

    return scale_fp8, packed64


@cute.jit
def _silu_f32(g: Float32) -> Float32:
    """Compute SiLU in FP32 using the CUDA-compatible fast exponential."""
    from ..cute_dsl.fp4_common import fdiv_rn

    denom = Float32(1.0) + cute.math.exp(-g, fastmath=True)
    return fdiv_rn(g, denom)


@cute.jit
def _silu_and_mul_half2(gate_h2: Uint32, up_h2: Uint32) -> Uint32:
    """Compute silu(gate) * up for one half2 pair, returned as a half2."""
    from ..cute_dsl.fp4_common import cvt_f32x2_to_half2

    g0, g1 = half2_to_float2_scaled(gate_h2, Float32(1.0))
    u0, u1 = half2_to_float2_scaled(up_h2, Float32(1.0))
    a0 = _silu_f32(g0) * u0
    a1 = _silu_f32(g1) * u1
    return cvt_f32x2_to_half2(a0, a1)


@cute.jit
def _silu_and_mul_bfloat2(gate_h2: Uint32, up_h2: Uint32) -> Uint32:
    """Compute silu(gate) * up for one bfloat2 pair, returned as a bfloat2."""
    from ..cute_dsl.fp4_common import cvt_f32x2_to_bfloat2

    g0, g1 = bfloat2_to_float2_scaled(gate_h2, Float32(1.0))
    u0, u1 = bfloat2_to_float2_scaled(up_h2, Float32(1.0))
    a0 = _silu_f32(g0) * u0
    a1 = _silu_f32(g1) * u1
    return cvt_f32x2_to_bfloat2(a0, a1)


@cute.jit
def _quantize_nvfp4_from_h2x8_half(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    row_amax: Float32 | None = None,
    global_decode_scale: Float32 | None = None,
    block_max_in: Float32 | None = None,
    use_f32x2: bool = False,
) -> tuple:
    """Quantize 16 FP16 values to an E4M3 scale and packed E2M1 output."""
    if cutlass.const_expr(block_max_in is not None):
        block_max = block_max_in
    else:
        block_max_h2 = half2_max_abs_8(h0, h1, h2, h3, h4, h5, h6, h7)
        block_max = hmax_reduce_to_f32(block_max_h2)

    if cutlass.const_expr(nvfp4_4over6_config is not None):
        values = _half2x8_to_f32x16(h0, h1, h2, h3, h4, h5, h6, h7)
        return _nvfp4_4over6_quant_from_values(
            values,
            block_max,
            global_scale,
            row_amax,
            disable_fp4_quant_fast_math,
            nvfp4_4over6_config,
            global_decode_scale=global_decode_scale,
            use_f32x2=use_f32x2,
        )

    scale_fp8, output_scale = _nvfp4_standard_quant_from_amax(
        block_max, global_scale, disable_fp4_quant_fast_math
    )
    packed64 = half2x8_to_e2m1x16_packed(h0, h1, h2, h3, h4, h5, h6, h7, output_scale)

    return scale_fp8, packed64


@cute.jit
def _quantize_nvfp4_from_h2x8_bfloat(
    h0: Uint32,
    h1: Uint32,
    h2: Uint32,
    h3: Uint32,
    h4: Uint32,
    h5: Uint32,
    h6: Uint32,
    h7: Uint32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    row_amax: Float32 | None = None,
    global_decode_scale: Float32 | None = None,
    block_max_in: Float32 | None = None,
    use_f32x2: bool = False,
) -> tuple:
    """Quantize 16 BF16 values to an E4M3 scale and packed E2M1 output."""
    if cutlass.const_expr(block_max_in is not None):
        block_max = block_max_in
    else:
        block_max_h2 = bfloat2_max_abs_8(h0, h1, h2, h3, h4, h5, h6, h7)
        block_max = bfloat2_hmax_reduce_to_f32(block_max_h2)

    if cutlass.const_expr(nvfp4_4over6_config is not None):
        values = _bfloat2x8_to_f32x16(h0, h1, h2, h3, h4, h5, h6, h7)
        return _nvfp4_4over6_quant_from_values(
            values,
            block_max,
            global_scale,
            row_amax,
            disable_fp4_quant_fast_math,
            nvfp4_4over6_config,
            global_decode_scale=global_decode_scale,
            use_f32x2=use_f32x2,
        )

    scale_fp8, output_scale = _nvfp4_standard_quant_from_amax(
        block_max, global_scale, disable_fp4_quant_fast_math
    )
    packed64 = bfloat2x8_to_e2m1x16_packed(h0, h1, h2, h3, h4, h5, h6, h7, output_scale)

    return scale_fp8, packed64


@cute.jit
def process_nvfp4_block_half(
    row_tensor,
    elem_base: Int32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    row_amax: Float32 | None = None,
) -> tuple:
    """
    Process a 16-element NVFP4 block for half precision input.

    Loads 16 FP16 elements, computes the E4M3 scale factor using global_scale,
    converts to E2M1, and packs the result into a u64 value.

    Args:
        row_tensor: Row tensor slice (mInput[row_idx, None])
        elem_base: Starting element index
        global_scale: User-provided global scale factor

    Returns:
        (scale_e4m3_u8, packed64):
        - scale_e4m3_u8: E4M3 scale factor as Uint8
        - packed64: Uint64 containing 16 E2M1 values
    """
    from ..cute_dsl.fp4_common import (
        get_ptr_as_int64,
        ld_global_v4_u32,
    )

    # Load 16 elements (2 x 128-bit = 8 half2 values)
    ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))

    h0, h1, h2, h3 = ld_global_v4_u32(ptr0)
    h4, h5, h6, h7 = ld_global_v4_u32(ptr1)

    return _quantize_nvfp4_from_h2x8_half(
        h0,
        h1,
        h2,
        h3,
        h4,
        h5,
        h6,
        h7,
        global_scale,
        disable_fp4_quant_fast_math,
        nvfp4_4over6_config,
        row_amax,
    )


@cute.jit
def process_nvfp4_block_bfloat(
    row_tensor,
    elem_base: Int32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    row_amax: Float32 | None = None,
) -> tuple:
    """
    Process a 16-element NVFP4 block for bfloat16 precision input.

    Loads 16 BF16 elements, computes the E4M3 scale factor using global_scale,
    converts to E2M1, and packs the result into a u64 value.

    Args:
        row_tensor: Row tensor slice (mInput[row_idx, None])
        elem_base: Starting element index
        global_scale: User-provided global scale factor

    Returns:
        (scale_e4m3_u8, packed64):
        - scale_e4m3_u8: E4M3 scale factor as Uint8
        - packed64: Uint64 containing 16 E2M1 values
    """
    from ..cute_dsl.fp4_common import (
        get_ptr_as_int64,
        ld_global_v4_u32,
    )

    # Load 16 elements (2 x 128-bit = 8 bfloat2 values)
    ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))

    h0, h1, h2, h3 = ld_global_v4_u32(ptr0)
    h4, h5, h6, h7 = ld_global_v4_u32(ptr1)

    return _quantize_nvfp4_from_h2x8_bfloat(
        h0,
        h1,
        h2,
        h3,
        h4,
        h5,
        h6,
        h7,
        global_scale,
        disable_fp4_quant_fast_math,
        nvfp4_4over6_config,
        row_amax,
    )


@cute.jit
def process_nvfp4_block_bfloat_smooth(
    row_tensor,
    pre_quant_scale,
    elem_base: Int32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    row_amax: Float32 | None = None,
) -> tuple:
    """Smooth and quantize one BF16 block without materializing ``x * scale``."""
    from ..cute_dsl.fp4_common import (
        bfloat2_mul,
        get_ptr_as_int64,
        ld_global_v4_u32,
    )

    ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))
    scale_ptr0 = get_ptr_as_int64(pre_quant_scale, elem_base)
    scale_ptr1 = get_ptr_as_int64(pre_quant_scale, elem_base + Int32(8))

    h0, h1, h2, h3 = ld_global_v4_u32(ptr0)
    h4, h5, h6, h7 = ld_global_v4_u32(ptr1)
    s0, s1, s2, s3 = ld_global_v4_u32(scale_ptr0)
    s4, s5, s6, s7 = ld_global_v4_u32(scale_ptr1)

    return _quantize_nvfp4_from_h2x8_bfloat(
        bfloat2_mul(h0, s0),
        bfloat2_mul(h1, s1),
        bfloat2_mul(h2, s2),
        bfloat2_mul(h3, s3),
        bfloat2_mul(h4, s4),
        bfloat2_mul(h5, s5),
        bfloat2_mul(h6, s6),
        bfloat2_mul(h7, s7),
        global_scale,
        disable_fp4_quant_fast_math,
        nvfp4_4over6_config,
        row_amax,
    )


@cute.jit
def process_nvfp4_silu_block_half(
    row_tensor,
    elem_base: Int32,
    up_offset: Int32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    row_amax: Float32 | None = None,
) -> tuple:
    """Apply SwiGLU to one FP16 block, then quantize it to NVFP4."""
    from ..cute_dsl.fp4_common import (
        get_ptr_as_int64,
        ld_global_v4_u32,
    )

    # Load matching gate and up blocks.
    g_ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    g_ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))
    u_ptr0 = get_ptr_as_int64(row_tensor, elem_base + up_offset)
    u_ptr1 = get_ptr_as_int64(row_tensor, elem_base + up_offset + Int32(8))

    g0, g1, g2, g3 = ld_global_v4_u32(g_ptr0)
    g4, g5, g6, g7 = ld_global_v4_u32(g_ptr1)
    u0, u1, u2, u3 = ld_global_v4_u32(u_ptr0)
    u4, u5, u6, u7 = ld_global_v4_u32(u_ptr1)

    h0 = _silu_and_mul_half2(g0, u0)
    h1 = _silu_and_mul_half2(g1, u1)
    h2 = _silu_and_mul_half2(g2, u2)
    h3 = _silu_and_mul_half2(g3, u3)
    h4 = _silu_and_mul_half2(g4, u4)
    h5 = _silu_and_mul_half2(g5, u5)
    h6 = _silu_and_mul_half2(g6, u6)
    h7 = _silu_and_mul_half2(g7, u7)

    return _quantize_nvfp4_from_h2x8_half(
        h0,
        h1,
        h2,
        h3,
        h4,
        h5,
        h6,
        h7,
        global_scale,
        disable_fp4_quant_fast_math,
        nvfp4_4over6_config,
        row_amax,
    )


@cute.jit
def process_nvfp4_silu_block_bfloat(
    row_tensor,
    elem_base: Int32,
    up_offset: Int32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
    nvfp4_4over6_config: NVFP44Over6Config | None = None,
    row_amax: Float32 | None = None,
) -> tuple:
    """Apply SwiGLU to one BF16 block, then quantize it to NVFP4."""
    from ..cute_dsl.fp4_common import (
        get_ptr_as_int64,
        ld_global_v4_u32,
    )

    # Load matching gate and up blocks.
    g_ptr0 = get_ptr_as_int64(row_tensor, elem_base)
    g_ptr1 = get_ptr_as_int64(row_tensor, elem_base + Int32(8))
    u_ptr0 = get_ptr_as_int64(row_tensor, elem_base + up_offset)
    u_ptr1 = get_ptr_as_int64(row_tensor, elem_base + up_offset + Int32(8))

    g0, g1, g2, g3 = ld_global_v4_u32(g_ptr0)
    g4, g5, g6, g7 = ld_global_v4_u32(g_ptr1)
    u0, u1, u2, u3 = ld_global_v4_u32(u_ptr0)
    u4, u5, u6, u7 = ld_global_v4_u32(u_ptr1)

    h0 = _silu_and_mul_bfloat2(g0, u0)
    h1 = _silu_and_mul_bfloat2(g1, u1)
    h2 = _silu_and_mul_bfloat2(g2, u2)
    h3 = _silu_and_mul_bfloat2(g3, u3)
    h4 = _silu_and_mul_bfloat2(g4, u4)
    h5 = _silu_and_mul_bfloat2(g5, u5)
    h6 = _silu_and_mul_bfloat2(g6, u6)
    h7 = _silu_and_mul_bfloat2(g7, u7)

    return _quantize_nvfp4_from_h2x8_bfloat(
        h0,
        h1,
        h2,
        h3,
        h4,
        h5,
        h6,
        h7,
        global_scale,
        disable_fp4_quant_fast_math,
        nvfp4_4over6_config,
        row_amax,
    )


@cute.jit
def fp8x16_to_e2m1x16_packed(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    output_scale: Float32,
) -> Uint64:
    """Convert 16 packed FP8 E4M3 values (4 x uint32) to 16 E2M1 values packed as Uint64.

    Each uint32 contains 4 E4M3 bytes. Output is 16 E2M1 nibbles packed into 8 bytes.
    """
    from ..cute_dsl.fp4_common import cvt_e4m3x4_to_f32x4

    f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(w0)
    f4, f5, f6, f7 = cvt_e4m3x4_to_f32x4(w1)
    f8, f9, f10, f11 = cvt_e4m3x4_to_f32x4(w2)
    f12, f13, f14, f15 = cvt_e4m3x4_to_f32x4(w3)

    s0 = f0 * output_scale
    s1 = f1 * output_scale
    s2 = f2 * output_scale
    s3 = f3 * output_scale
    s4 = f4 * output_scale
    s5 = f5 * output_scale
    s6 = f6 * output_scale
    s7 = f7 * output_scale
    s8 = f8 * output_scale
    s9 = f9 * output_scale
    s10 = f10 * output_scale
    s11 = f11 * output_scale
    s12 = f12 * output_scale
    s13 = f13 * output_scale
    s14 = f14 * output_scale
    s15 = f15 * output_scale

    packed_lo = cvt_e2m1x8_f32(s0, s1, s2, s3, s4, s5, s6, s7)
    packed_hi = cvt_e2m1x8_f32(s8, s9, s10, s11, s12, s13, s14, s15)

    return (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)


@cute.jit
def fp8_max_abs_16(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32) -> Float32:
    """Compute max absolute value across 16 FP8 E4M3 values (4 x uint32).

    Converts all 16 values to float32, takes abs, and reduces to a single max.
    """
    from ..cute_dsl.fp4_common import cvt_e4m3x4_to_f32x4

    f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(w0)
    f4, f5, f6, f7 = cvt_e4m3x4_to_f32x4(w1)
    f8, f9, f10, f11 = cvt_e4m3x4_to_f32x4(w2)
    f12, f13, f14, f15 = cvt_e4m3x4_to_f32x4(w3)

    from ..cute_dsl.fp4_common import fabs_f32, fmax_f32

    a0 = fabs_f32(f0)
    a1 = fabs_f32(f1)
    a2 = fabs_f32(f2)
    a3 = fabs_f32(f3)
    a4 = fabs_f32(f4)
    a5 = fabs_f32(f5)
    a6 = fabs_f32(f6)
    a7 = fabs_f32(f7)
    a8 = fabs_f32(f8)
    a9 = fabs_f32(f9)
    a10 = fabs_f32(f10)
    a11 = fabs_f32(f11)
    a12 = fabs_f32(f12)
    a13 = fabs_f32(f13)
    a14 = fabs_f32(f14)
    a15 = fabs_f32(f15)

    m01 = fmax_f32(a0, a1)
    m23 = fmax_f32(a2, a3)
    m45 = fmax_f32(a4, a5)
    m67 = fmax_f32(a6, a7)
    m89 = fmax_f32(a8, a9)
    m1011 = fmax_f32(a10, a11)
    m1213 = fmax_f32(a12, a13)
    m1415 = fmax_f32(a14, a15)

    m0123 = fmax_f32(m01, m23)
    m4567 = fmax_f32(m45, m67)
    m891011 = fmax_f32(m89, m1011)
    m12131415 = fmax_f32(m1213, m1415)

    m_lo = fmax_f32(m0123, m4567)
    m_hi = fmax_f32(m891011, m12131415)

    return fmax_f32(m_lo, m_hi)


@cute.jit
def process_nvfp4_block_fp8(
    row_tensor,
    elem_base: Int32,
    global_scale: Float32,
    disable_fp4_quant_fast_math: bool = False,
) -> tuple:
    """
    Process a 16-element NVFP4 block for FP8 E4M3 input.

    Matches the CUDA cvt_warp_fp8_to_fp4 behavior: FP8 values are first converted
    to float32, pre-scaled by 6/global_scale, and converted to half2. From there,
    the standard half2 pipeline is used for max-abs reduction, scale factor
    computation, and E2M1 conversion.

    Args:
        row_tensor: Row tensor slice (mInput[row_idx, None])
        elem_base: Starting element index
        global_scale: User-provided global scale factor

    Returns:
        (scale_e4m3_u8, packed64):
        - scale_e4m3_u8: E4M3 scale factor as Uint8
        - packed64: Uint64 containing 16 E2M1 values
    """
    from cutlass import Uint8

    from ..cute_dsl.fp4_common import (
        cvt_e4m3x4_to_f32x4,
        cvt_f32_to_e4m3,
        cvt_f32x2_to_half2,
        get_ptr_as_int64,
        ld_global_v4_u32,
        nvfp4_compute_output_scale,
        nvfp4_compute_output_scale_rn,
        nvfp4_scale_from_amax_rn,
        rcp_approx_ftz,
        rcp_rn,
    )

    # Load 16 FP8 elements (1 x 128-bit = 4 x uint32 = 16 bytes)
    ptr = get_ptr_as_int64(row_tensor, elem_base)
    w0, w1, w2, w3 = ld_global_v4_u32(ptr)

    # Convert FP8 to float32 and pre-scale by 6/global_scale.
    if cutlass.const_expr(disable_fp4_quant_fast_math):
        prescale = Float32(6.0) * rcp_rn(global_scale)
    else:
        prescale = Float32(6.0) * rcp_approx_ftz(global_scale)

    f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(w0)
    f4, f5, f6, f7 = cvt_e4m3x4_to_f32x4(w1)
    f8, f9, f10, f11 = cvt_e4m3x4_to_f32x4(w2)
    f12, f13, f14, f15 = cvt_e4m3x4_to_f32x4(w3)

    # Pack pre-scaled float pairs into half2 (matching __float22half2_rn in CUDA)
    h0 = cvt_f32x2_to_half2(f0 * prescale, f1 * prescale)
    h1 = cvt_f32x2_to_half2(f2 * prescale, f3 * prescale)
    h2 = cvt_f32x2_to_half2(f4 * prescale, f5 * prescale)
    h3 = cvt_f32x2_to_half2(f6 * prescale, f7 * prescale)
    h4 = cvt_f32x2_to_half2(f8 * prescale, f9 * prescale)
    h5 = cvt_f32x2_to_half2(f10 * prescale, f11 * prescale)
    h6 = cvt_f32x2_to_half2(f12 * prescale, f13 * prescale)
    h7 = cvt_f32x2_to_half2(f14 * prescale, f15 * prescale)

    # From here, use the same half2 pipeline as process_nvfp4_block_half
    block_max_h2 = half2_max_abs_8(h0, h1, h2, h3, h4, h5, h6, h7)
    block_max = hmax_reduce_to_f32(block_max_h2)

    # E4M3 scale factor computation
    if cutlass.const_expr(disable_fp4_quant_fast_math):
        scale_float = nvfp4_scale_from_amax_rn(block_max, global_scale)
    else:
        fp4_max_rcp = rcp_approx_ftz(Float32(6.0))
        scale_float = global_scale * (block_max * fp4_max_rcp)
    scale_fp8_u32 = cvt_f32_to_e4m3(scale_float)
    scale_fp8 = Uint8(scale_fp8_u32 & Uint32(0xFF))

    if cutlass.const_expr(disable_fp4_quant_fast_math):
        output_scale = nvfp4_compute_output_scale_rn(
            scale_fp8_u32, global_scale, block_max
        )
    else:
        output_scale = nvfp4_compute_output_scale(scale_fp8_u32, global_scale)

    # Convert pre-scaled half2 values to E2M1 and pack
    packed64 = half2x8_to_e2m1x16_packed(h0, h1, h2, h3, h4, h5, h6, h7, output_scale)

    return scale_fp8, packed64


__all__ = [
    # NVFP4 Constants
    "NVFP4_SF_VEC_SIZE",
    "NVFP44Over6Config",
    "NVFP44Over6ErrMode",
    # MXFP8 Constants
    "SF_VEC_SIZE",
    "INV_FLOAT8_E4M3_MAX",
    "WARP_SIZE",
    "ELTS_PER_THREAD",
    "THREADS_PER_SF",
    "SF_BLOCKS_PER_WARP",
    "ELTS_PER_THREAD_SMALL",
    "THREADS_PER_SF_SMALL",
    "SF_BLOCKS_PER_WARP_SMALL",
    "MXFP8_2T_SF_THRESHOLD",
    "ROW_TILE_SIZE",
    # MXFP4 Constants
    "MXFP4_SF_VEC_SIZE",
    "MXFP4_ELTS_PER_THREAD",
    "INV_FLOAT4_E2M1_MAX",
    "MXFP4_GLOBAL_SCALE_FACTOR",
    # Low-level intrinsics (MXFP8)
    "hmax_reduce_to_f32",
    "bfloat2_hmax_reduce_to_f32",
    "float_to_ue8m0_fast",
    "ue8m0_to_inv_scale_fast",
    "reduce_max_2threads",
    "reduce_max_4threads",
    "compute_sf_index_swizzled_128x4_gpu",
    "compute_sf_index_swizzled_8x4_gpu",
    "compute_sf_index_linear_gpu",
    # Low-level intrinsics (MXFP4 - E2M1 conversion)
    "half2_to_float2_scaled",
    "bfloat2_to_float2_scaled",
    "cvt_e2m1x8_f32",
    # High-level helper functions (MXFP8)
    "half2_max_abs_4",
    "bfloat2_max_abs_4",
    "half2x4_to_fp8x8_packed",
    "bfloat2x4_to_fp8x8_packed",
    # High-level helper functions (MXFP4)
    "half2_max_abs_8",
    "bfloat2_max_abs_8",
    "process_mxfp4_block_half",
    "process_mxfp4_block_bfloat",
    "ld_32_elements",
    "half2x16_to_e2m1x32_packed",
    "bfloat2x16_to_e2m1x32_packed",
    # High-level helper functions (NVFP4)
    "half2x8_to_e2m1x16_packed",
    "bfloat2x8_to_e2m1x16_packed",
    "process_nvfp4_block_half",
    "process_nvfp4_block_bfloat",
    "process_nvfp4_block_bfloat_smooth",
    "process_nvfp4_silu_block_half",
    "process_nvfp4_silu_block_bfloat",
    # High-level helper functions (NVFP4 - FP8 input)
    "fp8x16_to_e2m1x16_packed",
    "fp8_max_abs_16",
    "process_nvfp4_block_fp8",
]
