"""CuTeDSL W4A16 NVFP4/BF16 W4A16 MoE kernels."""

from __future__ import annotations

from b12x._lib.quant.block_codec import BLOCK_CODECS, IQ2_CODECS, block_codec

import os
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import OptLevel
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
)
from b12x._lib.compile_plan import attach_programs
from b12x._lib.prq_codec import (
    P1_ROWS_SCALE_FORMATS,
    P3,
    p2_row_planes_max_stages,
    split_p1_rows_scale_format,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.intrinsics import (
    atomic_add_global_i32,
    bf16_mma_m16n8k16_f32,
    bf16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    bfloat2_broadcast_lane,
    bfloat2_mul,
    bfloat2_to_float2_scaled,
    broadcast_f32_to_half2,
    broadcast_f32_to_bfloat2,
    cp_async4_shared_global,
    prefetch_global_l2,
    cp_async_u32_shared_global,
    cp_async_u64_shared_global,
    cp_async4_shared_global_pred,
    cvt_f32_to_e4m3,
    fabs_f32,
    fmax_f32,
    fmin_f32,
    fp8_e4m3_to_f32,
    prq1_fp4_word_sel,
    prq1_seed_words,
    prq2_fp4_word,
    prq3_fp4_word,
    byte_perm,
    nvfp4_mma_m16n8k64_f32_e2m1,
    quantize_block_fp4,
    st_global_u32,
    st_global_u64,
    st_global_u8,
    f16_mma_m16n8k16_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    fp8x4_e4m3_to_half2x2,
    half2_to_float2_scaled,
    get_ptr_as_int64,
    half2_mul,
    ld_global_acquire_i32,
    ld_global_nc_u32,
    ld_global_v4_f32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u16_zx,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x2_b16,
    packed_dequant_e2m1x4_to_bfloat2x2,
    packed_dequant_e2m1x4_to_half2x2,
    packed_dequant_e4m3x4_to_bfloat2x2,
    packed_dequant_e4m3x4_to_half2x2,
    packed_dequant_e8m0x4_to_bfloat2x2,
    packed_dequant_e8m0x4_to_half2x2,
    packed_decode_iq2_xs_to_bfloat2x4,
    iq2_xxs_descriptor_pair,
    q8_0_pair_to_bf16x2,
    ld_shared_u16_offset,
    packed_dequant_trellis_to_bfloat2x4,
    packed_dequant_trellis_to_half2x4,
    packed_dequant_trellis_stream_to_bfloat2x4,
    packed_dequant_trellis_stream_to_half2x4,
    packed_decode_lut_fp16_to_bfloat2x4,
    packed_decode_lut_fp16_to_half2x4,
    packed_decode_lut_e4m3_to_e4m3x8,
    packed_decode_lut_e4m3_direct_to_e4m3x8,
    ld_global_nc_v4_u32,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_f16x2,
    red_add_global_bf16x2,
    red_add_global_v4_f32,
    red_add_global_release_i32,
    red_max_global_f32_nonnegative,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_global_i32,
    st_global_v4_f32,
    st_shared_bf16_from_f32,
    st_shared_f16_from_f32,
    st_shared_f32,
    st_shared_i32,
    st_shared_u8,
    st_shared_u32,
    st_shared_u64,
    st_shared_v4_f32,
    st_shared_v4_u32,
    threadfence,
    trellis_align_stream_u32x2,
    warp_reduce,
)
from b12x._lib.quant.iq2_xs import iq2_xs_execution_lut
from b12x._lib.quant.lut_e4m3 import (
    lut_e4m3_direct_table,
    lut_e4m3_value_table,
)
from b12x.moe._shared.kernels.trellis_ring import (
    trellis256_lane_geom_bits as _trellis_ring_lane_geom_bits,
)
from b12x.moe._shared.trellis_codebooks import (
    MCG,
    LUT_E4M3,
    LUT_FP16,
    validate_codebook_bits,
)
from b12x._lib.quant.lut_fp16 import (
    lut_fp16_segment_table,
)
from b12x._lib.utils import current_cuda_stream, cuda_stream_to_int, make_ptr
from b12x.moe._shared.kernels.w4a16.route_pack import (
    pack_topk_routes_by_expert as _pack_topk_routes_by_expert,
)
from b12x.moe._shared.kernels.w4a16.host import (
    _W4A16_ALLOWED_ROUTED_SIZES,
    max_packed_route_slots,
    packed_e4m3_fc1_n_tail,
    packed_gemm_scratch_elements,
    plan_w4a16_buffers,
    prefill_fused_sum_eligible,
    prefill_fused_sum_enabled,
    select_route_block_size_m,
    validate_activation,
    w4a16_fc1_scratch_cols,
)
from b12x._lib.runtime_control import (
    raise_if_kernel_resolution_frozen,
)
from b12x.moe._shared.kernels.prq_staging import (
    W2S_TABLE_BYTES,
    prq_w2s_build_table,
    prq_w2s_map_word,
)
from b12x.moe._shared.kernels.activations import (
    GELU_TANH,
    GELU_TANH_CUBIC,
    GELU_TANH_SIGMOID_SCALE,
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
    SWIGLUOAI_UNINTERLEAVE,
    is_gated_moe_activation,
    normalize_moe_activation,
    normalize_swiglu_alpha_for_activation,
    normalize_swiglu_beta_for_activation,
    normalize_swiglu_limit_for_activation,
)
from b12x.moe._shared.kernels.micro import (
    MoEMicroKernelBackend,
)


_ALLOWED_ROUTED_SIZES = _W4A16_ALLOWED_ROUTED_SIZES
_PACK_FACTOR = 8
_STAGES = 4


def _w4a16_small_m_occupancy() -> int:
    """Resolve the packed NVFP4 small-M schedule: one CTA/four stages or two/three."""
    value = os.environ.get("B12X_W4A16_SMALL_M_OCCUPANCY", "1")
    if value not in ("1", "2"):
        raise ValueError("B12X_W4A16_SMALL_M_OCCUPANCY must be 1 or 2")
    return int(value)


def _w4a16_small_m_double_occupancy(
    *,
    weight_layout: str,
    scale_format: str,
    uses_m_block_8: bool,
    small_m_occupancy: int | None = None,
) -> bool:
    """Whether a small-M plan runs two CTAs per SM with three stages: opted in,
    and packed NVFP4 weights with E4M3 scales, the measured geometry."""
    return (
        uses_m_block_8
        and weight_layout == "packed"
        and scale_format == "e4m3_k16"
        and (
            _w4a16_small_m_occupancy()
            if small_m_occupancy is None
            else small_m_occupancy
        )
        == 2
    )


def _w4a16_small_m_splitk_enabled() -> bool:
    """Experimental small-M split-K schedule toggle.  NOT yet correct.

    The m8 TC-decode schedule normally assigns one whole-K mn-tile per CTA
    when the grid is larger than the tile count, idling the remaining CTAs.
    That is the right call for cheap decoders (MCG/MUL1), where the stripe
    split-K finalize costs more than it recovers, but it leaves ~5/6 of the
    GPU idle through the FC1 phase of expensive decoders: at TP12 decode
    the lookup-table codebook path drops from 210.5/263.7 us to 81.5/99.9 us
    (P33/P24) under this flag, and MCG from 54.8/58.9 us to 34.4/38.5 us.

    Pair-rate correctness under the stripe partition requires the decode
    and pair window loads to see ABSOLUTE k-tile indices
    (``reduce_k_tile + tile_idx``); the pipelines' ``tile_idx`` is
    slice-local and only the staging bases carry the slice offset.  The
    K-axis K2/K4 boundary (``logical_k16 < 8``) mis-selects rates on every
    mid-column slice otherwise (P33 is rate-uniform and immune).  Fixed and
    validated: the full pair reference suite passes with this flag on and
    off.  The flag participates in every affected kernel cache key.
    """

    return os.environ.get("B12X_W4A16_SMALL_M_SPLITK", "0") == "1"


def _lut_e4m3_smem_enabled() -> bool:
    """Stage the 4 KiB ``lut_e4m3`` value table once per fused CTA.

    The dynamic switch exists to compare the staged table against the direct
    L1/L2 path under an otherwise identical compiled split-K schedule.
    """

    return os.environ.get("B12X_LUT_E4M3_SMEM", "1") == "1"


_E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT = 64
_DEVICE_MAX_REG_BYTES = 256 * 1024
_DEFAULT_MAX_SHARED_MEM = 101_376
_SCALAR_ACC_FRAGMENT_WIDTH = 1
_WEIGHT_LAYOUTS = {"packed", "modelopt", "trellis_t256", "iq2_xs", "iq2_xxs", "q8_0"}
_WEIGHT_LAYOUTS.add("prq2")  # PRQ seed rows
_COMPACT_BLOCK_LAYOUTS = (*BLOCK_CODECS, "prq2")
_MODEL_OPT_W13_LAYOUTS = {"w13", "w31"}
_TRELLIS256_W13_LAYOUTS = {"packed", "trellis_t256_proj"}
# Native t256 tiles contain 256 tail-biting codes at one compile-time
# bitrate. Their exact storage is [16*bits] int16 == [8*bits] uint32 per tile.
_TRELLIS256_BITS = (2, 3, 4, 5, 6)
_TRELLIS256_CODEBOOKS = {MCG, LUT_E4M3, LUT_FP16}
_LUT_E4M3_VALUE_TABLE_ENTRIES = 1 << 12
_LUT_E4M3_SMEM_REGION_BYTES = _LUT_E4M3_VALUE_TABLE_ENTRIES
# E4M3 K16 scales kept as stage-readable lossless CSF storage
# (b12x/_lib/quant/nvfp4_csf_packed.py); each pipeline stage is rebuilt in
# shared memory from compressed bytes instead of a pre-expanded scale copy.
_CSF_SCALE_FORMAT = "e4m3_k16_csf"
_CSF_HEADER_BYTES = 1024
_PRQ2_ROWS_SCALE_FORMAT = "prq2_r128"
# Row-major A4 planes with one scale per 64 weights (FC2 of prq2_r128_w2g64 only).
_PRQ2_ROWS64_SCALE_FORMAT = "prq2_r64"
# P2 row-major A4 planes with one scale per 32 or 16 weights (P2_B32 / P2_B16,
# FC1 and FC2), read only by the A4 loop (prq2_rows_g16).
_PRQ2_ROWS32_SCALE_FORMAT = "prq2_r32"
_PRQ2_ROWS16_SCALE_FORMAT = "prq2_r16"
_PRQ2_ROWS_SCALE_FORMATS = (
    _PRQ2_ROWS_SCALE_FORMAT,
    _PRQ2_ROWS64_SCALE_FORMAT,
    _PRQ2_ROWS32_SCALE_FORMAT,
    _PRQ2_ROWS16_SCALE_FORMAT,
)
# Row formats that take the prq2_r128 A16 tiles and tuning rules (128x64 at small
# M, 128x128, 64x256): G32/G16 stage one scale set per K64 slice of a K128 tile.
_PRQ2_ROWS_A16_TILE_FORMATS = (
    _PRQ2_ROWS_SCALE_FORMAT,
    _PRQ2_ROWS32_SCALE_FORMAT,
    _PRQ2_ROWS16_SCALE_FORMAT,
)
# Row formats whose groups fit in a K64 slice: K % 64 == 0 suffices (the A4 loop
# reads one scale set per K64 slice and skips the second slice of a half tile).
_PRQ2_ROWS_K64_SCALE_FORMATS = (
    _PRQ2_ROWS64_SCALE_FORMAT,
    _PRQ2_ROWS32_SCALE_FORMAT,
    _PRQ2_ROWS16_SCALE_FORMAT,
)
# Fused-MoE format: FC1 prq2_r128, FC2 prq2_r64 (Gemma 4 FC2 K = I = 704).
_PRQ2_ROWS_W2G64_SCALE_FORMAT = "prq2_r128_w2g64"
_PRQ2_ROWS_SLOT_BYTES = 128
# P1 (PRQ1) row planes ([E,N,K/16] uint16 seeds, [E,N,K/128] scales), G128.
# compile_w4a16_fused_moe runs it as prq2_r128 with the GEMM prq1 flag.
_PRQ1_ROWS_SCALE_FORMAT = "prq1_r128"
_PRQ1_ROWS_W2G64_SCALE_FORMAT = "prq1_r128_w2g64"
# P3 (PRQ3) row planes ([E,N,3K/32] int32 packed 12-bit seeds, [E,N,K/128]
# scales; FC2 [E,H,I/64] scales for _w2g64). 48 seed bytes per row and K128.
_PRQ3_ROWS_SCALE_FORMAT = "prq3_r128"
_PRQ3_ROWS_W2G64_SCALE_FORMAT = "prq3_r128_w2g64"
# P3 row planes with one scale per 32 or 16 weights (P3_B32 / P3_B16, FC1 and
# FC2); compile_w4a16_fused_moe runs them as prq2_r32 / prq2_r16 with the prq3 flag.
_PRQ3_ROWS_SMALL_GROUP_SCALE_FORMATS = ("prq3_r32", "prq3_r16")
# Largest M that uses the 128x64 tiles on the PRQ2 row-major planes.
_PRQ2_ROWS_NARROW_MAX_M = 2
_SCALE_FORMATS = {
    "e4m3_k16": "e4m3_k16",
    _CSF_SCALE_FORMAT: _CSF_SCALE_FORMAT,
    "e8m0_k32": "e8m0_k32",
    "e4m3_k32": "e4m3_k32",
    "iq2_xs": "iq2_xs",
    "iq2_xxs": "iq2_xxs",
    "q8_0": "q8_0",
    **{f"prq2_g{g}": f"prq2_g{g}" for g in (16, 32, 64, 128)},
    # Row-major A4 planes ([E,N,K/16] seeds, [E,N,K/128] scales) read in place.
    _PRQ2_ROWS_SCALE_FORMAT: _PRQ2_ROWS_SCALE_FORMAT,
    _PRQ2_ROWS64_SCALE_FORMAT: _PRQ2_ROWS64_SCALE_FORMAT,
    _PRQ2_ROWS32_SCALE_FORMAT: _PRQ2_ROWS32_SCALE_FORMAT,
    _PRQ2_ROWS16_SCALE_FORMAT: _PRQ2_ROWS16_SCALE_FORMAT,
    _PRQ2_ROWS_W2G64_SCALE_FORMAT: _PRQ2_ROWS_W2G64_SCALE_FORMAT,
    # P1 rows: prq1_r128[_w2g64], prq1_r32, prq1_r16 (dual32) and
    # prq1_<codebook>_r128[_w2g64], _r32, _r16.
    **{f: f for f in P1_ROWS_SCALE_FORMATS},
    _PRQ3_ROWS_SCALE_FORMAT: _PRQ3_ROWS_SCALE_FORMAT,
    _PRQ3_ROWS_W2G64_SCALE_FORMAT: _PRQ3_ROWS_W2G64_SCALE_FORMAT,
    **{f: f for f in _PRQ3_ROWS_SMALL_GROUP_SCALE_FORMATS},
}


def _split_prq2_scale_format(scale_format: str) -> tuple[str, str]:
    """(FC1, FC2) GEMM scale formats of a fused-MoE scale format."""
    if scale_format == _PRQ2_ROWS_W2G64_SCALE_FORMAT:
        return _PRQ2_ROWS_SCALE_FORMAT, _PRQ2_ROWS64_SCALE_FORMAT
    return scale_format, scale_format


_E8M0_K32_FP16_GLOBAL_COMPENSATION = float(2.0**7)
# BF16 E8M0 path: FP4 unpack (2^-126) x scale materialized as 2^(e + 71 - 127)
# gives true_weight * 2^-55 in the MMA; the epilogue restores 2^55.  Keep in
# sync with the bias in intrinsics.packed_dequant_e8m0x4_to_bfloat2x2 and
# _E8M0_K32_BF16_MAX_SCALE_BYTE (= 254 - 71) in prepare.py / reference.py.
_E8M0_K32_BF16_SCALE_BIAS = 71
_E8M0_K32_BF16_GLOBAL_COMPENSATION = float(2.0 ** (126 - _E8M0_K32_BF16_SCALE_BIAS))
_MAX_DIRECT_TOPK_ROUTE_M = 6
_W4A16_SMALL_M_DIRECT_MAX_M = 8
_FC2_DIRECT_MIN_EXPERT_CAPACITY = 1024
_TC_DECODE_PACK_COLLIDING_PAIRS = 3
_TC_DECODE_PACK_SM_COVERAGE_CAP = 64
_TC_DECODE_PACK_SM_COVERAGE_NUMERATOR = 7
_TC_DECODE_PACK_SM_COVERAGE_DENOMINATOR = 8


@cute.jit
def _nvfp4_threshold_pair(v0, v1, value_scale) -> Uint32:
    """E2M1 byte of v0 (low nibble) and v1 over value_scale with the threshold
    compares of quantize_and_pack_16 (the staged phases' arithmetic for any scale)."""
    t025 = value_scale * cutlass.Float32(0.25)
    t075 = value_scale * cutlass.Float32(0.75)
    t125 = value_scale * cutlass.Float32(1.25)
    t175 = value_scale * cutlass.Float32(1.75)
    t250 = value_scale * cutlass.Float32(2.5)
    t350 = value_scale * cutlass.Float32(3.5)
    t500 = value_scale * cutlass.Float32(5.0)
    pair = Uint32(0)
    for i, q in enumerate((v0, v1)):
        mag = fabs_f32(q)
        nibble = Uint32(0)
        if mag > t025 and mag < t075:
            nibble = Uint32(1)
        elif mag >= t075 and mag <= t125:
            nibble = Uint32(2)
        elif mag > t125 and mag < t175:
            nibble = Uint32(3)
        elif mag >= t175 and mag <= t250:
            nibble = Uint32(4)
        elif mag > t250 and mag < t350:
            nibble = Uint32(5)
        elif mag >= t350 and mag <= t500:
            nibble = Uint32(6)
        elif mag > t500:
            nibble = Uint32(7)
        if nibble != Uint32(0) and q < cutlass.Float32(0.0):
            nibble = nibble | Uint32(8)
        pair = pair | (nibble << Uint32(4 * i))
    return pair


@dsl_user_op
def _nvfp4_code_pair(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    scale: cutlass.Float32,
    inv: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """E2M1 byte of v0 / scale (low nibble) and v1 / scale with exact ties.

    BF16 values over an E4M3 scale often hit an E2M1 rounding boundary exactly
    (for example 0.75 * scale). One FMA residual step turns v * (1 / scale)
    into the exact quotient there, so the RNE conversion makes the same choice
    as the threshold compares of quantize_and_pack_16."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
                cutlass.Float32(scale).ir_value(loc=loc, ip=ip),
                cutlass.Float32(inv).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 q0, q1, r0, r1, ns;
                .reg .b8 b;
                neg.f32 ns, $3;
                mul.rn.f32 q0, $1, $4;
                mul.rn.f32 q1, $2, $4;
                fma.rn.f32 r0, q0, ns, $1;
                fma.rn.f32 r1, q1, ns, $2;
                fma.rn.f32 q0, r0, $4, q0;
                fma.rn.f32 q1, r1, $4, q1;
                cvt.rn.satfinite.e2m1x2.f32 b, q1, q0;
                cvt.u32.u8 $0, b;
            }
            """,
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _round_words_256(words: int) -> int:
    """FP32 words rounded up to 256 bytes."""
    return (int(words) + 63) // 64 * 64


def prq2_a4_fc1_scratch_words(
    *, max_m_blocks: int, size_m: int, hidden_size: int
) -> int:
    """FC1 scratch (FP32 words) of the fused PRQ2 A4 kernel: the NVFP4 input rows
    (rounded to 256 bytes), then one readiness counter per route block and the
    FC2 tile queue counter."""
    return (
        _round_words_256((int(size_m) * int(hidden_size) + 1) // 2)
        + int(max_m_blocks)
        + 1
    )


@dsl_user_op
def _pack_modelopt_words(
    a0: Uint32,
    a1: Uint32,
    b0: Uint32,
    b1: Uint32,
    byte_index: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [value.ir_value(loc=loc, ip=ip) for value in (a0, a1, b0, b1, byte_index)],
            """
        {
            .reg .b32 sel, a, b, q, t, u;
            mad.lo.u32 sel, $5, 17, 64;
            prmt.b32 a, $1, $2, sel;
            prmt.b32 b, $3, $4, sel;
            prmt.b32 q, a, b, 0x5410;
            shr.u32 t, q, 4;
            xor.b32 t, t, q;
            and.b32 t, t, 0x00f000f0;
            shl.b32 u, t, 4;
            xor.b32 q, q, t;
            xor.b32 q, q, u;
            prmt.b32 $0, q, q, 0x3120;
        }
        """,
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dequant_native_fp4_word(
    packed: Uint32,
    is_fp16: cutlass.Constexpr[bool],
    *,
    loc=None,
    ip=None,
):
    dtype = "f16" if is_fp16 else "bf16"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [packed.ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 h0, h1, h2, h3, tmp;
            .reg .b8 q0, q1, q2, q3;
            cvt.u8.u32 q0, $4;
            shr.u32 tmp, $4, 8;
            cvt.u8.u32 q1, tmp;
            shr.u32 tmp, $4, 16;
            cvt.u8.u32 q2, tmp;
            shr.u32 tmp, $4, 24;
            cvt.u8.u32 q3, tmp;
        """
        + "\n".join(f"cvt.rn.{dtype}x2.e2m1x2 h{i}, q{i};" for i in range(4))
        + """
            prmt.b32 $0, h0, h2, 0x5410;
            prmt.b32 $1, h0, h2, 0x7632;
            prmt.b32 $2, h1, h3, 0x5410;
            prmt.b32 $3, h1, h3, 0x7632;
        }
        """,
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _gather_native_scale_bytes(
    a: Uint32, b: Uint32, c: Uint32, d: Uint32, byte: Uint32, *, loc=None, ip=None
):
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [v.ir_value(loc=loc, ip=ip) for v in (a, b, c, d, byte)],
            """
        {
            .reg .b32 selector, lo, hi;
            mad.lo.u32 selector, $5, 17, 64;
            prmt.b32 lo, $1, $2, selector;
            prmt.b32 hi, $3, $4, selector;
            prmt.b32 $0, lo, hi, 0x5410;
        }
        """,
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _trellis256_execution_lut(
    device: torch.device | str, codebook: str, *, direct_lut: bool = False
) -> torch.Tensor:
    if codebook == LUT_FP16:
        return lut_fp16_segment_table(device)
    if direct_lut:
        return lut_e4m3_direct_table(device)
    return lut_e4m3_value_table(device)


# TC-decode runs on the packed W4A16 object and folds the top-k sum into the FC2
# store epilogue. It is available across the small-M direct-topk range; the
# planner switches to expert-packed routing when route reuse amortizes packing.
# _TC_DECODE_M is retained for callers and tests that enumerate the range.
_TC_DECODE_MAX_M = _W4A16_SMALL_M_DIRECT_MAX_M
_TC_DECODE_M = tuple(range(1, _TC_DECODE_MAX_M + 1))


def _w4a16_tc_decode_preferred(
    *,
    m: int,
    topk: int,
    num_experts: int,
    sms: int,
) -> bool:
    """Choose direct TC-decode until expert packing has useful reuse.

    With ``r`` uniformly distributed routes over ``E`` experts, the birthday
    approximation predicts ``r * (r - 1) / (2 * E)`` colliding route pairs.
    Route packing starts to amortize its histogram/sort and separate top-k sum
    once it predicts several reusable expert rows and enough routed rows to
    cover the machine. The coverage proxy saturates because every routed row
    fans out into multiple FC tiles.
    """

    m = int(m)
    topk = int(topk)
    num_experts = max(int(num_experts), 1)
    sms = max(int(sms), 1)
    if m < 1 or m > _TC_DECODE_MAX_M:
        return False
    routed_rows = m * topk
    coverage_sms = min(sms, _TC_DECODE_PACK_SM_COVERAGE_CAP)
    pack_has_reuse = (
        routed_rows * _TC_DECODE_PACK_SM_COVERAGE_DENOMINATOR
        >= coverage_sms * _TC_DECODE_PACK_SM_COVERAGE_NUMERATOR
        and routed_rows * (routed_rows - 1)
        >= 2 * _TC_DECODE_PACK_COLLIDING_PAIRS * num_experts
    )
    return not pack_has_reuse


@dsl_user_op
def _materialize_w4a16_topk_route_f32(value, *, loc=None, ip=None):
    """Keep the BF16-to-F32 conversion outside the unrolled reduction add.

    NVVM 23 otherwise folds the conversion into ``add.rn.f32.bf16``.  On
    SM120, ptxas assigns the six live BF16 sources to a sparse register span
    for that instruction sequence, increasing this kernel from 15 to 18 GPRs.
    The identity ``mov.b32`` is an opaque precision/lifetime boundary in NVVM;
    ptxas removes it and emits the spill-free 15-GPR CVT/FADD sequence.
    """
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _m_specialization_key(size_m: int) -> int:
    """M bucket for branches that genuinely specialize on token count."""
    return 1 if int(size_m) == 1 else 0


def _fake_m_for_specialization(size_m: int) -> int:
    return 1 if _m_specialization_key(size_m) == 1 else 2


# The W4A16 launch model chooses blocks/SM from static resource usage
# for each specialization. Most entries are measured from the local SM121 JIT
# output; conservative caps keep supported intermediate route tiles launchable
# when their exact count cannot change the resulting occupancy.
_W4A16_REGS_SM121 = {
    (256, 1, 8, 8, True): 118,
    (256, 1, 16, 4, True): 118,
    (256, 1, 16, 8, True): 118,
    (256, 1, 32, 2, True): 118,
    (128, 1, 4, 8, True): 118,
    (128, 1, 8, 4, True): 120,
    (256, 1, 8, 8, False): 158,
    # The wide-N single-route tile is already above the one-CTA/SM register
    # threshold in the narrower N=128 schedule. The architectural cap keeps
    # the same launch contract until this specialization is measured directly.
    (256, 1, 16, 4, False): 255,
    (128, 1, 4, 8, False): 154,
    (128, 1, 8, 4, False): 143,
    (256, 2, 16, 4, False): 212,
    (128, 2, 4, 8, False): 215,
    (128, 2, 8, 4, False): 214,
    # Measured from the spill-free mixed-Trellis block-32 prefill kernel.
    # FC2 keeps the paired-M8 schedule qualified by mixed_trellis.py.
    (256, 2, 8, 8, False): 175,
    (256, 3, 16, 4, False): 249,
    # Block-48 is already above the one-CTA/SM register threshold at block-32.
    # Use the architectural cap until it has its own measured resource entry;
    # both values produce the same one-CTA/SM launch contract.
    (256, 3, 8, 8, False): 255,
    (128, 3, 4, 8, False): 249,
    (128, 3, 8, 4, False): 250,
    (256, 4, 16, 4, False): 255,
    # Measured by the mixed-Trellis block-64 qualification gate. This is the
    # stock one-grid prefill tile geometry (N=128, K=128) with four 16-row
    # route blocks per CTA. Keeping the measured entry permits block-64
    # routing without changing the K3/K4 accumulation geometry.
    (256, 4, 8, 8, False): 255,
    (128, 4, 4, 8, False): 255,
    (128, 4, 8, 4, False): 255,
    # tile_k = 32 FC2 tiles for intermediate sizes that are 32 mod 64, measured
    # from the fused kernel (CUPTI, SM120). The 256-thread (32, 512) entries
    # were measured at intermediate 224 with FC1 pinned to (128, 128) for route
    # blocks up to 16 and (64, 256) above.
    (128, 1, 16, 2, True): 113,
    (128, 1, 16, 2, False): 128,
    (128, 2, 16, 2, False): 167,
    (128, 3, 16, 2, False): 204,
    (128, 4, 16, 2, False): 236,
    (256, 1, 32, 2, False): 128,
    (256, 2, 32, 2, False): 166,
    (256, 3, 32, 2, False): 202,
    (256, 4, 32, 2, False): 238,
}
# Unmeasured specializations fall back to the packed table (a conservative
# upper bound).
# tile_k = 32 FC2 tiles, only considered when K is 32 mod 64 (see
# _candidate_tile_fits), so shapes with K % 64 == 0 keep their tiles.
_K32_TILE_CONFIGS = (
    (32, 512, 256),
    (32, 256, 128),
)
_SMALL_BATCH_TILE_CONFIGS = (
    (128, 128, 256),
    (64, 128, 128),
    (128, 64, 128),
) + _K32_TILE_CONFIGS
_LARGE_BATCH_TILE_CONFIGS = (
    (64, 256, 256),
    (64, 128, 128),
    (128, 64, 128),
) + _K32_TILE_CONFIGS


_PRQ3_WINDOW_BYTES = 64  # P3 seed windows: 64-byte aligned memory blocks
_PRQ3_WINDOW_SLOTS = 4  # ring of windows per row (4 x 64 = the two 128-byte slots)


def _prq3_ring_max_lag(tile_units: int) -> int:
    """Most tiles in flight behind a P3 window load (stages - 1).

    Row bytes start s * 8 bytes into a 64-byte window (s = 0..7). Tile t needs
    8-byte units [U t + s, U t + s + U) (U = tile_units: 6 at K128, 3 at K64) and
    loads the windows it first touches into slot window % 4. Tile t + L must not
    overwrite a window that tile t reads: with s = 7 the worst case, this holds
    while U (L + 1) < 4 * 8 - 8 + 2, i.e. L <= 25 // U - 1 (3 at K128, 7 at K64).
    """
    units = _PRQ3_WINDOW_BYTES // 8
    return (units * _PRQ3_WINDOW_SLOTS - units + 1) // tile_units - 1


def _covering_count(total: int, quantum: int) -> int:
    return (total + quantum - 1) // quantum


def _e8m0_logical_tail_scale_n(size_n: int) -> int:
    return (
        (int(size_n) + _E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT - 1)
        // _E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT
    ) * _E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT


def _normalize_swiglu_limit(swiglu_limit: float | None) -> float | None:
    return normalize_swiglu_limit_for_activation("silu", swiglu_limit)


def _normalize_activation_swiglu_params(
    activation: str,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> tuple[float | None, float, float]:
    activation = normalize_moe_activation(activation)
    return (
        normalize_swiglu_limit_for_activation(activation, swiglu_limit),
        normalize_swiglu_alpha_for_activation(activation, swiglu_alpha),
        normalize_swiglu_beta_for_activation(activation, swiglu_beta),
    )


def _w4a16_num_regs(
    *,
    cta_threads: int,
    cta_m_blocks: int,
    cta_n_blocks: int,
    cta_k_blocks: int,
    uses_m_block_8: bool,
    weight_layout: str = "packed",
    scale_format: str = "e4m3_k16",
    pipeline_stages: int | None = None,
) -> int:
    key = (
        int(cta_threads),
        int(cta_m_blocks),
        int(cta_n_blocks),
        int(cta_k_blocks),
        bool(uses_m_block_8),
    )
    if weight_layout == "prq2":
        # GB10 G128 M1/M8 kernels use 96-102 registers with this two-stage tile.
        # Keep the existing 128-register compact-codec budget for this case.
        if (
            scale_format in ("prq2_g128", *_PRQ2_ROWS_A16_TILE_FORMATS)
            and key == (256, 1, 8, 8, True)
            and (
                pipeline_stages in (None, 2)
                or (
                    scale_format in _PRQ2_ROWS_A16_TILE_FORMATS
                    and pipeline_stages in (3, 4)
                )
            )
        ):
            return 128
        if scale_format in _PRQ2_ROWS_SCALE_FORMATS and key == (128, 1, 8, 8, True):
            # PRQ2 A4 (128 threads on the 128x128 tile): two CTAs per SM.
            return 128
        return 255
    if weight_layout in _COMPACT_BLOCK_LAYOUTS:
        if uses_m_block_8 and (
            cta_threads == 256 or (cta_n_blocks == 4 and cta_k_blocks == 8)
        ):
            return 128
        return 255
    try:
        return _W4A16_REGS_SM121[key]
    except KeyError as exc:
        raise ValueError(
            f"missing W4A16 register count for NVFP4 BF16 specialization {key}"
        ) from exc


def _iq2_xs_stage_bytes(tile_k: int, tile_n: int, codec: str = "iq2_xs") -> int:
    return (
        tile_k * tile_n // block_codec(codec).pack_factor
        + _covering_count(tile_k, block_codec(codec).block_weights) * tile_n * 2
        + tile_k // 32 * tile_n * (block_codec(codec).subscale_bytes // 8)
    )


def _w4a16_pipeline_stages(
    *,
    weight_layout: str,
    tile_n: int,
    tile_k: int,
    uses_m_block_8: bool,
    pipeline_stages: int | None = None,
    scale_format: str = "e4m3_k16",
    small_m_occupancy: int | None = None,
) -> int:
    if pipeline_stages is not None:
        if type(pipeline_stages) is not int or pipeline_stages not in (2, 3, 4, 5):
            raise ValueError("W4A16 pipeline_stages must be 2, 3, 4 or 5")
        return pipeline_stages
    if (
        scale_format in _PRQ2_ROWS_A16_TILE_FORMATS
        and uses_m_block_8
        and tile_n == 128
        and tile_k == 128
    ):
        # The row-major seeds arrive one 128-byte block (4 K tiles) at a time;
        # 4 stages start each block 3 tiles ahead. The 51.9 KB footprint keeps
        # one CTA per SM, which is faster on GB10 at M 4 to 128 than two CTAs
        # with 2 stages (its split-K grid differs from the paired kernel).
        return 4
    if weight_layout in _COMPACT_BLOCK_LAYOUTS and tile_n == 128 and tile_k == 128:
        return 2
    if (
        weight_layout in _COMPACT_BLOCK_LAYOUTS
        and uses_m_block_8
        and tile_n == 64
        and tile_k == 128
    ):
        return 3
    if _w4a16_small_m_double_occupancy(
        weight_layout=weight_layout,
        scale_format=scale_format,
        uses_m_block_8=uses_m_block_8,
        small_m_occupancy=small_m_occupancy,
    ):
        # Three stages leave room for two resident CTAs per SM.
        return 3
    return _STAGES


def _reduction_shared_bytes(tile_n: int, tile_k: int, uses_m_block_8: bool) -> int:
    """Extent of the FP32 stores in the CTA partial reduction.

    M8 uses four vec4 stores with a two-vector stride; larger M uses eight
    contiguous vec4 stores. The K128 first pass also uses a second row eight
    strides away. This is larger than the dense BF16 output tile and may
    extend into the dead activation staging region.
    It must never overlap a codec LUT appended after the GEMM's shared region.
    """
    reduction_rows = int(tile_k) // 64
    if reduction_rows == 0:
        return 0
    vectors = (7 if uses_m_block_8 else 8) + (8 if reduction_rows == 2 else 0)
    return (int(tile_n) // 2) * vectors * 16


@dataclass(frozen=True)
class _CsfStage:
    """Shared-memory layout of one pipeline stage of compressed (CSF) scales.

    A stage covers ``groups`` K16 groups of ``slabs`` 128-row slabs. Byte
    offsets: row bases, 4-bit codes, the exception records of the ``atoms``
    four-group atoms it touches, the record heads of the stage ``stages - 1``
    later, and a window of ``cap + 4`` replacement words per slab.
    """

    slabs: int
    groups: int
    atoms: int
    cap: int
    bases: int
    codes: int
    records: int
    heads: int
    words: int
    bytes: int


def _csf_stage(tile_n: int, tile_k: int) -> _CsfStage:
    slabs, groups = int(tile_n) // 128, int(tile_k) // 16
    atoms = max(1, groups // 4)
    cap = max(8, 4 * groups)
    codes = 128 * slabs
    records = codes + 64 * groups * slabs
    heads = records + 32 * atoms * slabs
    words = heads + 16 * atoms * slabs
    total = words + 4 * (cap + 4) * slabs
    return _CsfStage(
        slabs,
        groups,
        atoms,
        cap,
        0,
        codes,
        records,
        heads,
        words,
        _covering_count(total, 16) * 16,
    )


def _csf_extra_shared_bytes(tile_n: int, tile_k: int, stages: int) -> int:
    """Compressed-scale stages, the first stages' record heads and the storage address."""
    csf = _csf_stage(tile_n, tile_k)
    prologue = _covering_count((stages - 1) * 16 * csf.atoms * csf.slabs, 16) * 16
    return stages * csf.bytes + prologue + 16


def _shared_memory_footprint(
    *,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    uses_m_block_8: bool = False,
    pipeline_stages: int | None = None,
    small_m_occupancy: int | None = None,
    prq2_a4: bool = False,
    prq2_a4_rows: int = 8,
) -> int:
    cta_m = int(cta_m_blocks) * 16
    cta_n = int(tile_n)
    cta_k = int(tile_k)
    stages = _w4a16_pipeline_stages(
        weight_layout=weight_layout,
        tile_n=cta_n,
        tile_k=cta_k,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        scale_format=scale_format,
        small_m_occupancy=small_m_occupancy,
    )
    activation_rows = (
        (int(prq2_a4_rows) if prq2_a4 else 8)
        if uses_m_block_8 and (stages == 3 or prq2_a4)
        else cta_m
    )
    sh_block_meta_size = activation_rows * 16
    sh_a_size = stages * (activation_rows * cta_k) * 2
    staged_weight_bits = int(weight_bits)
    sh_b_size = stages * (cta_k * cta_n * staged_weight_bits // 8)
    if weight_layout == "prq2":
        sh_b_size = stages * _prq2_stage_bytes(
            cta_k, cta_n, scale_format
        ) + _prq2_slot_bytes(cta_n, scale_format)
    elif weight_layout in BLOCK_CODECS:
        sh_b_size = stages * _iq2_xs_stage_bytes(cta_k, cta_n, weight_layout)
    sh_red_size = cta_m * (cta_n + 8) * 2
    sh_bias_size = cta_n * 2
    tmp_size = min(sh_b_size, sh_red_size) + sh_bias_size
    tmp_size = max(max(sh_b_size, sh_red_size), tmp_size)
    sh_s_size = 0
    if weight_layout not in _COMPACT_BLOCK_LAYOUTS:
        sh_s_size = (
            _covering_count(cta_k, _scale_group_size(scale_format)) * cta_n * 2 * stages
        )
    lut_size = (
        block_codec(weight_layout).lut_bytes(selectors=True)
        if weight_layout in BLOCK_CODECS
        else 0
    )
    gemm_size = tmp_size + sh_a_size + sh_s_size + sh_block_meta_size
    route_rows = 8 if uses_m_block_8 else cta_m
    gemm_size = max(
        gemm_size,
        route_rows * 16 + _reduction_shared_bytes(cta_n, cta_k, uses_m_block_8),
    )
    if scale_format == _CSF_SCALE_FORMAT:
        gemm_size += _csf_extra_shared_bytes(cta_n, cta_k, stages)
    return gemm_size + lut_size


def _determine_blocks_per_sm(
    *,
    problem_m: int,
    problem_n: int,
    top_k: int,
    cta_threads: int,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    uses_m_block_8: bool,
    sms: int,
    max_shared_mem: int,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    pipeline_stages: int | None = None,
    small_m_occupancy: int | None = None,
    prq2_a4: bool = False,
    prq2_a4_rows: int = 8,
) -> int:
    num_regs = _w4a16_num_regs(
        cta_threads=cta_threads,
        cta_m_blocks=cta_m_blocks,
        cta_n_blocks=tile_n // 16,
        cta_k_blocks=tile_k // 16,
        uses_m_block_8=uses_m_block_8,
        weight_layout=weight_layout,
        scale_format=scale_format,
        pipeline_stages=pipeline_stages,
    )
    register_bytes = max(num_regs, 1) * int(cta_threads) * 4
    smem_bytes = _shared_memory_footprint(
        cta_m_blocks=cta_m_blocks,
        tile_n=tile_n,
        tile_k=tile_k,
        scale_format=scale_format,
        weight_layout=weight_layout,
        weight_bits=weight_bits,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        small_m_occupancy=small_m_occupancy,
        prq2_a4=prq2_a4,
        prq2_a4_rows=prq2_a4_rows,
    )
    blocks_per_sm_limit = min(
        _DEVICE_MAX_REG_BYTES // register_bytes,
        int(max_shared_mem) // (smem_bytes + 1536),
    )
    if prq2_a4:
        # SM12x: per-SM shared memory = opt-in block limit + 1 KiB, and each CTA
        # reserves 1 KiB; the fused A4 kernel adds a 16-byte readiness slot (the
        # same check as W4A16FusedMoeKernel). The generic 1.5 KiB margin above
        # would leave one CTA per SM for the M16 FC2 G64 tile (49.2 KB).
        blocks_per_sm_limit = min(
            _DEVICE_MAX_REG_BYTES // register_bytes,
            (int(max_shared_mem) + 1024) // (smem_bytes + 16 + 1024),
        )
    if uses_m_block_8 and weight_layout not in _COMPACT_BLOCK_LAYOUTS:
        # Small-M (moe_block_size==8) TC-decode is weight-bandwidth/overhead
        # bound, not parallelism bound (only m*top_k route-blocks of GEMM work).
        # The fused FC1->activation->FC2 path crosses several grid barriers whose
        # tid==0 atomic-counter increment serializes across all grid_x CTAs, so an
        # oversized grid pays barrier-atomic latency proportional to grid_x for no
        # extra GEMM throughput. Pin one persistent CTA per SM to minimize the
        # barrier participant count while still covering the machine for the
        # I_tp=1024 GEMMs. The split-K persistent loop is grid_x-agnostic, so this
        # is numerically identical. Narrow NVFP4 experts may opt into two
        # CTAs per SM (see _w4a16_small_m_occupancy).
        blocks_per_sm_limit = (
            min(blocks_per_sm_limit, 2)
            if _w4a16_small_m_double_occupancy(
                weight_layout=weight_layout,
                scale_format=scale_format,
                uses_m_block_8=uses_m_block_8,
                small_m_occupancy=small_m_occupancy,
            )
            else 1
        )
    elif uses_m_block_8:
        block_limit = 4 if tile_n == 64 and tile_k == 128 else 2
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, block_limit), 1)
    elif cta_m_blocks == 1:
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 4), 1)
    else:
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 2), 1)

    work_cta_count = (int(problem_n) // int(tile_n)) * int(problem_m) * int(top_k) * 4
    if (
        not (weight_layout in _COMPACT_BLOCK_LAYOUTS and uses_m_block_8)
        and work_cta_count < int(sms) * blocks_per_sm_limit
    ):
        blocks_per_sm_limit = max(work_cta_count // int(sms), 1)
    return int(blocks_per_sm_limit)


def _prq2_tile_supported(tile_k: int, tile_n: int, scale_format: str) -> bool:
    if scale_format == _PRQ2_ROWS64_SCALE_FORMAT:
        # A16 tile selection: one G64 scale per K64 tile. (The PRQ2 A4 128x128
        # tile reads two per K128 tile; W4A16GemmKernel admits it for A4 only.)
        return (int(tile_k), int(tile_n)) in ((64, 128), (64, 256))
    # G32/G16 rows (prq2_r32 / prq2_r16) take the prq2_r128 tiles: one aligned scale
    # word per row and K64 slice (two per K128 tile). K64/N128 stays for K % 128 ==
    # 64 (Gemma 4 FC2 K = I = 704), whose only small-batch candidate it is.
    if scale_format in (_PRQ2_ROWS32_SCALE_FORMAT, _PRQ2_ROWS16_SCALE_FORMAT) and (
        int(tile_k),
        int(tile_n),
    ) == (64, 128):
        return True
    return (int(tile_k), int(tile_n)) == (128, 64) or (
        scale_format in ("prq2_g128", *_PRQ2_ROWS_A16_TILE_FORMATS)
        and (int(tile_k), int(tile_n)) in ((128, 128), (64, 256))
    )


def _prq2_stage_bytes(tile_k: int, tile_n: int, scale_format: str) -> int:
    groups = _covering_count(int(tile_k), _scale_group_size(scale_format))
    if scale_format in _PRQ2_ROWS_SCALE_FORMATS:
        # One scale set per K64 slice for G <= 64 (G32/G16 keep their 64 / G
        # groups of a slice in one aligned word).
        groups = _covering_count(int(tile_k), max(_scale_group_size(scale_format), 64))
        # Per row: the aligned 4-byte scale word and its byte offset; plus one
        # 16-byte descriptor of the slot and tile that the stage reads. The
        # seeds live in two slots outside the stages (_prq2_slot_bytes).
        return groups * int(tile_n) * 5 + 16
    return int(tile_k) * int(tile_n) // 4 + groups * int(tile_n)


def _prq2_slot_bytes(tile_n: int, scale_format: str) -> int:
    """Two 128-byte seed slots per row (row-major A4 planes), shared by all stages."""
    if scale_format in _PRQ2_ROWS_SCALE_FORMATS:
        return 2 * _PRQ2_ROWS_SLOT_BYTES * int(tile_n)
    return 0


def _candidate_tile_fits(
    *,
    problem_n: int,
    problem_k: int,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    cta_threads: int,
    max_shared_mem: int,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    allow_logical_tail: bool = False,
    allow_qualified_fc2_tile: bool = False,
    uses_m_block_8: bool = False,
    pipeline_stages: int | None = None,
    small_m_occupancy: int | None = None,
) -> bool:
    if int(tile_k) == -1 or int(tile_n) == -1 or int(cta_threads) == -1:
        return False
    if weight_layout in _COMPACT_BLOCK_LAYOUTS and int(tile_k) > 128:
        return False
    if weight_layout == "prq2" and not _prq2_tile_supported(
        tile_k, tile_n, scale_format
    ):
        return False
    # Compressed scales are staged in whole 128-row slabs and half atoms.
    if scale_format == _CSF_SCALE_FORMAT and (int(tile_n) % 128 or int(tile_k) % 32):
        return False
    scale_group_size = _scale_group_size(scale_format)
    exact_n = int(problem_n) % int(tile_n) == 0
    # Native NVFP4 (ModelOpt E4M3 K16) with K % 128 == 64 (Gemma 4 FC2, I = 704):
    # the last K128 tile is half full (W4A16GemmKernel modelopt_k_half_tail).
    # PRQ row planes read a half last K128 tile and a partial last scale group
    # (W4A16GemmKernel prq_rows_k_half_tail).
    prq_rows = weight_layout == "prq2" and scale_format in _PRQ2_ROWS_SCALE_FORMATS
    exact_k = (
        int(problem_k) % int(tile_k) == 0
        or _modelopt_k_half_tail(weight_layout, scale_format, problem_k, tile_k)
        or (prq_rows and int(problem_k) % int(tile_k) == 64)
    )
    exact_scale_k = int(problem_k) % scale_group_size == 0 or prq_rows
    if not allow_logical_tail:
        if not exact_n or not exact_k:
            return False
        if not exact_scale_k or (
            int(tile_k) % scale_group_size != 0 and weight_layout != "prq2"
        ):
            return False
    elif _normalize_scale_format(scale_format) == "e4m3_k16":
        # Packed E4M3 weights support only an N tail (an FC1 whose N is not a
        # multiple of 128), covering no more N than 128-alignment would.
        if (
            weight_layout != "packed"
            or not exact_k
            or not exact_scale_k
            or int(problem_n) % 64 != 0
            or int(tile_k) % scale_group_size != 0
            or _covering_count(int(problem_n), int(tile_n)) * int(tile_n)
            > _covering_count(int(problem_n), 128) * 128
        ):
            return False
    elif (
        _normalize_scale_format(scale_format) != "e8m0_k32"
        or int(problem_n) % 16 != 0
        or int(problem_k) % 8 != 0
        or int(tile_n) % 16 != 0
        or int(tile_k) % scale_group_size != 0
    ):
        return False
    # The FC2 wave-balanced decode schedule uses one qualified 32x512 tile.
    # Keep the generic tile floor while allowing that exact geometry to pass
    # through the explicit-pin path used by the Torch custom-op boundary.
    wide_n_fc2_tile = (
        allow_qualified_fc2_tile
        and int(tile_k) == 32
        and int(tile_n) == 512
        and int(cta_threads) == 256
    )
    # Generic tile_k = 32 tiles serve only packed E4M3 weights with K = 32 mod 64
    # (e.g. an FC2 whose intermediate size is 160), which no tile_k >= 64 tile
    # divides. Native E8M0 shapes keep their logical K tail.
    k32_tile = (
        int(tile_k) == 32
        and int(problem_k) % 64 != 0
        and int(problem_k) % 32 == 0
        and weight_layout == "packed"
        and _normalize_scale_format(scale_format) == "e4m3_k16"
    )
    if (
        int(tile_n) < 64
        or int(cta_threads) < 128
        or (int(tile_k) < 64 and not wide_n_fc2_tile and not k32_tile)
    ):
        return False
    smem_bytes = _shared_memory_footprint(
        cta_m_blocks=cta_m_blocks,
        tile_n=tile_n,
        tile_k=tile_k,
        scale_format=scale_format,
        weight_layout=weight_layout,
        weight_bits=weight_bits,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        small_m_occupancy=small_m_occupancy,
    )
    return smem_bytes <= int(max_shared_mem)


def _modelopt_k_half_tail(
    weight_layout: str, scale_format: str, size_k: int, tile_k: int
) -> bool:
    """Native NVFP4 K128 tiles over K % 128 == 64: the last tile holds one K64 half.

    The logical-tail staging zero-fills its activations, weights and scales past K,
    so the half adds nothing. This keeps K128 tiles (64 contiguous source bytes per
    row) for the ModelOpt layout when K % 128 == 64.
    """
    return (
        weight_layout == "modelopt"
        and _normalize_scale_format(scale_format) == "e4m3_k16"
        and int(tile_k) == 128
        and int(size_k) % 128 == 64
    )


def _select_tile_config(
    *,
    problem_m: int,
    problem_n: int,
    problem_k: int,
    top_k: int,
    moe_block_size: int,
    sms: int,
    max_shared_mem: int,
    required_cta_threads: int | None = None,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    allow_logical_tail: bool = False,
    small_m_occupancy: int | None = None,
) -> tuple[int, int, int, int]:
    cta_m_blocks = _covering_count(moe_block_size, 16)
    uses_m_block_8 = moe_block_size == 8
    configs = (
        _LARGE_BATCH_TILE_CONFIGS if cta_m_blocks > 1 else _SMALL_BATCH_TILE_CONFIGS
    )
    best_occupancy = 0
    best_tile_config: tuple[int, int, int, int] | None = None
    for tile_k, tile_n, cta_threads in configs:
        if required_cta_threads is not None and int(cta_threads) != int(
            required_cta_threads
        ):
            continue
        if not _candidate_tile_fits(
            problem_n=problem_n,
            problem_k=problem_k,
            cta_m_blocks=cta_m_blocks,
            tile_n=tile_n,
            tile_k=tile_k,
            cta_threads=cta_threads,
            max_shared_mem=int(max_shared_mem) - 512,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_logical_tail,
            small_m_occupancy=small_m_occupancy,
        ):
            continue
        occupancy_problem_n = (
            _covering_count(int(problem_n), int(tile_n)) * int(tile_n)
            if allow_logical_tail
            else int(problem_n)
        )
        blocks_per_sm_limit = _determine_blocks_per_sm(
            problem_m=problem_m,
            problem_n=occupancy_problem_n,
            top_k=top_k,
            cta_threads=cta_threads,
            cta_m_blocks=cta_m_blocks,
            tile_n=tile_n,
            tile_k=tile_k,
            uses_m_block_8=uses_m_block_8,
            sms=sms,
            max_shared_mem=max_shared_mem,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            small_m_occupancy=small_m_occupancy,
        )
        occupancy = blocks_per_sm_limit * (
            cta_threads if weight_layout in _COMPACT_BLOCK_LAYOUTS else 1
        )
        if occupancy > best_occupancy:
            best_occupancy = occupancy
            best_tile_config = (tile_k, tile_n, cta_threads, blocks_per_sm_limit)
    if best_tile_config is None:
        cta_thread_msg = (
            ""
            if required_cta_threads is None
            else f", required_cta_threads={required_cta_threads}"
        )
        raise ValueError(
            "no valid W4A16 tile config for "
            f"M/N/K={problem_m}/{problem_n}/{problem_k}, moe_block_size={moe_block_size}"
            f"{cta_thread_msg}"
        )
    return best_tile_config


@dataclass(frozen=True)
class W4A16GemmCompileResult:
    compiled: object
    tile_n: int
    tile_k: int
    moe_block_size: int
    max_m_blocks: int
    blocks_per_sm: int
    weight_layout: str = "packed"
    scale_format: str = "e4m3_k16"
    w13_layout: str = "w13"
    dense_route_fast_path: bool = False
    trellis_bits: int = 3
    trellis_codebook: str = LUT_E4M3
    trellis_pair_kind: str | None = None
    trellis_rate_axis: str | None = None
    schedule_whole_tiles: bool = False


@dataclass(frozen=True)
class W4A16ActivationCompileResult:
    compiled: object
    rows: int
    intermediate_size: int
    activation: str
    swiglu_limit: float | None
    swiglu_alpha: float
    swiglu_beta: float


@dataclass(frozen=True)
class W4A16TopKSumCompileResult:
    compiled: object
    m: int
    topk: int
    hidden_size: int
    full_rotation: bool = False
    intermediate_hadamard: bool = False
    num_experts: int = 0
    route_num_experts: int = 0
    route_ids_dtype: torch.dtype = torch.int32
    use_expert_map: bool = False
    broadcast_svh: bool = False


@dataclass(frozen=True)
class W4A16FusedMoeCompileResult:
    compiled: object
    size_m: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    activation: str
    apply_router_weight_on_input: bool
    zero_fc2_output: bool
    element_dtype: str
    fast_math: bool
    swiglu_limit: float | None
    swiglu_alpha: float
    swiglu_beta: float
    fc1_tile_n: int
    fc1_tile_k: int
    fc2_tile_n: int
    fc2_tile_k: int
    moe_block_size: int
    max_m_blocks: int
    blocks_per_sm: int
    weight_layout: str = "packed"
    prq2_native_bf16_cvt: bool = False
    w13_layout: str = "w13"
    direct_topk_routes: bool = False
    use_expert_map: bool = False
    scale_format: str = "e4m3_k16"
    tc_decode_fused_sum: bool = False
    prefill_fused_sum_fp32: bool = False
    collect_activation_amax: bool = False
    schedule_whole_tiles: bool = False
    intermediate_rotation: bool = False
    dual_a: bool = False
    trellis_bits: int = 3
    trellis_codebook: str = LUT_E4M3
    fc1_trellis_pair_kind: str | None = None
    fc2_trellis_pair_kind: str | None = None
    full_rotation: bool = False
    intermediate_hadamard: bool = False
    rotation_input_dtype: str = "fp16"
    cta_threads: int = -1
    shared_memory_bytes: int = -1
    broadcast_suh: bool = False
    small_m_direct_launches: tuple[_W4A16SmallMDirectLaunch, ...] = ()
    trellis_direct_lut: bool = False
    fc1_pipeline_stages: int = -1
    fc2_pipeline_stages: int = -1
    prq2_a4: bool = False
    prq_w2s: bool = False
    prq2_a4_static: bool = False


@dataclass(frozen=True)
class _W4A16GemmLaunch:
    kernel: W4A16GemmCompileResult
    c_tmp: torch.Tensor


class _W4A16SmallMDirectLaunch(NamedTuple):
    compiled: object
    grid_x: int
    m: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    topk: int
    activation: str
    fast_math: bool
    topk_ids_dtype: torch.dtype


class _W4A16FC2DirectLaunch(NamedTuple):
    compiled: object
    grid_x: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    topk_ids_dtype: torch.dtype


class MoEMicroKernelW4A16SmallMDirect(MoEMicroKernelBackend):
    """Decode-sized W4A16 specialization using the native ModelOpt layout."""

    _SUPPORTED_M = tuple(range(1, _W4A16_SMALL_M_DIRECT_MAX_M + 1))

    @classmethod
    def is_supported(
        cls,
        *,
        m: int,
        hidden_size: int,
        intermediate_size: int,
        topk: int,
        num_experts: int,
        scale_format: str = "e4m3_k16",
    ) -> bool:
        # E8M0 reads the shared packed scale grid. Both block axes must be /32.
        # The FC2 chunking (256 intermediate values per chunk, fc2_n_chunks)
        # masks a tail inside a single chunk correctly (I=128 oracle-covered),
        # but multi-chunk shards with a partial last chunk (352, 384) index
        # scale columns past the e8m0 grid and corrupt decode outputs — the
        # e4m3_k16 path masks this fine; e8m0 must cover multi-chunk exactly.
        if scale_format == "e8m0_k32":
            fc2_n_chunks = ((int(intermediate_size) // 2) + 127) // 128
            scale_block_ok = (
                int(hidden_size) % 32 == 0
                and int(intermediate_size) % 32 == 0
                and (fc2_n_chunks == 1 or int(intermediate_size) % 256 == 0)
            )
        else:
            scale_block_ok = True
        return (
            int(m) in cls._SUPPORTED_M
            and int(m) <= _W4A16_SMALL_M_DIRECT_MAX_M
            and int(hidden_size) > 0
            and int(hidden_size) % 128 == 0
            and int(intermediate_size) > 0
            and int(intermediate_size) % 16 == 0
            and scale_block_ok
            and 0 < int(topk) <= 32
            and int(num_experts) > 0
            and MoEMicroKernelBackend.is_supported(
                int(m),
                int(hidden_size),
                int(intermediate_size),
                int(topk),
                int(num_experts),
            )
        )

    def __init__(
        self,
        *,
        activation: str,
        fast_math: bool,
        share_input_across_experts: bool,
        share_expert_scales: bool,
        single_token: bool,
        scale_format: str = "e4m3_k16",
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        w13_layout: str = "w13",
        compile_time_phase: int = 0,
    ):
        super().__init__(
            sf_vec_size=16,
            mma_tiler_mn=(64, 128),
            output_tile_count_n=1,
            fast_math=fast_math,
            activation=activation,
            share_input_across_experts=share_input_across_experts,
            share_expert_scales=share_expert_scales,
            single_token=single_token,
            dynamic_down_scale=False,
            w4a16_mode=True,
            scale_format=scale_format,
            e4m3_scale_layout="modelopt",
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            w13_layout=w13_layout,
            compile_time_phase=compile_time_phase,
        )


class W4A16GemmKernel:
    def __init__(
        self,
        *,
        size_m: int,
        size_n: int,
        size_k: int,
        num_experts: int,
        top_k: int,
        mul_topk_weights: bool,
        tile_n: int,
        tile_k: int,
        moe_block_size: int,
        max_m_blocks: int,
        element_dtype: str = "bf16",
        epilogue_activation: str | None = None,
        weight_layout: str = "packed",
        scale_format: str = "e4m3_k16",
        w13_layout: str = "w13",
        trellis_bits: int = 3,
        trellis_codebook: str = LUT_E4M3,
        trellis_pair_kind: str | None = None,
        trellis_rate_axis: str | None = None,
        source_n_rotation: int = 0,
        single_token_route_fast_path: bool = False,
        direct_topk_routes: bool = False,
        dense_route_fast_path: bool = False,
        dual_a: bool = False,
        route_major_a: bool = False,
        fused_topk_sum: bool = False,
        fused_sum_fp32: bool = False,
        fused_sum_topk: int = 1,
        schedule_whole_tiles: bool = False,
        dynamic_num_experts: bool = False,
        schedule_route_block_factor: int = 1,
        pipeline_stages: int | None = None,
        skip_empty_m_blocks: bool | None = None,
        small_m_occupancy: int | None = None,
        prq2_a4: bool = False,
        prq_w2s: bool = False,
        prq2_a4_static: bool = False,
        activation_fast_math: bool = False,
        prq2_a4_wait_tiles: int = 0,
        prq2_a4_signal: bool = False,
        prq1: bool = False,
        prq3: bool = False,
        p1_codebook: str = "dual32",
    ):
        if element_dtype not in {"bf16", "fp16"}:
            raise ValueError(f"unsupported element_dtype {element_dtype!r}")
        # PRQ2 A4: NVFP4 activations (quantized in registers from the BF16 A
        # tile) against the PRQ2 row planes, one m16n8k64 MMA per warp, K64 and
        # N16 per stage. Half the threads of the BF16 tile, so that each warp
        # owns one K64 slice of the K128 stage.
        self.prq2_a4 = bool(prq2_a4)
        # W2-s: the A4 block-scale bytes |g| go through T_G (prq_staging.prq_w2s_*),
        # built per tile from global_scale[e] = G (the per-expert prefill global).
        self.prq_w2s = bool(prq_w2s)
        if self.prq_w2s and not self.prq2_a4:
            raise ValueError("W2-s scales need the PRQ A4 loop")
        # Static activation scales: the A4 input and the FC2 requantization use the
        # multipliers of global_scale's A4 block (rows 2, 3) instead of 1.
        self.prq2_a4_static = bool(prq2_a4_static)
        if self.prq2_a4_static and not self.prq2_a4:
            raise ValueError("static activation scales need the PRQ A4 loop")
        # prq2_a4_silu: the gated (paired gate/up) FC1 epilogue, SiLU or GELU-tanh.
        self.prq2_a4_silu = self.prq2_a4 and epilogue_activation in ("silu", GELU_TANH)
        self.prq2_a4_gelu = self.prq2_a4 and epilogue_activation == GELU_TANH
        # FC1 of PRQ2 A4 accumulates K sequentially (see _prq2_a4_k64_step).
        self.prq2_a4_seq = self.prq2_a4 and epilogue_activation in (
            "relu2",
            "silu",
            GELU_TANH,
        )
        # Small-capacity FC1 (size_m <= 32) with K 1024 (two aligned 128-byte row
        # windows, no row shift): load whole rows per tile (GB10 Nemotron-H N 8/32).
        self.prq2_a4_whole_rows = bool(
            self.prq2_a4_seq and size_k == 1024 and int(size_m) <= 32
        )
        self.activation_fast_math = bool(activation_fast_math)
        # Route-block readiness instead of the FC1 -> FC2 grid barrier: FC1 tiles
        # count their completion per route block; an FC2 tile waits until its
        # block counts prq2_a4_wait_tiles FC1 tiles (the fused kernel's job).
        self.prq2_a4_wait_tiles = int(prq2_a4_wait_tiles)
        self.prq2_a4_signal = bool(prq2_a4_signal)
        # Shared-memory byte offset of the pending FC1 readiness slot (the fused
        # kernel places it after both phases' regions).
        self.prq2_a4_pending_smem_off = 0
        if self.prq2_a4 and not (
            weight_layout == "prq2"
            and scale_format in _PRQ2_ROWS_SCALE_FORMATS
            and element_dtype == "bf16"
            and moe_block_size in (8, 16)
            and (tile_k, tile_n) == (128, 128)
            and epilogue_activation in (None, "relu2", "silu", GELU_TANH)
            and not (mul_topk_weights and epilogue_activation is not None)
            and (
                epilogue_activation not in ("silu", GELU_TANH)
                or (size_n % 128 == 0 and source_n_rotation == 0)
            )
            # G64 rows are the FC2 (K) side of the A4 loop only; G32/G16 rows
            # (P2_B32/B16) serve FC1 and FC2.
            and (
                scale_format
                in (
                    _PRQ2_ROWS_SCALE_FORMAT,
                    _PRQ2_ROWS32_SCALE_FORMAT,
                    _PRQ2_ROWS16_SCALE_FORMAT,
                )
                or epilogue_activation is None
            )
        ):
            raise ValueError(
                "PRQ2 A4 needs prq2_r128/r32/r16 BF16 weights, M8 or M16 route blocks, "
                "a 128x128 tile, and no top-k weight multiply before the activation requant"
            )
        if epilogue_activation in ("silu", GELU_TANH) and not self.prq2_a4:
            raise ValueError("a gated GEMM epilogue exists only for PRQ2 A4")
        if weight_layout not in _WEIGHT_LAYOUTS:
            raise ValueError(f"unsupported W4A16 weight_layout {weight_layout!r}")
        trellis_bits = int(trellis_bits)
        trellis_codebook = str(trellis_codebook).lower()
        scale_format = _normalize_scale_format(scale_format)
        if weight_layout == "modelopt":
            if w13_layout not in _MODEL_OPT_W13_LAYOUTS:
                raise ValueError(f"unsupported W4A16 w13_layout {w13_layout!r}")
        elif weight_layout == "trellis_t256":
            if w13_layout not in _TRELLIS256_W13_LAYOUTS:
                raise ValueError(f"unsupported trellis_t256 w13_layout {w13_layout!r}")
        else:
            w13_layout = "packed"
            if not (
                weight_layout == "prq2" and scale_format in _PRQ2_ROWS_SCALE_FORMATS
            ):
                source_n_rotation = 0
        if weight_layout == "trellis_t256":
            if trellis_codebook not in _TRELLIS256_CODEBOOKS:
                raise ValueError(
                    "trellis_t256 codebook must be one of "
                    f"{sorted(_TRELLIS256_CODEBOOKS)}, got {trellis_codebook!r}"
                )
            if trellis_bits not in _TRELLIS256_BITS:
                raise ValueError(
                    "trellis_t256 bits must be one of "
                    f"{_TRELLIS256_BITS}, got {trellis_bits}"
                )
            validate_codebook_bits(trellis_codebook, trellis_bits)
            if scale_format != "e4m3_k32":
                raise ValueError(
                    "trellis_t256 W4A16 weights require scale_format='e4m3_k32'"
                )
        elif weight_layout == "prq2":
            if element_dtype != "bf16" or not (
                scale_format.startswith("prq2_g")
                or scale_format in _PRQ2_ROWS_SCALE_FORMATS
            ):
                raise ValueError(
                    "PRQ2 requires BF16 activations and signed PRQ2 scales"
                )
            r64_a4_tile = (
                self.prq2_a4
                and scale_format in _PRQ2_ROWS_K64_SCALE_FORMATS
                and (int(tile_k), int(tile_n)) == (128, 128)
            )
            if (
                # Row planes take K % 64 (a partial last G128 group and a half
                # last K128 tile, see prq_rows_k_half_tail); paired planes K128.
                size_k % (64 if scale_format in _PRQ2_ROWS_SCALE_FORMATS else 128)
                or size_n % 64
                or not (
                    _prq2_tile_supported(tile_k, tile_n, scale_format) or r64_a4_tile
                )
            ):
                raise ValueError("PRQ2 requires K128/N64 geometry and supported tiles")
        elif weight_layout in BLOCK_CODECS:
            if element_dtype != "bf16":
                raise ValueError("IQ2_XS W4A16 requires BF16 activations")
            if scale_format != weight_layout:
                raise ValueError("IQ2_XS W4A16 weights require scale_format='iq2_xs'")
            if (
                size_k % max(128, block_codec(weight_layout).block_weights) != 0
                or size_n % 16 != 0
            ):
                raise ValueError(
                    "IQ2_XS W4A16 requires K % 256 == 0 and N % 16 == 0; "
                    f"got N={size_n} K={size_k}"
                )
        trellis_pair_kind = (
            None if trellis_pair_kind is None else str(trellis_pair_kind).upper()
        )
        trellis_rate_axis = (
            None if trellis_rate_axis is None else str(trellis_rate_axis).lower()
        )
        if (trellis_pair_kind is None) != (trellis_rate_axis is None):
            raise ValueError(
                "trellis_pair_kind and trellis_rate_axis must be supplied together"
            )
        if trellis_pair_kind is not None:
            if weight_layout != "trellis_t256":
                raise ValueError("trellis pairs require trellis_t256 weights")
            if trellis_pair_kind not in {
                "P24",
                "P33",
                "P43",
                "P44",
                "PDYNAMIC",
                "P33_P43",
            }:
                raise ValueError(
                    "trellis_pair_kind must be P24, P33, P43, P44, "
                    "PDYNAMIC, or P33_P43, got "
                    f"{trellis_pair_kind!r}"
                )
            if trellis_rate_axis not in {"k", "n"}:
                raise ValueError(
                    f"trellis_rate_axis must be 'k' or 'n', got {trellis_rate_axis!r}"
                )
            if trellis_bits != 3:
                raise ValueError(
                    "Trellis pair decoding requires the trellis_bits=3 base "
                    "specialization"
                )
        if epilogue_activation not in (None, "relu2") and not self.prq2_a4_silu:
            raise ValueError(
                "W4A16 GEMM epilogue activation currently supports only relu2"
            )
        if tile_n % 16 != 0 or tile_k % 16 != 0:
            raise ValueError("tile_n/tile_k must be multiples of 16")
        if weight_layout in _COMPACT_BLOCK_LAYOUTS and tile_k > 128:
            raise ValueError("IQ2_XS warp reduction requires tile_k <= 128")
        if trellis_rate_axis == "n" and (size_n % 256 or tile_n != 256):
            raise ValueError(
                "N-axis trellis pairs require size_n % 256 == 0 and "
                "tile_n=256 so every CTA consumes one complete fixed-rate pair"
            )
        if trellis_rate_axis == "k" and (size_k != 256 or tile_k > 128 or 128 % tile_k):
            raise ValueError(
                "K-axis trellis pairs require size_k=256 and a tile_k that "
                "divides one 128-channel record"
            )
        scale_group_size = _scale_group_size(scale_format)
        has_n_tile_tail = int(size_n) % int(tile_n) != 0
        # PRQ row planes with K % 128 == 64 (Gemma 4 I = 704; any FC1/FC2 K % 64):
        # the last K128 tile holds one K64 slice. A4 skips the second slice
        # (_prq2_a4_k64_step); A16 zero-fills its activations (finite stale seeds
        # times zero). A G128 row has ceil(K/128) scales (partial last group).
        prq_rows_k_half_tail = bool(
            weight_layout == "prq2"
            and scale_format in _PRQ2_ROWS_SCALE_FORMATS
            and int(size_k) % int(tile_k) == 64
        )
        self.prq2_a4_k_half_tail = bool(prq2_a4) and prq_rows_k_half_tail
        self.prq_rows_a16_k_half_tail = not bool(prq2_a4) and prq_rows_k_half_tail
        has_k_tile_tail = int(size_k) % int(tile_k) != 0 and not prq_rows_k_half_tail
        has_scale_k_tail = int(size_k) % scale_group_size != 0 and not (
            weight_layout == "prq2" and scale_format in _PRQ2_ROWS_SCALE_FORMATS
        )
        has_logical_tail = has_n_tile_tail or has_k_tile_tail or has_scale_k_tail
        # Native NVFP4 K128 tiles with a half last tile: the K-tail part of the
        # logical-tail staging (zero activations, weights and scales past K).
        modelopt_k_half_tail = (
            _modelopt_k_half_tail(weight_layout, scale_format, size_k, tile_k)
            and not has_n_tile_tail
            and not has_scale_k_tail
        )
        packed_e4m3_n_tail = (
            weight_layout == "packed"
            and scale_format == "e4m3_k16"
            and has_n_tile_tail
            and not has_k_tile_tail
            and not has_scale_k_tail
            and int(size_n) % 64 == 0
        )
        if modelopt_k_half_tail:
            pass
        elif has_logical_tail:
            if not packed_e4m3_n_tail and (
                weight_layout != "modelopt" or scale_format != "e8m0_k32"
            ):
                raise ValueError(
                    "W4A16 logical tail tiles are only supported for native "
                    "E8M0 K/32 weights and packed E4M3 N tails"
                )
            if int(size_n) % 16 != 0:
                raise ValueError("W4A16 logical tail tiles require size_n % 16 == 0")
            if int(size_k) % 8 != 0:
                raise ValueError("W4A16 logical tail tiles require size_k % 8 == 0")
            if int(tile_k) % scale_group_size != 0:
                raise ValueError(
                    "W4A16 logical tail tiles require tile_k multiples of "
                    f"{scale_group_size}"
                )
        else:
            if size_n % tile_n != 0:
                raise ValueError("size_n must be divisible by tile_n")
            if size_k % tile_k != 0 and not prq_rows_k_half_tail:
                raise ValueError("size_k must be divisible by tile_k")
            if scale_format == "e8m0_k32" and (size_k % 32 != 0 or tile_k % 32 != 0):
                raise ValueError(
                    "E8M0 K/32 W4A16 scales require size_k/tile_k multiples of 32"
                )
            if scale_format == "e4m3_k32" and (size_k % 32 != 0 or tile_k % 32 != 0):
                raise ValueError(
                    "E4M3 K/32 W4A16 scales require size_k/tile_k multiples of 32"
                )
        if moe_block_size not in _ALLOWED_ROUTED_SIZES:
            raise ValueError(f"unsupported moe_block_size {moe_block_size}")
        if moe_block_size != 8 and moe_block_size % 16 != 0:
            raise ValueError("moe_block_size must be 8 or a multiple of 16")
        cta_threads = tile_n * tile_k // (128 if self.prq2_a4 else 64)
        if cta_threads not in (128, 256):
            raise ValueError("W4A16 GEMM expects 128 or 256 CTA threads")
        self.size_m = int(size_m)
        self.size_n = int(size_n)
        self.size_k = int(size_k)
        self.num_experts = int(num_experts)
        self.dynamic_num_experts = bool(dynamic_num_experts)
        if self.dynamic_num_experts and weight_layout not in {
            "packed",
            "trellis_t256",
            "iq2_xs",
            "iq2_xxs",
            "q8_0",
            "prq2",
        }:
            raise ValueError(
                "dynamic_num_experts is only supported for packed and "
                "native compressed-codebook weights"
            )
        self.top_k = int(top_k)
        self.mul_topk_weights = bool(mul_topk_weights)
        self.tile_n = int(tile_n)
        self.tile_k = int(tile_k)
        self.cta_n_blocks = int(tile_n // 16)
        self.cta_k_blocks = int(tile_k // 16)
        self.cta_threads = int(cta_threads)
        self.moe_block_size = int(moe_block_size)
        self.element_dtype = element_dtype
        self.is_fp16 = element_dtype == "fp16"
        self.epilogue_relu2 = epilogue_activation == "relu2"
        self.weight_layout = weight_layout
        self.trellis_bits = trellis_bits
        self.trellis_codebook = trellis_codebook
        self.trellis_pair_kind = trellis_pair_kind
        self.trellis_rate_axis = trellis_rate_axis
        self.weight_layout_trellis256_pair = trellis_pair_kind is not None
        self.trellis_pair_dynamic = trellis_pair_kind in {"PDYNAMIC", "P33_P43"}
        self.trellis_pair_compact_offsets = trellis_pair_kind == "P33_P43"
        static_pair_rates = {
            "P24": (2, 4),
            "P33": (3, 3),
            "P43": (4, 3),
            "P44": (4, 4),
        }
        self.trellis_pair_low_bits, self.trellis_pair_high_bits = static_pair_rates.get(
            trellis_pair_kind, (3, 3)
        )
        self.lut_e4m3_smem = False
        self.trellis_direct_lut = False
        # Large-M route blocks only issue the MMAs of 16-row blocks that hold
        # live routes; padded rows of a partial block are never read back.
        self.skip_empty_m_blocks = (
            os.environ.get("B12X_W4A16_SKIP_EMPTY_M_BLOCKS", "1") == "1"
            if skip_empty_m_blocks is None
            else skip_empty_m_blocks
        )
        # Small-M stripe split-K: opt out of the one-tile-per-CTA fast path
        # so decode-heavy small-M phases spread each mn-tile's K range across
        # multiple CTAs (existing tail scheduling plus cross-CTA finalize).
        self.small_m_splitk = (
            weight_layout in _COMPACT_BLOCK_LAYOUTS and moe_block_size == 8
        ) or _w4a16_small_m_splitk_enabled()
        self.weight_layout_trellis256 = weight_layout == "trellis_t256"
        self.prq2 = weight_layout == "prq2"
        # Read the row-major A4 planes instead of the A16 paired-row planes.
        self.prq2_rows = self.prq2 and scale_format in _PRQ2_ROWS_SCALE_FORMATS
        # P1 (PRQ1, b12x._lib.prq_codec.P1) row planes: one uint16 seed per K16
        # (16 weights) where P2 has one int32 seed pair. A seed
        # gives the same two E2M1 words as a P2 pair. A row holds K/8 bytes, so
        # rows start on 8-byte boundaries when K % 128 == 64 (Gemma 4 FC2 K 704).
        # P1 staging (_stage_prq1_seeds) counts 8-byte "halves" (K64) and reads
        # 16-byte chunks of absolute 128-byte line windows, for A16 and A4.
        self.prq1 = bool(prq1)
        # P1 seed codebook (b12x._lib.prq_codec.P1_CODEBOOKS), compile-time.
        self.p1_codebook = str(p1_codebook)
        if self.prq1 and not (
            self.prq2_rows and size_k % 64 == 0 and self.tile_k in (64, 128)
        ):
            raise ValueError(
                "PRQ1 needs PRQ2 row planes, K % 64 == 0 and K64/K128 tiles"
            )
        # P3 (PRQ3, b12x._lib.prq_codec.P3) row planes: int32 [E,N,3K/32], one
        # 24-bit container (two 12-bit seeds) per K8, P3.seed_bytes(K) bytes per
        # row (24 per K64). Rows start on 8-byte boundaries (16-byte when
        # K % 128 == 0). _stage_prq3_seeds loads whole 64-byte aligned memory
        # windows (full DRAM sectors, not 48-byte row pieces) into a 4-slot ring
        # per row (the two 128-byte slots); the decode adds the row's start
        # offset in its first window (_prq2_row_shift, 8-byte units, 0..7).
        self.prq3 = bool(prq3)
        if self.prq3 and (
            self.prq1
            or not (self.prq2_rows and size_k % 64 == 0 and self.tile_k in (64, 128))
        ):
            raise ValueError(
                "PRQ3 needs PRQ2 row planes, K % 64 == 0 and K64/K128 tiles"
            )
        # 8-byte ring units per tile and per row (byte counts from P3.seed_bytes).
        self.prq3_tile_units = P3.seed_bytes(self.tile_k) // 8 if self.prq3 else 0
        self.prq3_row_units = P3.seed_bytes(size_k) // 8 if self.prq3 else 0
        self.prq3_tile_bytes = P3.seed_bytes(self.tile_k) if self.prq3 else 0
        # 16-byte copies when every tile starts on a 16-byte boundary of a
        # 16-byte aligned row (K % 128 == 0 and K128 tiles); else 8-byte copies.
        self.prq3_copy16 = bool(
            self.prq3 and size_k % 128 == 0 and P3.seed_bytes(self.tile_k) % 16 == 0
        )
        # P2 rows with G32/G16 scales (prq2_r32, prq2_r16): G / 16, else 0. The
        # four K16 blocks of a K64 slice use 64 / G groups, which lie in one
        # aligned scale word (K % 64 == 0); A4 loop only (per-word signs, one
        # SFA byte per K16 block).
        self.prq2_rows_g16 = (
            _scale_group_size(scale_format) // 16
            if self.prq2_rows and _scale_group_size(scale_format) in (16, 32)
            else 0
        )
        if self.prq2_rows_g16 and (size_k % 64 or self.tile_k not in (64, 128)):
            raise ValueError(
                "P1/P2/P3 G32/G16 row planes need K % 64 == 0 and K64/K128 tiles"
            )
        # P1 A16 M8 decode with a K-permuted fragment.
        # Each warp owns K32 of a stage (two K16 steps). Lane q of a quad expands
        # one E2M1 word (seed q / 2, word q % 2: K 8q..8q+7 of the K32) once per
        # stage and N16 block, instead of four lanes expanding both words of the
        # same seed at each K16 step. The activation fragment takes the same K
        # permutation (_load_a_registers_m8). The final value set must be
        # decided after the stage geometry (b_sh_wr_iters) below.
        self.prq1_a16_perm = (
            self.prq1
            and not self.prq2_a4
            # G32/G16 rows have several scale groups per lane K32: unpermuted decode.
            and not self.prq2_rows_g16
        )
        # Two scale sets per K128 stage, one per K64 slice: G64 (PRQ2 A4 FC2 on
        # prq2_r64 rows), and G32/G16 (prq2_r32, prq2_r16).
        self.prq2_rows_two_scales = bool(
            self.prq2_rows
            and self.tile_k // max(_scale_group_size(scale_format), 64) == 2
        )
        # Match Ganesh's PRQ2 consumer; older toolchains retain byte expansion.
        self.prq2_native_bf16_cvt = self.prq2 and (
            cutlass.CUDA_VERSION.major,
            cutlass.CUDA_VERSION.minor,
        ) >= (13, 2)
        self.weight_layout_block = weight_layout in _COMPACT_BLOCK_LAYOUTS
        self.iq2_xxs = weight_layout == "iq2_xxs"
        self.q8 = weight_layout == "q8_0"
        self.block_pack_factor = (
            4
            if self.prq2
            else block_codec(weight_layout).pack_factor
            if self.weight_layout_block
            else 1
        )
        self.block_k = (
            _scale_group_size(scale_format)
            if self.prq2
            else block_codec(weight_layout).block_weights
            if self.weight_layout_block
            else 256
        )
        self.block_metadata_bytes = (
            1
            if self.prq2
            else block_codec(weight_layout).metadata_bytes
            if self.weight_layout_block
            else 0
        )
        self.block_tile_bytes = 256 // self.block_pack_factor
        self.iq2_xs_smem_lut = False
        self.weight_layout_trellis256_proj = (
            self.weight_layout_trellis256 and w13_layout == "trellis_t256_proj"
        )
        if self.weight_layout_trellis256_proj and (
            self.size_n % 2 != 0 or (self.size_n // 2) % self.tile_n != 0
        ):
            raise ValueError(
                "trellis_t256_proj requires each FC1 projection to contain "
                "an integral number of CTA N tiles"
            )
        self.b_region_variable = (
            self.weight_layout_trellis256 or self.weight_layout_block
        )
        self.b_bundle_rows = 2
        self.scale_format = scale_format
        self.csf_scales = scale_format == _CSF_SCALE_FORMAT
        self.native_nvfp4_scales = (
            weight_layout == "modelopt" and scale_format == "e4m3_k16"
        )
        self.scale_format_e8m0_k32 = scale_format == "e8m0_k32"
        # k32 scale cadence (two K16 rows share one scale group); the scale
        # DECODE stays keyed on scale_format_e8m0_k32 (e4m3_k32 uses the e4m3
        # decode arm, its 2**116 compensation lives in the global_scale tensor).
        self.scale_k32 = scale_format in ("e8m0_k32", "e4m3_k32")
        self.scale_group_size = int(scale_group_size)
        self.scale_k_groups = _covering_count(self.size_k, self.scale_group_size)
        self.n_tiles = _covering_count(self.size_n, self.tile_n)
        self.k_tiles = _covering_count(self.size_k, self.tile_k)
        self.covered_size_n = self.n_tiles * self.tile_n
        self.covered_size_k = self.k_tiles * self.tile_k
        self.has_n_tile_tail = bool(has_n_tile_tail)
        self.has_k_tile_tail = bool(has_k_tile_tail)
        self.has_scale_k_tail = bool(has_scale_k_tail)
        self.has_logical_tail = bool(has_logical_tail)
        self.modelopt_row_prefetch = (
            weight_layout == "modelopt"
            and _normalize_scale_format(scale_format) == "e4m3_k16"
            and int(tile_k) == 128
            and (int(size_k) // 2) % 64 != 0
        )
        # Only the last N tile of a packed E4M3 N tail reads past size_n. Its
        # extra output columns are never stored (_drain_output_smem_tail).
        self.packed_n_tail = bool(packed_e4m3_n_tail)
        self.scale_size_n = (
            _e8m0_logical_tail_scale_n(self.size_n)
            if self.scale_format_e8m0_k32 and self.has_n_tile_tail
            else self.size_n
        )
        self.scale_n_groups = self.scale_size_n // 16
        self.w13_layout = w13_layout
        self.source_n_rotation = int(source_n_rotation)
        self.single_token_route_fast_path = bool(single_token_route_fast_path)
        self.direct_topk_routes = bool(direct_topk_routes)
        self.dense_route_fast_path = bool(dense_route_fast_path)
        if self.dense_route_fast_path and (
            self.direct_topk_routes
            or self.single_token_route_fast_path
            or self.num_experts != 1
            or self.top_k != 1
            or self.mul_topk_weights
        ):
            raise ValueError(
                "dense_route_fast_path requires E=1, top_k=1, no top-k weights, "
                "and no other route fast path"
            )
        self.dual_a = bool(dual_a)
        if self.dual_a and not self.weight_layout_trellis256_proj:
            raise ValueError(
                "dual_a is only valid for projection-major trellis_t256 FC1"
            )
        self.route_major_a = bool(route_major_a)
        if self.route_major_a and not self.dual_a:
            raise ValueError("route_major_a requires the exact dual-A FC1 path")
        self.fused_topk_sum = bool(fused_topk_sum)
        self.fused_sum_fp32 = bool(fused_sum_fp32)
        self.fused_sum_topk = int(fused_sum_topk)
        # Whole-tile persistent scheduling: every mn-tile is computed by one
        # CTA over the full K (grid-strided waves, ragged last wave), skipping
        # the split-K tail machinery entirely. Requires the host to bound the
        # wave count; used by the exact-geometry hybrid decode schedule.
        self.schedule_whole_tiles = bool(schedule_whole_tiles)
        self.schedule_route_block_factor = int(schedule_route_block_factor)
        # PRQ2 only: route-packed large-M GEMMs run every mn-tile over the full K in
        # one CTA (no cross-CTA split-K tail). Each route then has one FP32 summation
        # order, independent of its position in the route pack, so the route values
        # do not change from call to call (the fused FP32 route sum, when enabled,
        # still adds them in an unordered way). Other codecs keep their schedule.
        self.prefill_whole_tiles = bool(
            weight_layout == "prq2"
            and (int(moe_block_size) > 8 or self.prq2_a4_seq)
            and not self.direct_topk_routes
            and not self.dense_route_fast_path
        )
        if self.schedule_route_block_factor < 1:
            raise ValueError("schedule_route_block_factor must be >= 1")
        if self.schedule_route_block_factor != 1 and (
            not self.schedule_whole_tiles
            or self.direct_topk_routes
            or self.dense_route_fast_path
        ):
            raise ValueError(
                "grouped route-block scheduling requires route-packed "
                "whole-tile execution"
            )
        if (
            self.schedule_whole_tiles
            and not self.direct_topk_routes
            and not self.weight_layout_trellis256
        ):
            raise ValueError(
                "schedule_whole_tiles requires direct_topk_routes or trellis_t256"
            )
        if self.fused_topk_sum and self.fused_sum_topk < 1:
            raise ValueError("fused_sum_topk must be >= 1")
        if self.fused_sum_fp32 and not self.fused_topk_sum:
            raise ValueError("fused_sum_fp32 requires fused_topk_sum")
        self.cta_m_blocks = int(_covering_count(moe_block_size, 16))
        # PRQ2 A4 runs the M8 machinery also at M16 route blocks: the K64 step
        # issues one N8 token MMA per 8-row half (shared weight fragments), and
        # the epilogues run once per half (_finish_tile).
        self.prq2_a4_rows = int(moe_block_size) if self.prq2_a4 else 8
        self.uses_m_block_8 = moe_block_size == 8 or self.prq2_a4
        # P1 A16 M8: three stages and two CTAs per
        # SM (<= 128 registers via min_blocks_per_mp). The P1 decode is
        # latency-bound at one CTA (two warps per SM sub-partition); P1 seeds
        # fill a 128-byte slot window per 8 K128 tiles, so three stages keep it.
        self.prq1_a16_double_occupancy = (
            bool(prq1)
            and not self.prq2_a4
            and self.uses_m_block_8
            and pipeline_stages is None
        )
        # P1 A16 at 128-thread CTAs: 64-byte
        # seed slot windows (K512 per window) halve the two slots, so three
        # CTAs fit per SM (four also fit, but were slower on GB10; Gemma 4 I704:
        # FC1 64x128 / FC2 128x64 tiles).
        self.rows_slot_bytes = (
            _PRQ2_ROWS_SLOT_BYTES // 2
            if self.prq1_a16_double_occupancy and self.cta_threads == 128
            else _PRQ2_ROWS_SLOT_BYTES
        )
        self.stages = _w4a16_pipeline_stages(
            weight_layout=weight_layout,
            tile_n=self.tile_n,
            tile_k=self.tile_k,
            uses_m_block_8=self.uses_m_block_8,
            pipeline_stages=3 if self.prq1_a16_double_occupancy else pipeline_stages,
            scale_format=scale_format,
            small_m_occupancy=small_m_occupancy,
        )
        if self.prq2_rows and self.stages - 1 > (
            self.rows_slot_bytes * 8 // self.tile_k - 1
            if self.prq1
            else _prq3_ring_max_lag(self.prq3_tile_units)
            if self.prq3
            else p2_row_planes_max_stages(self.tile_k, self.size_k) - 1
        ):
            # A slot is refilled stages - 1 tiles ahead; the previous block in it
            # must be complete by then.
            raise ValueError(
                "PRQ row planes allow at most 128*4/tile_k + 1 pipeline stages "
                "(P2 with an odd K/64 count: 128*4/tile_k)"
            )
        self.max_m_blocks = int(max_m_blocks)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            self.sms = int(props.multi_processor_count)
            max_shared_mem = int(
                getattr(props, "shared_memory_per_block_optin", _DEFAULT_MAX_SHARED_MEM)
            )
        else:
            self.sms = 120
            max_shared_mem = _DEFAULT_MAX_SHARED_MEM
        self.max_shared_mem = max_shared_mem
        self.blocks_per_sm = _determine_blocks_per_sm(
            problem_m=self.size_m,
            problem_n=self.covered_size_n,
            top_k=self.top_k,
            cta_threads=self.cta_threads,
            cta_m_blocks=self.cta_m_blocks,
            tile_n=self.tile_n,
            tile_k=self.tile_k,
            uses_m_block_8=self.uses_m_block_8,
            sms=self.sms,
            max_shared_mem=max_shared_mem,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=(
                max(4, self.trellis_bits) if self.weight_layout_trellis256 else 4
            ),
            pipeline_stages=self.stages,
            small_m_occupancy=small_m_occupancy,
            prq2_a4=self.prq2_a4,
            prq2_a4_rows=self.prq2_a4_rows,
        )
        if self.prq1_a16_double_occupancy:
            smem_bytes = (
                _shared_memory_footprint(
                    cta_m_blocks=self.cta_m_blocks,
                    tile_n=self.tile_n,
                    tile_k=self.tile_k,
                    scale_format=scale_format,
                    weight_layout=weight_layout,
                    uses_m_block_8=self.uses_m_block_8,
                    pipeline_stages=self.stages,
                )
                - 2 * (_PRQ2_ROWS_SLOT_BYTES - self.rows_slot_bytes) * self.tile_n
            )
            # SM12x: per-SM shared memory = opt-in block limit + 1 KiB; each CTA
            # reserves 1 KiB (as for PRQ2 A4 in _determine_blocks_per_sm).
            self.blocks_per_sm = max(
                1,
                min(
                    3 if self.rows_slot_bytes < _PRQ2_ROWS_SLOT_BYTES else 2,
                    (int(max_shared_mem) + 1024) // (smem_bytes + 16 + 1024),
                ),
            )

        # W4A16 shared-memory geometry, in int4 units unless noted.
        self.a_sh_stride = 16 * self.cta_k_blocks // 8
        self.a_sh_stage = self.a_sh_stride * (
            # PRQ2 A4 reads token rows 0..7 (M8) or 0..15 (M16) only.
            self.prq2_a4_rows
            if self.prq2_a4
            else 8
            if self.uses_m_block_8 and self.stages == 3
            else 16 * self.cta_m_blocks
        )
        self.a_gl_rd_delta_o = 16 * self.cta_k_blocks // 8
        self.a_sh_wr_delta = self.a_sh_stride * (
            self.cta_threads // self.a_gl_rd_delta_o
        )
        self.a_sh_wr_iters = _covering_count(self.a_sh_stage, self.a_sh_wr_delta)
        self.a_sh_rd_delta_i = self.a_sh_stride * 16

        self.b_sh_stride = ((self.cta_n_blocks * 16) * 16 // _PACK_FACTOR) // 4
        self.b_thread_vecs = 1
        self.b_sh_stride_threads = self.b_sh_stride
        self.b_sh_stage = self.b_sh_stride * self.cta_k_blocks
        self.b_sh_wr_iters = self.b_sh_stage // self.cta_threads
        if self.prq1_a16_perm and self.b_sh_wr_iters != 2:
            self.prq1_a16_perm = False
        if self.prq2_a4 and self.b_sh_wr_iters != 4:
            raise ValueError(
                "PRQ2 A4 needs four K16 steps (one K64) per warp and stage"
            )
        # Native t256 uses 4*bits bytes per 32 codes;
        # packed/modelopt use 16 bytes for the same logical unit.
        self.b_unit_bytes = 16
        if self.weight_layout_trellis256:
            self.b_unit_bytes = 4 * self.trellis_bits
            if self.weight_layout_trellis256_pair:
                if self.trellis_rate_axis == "k":
                    self.b_unit_bytes = 16
                elif self.trellis_pair_compact_offsets:
                    self.b_unit_bytes = 14
                elif not self.trellis_pair_dynamic:
                    self.b_unit_bytes = 2 * (
                        self.trellis_pair_low_bits + self.trellis_pair_high_bits
                    )
        self.b_sh_stage_bytes = self.b_sh_stage * self.b_unit_bytes
        if self.prq2:
            self.b_sh_stage_bytes = _prq2_stage_bytes(
                self.tile_k, self.tile_n, scale_format
            )
        elif self.weight_layout_block:
            self.b_sh_stage_bytes = _iq2_xs_stage_bytes(
                self.tile_k, self.tile_n, weight_layout
            )
        if self.b_region_variable:
            if self.b_sh_stage_bytes % 16 != 0:
                raise ValueError(
                    "trellis B stage bytes must be a multiple of 16; "
                    f"got {self.b_sh_stage_bytes}"
                )
            self.b_sh_chunks = self.b_sh_stage_bytes // 16
            self.b_sh_wr_iters_var = _covering_count(self.b_sh_chunks, self.cta_threads)
        else:
            self.b_sh_chunks = self.b_sh_stage
            self.b_sh_wr_iters_var = self.b_sh_wr_iters

        self.s_sh_stride = 16 * self.cta_n_blocks // 16
        self.s_tb_groups = (
            self.cta_k_blocks // 2 if self.scale_k32 else self.cta_k_blocks
        )
        self.s_sh_stage = (
            0 if self.weight_layout_block else self.s_tb_groups * self.s_sh_stride
        )
        self.tb_n_warps = self.cta_n_blocks // 4

        sh_block_route_indices = self.moe_block_size // 4
        sh_rd_block_route_indices = self.moe_block_size // 4
        sh_block_topk_weights = self.moe_block_size // 2
        self.sh_valid_count_off = (
            sh_block_route_indices + sh_rd_block_route_indices + sh_block_topk_weights
        )
        self.sh_route_off = 0
        self.sh_rd_route_off = sh_block_route_indices
        self.sh_topk_off = sh_block_route_indices + sh_rd_block_route_indices

        sh_red_size = (2 * self.cta_n_blocks + 1) * 16 * self.cta_m_blocks
        # B region size in int4 (16-byte) units, rounded up to a 16-byte
        # multiple so the following SMEM regions keep their 16-byte alignment
        # (exact for all supported tiles since b_sh_stage is a multiple of 4).
        sh_b_size = _covering_count(
            self.stages * self.b_sh_stage_bytes
            + (
                _prq2_slot_bytes(self.tile_n, scale_format)
                * self.rows_slot_bytes
                // _PRQ2_ROWS_SLOT_BYTES
                if self.prq2
                else 0
            ),
            16,
        )
        sh_size_min = min(sh_red_size, sh_b_size)
        sh_size_max = max(sh_red_size, sh_b_size)
        sh_bias_size = self.cta_n_blocks * 16 // 8
        sh_b_red_bias_size = max(sh_size_max, sh_size_min + sh_bias_size)
        self.sh_b_off = self.sh_valid_count_off
        self.sh_red_off = self.sh_valid_count_off
        self.sh_s_off = self.sh_valid_count_off + sh_b_red_bias_size
        self.sh_a_off = self.sh_s_off + self.stages * self.s_sh_stage
        self.shared_int4 = self.sh_a_off + self.stages * self.a_sh_stage
        self.shared_int4 = max(
            self.shared_int4,
            self.sh_red_off
            + _reduction_shared_bytes(self.tile_n, self.tile_k, self.uses_m_block_8)
            // 16,
        )
        # Compressed scales stage after every other region: the partial
        # reduction never reaches them, and each tile restages its own.
        if self.csf_scales:
            if (
                weight_layout != "packed"
                or self.tile_n % 128
                or self.tile_k % 32
                or self.size_n % self.tile_n
                or self.size_k % self.tile_k
                or self.size_k % 64
                or self.has_logical_tail
                or self.has_n_tile_tail
                or self.has_k_tile_tail
                or self.has_scale_k_tail
            ):
                raise ValueError(
                    "compressed W4A16 scales need packed weights, 128-row N "
                    "tiles and whole K32 stages"
                )
            # Storage geometry of b12x/_lib/quant/nvfp4_csf_packed.py: one
            # block per expert (slab fixed streams, then atom records); the
            # records address replacement words from the storage start.
            if self.b_sh_wr_iters < 2:
                raise ValueError("compressed W4A16 scales need two K16 steps per stage")
            self.csf = _csf_stage(self.tile_n, self.tile_k)
            self.csf_slabs = self.size_n // 128
            self.csf_atoms_per_slab = self.size_k // 64
            self.csf_slab_bytes = 128 + 64 * (self.size_k // 16)
            self.csf_records_in_block = self.csf_slabs * self.csf_slab_bytes
            self.csf_block_bytes = self.csf_records_in_block + (
                self.csf_slabs * self.csf_atoms_per_slab * 32
            )
            self.sh_csf_off = self.shared_int4
            self.sh_csf_prologue_off = self.sh_csf_off + self.stages * (
                self.csf.bytes // 16
            )
            # The storage address, for replacement words past a stage's window.
            self.sh_csf_address_off = self.sh_csf_prologue_off + _covering_count(
                (self.stages - 1) * 16 * self.csf.atoms * self.csf.slabs, 16
            )
            self.shared_int4 = self.sh_csf_address_off + 1
        if self.prq_w2s:
            # Its own region: no other phase region of the tile reaches it.
            self.sh_w2s_off = self.shared_int4
            self.shared_int4 += W2S_TABLE_BYTES // 16
        if self.prq2_a4_static:
            # The FC2 input multiplier (row 3 of the FC1 A4 global block) for the
            # FC1 epilogue requantization; one 16-byte unit of its own.
            self.sh_static_gs_off = self.shared_int4
            self.shared_int4 += 1
        self.shared_words = self.shared_int4 * 4
        if self.shared_words * 4 > int(max_shared_mem):
            raise ValueError(
                "W4A16 shared-memory footprint exceeds device opt-in limit: "
                f"{self.shared_words * 4} > {int(max_shared_mem)} bytes "
                f"(layout={self.weight_layout})"
            )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        key = (
            self.size_n,
            self.size_k,
            self.covered_size_n,
            self.covered_size_k,
            self.scale_k_groups,
            self.has_logical_tail,
            None if self.dynamic_num_experts else self.num_experts,
            self.dynamic_num_experts,
            self.top_k,
            self.mul_topk_weights,
            self.tile_n,
            self.tile_k,
            self.stages,
            self.cta_threads,
            self.moe_block_size,
            self.element_dtype,
            self.epilogue_relu2,
            self.weight_layout,
            self.trellis_bits,
            self.trellis_codebook,
            self.trellis_pair_kind,
            self.trellis_rate_axis,
            self.scale_format,
            self.native_nvfp4_scales,
            self.w13_layout,
            self.source_n_rotation,
            self.single_token_route_fast_path,
            self.direct_topk_routes,
            self.dense_route_fast_path,
            self.dual_a,
            self.route_major_a,
            self.fused_topk_sum,
            self.fused_sum_fp32,
            self.fused_sum_topk,
            self.size_m if self.fused_sum_fp32 else None,
            self.cta_m_blocks,
            self.uses_m_block_8,
            self.shared_words,
            # Launch bounds are part of the compiled kernel.  Keep binaries
            # planned for different residency targets out of the same cache
            # entry even when their arithmetic geometry otherwise matches.
            self.blocks_per_sm,
            self.schedule_whole_tiles,
            self.schedule_route_block_factor,
            self.lut_e4m3_smem,
            self.trellis_direct_lut,
            self.small_m_splitk,
            self.skip_empty_m_blocks,
        )
        return (
            key
            + (self.modelopt_row_prefetch, self.prq2_native_bf16_cvt)
            + (("prefill_whole_tiles",) if self.prefill_whole_tiles else ())
            + (
                (
                    "prq2_a4",
                    self.prq2_a4_silu,
                    self.prq2_a4_gelu,  # SiLU and GELU-tanh share prq2_a4_silu
                    self.prq2_a4_seq,
                    self.activation_fast_math,
                    self.prq2_a4_wait_tiles,
                    self.prq2_a4_signal,
                    self.prq2_a4_whole_rows,
                    self.prq2_a4_rows,
                    self.prq_w2s,
                    self.prq2_a4_static,
                )
                if self.prq2_a4
                else ()
            )
            + (
                ("prq1", self.p1_codebook, self.prq1_a16_perm, self.rows_slot_bytes)
                if self.prq1
                else ()
            )
            + (("prq3",) if self.prq3 else ())
        )

    @cute.jit
    def _activation_smem_permuted_offset(self, i: Int32) -> Int32:
        row = i // Int32(self.a_gl_rd_delta_o)
        # The XOR swizzle must stay inside one activation row. A tile_k=32
        # row holds only four int4s.
        swizzle_mask = min(7, self.a_gl_rd_delta_o - 1)
        return Int32(self.a_gl_rd_delta_o) * row + (
            (i - row * Int32(self.a_gl_rd_delta_o)) ^ (row & Int32(swizzle_mask))
        )

    @cute.jit
    def _int4_addr(self, smem_base: Int32, int4_off: Int32) -> Int32:
        return smem_base + int4_off * Int32(16)

    @cute.jit
    def _iq2_xs_descriptor_offset(
        self, expert_idx: Int32, global_k16: Int32, global_n16: Int32
    ):
        tile = (
            Int64(expert_idx) * Int64(self.size_n // 64) + Int64(global_n16 // Int32(4))
        ) * Int64(self.size_k // 128) + Int64(global_k16 // Int32(8))
        return tile * Int64(32 * self.block_tile_bytes // 4) + (
            Int64(global_k16 % Int32(8)) * Int64(4) + Int64(global_n16 % Int32(4))
        ) * Int64(self.block_tile_bytes // 4)

    @cute.jit
    def _dequant_e2m1x4_to_elem2x2(self, packed: Uint32):
        if cutlass.const_expr(self.is_fp16):
            return packed_dequant_e2m1x4_to_half2x2(packed)
        return packed_dequant_e2m1x4_to_bfloat2x2(packed)

    @cute.jit
    def _dequant_e4m3x4_to_elem2x2(self, packed: Uint32):
        if cutlass.const_expr(self.is_fp16):
            return packed_dequant_e4m3x4_to_half2x2(packed)
        return packed_dequant_e4m3x4_to_bfloat2x2(packed)

    @cute.jit
    def _dequant_scale_x4_to_elem2x2(self, packed: Uint32):
        if cutlass.const_expr(self.native_nvfp4_scales):
            if cutlass.const_expr(self.is_fp16):
                return fp8x4_e4m3_to_half2x2(packed)
            s0, s1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(packed)
            # The bitwise FP4 decoder produces values scaled by 2**-126.
            # All finite E4M3 scales remain representable after a 2**119 lift;
            # the remaining factor of 128 is applied with the weight global.
            lift = Uint32(0x7B007B00)
            return bfloat2_mul(s0, lift), bfloat2_mul(s1, lift)
        if cutlass.const_expr(self.scale_format_e8m0_k32):
            if cutlass.const_expr(self.is_fp16):
                return packed_dequant_e8m0x4_to_half2x2(packed)
            return packed_dequant_e8m0x4_to_bfloat2x2(packed)
        if cutlass.const_expr(self.is_fp16):
            return packed_dequant_e4m3x4_to_half2x2(packed)
        return packed_dequant_e4m3x4_to_bfloat2x2(packed)

    @cute.jit
    def _elem2_mul(self, a: Uint32, b: Uint32) -> Uint32:
        if cutlass.const_expr(self.is_fp16):
            return half2_mul(a, b)
        return bfloat2_mul(a, b)

    @cute.jit
    def _broadcast_f32_to_elem2(self, x: cutlass.Float32) -> Uint32:
        if cutlass.const_expr(self.is_fp16):
            return broadcast_f32_to_half2(x)
        return broadcast_f32_to_bfloat2(x)

    @cute.jit
    def _pack_f32x2_to_elem2(self, x0: cutlass.Float32, x1: cutlass.Float32) -> Uint32:
        if cutlass.const_expr(self.is_fp16):
            return pack_f32x2_to_f16x2(x0, x1)
        return pack_f32x2_to_bfloat2(x0, x1)

    @cute.jit
    def _elem2_to_f32x2(self, packed: Uint32):
        if cutlass.const_expr(self.is_fp16):
            return half2_to_float2_scaled(packed, cutlass.Float32(1.0))
        return bfloat2_to_float2_scaled(packed, cutlass.Float32(1.0))

    @cute.jit
    def _relu2_elem2(self, packed: Uint32) -> Uint32:
        x0, x1 = self._elem2_to_f32x2(packed)
        if x0 < cutlass.Float32(0.0):
            x0 = cutlass.Float32(0.0)
        if x1 < cutlass.Float32(0.0):
            x1 = cutlass.Float32(0.0)
        return self._pack_f32x2_to_elem2(x0 * x0, x1 * x1)

    @cute.jit
    def _st_shared_elem_from_f32(self, addr: Int32, val: cutlass.Float32):
        if cutlass.const_expr(self.is_fp16):
            st_shared_f16_from_f32(addr, val)
        else:
            st_shared_bf16_from_f32(addr, val)

    @cute.jit
    def _mma_m16n8k16_f32(
        self,
        d0: cutlass.Float32,
        d1: cutlass.Float32,
        d2: cutlass.Float32,
        d3: cutlass.Float32,
        a0: Uint32,
        a1: Uint32,
        a2: Uint32,
        a3: Uint32,
        b0: Uint32,
        b1: Uint32,
    ):
        if cutlass.const_expr(self.is_fp16):
            return f16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)
        return bf16_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)

    @cute.jit
    def _mma_rhs_fragments_as_mma_a_m16n8k16_f32(
        self,
        d0: cutlass.Float32,
        d1: cutlass.Float32,
        d2: cutlass.Float32,
        d3: cutlass.Float32,
        b0_0: Uint32,
        b1_0: Uint32,
        b0_1: Uint32,
        b1_1: Uint32,
        a0: Uint32,
        a1: Uint32,
    ):
        if cutlass.const_expr(self.is_fp16):
            return f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                d0, d1, d2, d3, b0_0, b1_0, b0_1, b1_1, a0, a1
            )
        return bf16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            d0, d1, d2, d3, b0_0, b1_0, b0_1, b1_1, a0, a1
        )

    @cute.jit
    def __call__(
        self,
        a_bf16_ptr: cute.Pointer,
        a_alt_bf16_ptr: cute.Pointer,
        b_i32_flat: cute.Tensor,
        c_bf16_ptr: cute.Pointer,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_flat: cute.Tensor,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        a_bf16_flat = cute.make_tensor(
            a_bf16_ptr,
            layout=cute.make_layout((active_m * Int32(self.size_k),), stride=(1,)),
        )
        a_alt_bf16_flat = cute.make_tensor(
            a_alt_bf16_ptr,
            layout=cute.make_layout((active_m * Int32(self.size_k),), stride=(1,)),
        )
        c_bf16_flat = cute.make_tensor(
            c_bf16_ptr,
            layout=cute.make_layout(
                (active_m * Int32(self.top_k) * Int32(self.size_n),), stride=(1,)
            ),
        )
        grid = (grid_x, 1, 1)
        self.kernel(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            c_bf16_flat,
            scales_i32_flat,
            global_scale,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            topk_weights_flat,
            c_tmp_f32_flat,
            locks_i32_flat,
            trellis_lut_flat,
            active_m,
        ).launch(
            grid=grid,
            block=[self.cta_threads, 1, 1],
            min_blocks_per_mp=self.blocks_per_sm,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        c_bf16_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_flat: cute.Tensor,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        grid_x, _, _ = cute.arch.grid_dim()
        trellis_lut_addr = get_ptr_as_int64(trellis_lut_flat, Int32(0))
        self._run_persistent_gemm(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            c_bf16_flat,
            scales_i32_flat,
            global_scale,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            topk_weights_flat,
            c_tmp_f32_flat,
            locks_i32_flat,
            trellis_lut_addr,
            smem_base,
            tid,
            cta,
            Int32(grid_x),
            Int32(active_m),
        )

    @cute.jit
    def _run_persistent_gemm(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        c_bf16_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_size_m: Int32,
        emit_tile: cutlass.Constexpr = None,
        expert_bound: cutlass.Constexpr = None,
    ):
        # expert_bound (map-free direct routes): the runtime expert count. Route
        # ids at or above it contribute zero, like negative (unrouted) ids.
        n_tiles = Int32(self.n_tiles)
        route_blocks = active_size_m * Int32(self.top_k)
        if cutlass.const_expr(self.dense_route_fast_path):
            route_blocks = (
                active_size_m + Int32(self.moe_block_size) - Int32(1)
            ) // Int32(self.moe_block_size)
        elif cutlass.const_expr(not self.direct_topk_routes):
            route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(
                self.moe_block_size * self.schedule_route_block_factor
            )
        k_tiles = Int32(self.k_tiles)
        global_mn_tiles = route_blocks * n_tiles

        if cutlass.const_expr(self.prq2_a4_wait_tiles > 0):
            # PRQ2 A4 FC2: whole-K tiles taken from a grid-wide queue (counter
            # after the route-block readiness counters) in route-block order, so
            # CTAs that end FC1 early take more FC2 tiles. No split-K.
            queue_addr = trellis_lut_addr + Int64(route_blocks) * Int64(4)
            task = self._prq2_a4_next_task(queue_addr, smem_base, tid)
            while task < global_mn_tiles:
                queue_block = task // n_tiles
                queue_n_tile = task - queue_block * n_tiles
                queue_expert = block_expert_ids[queue_block].to(Int32)
                if cutlass.const_expr(expert_bound is not None):
                    if queue_expert >= expert_bound:
                        queue_expert = Int32(-1)
                if queue_expert >= Int32(0):
                    self._run_tile(
                        a_bf16_flat,
                        a_alt_bf16_flat,
                        b_i32_flat,
                        c_bf16_flat,
                        scales_i32_flat,
                        global_scale,
                        packed_route_indices,
                        topk_weights_flat,
                        c_tmp_f32_flat,
                        locks_i32_flat,
                        trellis_lut_addr,
                        smem_base,
                        tid,
                        queue_block,
                        queue_expert,
                        queue_n_tile,
                        Int32(0),
                        k_tiles,
                        Int32(1),
                        Int32(0),
                        Int32(0),
                        active_size_m,
                    )
                task = self._prq2_a4_next_task(queue_addr, smem_base, tid)
            return

        tail_mn_tiles = global_mn_tiles
        full_grid_mn_iters = Int32(0)
        force_one_tile_per_cta = Int32(0)
        if cutlass.const_expr(self.schedule_whole_tiles or self.prefill_whole_tiles):
            # Whole-tile waves: one CTA computes each mn-tile over the full K,
            # task = cta + wave * grid_x, ragged last wave skipped through the
            # route_block_idx bound below. No split-K tail, no lock traffic.
            tail_mn_tiles = Int32(0)
            full_grid_mn_iters = (global_mn_tiles + grid_x - Int32(1)) // grid_x
        if cutlass.const_expr(
            not (self.schedule_whole_tiles or self.prefill_whole_tiles)
        ):
            if cutlass.const_expr(self.uses_m_block_8 and not self.small_m_splitk):
                # TC-decode small-M: when every mn-tile fits inside the launched grid
                # (FC1 has only route_blocks*n_tiles tiles, far fewer than grid_x),
                # the default tail path fans each mn-tile across multiple CTAs along
                # K and pays a lock-serialized cross-CTA split-K finalize plus the
                # reduction-turn handshake. Instead give the first global_mn_tiles
                # CTAs exactly one full mn-tile (all k_tiles, reduce_slice_count==1,
                # no finalize, no lock traffic) and idle the rest. grid_x and the
                # grid-barrier participant count are unchanged (so FC2 coverage is
                # untouched); only FC1's intra-GEMM work partition changes. Numerically
                # identical: a single CTA computes the whole K-reduction per tile.
                # Decode-heavy codecs opt back into the stripe split-K partition
                # via ``B12X_W4A16_SMALL_M_SPLITK`` (see
                # ``_w4a16_small_m_splitk_enabled``): idling 5/6 of the grid
                # through an expensive FC1 costs far more than the finalize.
                if global_mn_tiles <= grid_x:
                    force_one_tile_per_cta = Int32(1)
            whole_k_waves = Int32(0)
            if cutlass.const_expr(self.weight_layout_block and self.direct_topk_routes):
                if global_mn_tiles >= grid_x:
                    whole_k_waves = Int32(1)
            if whole_k_waves != Int32(0):
                tail_mn_tiles = Int32(0)
                full_grid_mn_iters = (global_mn_tiles + grid_x - Int32(1)) // grid_x
            elif force_one_tile_per_cta != Int32(0):
                tail_mn_tiles = Int32(0)
                full_grid_mn_iters = Int32(1)
            elif global_mn_tiles > grid_x:
                tail_mn_tiles = global_mn_tiles - (global_mn_tiles // grid_x) * grid_x
                if tail_mn_tiles * Int32(3) <= grid_x:
                    tail_mn_tiles += grid_x
                full_grid_mn_iters = (global_mn_tiles - tail_mn_tiles) // grid_x

        iters = (k_tiles * tail_mn_tiles + grid_x - Int32(1)) // grid_x

        lock_slot = Int32(0)
        if tail_mn_tiles >= grid_x:
            lock_slot = cta
        else:
            lock_slot = (iters * cta) // k_tiles - Int32(1)

        in_tail_region = Int32(0)
        has_work = Int32(1)
        work_mn_tile = cta
        reduce_k_tile = Int32(0)
        route_block_idx = Int32(0)
        output_n_tile = Int32(0)
        if iters == Int32(0) and full_grid_mn_iters == Int32(0):
            has_work = Int32(0)

        while has_work != Int32(0):
            reduce_tile_count = Int32(0)
            reduce_slice_count = Int32(1)
            reduce_slice_idx = Int32(0)

            if in_tail_region == Int32(0) and full_grid_mn_iters > Int32(0):
                route_block_idx = work_mn_tile // n_tiles
                output_n_tile = work_mn_tile - route_block_idx * n_tiles
                reduce_k_tile = Int32(0)
                reduce_tile_count = k_tiles
                full_grid_mn_iters -= Int32(1)
            else:
                if in_tail_region == Int32(0):
                    in_tail_region = Int32(1)
                    tail_mn_base = global_mn_tiles - tail_mn_tiles
                    cta_iter_start = iters * cta
                    work_mn_tile = cta_iter_start // k_tiles
                    reduce_k_tile = cta_iter_start - work_mn_tile * k_tiles
                    global_mn_tile = work_mn_tile + tail_mn_base
                    route_block_idx = global_mn_tile // n_tiles
                    output_n_tile = global_mn_tile - route_block_idx * n_tiles

                if work_mn_tile < tail_mn_tiles and iters > Int32(0):
                    reduce_tile_count = iters * (cta + Int32(1)) - (
                        k_tiles * work_mn_tile + reduce_k_tile
                    )
                    if reduce_tile_count < Int32(0):
                        reduce_tile_count = Int32(0)
                    if reduce_k_tile + reduce_tile_count > k_tiles:
                        reduce_tile_count = k_tiles - reduce_k_tile

                    if reduce_tile_count > Int32(0):
                        first_reduce_boundary = iters * (
                            (k_tiles * work_mn_tile + iters - Int32(1)) // iters
                        )
                        if first_reduce_boundary <= k_tiles * (work_mn_tile + Int32(1)):
                            reduce_boundary_offset = (
                                first_reduce_boundary - k_tiles * work_mn_tile
                            )
                            reduce_slice_count = (
                                k_tiles - reduce_boundary_offset + iters - Int32(1)
                            ) // iters
                            if reduce_boundary_offset > Int32(0):
                                reduce_slice_count += Int32(1)
                            reduce_boundary_delta = iters * cta - first_reduce_boundary
                            if reduce_boundary_delta < Int32(0):
                                reduce_slice_idx = reduce_slice_count - Int32(1)
                            else:
                                if reduce_boundary_offset == Int32(
                                    0
                                ) and reduce_boundary_delta == Int32(0):
                                    reduce_slice_idx = reduce_slice_count - Int32(1)
                                else:
                                    reduce_slice_idx = (
                                        reduce_slice_count
                                        - Int32(1)
                                        - reduce_boundary_delta // iters
                                    )
                                    if reduce_boundary_offset > Int32(0):
                                        reduce_slice_idx -= Int32(1)

                        if tail_mn_tiles >= grid_x:
                            if reduce_slice_count > Int32(
                                1
                            ) and reduce_slice_idx == reduce_slice_count - Int32(1):
                                lock_slot += Int32(1)
                        else:
                            lock_slot += Int32(1)
                    else:
                        has_work = Int32(0)
                else:
                    has_work = Int32(0)

            if (
                has_work != Int32(0)
                and reduce_tile_count > Int32(0)
                and route_block_idx < route_blocks
            ):
                if cutlass.const_expr(emit_tile is not None):
                    # Trace-time tile emission hook: the caller owns expert
                    # resolution and the _run_tile dispatch (e.g. the hybrid
                    # multi-tier route map). The scheduling state machine above
                    # is unchanged; only tile emission is delegated.
                    emit_tile(
                        route_block_idx,
                        output_n_tile,
                        reduce_k_tile,
                        reduce_tile_count,
                        reduce_slice_count,
                        reduce_slice_idx,
                        lock_slot,
                    )
                else:
                    if cutlass.const_expr(self.dense_route_fast_path):
                        expert_idx = Int32(0)
                    elif cutlass.const_expr(self.direct_topk_routes):
                        expert_idx = packed_route_indices[route_block_idx].to(Int32)
                    else:
                        expert_idx = block_expert_ids[route_block_idx].to(Int32)
                    if cutlass.const_expr(expert_bound is not None):
                        if expert_idx >= expert_bound:
                            expert_idx = Int32(-1)
                    if expert_idx >= Int32(0):
                        self._run_tile(
                            a_bf16_flat,
                            a_alt_bf16_flat,
                            b_i32_flat,
                            c_bf16_flat,
                            scales_i32_flat,
                            global_scale,
                            packed_route_indices,
                            topk_weights_flat,
                            c_tmp_f32_flat,
                            locks_i32_flat,
                            trellis_lut_addr,
                            smem_base,
                            tid,
                            route_block_idx,
                            expert_idx,
                            output_n_tile,
                            reduce_k_tile,
                            reduce_tile_count,
                            reduce_slice_count,
                            reduce_slice_idx,
                            lock_slot,
                            active_size_m,
                        )

            if has_work != Int32(0):
                if in_tail_region == Int32(0):
                    work_mn_tile += grid_x
                else:
                    reduce_k_tile = Int32(0)
                    work_mn_tile += Int32(1)
                    output_n_tile += Int32(1)
                    if output_n_tile == n_tiles:
                        output_n_tile = Int32(0)
                        route_block_idx += Int32(1)

    @cute.jit
    def _read_moe_block_data_prq2_a4(
        self,
        packed_route_indices: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        global_scale_f32: cutlass.Float32,
        active_size_m: Int32,
    ) -> Int32:
        # The initial weight stages are already in flight (_run_tile_m8):
        # read the routes with plain loads and keep the valid count out of
        # shared memory (its word is the first word of the B region).
        if tid < Int32(self.moe_block_size // 4):
            r0, r1, r2, r3 = ld_global_nc_v4_u32(
                get_ptr_as_int64(
                    packed_route_indices,
                    route_block_idx * Int32(self.moe_block_size) + tid * Int32(4),
                )
            )
            st_shared_v4_u32(
                self._int4_addr(smem_base, Int32(self.sh_route_off) + tid),
                r0,
                r1,
                r2,
                r3,
            )
        cute.arch.sync_threads()
        valid_rows = Int32(0)
        for j in cutlass.range_constexpr(self.moe_block_size):
            route = ld_shared_i32_relaxed(
                smem_base + Int32(self.sh_route_off * 16) + Int32(j * 4)
            )
            if route < active_size_m * Int32(self.top_k):
                valid_rows += Int32(1)
        if tid < Int32(self.moe_block_size):
            route = ld_shared_i32_relaxed(
                smem_base + Int32(self.sh_route_off * 16) + tid * Int32(4)
            )
            st_shared_i32(
                smem_base + Int32(self.sh_rd_route_off * 16) + tid * Int32(4),
                route // Int32(self.top_k),
            )
            if cutlass.const_expr(self.mul_topk_weights):
                safe_route = route
                if route >= active_size_m * Int32(self.top_k):
                    safe_route = Int32(0)
                # FP32 weights: the A4 FC2 epilogue scales the FP32 sums once,
                # as the B12X A4 phase-2 kernel does.
                st_shared_f32(
                    smem_base + Int32(self.sh_topk_off * 16) + tid * Int32(4),
                    topk_weights_flat[safe_route].to(cutlass.Float32)
                    * global_scale_f32,
                )
        cute.arch.sync_threads()
        return valid_rows

    @cute.jit
    def _read_moe_block_data(
        self,
        packed_route_indices: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        global_scale_f32: cutlass.Float32,
        active_size_m: Int32,
    ) -> Int32:
        if cutlass.const_expr(self.dense_route_fast_path):
            block_row = route_block_idx * Int32(self.moe_block_size)
            valid_rows = active_size_m - block_row
            if valid_rows > Int32(self.moe_block_size):
                valid_rows = Int32(self.moe_block_size)
            if valid_rows < Int32(0):
                valid_rows = Int32(0)
            if tid < Int32(self.moe_block_size):
                row = block_row + tid
                st_shared_i32(
                    smem_base + Int32(self.sh_route_off * 16) + tid * Int32(4),
                    row,
                )
                st_shared_i32(
                    smem_base + Int32(self.sh_rd_route_off * 16) + tid * Int32(4),
                    row,
                )
            cute.arch.sync_threads()
            return valid_rows

        if cutlass.const_expr(self.direct_topk_routes):
            if tid == Int32(0):
                idx = route_block_idx
                st_shared_i32(smem_base + Int32(self.sh_route_off * 16), idx)
                rd_row = idx // Int32(self.top_k)
                if cutlass.const_expr(self.route_major_a):
                    rd_row = idx
                st_shared_i32(smem_base + Int32(self.sh_rd_route_off * 16), rd_row)
                if cutlass.const_expr(self.mul_topk_weights):
                    topk = topk_weights_flat[idx].to(cutlass.Float32) * global_scale_f32
                    st_shared_u32(
                        smem_base + Int32(self.sh_topk_off * 16),
                        self._broadcast_f32_to_elem2(topk),
                    )
            cute.arch.sync_threads()
            return Int32(1)

        if cutlass.const_expr(self.single_token_route_fast_path):
            if tid == Int32(0):
                idx = packed_route_indices[
                    route_block_idx * Int32(self.moe_block_size)
                ].to(Int32)
                st_shared_i32(smem_base + Int32(self.sh_route_off * 16), idx)
                rd_row = idx // Int32(self.top_k)
                if cutlass.const_expr(self.route_major_a):
                    rd_row = idx
                st_shared_i32(smem_base + Int32(self.sh_rd_route_off * 16), rd_row)
                if cutlass.const_expr(self.mul_topk_weights):
                    safe_idx = idx
                    if idx >= active_size_m * Int32(self.top_k):
                        safe_idx = Int32(0)
                    topk = (
                        topk_weights_flat[safe_idx].to(cutlass.Float32)
                        * global_scale_f32
                    )
                    st_shared_u32(
                        smem_base + Int32(self.sh_topk_off * 16),
                        self._broadcast_f32_to_elem2(topk),
                    )
            cute.arch.sync_threads()
            return Int32(1)

        if cutlass.const_expr(self.prq2_a4):
            return self._read_moe_block_data_prq2_a4(
                packed_route_indices,
                topk_weights_flat,
                smem_base,
                tid,
                route_block_idx,
                global_scale_f32,
                active_size_m,
            )

        route_indices_int4_addr = self._int4_addr(
            smem_base, Int32(self.sh_route_off) + tid
        )
        route_indices_gmem = get_ptr_as_int64(
            packed_route_indices,
            route_block_idx * Int32(self.moe_block_size) + tid * Int32(4),
        )
        cp_async4_shared_global_pred(
            route_indices_int4_addr,
            route_indices_gmem,
            (tid < Int32(self.moe_block_size // 4)).to(Int32),
        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if tid >= Int32(self.cta_threads - 32):
            size_per_thread = _covering_count(self.moe_block_size, 32)
            lane = tid - Int32(self.cta_threads - 32)
            local_count = Int32(0)
            for i in cutlass.range_constexpr(size_per_thread):
                j = lane * Int32(size_per_thread) + Int32(i)
                if j < Int32(self.moe_block_size):
                    idx = ld_shared_i32_relaxed(
                        smem_base + Int32(self.sh_route_off * 16) + j * Int32(4)
                    )
                    if idx < active_size_m * Int32(self.top_k):
                        local_count += Int32(1)
            valid = cute.arch.warp_redux_sync(local_count, "add")
            if lane == Int32(0):
                st_shared_i32(smem_base + Int32(self.sh_valid_count_off * 16), valid)

        if tid < Int32(self.moe_block_size):
            idx = ld_shared_i32_relaxed(
                smem_base + Int32(self.sh_route_off * 16) + tid * Int32(4)
            )
            rd_row = idx // Int32(self.top_k)
            if cutlass.const_expr(self.route_major_a):
                rd_row = idx
            st_shared_i32(
                smem_base + Int32(self.sh_rd_route_off * 16) + tid * Int32(4),
                rd_row,
            )
            if cutlass.const_expr(self.mul_topk_weights):
                safe_idx = idx
                if idx >= active_size_m * Int32(self.top_k):
                    safe_idx = Int32(0)
                topk = (
                    topk_weights_flat[safe_idx].to(cutlass.Float32) * global_scale_f32
                )
                packed_topk = self._broadcast_f32_to_elem2(topk)
                # top-k weights are cached as packed element pairs.
                topk_word_addr = (
                    smem_base + Int32(self.sh_topk_off * 16) + tid * Int32(4)
                )
                st_shared_u32(topk_word_addr, packed_topk)

        cute.arch.sync_threads()
        valid_count = ld_shared_i32_relaxed(
            smem_base + Int32(self.sh_valid_count_off * 16)
        )
        cute.arch.sync_threads()
        return valid_count

    @cute.jit
    def _run_tile(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        c_bf16_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
        active_size_m: Int32,
    ):
        if cutlass.const_expr(self.trellis_pair_dynamic):
            # One expert-static, CTA-uniform branch chooses a fully specialized
            # pair path.  The mode never changes during this tile, so carrying
            # it as a constexpr keeps all inner staging/decode loops branchless.
            pair_mode = scales_i32_flat[expert_idx].to(Int64)
            if cutlass.const_expr(self.trellis_pair_compact_offsets):
                pair_mode = pair_mode & Int64(1)
            if pair_mode != Int64(0):
                self._run_tile_with_pair_override(
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    b_i32_flat,
                    c_bf16_flat,
                    scales_i32_flat,
                    global_scale,
                    packed_route_indices,
                    topk_weights_flat,
                    c_tmp_f32_flat,
                    locks_i32_flat,
                    trellis_lut_addr,
                    smem_base,
                    tid,
                    route_block_idx,
                    expert_idx,
                    output_n_tile,
                    reduce_k_tile,
                    reduce_tile_count,
                    reduce_slice_count,
                    reduce_slice_idx,
                    lock_slot,
                    active_size_m,
                    2 if cutlass.const_expr(self.trellis_pair_compact_offsets) else 1,
                )
            else:
                self._run_tile_with_pair_override(
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    b_i32_flat,
                    c_bf16_flat,
                    scales_i32_flat,
                    global_scale,
                    packed_route_indices,
                    topk_weights_flat,
                    c_tmp_f32_flat,
                    locks_i32_flat,
                    trellis_lut_addr,
                    smem_base,
                    tid,
                    route_block_idx,
                    expert_idx,
                    output_n_tile,
                    reduce_k_tile,
                    reduce_tile_count,
                    reduce_slice_count,
                    reduce_slice_idx,
                    lock_slot,
                    active_size_m,
                    0,
                )
            return
        self._run_tile_with_pair_override(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            c_bf16_flat,
            scales_i32_flat,
            global_scale,
            packed_route_indices,
            topk_weights_flat,
            c_tmp_f32_flat,
            locks_i32_flat,
            trellis_lut_addr,
            smem_base,
            tid,
            route_block_idx,
            expert_idx,
            output_n_tile,
            reduce_k_tile,
            reduce_tile_count,
            reduce_slice_count,
            reduce_slice_idx,
            lock_slot,
            active_size_m,
            -1,
        )

    @cute.jit
    def _run_tile_with_pair_override(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        c_bf16_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
        active_size_m: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.uses_m_block_8):
            self._run_tile_m8(
                a_bf16_flat,
                a_alt_bf16_flat,
                b_i32_flat,
                c_bf16_flat,
                scales_i32_flat,
                global_scale,
                packed_route_indices,
                topk_weights_flat,
                c_tmp_f32_flat,
                locks_i32_flat,
                trellis_lut_addr,
                smem_base,
                tid,
                route_block_idx,
                expert_idx,
                output_n_tile,
                reduce_k_tile,
                reduce_tile_count,
                reduce_slice_count,
                reduce_slice_idx,
                lock_slot,
                active_size_m,
                dynamic_pair_override,
            )
        else:
            self._run_tile_large_m(
                a_bf16_flat,
                a_alt_bf16_flat,
                b_i32_flat,
                c_bf16_flat,
                scales_i32_flat,
                global_scale,
                packed_route_indices,
                topk_weights_flat,
                c_tmp_f32_flat,
                locks_i32_flat,
                trellis_lut_addr,
                smem_base,
                tid,
                route_block_idx,
                expert_idx,
                output_n_tile,
                reduce_k_tile,
                reduce_tile_count,
                reduce_slice_count,
                reduce_slice_idx,
                lock_slot,
                active_size_m,
                dynamic_pair_override,
            )

    @cute.jit
    def _tile_common_prologue(
        self,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        active_size_m: Int32,
    ):
        global_scale_f32 = global_scale[expert_idx].to(cutlass.Float32)
        if cutlass.const_expr(self.native_nvfp4_scales and not self.is_fp16):
            global_scale_f32 *= cutlass.Float32(128.0)
        if cutlass.const_expr(self.scale_format_e8m0_k32):
            if cutlass.const_expr(self.is_fp16):
                global_scale_f32 *= cutlass.Float32(_E8M0_K32_FP16_GLOBAL_COMPENSATION)
            else:
                global_scale_f32 *= cutlass.Float32(_E8M0_K32_BF16_GLOBAL_COMPENSATION)
        block_valid_rows = self._read_moe_block_data(
            packed_route_indices,
            topk_weights_flat,
            smem_base,
            tid,
            route_block_idx,
            global_scale_f32,
            active_size_m,
        )
        (
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            b_sh_rd,
            s_sh_rd,
        ) = self._tile_stream_offsets(tid, expert_idx, output_n_tile)
        return (
            global_scale_f32,
            block_valid_rows,
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            b_sh_rd,
            s_sh_rd,
        )

    @cute.jit
    def _tile_stream_offsets(self, tid: Int32, expert_idx: Int32, output_n_tile: Int32):
        a_gl_stride = Int32(self.size_k // 8)
        b_gl_stride = Int32(16 * self.size_n // (_PACK_FACTOR * 4))
        s_gl_stride = Int32(self.scale_n_groups)
        if cutlass.const_expr(self.scale_k32):
            if cutlass.const_expr(self.scale_format_e8m0_k32 and self.has_logical_tail):
                scales_expert_stride = Int32(self.scale_k_groups * self.scale_n_groups)
            else:
                scales_expert_stride = Int32((self.size_n * self.size_k) // (32 * 16))
        else:
            scales_expert_stride = Int32((self.size_n * self.size_k) // (16 * 16))
        b_expert_off = (
            Int32((self.size_n * self.size_k) // (_PACK_FACTOR * 4)) * expert_idx
        )
        scales_expert_off = scales_expert_stride * expert_idx

        a_gl_rd_row = tid // Int32(self.a_gl_rd_delta_o)
        a_gl_rd_col0 = tid - a_gl_rd_row * Int32(self.a_gl_rd_delta_o)
        a_sh_wr = Int32(self.a_sh_stride) * (tid // Int32(self.a_gl_rd_delta_o)) + (
            tid - (tid // Int32(self.a_gl_rd_delta_o)) * Int32(self.a_gl_rd_delta_o)
        )
        a_rows_per_iter = Int32(self.cta_threads // self.a_gl_rd_delta_o)

        if cutlass.const_expr(self.cta_threads <= self.b_sh_stride):
            b_gl_rd_base = tid
        else:
            b_gl_rd_base = b_gl_stride * (tid // Int32(self.b_sh_stride)) + (
                tid % Int32(self.b_sh_stride)
            )
        b_gl_rd_base += b_expert_off + Int32(self.b_sh_stride) * output_n_tile
        b_sh_rd = tid
        b_sh_rd += (b_sh_rd // Int32(self.b_sh_stride)) * Int32(
            self.b_sh_stride * (self.b_sh_wr_iters - 1)
        )

        s_sh_rd = Int32(8) * ((tid // Int32(32)) % Int32(self.tb_n_warps)) + (
            tid & Int32(31)
        ) // Int32(4)
        return (
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            b_sh_rd,
            s_sh_rd,
        )

    @cute.jit
    def _a_shared_read_offset(self, tid: Int32, lanes_per_row: cutlass.Constexpr[int]):
        if cutlass.const_expr(self.prq1_a16_perm and lanes_per_row == 8):
            # P1 A16 M8: lane (token g = lane / 4, q = lane % 4) reads the
            # 16-byte chunk q (K 8q..8q+7) of its warp's K32 in token row g.
            a_sh_rd = Int32(self.a_sh_stride) * ((tid & Int32(31)) >> Int32(2)) + (
                tid & Int32(3)
            )
        else:
            a_sh_rd = Int32(self.a_sh_stride) * (
                (tid & Int32(31)) % Int32(lanes_per_row)
            ) + (tid & Int32(31)) // Int32(lanes_per_row)
        a_sh_rd += (
            Int32(2)
            * ((tid // Int32(32)) // Int32(self.tb_n_warps))
            * Int32(self.b_sh_wr_iters)
        )
        return a_sh_rd

    @cute.jit
    def _run_tile_m8(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        c_bf16_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
        active_size_m: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.prq2_a4):
            # PRQ2 A4: the weight windows of the first stages depend only on the
            # expert and N tile; issue them before the route read so that the
            # route latency overlaps the DRAM latency. The A copies follow in
            # _prefetch_initial_tiles (one cp.async group per stage, after this one).
            for p in cutlass.range_constexpr(self.stages - 1):
                if Int32(p) < reduce_tile_count:
                    self._stage_prq2_rows(
                        b_i32_flat,
                        scales_i32_flat,
                        smem_base,
                        tid,
                        Int32(p),
                        reduce_k_tile + Int32(p),
                        expert_idx,
                        output_n_tile,
                        reduce_k_tile,
                        reduce_k_tile + reduce_tile_count,
                    )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(self.prq_w2s):
                # The previous tile's last table read precedes its epilogue sync;
                # the syncs of _tile_common_prologue publish this one. G is row 1
                # of the A4 global block (fused_moe._impl.prq_a4_global_block).
                prq_w2s_build_table(
                    self._int4_addr(smem_base, Int32(self.sh_w2s_off)),
                    tid,
                    self.cta_threads,
                    global_scale[expert_idx + Int32(global_scale.shape[0])].to(
                        cutlass.Float32
                    ),
                )
            if cutlass.const_expr(self.prq2_a4_static):
                # Row 3: one value for every expert and tile (rewrites are identical);
                # the syncs of _tile_common_prologue publish it.
                if tid == Int32(0):
                    st_shared_f32(
                        self._int4_addr(smem_base, Int32(self.sh_static_gs_off)),
                        global_scale[Int32(3) * Int32(global_scale.shape[0])].to(
                            cutlass.Float32
                        ),
                    )
        (
            global_scale_f32,
            block_valid_rows,
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            b_sh_rd,
            s_sh_rd,
        ) = self._tile_common_prologue(
            global_scale,
            packed_route_indices,
            topk_weights_flat,
            smem_base,
            tid,
            route_block_idx,
            expert_idx,
            output_n_tile,
            active_size_m,
        )
        a_sh_rd = self._a_shared_read_offset(tid, 8)
        if cutlass.const_expr(self.prq2_a4_wait_tiles > 0):
            # PRQ2 A4 FC2: the LUT ABI slot address carries the route-block readiness
            # counters (PRQ2 has no LUT). Wait for the FC1 tiles of this block.
            if tid == Int32(0):
                ready_addr = trellis_lut_addr + Int64(route_block_idx) * Int64(4)
                ready = ld_global_acquire_i32(ready_addr)
                while ready < Int32(self.prq2_a4_wait_tiles):
                    ready = ld_global_acquire_i32(ready_addr)
            cute.arch.sync_threads()
        # LLVM 23 also promotes this 16-f32 accumulator across the pipelined
        # control-flow joins, repeatedly packing adjacent values through i64
        # temporaries.  Keep the values in independent scalar fragments, as in
        # the large-M path below, so those PHIs remain scalar.
        # PRQ2 A4 M16: one 16-value set per 8-row half.
        acc_values = 16 * (self.prq2_a4_rows // 8)
        acc = [
            cute.make_rmem_tensor((_SCALAR_ACC_FRAGMENT_WIDTH,), cutlass.Float32)
            for _ in range(acc_values // _SCALAR_ACC_FRAGMENT_WIDTH)
        ]
        for frag in cutlass.range_constexpr(acc_values // _SCALAR_ACC_FRAGMENT_WIDTH):
            acc[frag].fill(0.0)

        k_tiles = reduce_tile_count
        self._prefetch_initial_tiles(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            scales_i32_flat,
            smem_base,
            tid,
            k_tiles,
            reduce_k_tile,
            block_valid_rows,
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            output_n_tile,
            expert_idx,
            dynamic_pair_override,
        )

        b_scale_cur = cute.make_rmem_tensor((self.b_bundle_rows, 4), Uint32)
        b_scale_next = cute.make_rmem_tensor((self.b_bundle_rows, 4), Uint32)
        self._load_b_scale_register_bundle(
            b_scale_cur,
            smem_base,
            tid,
            b_sh_rd,
            s_sh_rd,
            Int32(0),
            Int32(0),
            reduce_k_tile,
            dynamic_pair_override,
        )
        a_regs_cur = cute.make_rmem_tensor((2,), Uint32)
        a_regs_next = cute.make_rmem_tensor((2,), Uint32)
        self._load_a_register_bundle(
            a_regs_cur,
            smem_base,
            a_sh_rd,
            Int32(0),
            Int32(0),
            True,
        )
        self._run_mma_pipeline(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            scales_i32_flat,
            trellis_lut_addr,
            smem_base,
            tid,
            acc,
            acc,
            acc,
            acc,
            b_scale_cur,
            b_scale_next,
            a_regs_cur,
            a_regs_next,
            b_sh_rd,
            s_sh_rd,
            a_sh_rd,
            k_tiles,
            reduce_k_tile,
            block_valid_rows,
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            output_n_tile,
            expert_idx,
            dynamic_pair_override,
            True,
        )
        if cutlass.const_expr(self.prq2_a4_seq and self.prq2_a4_signal):
            # The previous tile's stores drained during this main loop: its
            # release no longer waits on them.
            self._prq2_a4_release_pending(smem_base, tid, trellis_lut_addr)

        self._finish_tile(
            acc,
            acc,
            acc,
            acc,
            c_bf16_flat,
            c_tmp_f32_flat,
            locks_i32_flat,
            smem_base,
            tid,
            output_n_tile,
            block_valid_rows,
            global_scale_f32,
            reduce_slice_count,
            reduce_slice_idx,
            lock_slot,
            True,
        )
        if cutlass.const_expr(self.prq2_a4_seq and self.prq2_a4_signal):
            # The tile's stores ended with a block barrier (drain). Releasing them
            # here stalls the CTA until they complete (about 3-4 us per FC1 tile on
            # GB10), so thread 0 only records the block; the release happens after
            # the next tile's main loop or at the end of FC1 (_prq2_a4_release_pending).
            if tid == Int32(0):
                st_shared_i32(
                    smem_base + Int32(self.prq2_a4_pending_smem_off),
                    route_block_idx + Int32(1),
                )

    @cute.jit
    def _prq2_a4_second_half_routes(self, smem_base: Int32, tid: Int32):
        # PRQ2 A4 M16: the M8 epilogues read route slots 0..7 (route index and
        # FP32 route weight); copy slots 8..15 there for the second half. The
        # first half's epilogue ended with a block barrier.
        if tid < Int32(8):
            route = ld_shared_i32_relaxed(
                smem_base + Int32(self.sh_route_off * 16) + (tid + Int32(8)) * Int32(4)
            )
            weight = ld_shared_f32(
                smem_base + Int32(self.sh_topk_off * 16) + (tid + Int32(8)) * Int32(4)
            )
            # Thread t reads slot t + 8 and writes slot t: no slot is both read and written.
            st_shared_i32(
                smem_base + Int32(self.sh_route_off * 16) + tid * Int32(4), route
            )
            st_shared_f32(
                smem_base + Int32(self.sh_topk_off * 16) + tid * Int32(4), weight
            )
        cute.arch.sync_threads()

    @cute.jit
    def _prq2_a4_next_task(
        self, queue_addr: Int64, smem_base: Int32, tid: Int32
    ) -> Int32:
        # Thread 0 takes the next FC2 tile; the shared slot (FC1's pending slot,
        # unused after FC1) broadcasts it.
        slot = smem_base + Int32(self.prq2_a4_pending_smem_off)
        if tid == Int32(0):
            st_shared_i32(slot, atomic_add_global_i32(queue_addr, Int32(1)))
        cute.arch.sync_threads()
        task = Int32(ld_shared_u32(slot))
        cute.arch.sync_threads()
        return task

    @cute.jit
    def _prq2_a4_release_pending(self, smem_base: Int32, tid: Int32, ready_addr: Int64):
        # PRQ2 A4 FC1: count the CTA's recorded FC1 tile (shared slot holds its
        # route block + 1, 0 = none) on the route-block readiness counter. A GPU-scope
        # release by thread 0 after the tile's drain barrier publishes all of the
        # tile's stores (cumulativity).
        if tid == Int32(0):
            slot = smem_base + Int32(self.prq2_a4_pending_smem_off)
            pending = Int32(ld_shared_u32(slot))
            if pending > Int32(0):
                red_add_global_release_i32(
                    ready_addr + Int64(pending - Int32(1)) * Int64(4), Int32(1)
                )
                st_shared_i32(slot, Int32(0))

    @cute.jit
    def _run_tile_large_m(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        c_bf16_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        route_block_idx: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
        active_size_m: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        (
            global_scale_f32,
            block_valid_rows,
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            b_sh_rd,
            s_sh_rd,
        ) = self._tile_common_prologue(
            global_scale,
            packed_route_indices,
            topk_weights_flat,
            smem_base,
            tid,
            route_block_idx,
            expert_idx,
            output_n_tile,
            active_size_m,
        )
        a_sh_rd = self._a_shared_read_offset(tid, 16)
        # Keep each accumulator element in its own scalar rmem tensor. LLVM 23
        # otherwise promotes the 128-f32 accumulator to wide vector PHIs and
        # repeatedly packs/unpacks adjacent f32 values through i64 temporaries.
        acc0 = [
            cute.make_rmem_tensor((_SCALAR_ACC_FRAGMENT_WIDTH,), cutlass.Float32)
            for _ in range(32 // _SCALAR_ACC_FRAGMENT_WIDTH)
        ]
        for frag in cutlass.range_constexpr(32 // _SCALAR_ACC_FRAGMENT_WIDTH):
            acc0[frag].fill(0.0)
        acc1 = acc0
        acc2 = acc0
        acc3 = acc0
        if cutlass.const_expr(self.cta_m_blocks > 1):
            acc1 = [
                cute.make_rmem_tensor((_SCALAR_ACC_FRAGMENT_WIDTH,), cutlass.Float32)
                for _ in range(32 // _SCALAR_ACC_FRAGMENT_WIDTH)
            ]
            for frag in cutlass.range_constexpr(32 // _SCALAR_ACC_FRAGMENT_WIDTH):
                acc1[frag].fill(0.0)
        if cutlass.const_expr(self.cta_m_blocks > 2):
            acc2 = [
                cute.make_rmem_tensor((_SCALAR_ACC_FRAGMENT_WIDTH,), cutlass.Float32)
                for _ in range(32 // _SCALAR_ACC_FRAGMENT_WIDTH)
            ]
            for frag in cutlass.range_constexpr(32 // _SCALAR_ACC_FRAGMENT_WIDTH):
                acc2[frag].fill(0.0)
        if cutlass.const_expr(self.cta_m_blocks > 3):
            acc3 = [
                cute.make_rmem_tensor((_SCALAR_ACC_FRAGMENT_WIDTH,), cutlass.Float32)
                for _ in range(32 // _SCALAR_ACC_FRAGMENT_WIDTH)
            ]
            for frag in cutlass.range_constexpr(32 // _SCALAR_ACC_FRAGMENT_WIDTH):
                acc3[frag].fill(0.0)

        k_tiles = reduce_tile_count
        self._prefetch_initial_tiles(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            scales_i32_flat,
            smem_base,
            tid,
            k_tiles,
            reduce_k_tile,
            block_valid_rows,
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            output_n_tile,
            expert_idx,
            dynamic_pair_override,
        )

        b_scale_cur = cute.make_rmem_tensor((self.b_bundle_rows, 4), Uint32)
        b_scale_next = cute.make_rmem_tensor((self.b_bundle_rows, 4), Uint32)
        self._load_b_scale_register_bundle(
            b_scale_cur,
            smem_base,
            tid,
            b_sh_rd,
            s_sh_rd,
            Int32(0),
            Int32(0),
            reduce_k_tile,
            dynamic_pair_override,
        )
        a_regs = cute.make_rmem_tensor((self.cta_m_blocks, 4), Uint32)
        a_regs_next = cute.make_rmem_tensor((self.cta_m_blocks, 4), Uint32)
        self._load_a_register_bundle(
            a_regs,
            smem_base,
            a_sh_rd,
            Int32(0),
            Int32(0),
            False,
        )
        self._run_mma_pipeline(
            a_bf16_flat,
            a_alt_bf16_flat,
            b_i32_flat,
            scales_i32_flat,
            trellis_lut_addr,
            smem_base,
            tid,
            acc0,
            acc1,
            acc2,
            acc3,
            b_scale_cur,
            b_scale_next,
            a_regs,
            a_regs_next,
            b_sh_rd,
            s_sh_rd,
            a_sh_rd,
            k_tiles,
            reduce_k_tile,
            block_valid_rows,
            a_gl_stride,
            b_gl_stride,
            s_gl_stride,
            scales_expert_off,
            b_gl_rd_base,
            a_gl_rd_row,
            a_gl_rd_col0,
            a_sh_wr,
            a_rows_per_iter,
            output_n_tile,
            expert_idx,
            dynamic_pair_override,
            False,
        )

        self._finish_tile(
            acc0,
            acc1,
            acc2,
            acc3,
            c_bf16_flat,
            c_tmp_f32_flat,
            locks_i32_flat,
            smem_base,
            tid,
            output_n_tile,
            block_valid_rows,
            global_scale_f32,
            reduce_slice_count,
            reduce_slice_idx,
            lock_slot,
            False,
        )

    @cute.jit
    def _run_mma_pipeline(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        acc0,
        acc1,
        acc2,
        acc3,
        b_scale_cur: cute.Tensor,
        b_scale_next: cute.Tensor,
        a_regs_cur: cute.Tensor,
        a_regs_next: cute.Tensor,
        b_sh_rd: Int32,
        s_sh_rd: Int32,
        a_sh_rd: Int32,
        k_tiles: Int32,
        reduce_k_tile: Int32,
        block_valid_rows: Int32,
        a_gl_stride: Int32,
        b_gl_stride: Int32,
        s_gl_stride: Int32,
        scales_expert_off: Int32,
        b_gl_rd_base: Int32,
        a_gl_rd_row: Int32,
        a_gl_rd_col0: Int32,
        a_sh_wr: Int32,
        a_rows_per_iter: Int32,
        output_n_tile: Int32,
        expert_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
        uses_m_block_8: cutlass.Constexpr[bool],
    ):
        # P1 A16 permuted decode keeps per-stage words and scales in columns 2..9.
        b_frag = cute.make_rmem_tensor((2, 10 if self.prq1_a16_perm else 2), Uint32)
        live_m_blocks = (block_valid_rows + Int32(15)) // Int32(16)
        tile_idx = Int32(0)
        while tile_idx < k_tiles:
            for pipe in cutlass.range(
                self.stages,
                unroll=1 if self.weight_layout_block else 0,
                unroll_full=not self.weight_layout_block,
            ):
                if tile_idx < k_tiles:
                    for kk in cutlass.range_constexpr(self.b_sh_wr_iters):
                        if cutlass.const_expr(
                            not (self.weight_layout_block or self.csf_scales)
                            or kk + 1 < self.b_sh_wr_iters
                        ):
                            self._load_next_fragment_bundle(
                                b_scale_next,
                                a_regs_next,
                                smem_base,
                                tid,
                                b_sh_rd,
                                s_sh_rd,
                                a_sh_rd,
                                pipe,
                                kk,
                                tile_idx,
                                k_tiles,
                                reduce_k_tile,
                                dynamic_pair_override,
                                uses_m_block_8,
                            )

                        self._prefetch_pipeline_step(
                            a_bf16_flat,
                            a_alt_bf16_flat,
                            b_i32_flat,
                            scales_i32_flat,
                            smem_base,
                            tid,
                            pipe,
                            kk,
                            tile_idx,
                            k_tiles,
                            reduce_k_tile,
                            block_valid_rows,
                            a_gl_stride,
                            b_gl_stride,
                            s_gl_stride,
                            scales_expert_off,
                            b_gl_rd_base,
                            a_gl_rd_row,
                            a_gl_rd_col0,
                            a_sh_wr,
                            a_rows_per_iter,
                            output_n_tile,
                            expert_idx,
                            dynamic_pair_override,
                        )

                        if cutlass.const_expr(self.trellis_pair_dynamic):
                            if cutlass.const_expr(int(dynamic_pair_override) != 0):
                                self._dequant_and_accumulate_bundle(
                                    acc0,
                                    acc1,
                                    acc2,
                                    acc3,
                                    b_frag,
                                    b_scale_cur,
                                    a_regs_cur,
                                    tid,
                                    smem_base,
                                    Int32(pipe),
                                    reduce_k_tile + tile_idx,
                                    kk,
                                    trellis_lut_addr,
                                    uses_m_block_8,
                                    dynamic_pair_override,
                                    live_m_blocks,
                                )
                            else:
                                self._dequant_and_accumulate_bundle(
                                    acc0,
                                    acc1,
                                    acc2,
                                    acc3,
                                    b_frag,
                                    b_scale_cur,
                                    a_regs_cur,
                                    tid,
                                    smem_base,
                                    Int32(pipe),
                                    reduce_k_tile + tile_idx,
                                    kk,
                                    trellis_lut_addr,
                                    uses_m_block_8,
                                    0,
                                    live_m_blocks,
                                )
                        else:
                            self._dequant_and_accumulate_bundle(
                                acc0,
                                acc1,
                                acc2,
                                acc3,
                                b_frag,
                                b_scale_cur,
                                a_regs_cur,
                                tid,
                                smem_base,
                                Int32(pipe),
                                reduce_k_tile + tile_idx,
                                kk,
                                trellis_lut_addr,
                                uses_m_block_8,
                                -1,
                                live_m_blocks,
                            )

                        if cutlass.const_expr(
                            self.csf_scales and kk + 1 == self.b_sh_wr_iters
                        ):
                            # Rebuild the next stage's scale words once this
                            # step's MMAs are issued, so they hide its latency.
                            self._load_next_fragment_bundle(
                                b_scale_next,
                                a_regs_next,
                                smem_base,
                                tid,
                                b_sh_rd,
                                s_sh_rd,
                                a_sh_rd,
                                pipe,
                                kk,
                                tile_idx,
                                k_tiles,
                                reduce_k_tile,
                                dynamic_pair_override,
                                uses_m_block_8,
                            )
                        if cutlass.const_expr(
                            self.weight_layout_block and kk + 1 == self.b_sh_wr_iters
                        ):
                            # All inline weight reads finish before a stage is reused.
                            cute.arch.cp_async_wait_group(self.stages - 2)
                            cute.arch.sync_threads()
                            self._load_next_fragment_bundle(
                                b_scale_next,
                                a_regs_next,
                                smem_base,
                                tid,
                                b_sh_rd,
                                s_sh_rd,
                                a_sh_rd,
                                pipe,
                                kk,
                                tile_idx,
                                k_tiles,
                                reduce_k_tile,
                                dynamic_pair_override,
                                uses_m_block_8,
                            )

                        if cutlass.const_expr(uses_m_block_8):
                            self._copy_a_register_bundle(
                                a_regs_cur,
                                a_regs_next,
                                uses_m_block_8,
                            )
                            self._copy_b_scale_register_bundle(
                                b_scale_cur, b_scale_next
                            )
                        else:
                            self._copy_b_scale_register_bundle(
                                b_scale_cur, b_scale_next
                            )
                            self._copy_a_register_bundle(
                                a_regs_cur,
                                a_regs_next,
                                uses_m_block_8,
                            )
                    tile_idx += Int32(1)
            cute.arch.sync_threads()
            if tile_idx < k_tiles:
                self._load_b_scale_register_bundle(
                    b_scale_cur,
                    smem_base,
                    tid,
                    b_sh_rd,
                    s_sh_rd,
                    Int32(0),
                    Int32(0),
                    reduce_k_tile + tile_idx,
                    dynamic_pair_override,
                )
                self._load_a_register_bundle(
                    a_regs_cur,
                    smem_base,
                    a_sh_rd,
                    Int32(0),
                    Int32(0),
                    uses_m_block_8,
                )

    @cute.jit
    def _prq2_a4_k64_step(self, acc, smem_base, tid, pipe, tile_idx):
        """The warp's K64 work of one K128 stage.

        FC1 (sequential K, prq2_a4_seq): warp w owns N16 blocks 2w and 2w + 1 and
        runs both K64 slices of the stage in order, so every FC1 output is one
        FP32 chain over K in K64 order, as in the staged NVFP4 phase-1 kernel
        (with whole-tile scheduling, no split-K). The NVFP4 quantization of the
        activation then sees the same FP32 values as the B12X A4 control.
        FC2: K-warp row r owns slice r of N16 blocks 4 (w % 2) .. + 3."""
        warp = tid >> Int32(5)
        if cutlass.const_expr(self.prq2_a4_seq):
            for k_slice in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.prq2_a4_k_half_tail and k_slice == 1):
                    # K % 128 == 64: the last K128 tile has no second K64 slice.
                    if tile_idx != Int32(self.k_tiles - 1):
                        self._prq2_a4_k64_slice(
                            acc,
                            smem_base,
                            tid,
                            pipe,
                            tile_idx,
                            Int32(k_slice),
                            Int32(2) * warp,
                            2,
                        )
                else:
                    self._prq2_a4_k64_slice(
                        acc,
                        smem_base,
                        tid,
                        pipe,
                        tile_idx,
                        Int32(k_slice),
                        Int32(2) * warp,
                        2,
                    )
        else:
            k_warp = warp // Int32(self.tb_n_warps)
            if cutlass.const_expr(self.prq2_a4_k_half_tail):
                # K % 128 == 64: the last K128 tile has no second K64 slice.
                if tile_idx != Int32(self.k_tiles - 1) or k_warp == Int32(0):
                    self._prq2_a4_k64_slice(
                        acc,
                        smem_base,
                        tid,
                        pipe,
                        tile_idx,
                        k_warp,
                        Int32(4) * (warp % Int32(self.tb_n_warps)),
                        4,
                    )
            else:
                self._prq2_a4_k64_slice(
                    acc,
                    smem_base,
                    tid,
                    pipe,
                    tile_idx,
                    k_warp,
                    Int32(4) * (warp % Int32(self.tb_n_warps)),
                    4,
                )

    @cute.jit
    def _prq2_a4_k64_slice(
        self,
        acc,
        smem_base,
        tid,
        pipe,
        tile_idx,
        k_warp,
        nt_base,
        blocks: cutlass.Constexpr[int],
    ):
        """One K64 slice (K [64 k_warp, 64 k_warp + 64) of the K128 stage) of N16
        blocks nt_base .. nt_base + blocks - 1 as m16n8k64 kind::mxf4nvf4 MMAs with swapped operands:
        weight rows are the M16 A operand (PRQ2 seeds -> E2M1 words, SFA = the
        unsigned G128 scale in all four K16 bytes, the sign folded into the
        nibbles), tokens are the N8 B operand. Accumulator registers and the
        weight-row/token mapping are those of the BF16 M8 path. M16 route blocks
        run one MMA per 8-row token half on the same weight fragment; half h
        accumulates into acc[16 h .. 16 h + 15]."""
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        halves = self.prq2_a4_rows // 8
        # Token B operand from the NVFP4 A tile (see _prq2_a4_quantize_input):
        # lane (q, c) holds token q (+ 8 h), K 32j + 8c .. 32j + 8c + 7 (bytes
        # 32r + 16j + 4c of the K128 unit), and the SFB word holds the four K16
        # scales of the warp's K64 (bytes 64 + 4r).
        b_lo = cute.make_rmem_tensor((halves,), Uint32)
        b_hi = cute.make_rmem_tensor((halves,), Uint32)
        sfb = cute.make_rmem_tensor((halves,), Uint32)
        for h in cutlass.range_constexpr(halves):
            token = q + Int32(8 * h)
            b_lo[h] = ld_shared_u32(
                self._int4_addr(
                    smem_base,
                    Int32(self.sh_a_off)
                    + pipe * Int32(self.a_sh_stage)
                    + self._activation_smem_permuted_offset(
                        token * Int32(self.a_gl_rd_delta_o) + k_warp * Int32(2)
                    ),
                )
                + c * Int32(4)
            )
            b_hi[h] = ld_shared_u32(
                self._int4_addr(
                    smem_base,
                    Int32(self.sh_a_off)
                    + pipe * Int32(self.a_sh_stage)
                    + self._activation_smem_permuted_offset(
                        token * Int32(self.a_gl_rd_delta_o)
                        + k_warp * Int32(2)
                        + Int32(1)
                    ),
                )
                + c * Int32(4)
            )
            sfb[h] = ld_shared_u32(
                self._int4_addr(
                    smem_base,
                    Int32(self.sh_a_off)
                    + pipe * Int32(self.a_sh_stage)
                    + self._activation_smem_permuted_offset(
                        token * Int32(self.a_gl_rd_delta_o) + Int32(4)
                    ),
                )
                + k_warp * Int32(4)
            )

        region = self._prq2_rows_stage_region(smem_base, pipe)
        if cutlass.const_expr(self.prq2_rows_two_scales):
            # G64 rows: the K64 slice's own scale set (_stage_prq2_rows_aligned).
            region = region + k_warp * Int32(self.tile_n * 5)
        slots = smem_base + Int32(self.sh_b_off * 16)
        unit_base = Int32(2) * tile_idx + k_warp
        for jj in cutlass.range_constexpr(blocks):
            nt = nt_base + Int32(jj)
            n0 = nt * Int32(16) + q
            offsets = Uint32(
                ld_shared_u16_zx(
                    region + Int32(self.tile_n * 4) + nt * Int32(16) + q * Int32(2)
                )
            )
            w0 = ld_shared_u32(region + n0 * Int32(4))
            w1 = ld_shared_u32(region + (n0 + Int32(8)) * Int32(4))
            sc0 = (w0 >> ((offsets & Uint32(3)) * Uint32(8))) & Uint32(255)
            sc1 = (w1 >> (((offsets >> Uint32(8)) & Uint32(3)) * Uint32(8))) & Uint32(
                255
            )
            # G32/G16 (prq2_rows_g16): words c and c + 4 lie in K16 blocks c / 2
            # and 2 + c / 2 of the slice; each takes the sign of its own group.
            sc0_hi = sc0
            sc1_hi = sc1
            if cutlass.const_expr(self.prq2_rows_g16 > 0):
                s0 = w0 >> ((offsets & Uint32(3)) * Uint32(8))
                s1 = w1 >> (((offsets >> Uint32(8)) & Uint32(3)) * Uint32(8))
                lo_byte = Uint32((c >> Int32(1)) // Int32(self.prq2_rows_g16))
                hi_byte = Uint32(
                    (Int32(2) + (c >> Int32(1))) // Int32(self.prq2_rows_g16)
                )
                sc0 = (s0 >> (lo_byte * Uint32(8))) & Uint32(255)
                sc1 = (s1 >> (lo_byte * Uint32(8))) & Uint32(255)
                sc0_hi = (s0 >> (hi_byte * Uint32(8))) & Uint32(255)
                sc1_hi = (s1 >> (hi_byte * Uint32(8))) & Uint32(255)
            unit0 = unit_base + Int32((offsets >> Uint32(2)) & Uint32(7))
            unit1 = unit_base + Int32((offsets >> Uint32(10)) & Uint32(7))
            row0 = (
                slots
                + ((unit0 >> Int32(3)) & Int32(1))
                * Int32(_PRQ2_ROWS_SLOT_BYTES * self.tile_n)
                + self._prq2_rows_word_offset(n0, unit0 & Int32(7), Int32(0))
                + c * Int32(2)
            )
            row1 = (
                slots
                + ((unit1 >> Int32(3)) & Int32(1))
                * Int32(_PRQ2_ROWS_SLOT_BYTES * self.tile_n)
                + self._prq2_rows_word_offset(n0 + Int32(8), unit1 & Int32(7), Int32(0))
                + c * Int32(2)
            )
            if cutlass.const_expr(self.prq1):
                # Words c and c + 4 of the K64 slice (row half 2t + k_warp):
                # seeds c / 2 and c / 2 + 2 of the half, low word for even c.
                half = Int32(2) * tile_idx + k_warp
                seed_off = (c >> Int32(1)) * Int32(2)
                p1_row0 = (
                    self._prq1_seed_addr(
                        slots, n0, half, Int32((offsets >> Uint32(2)) & Uint32(15))
                    )
                    + seed_off
                )
                p1_row1 = (
                    self._prq1_seed_addr(
                        slots,
                        n0 + Int32(8),
                        half,
                        Int32((offsets >> Uint32(10)) & Uint32(15)),
                    )
                    + seed_off
                )
                odd = Uint32(0) - Uint32(c & Int32(1))
                a0 = prq1_fp4_word_sel(
                    Uint32(ld_shared_u16_zx(p1_row0)), sc0, odd, self.p1_codebook
                )
                a1 = prq1_fp4_word_sel(
                    Uint32(ld_shared_u16_zx(p1_row1)), sc1, odd, self.p1_codebook
                )
                # sc0_hi/sc1_hi: the groups of K16 block 2 + c / 2 (G32/G16), else sc0/sc1.
                a2 = prq1_fp4_word_sel(
                    Uint32(ld_shared_u16_zx(p1_row0 + Int32(4))),
                    sc0_hi,
                    odd,
                    self.p1_codebook,
                )
                a3 = prq1_fp4_word_sel(
                    Uint32(ld_shared_u16_zx(p1_row1 + Int32(4))),
                    sc1_hi,
                    odd,
                    self.p1_codebook,
                )
            elif cutlass.const_expr(self.prq3):
                # Words c and c + 4 of the K64 slice s = container c of K32
                # groups 2s and 2s + 1 (_prq3_container), rows n0 and n0 + 8.
                group = Int32(2) * (Int32(self.tile_k // 64) * tile_idx + k_warp)
                r0 = Int32((offsets >> Uint32(2)) & Uint32(7))
                r1 = Int32((offsets >> Uint32(10)) & Uint32(7))
                a0 = prq3_fp4_word(self._prq3_container(slots, n0, r0, group, c), sc0)
                a1 = prq3_fp4_word(
                    self._prq3_container(slots, n0 + Int32(8), r1, group, c), sc1
                )
                # (sc0_hi/sc1_hi = sc0/sc1 unless G32/G16: K16 block 2 + c / 2.)
                a2 = prq3_fp4_word(
                    self._prq3_container(slots, n0, r0, group + Int32(1), c), sc0_hi
                )
                a3 = prq3_fp4_word(
                    self._prq3_container(slots, n0 + Int32(8), r1, group + Int32(1), c),
                    sc1_hi,
                )
            else:
                a0 = prq2_fp4_word(Uint32(ld_shared_u16_zx(row0)), sc0)
                a1 = prq2_fp4_word(Uint32(ld_shared_u16_zx(row1)), sc1)
                a2 = prq2_fp4_word(Uint32(ld_shared_u16_zx(row0 + Int32(8))), sc0_hi)
                a3 = prq2_fp4_word(Uint32(ld_shared_u16_zx(row1 + Int32(8))), sc1_hi)
            sfa_byte = sc0
            if (c & Int32(1)) != Int32(0):
                sfa_byte = sc1
            sfa = (sfa_byte & Uint32(127)) * Uint32(0x01010101)
            if cutlass.const_expr(self.prq2_rows_g16 > 0):
                # One UE4M3 byte per K16 block of the lane's row (n0 for even c,
                # n0 + 8 for odd c): G16 bytes 0..3, G32 bytes [0, 0, 1, 1].
                row_word = w0 >> ((offsets & Uint32(3)) * Uint32(8))
                if (c & Int32(1)) != Int32(0):
                    row_word = w1 >> (((offsets >> Uint32(8)) & Uint32(3)) * Uint32(8))
                if cutlass.const_expr(self.prq2_rows_g16 == 2):
                    row_word = byte_perm(row_word, Uint32(0), Int32(0x1100))
                sfa = row_word & Uint32(0x7F7F7F7F)
            if cutlass.const_expr(self.prq_w2s):
                sfa = prq_w2s_map_word(
                    sfa,
                    self._int4_addr(smem_base, Int32(self.sh_w2s_off)),
                    self.prq2_rows_g16 == 0,
                )
            for h in cutlass.range_constexpr(halves):
                base = 16 * h + jj * 4
                d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                    acc[base // _SCALAR_ACC_FRAGMENT_WIDTH][
                        base % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(base + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (base + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(base + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (base + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(base + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (base + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    a0,
                    a1,
                    a2,
                    a3,
                    b_lo[h],
                    b_hi[h],
                    sfa,
                    sfb[h],
                )
                acc[base // _SCALAR_ACC_FRAGMENT_WIDTH][
                    base % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = d0
                acc[(base + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (base + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = d1
                acc[(base + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (base + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = d2
                acc[(base + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (base + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = d3

    @cute.jit
    def _dequant_and_accumulate_bundle(
        self,
        acc0,
        acc1,
        acc2,
        acc3,
        b_frag: cute.Tensor,
        b_scale_cur: cute.Tensor,
        a_regs_cur: cute.Tensor,
        tid: Int32,
        smem_base: Int32,
        pipe: Int32,
        tile_idx: Int32,
        kk: cutlass.Constexpr[int],
        trellis_lut_addr: Int64,
        uses_m_block_8: cutlass.Constexpr[bool],
        dynamic_pair_override: cutlass.Constexpr[int],
        live_m_blocks: Int32,
    ):
        if cutlass.const_expr(self.prq2_a4):
            # The whole K64 slice of the stage at the first K16 step.
            if cutlass.const_expr(kk == 0):
                self._prq2_a4_k64_step(acc0, smem_base, tid, pipe, tile_idx)
            return
        if cutlass.const_expr(
            uses_m_block_8
            and self.weight_layout_trellis256_pair
            and self.trellis_rate_axis == "k"
            and (
                self.trellis_pair_kind in {"P24", "P43", "P44"}
                or (self.trellis_pair_dynamic and int(dynamic_pair_override) in (1, 2))
            )
        ):
            # FC2 assigns an entire warp/kk fragment to one side of an
            # asymmetric pair.  Select the record bitrate once, outside the
            # four unrolled N16 fragments.
            low_bits = self.trellis_pair_low_bits
            high_bits = self.trellis_pair_high_bits
            if cutlass.const_expr(
                self.trellis_pair_dynamic and int(dynamic_pair_override) == 1
            ):
                low_bits = 2
                high_bits = 4
            elif cutlass.const_expr(
                self.trellis_pair_dynamic and int(dynamic_pair_override) == 2
            ):
                low_bits = 4
                high_bits = 3
            warp_id = tid >> Int32(5)
            warp_row = warp_id // Int32(self.tb_n_warps)
            kt_local = Int32(self.b_sh_wr_iters) * warp_row + Int32(kk)
            logical_k16 = tile_idx * Int32(self.cta_k_blocks) + kt_local
            if logical_k16 < Int32(8):
                for jj in cutlass.range_constexpr(4):
                    self._scaled_dequant_b_fragment_trellis256_bits(
                        b_frag,
                        b_scale_cur[0, jj],
                        b_scale_cur[1, jj],
                        trellis_lut_addr,
                        low_bits,
                    )
                    self._mma_accumulate_m8(acc0, jj, a_regs_cur, b_frag)
            else:
                for jj in cutlass.range_constexpr(4):
                    self._scaled_dequant_b_fragment_trellis256_bits(
                        b_frag,
                        b_scale_cur[0, jj],
                        b_scale_cur[1, jj],
                        trellis_lut_addr,
                        high_bits,
                    )
                    self._mma_accumulate_m8(acc0, jj, a_regs_cur, b_frag)
            return

        for jj in cutlass.range_constexpr(4):
            if cutlass.const_expr(
                self.prq2_rows and self.prq1_a16_perm and uses_m_block_8
            ):
                self._load_decode_prq1_perm_fragment(
                    b_frag, smem_base, tid, pipe, kk, jj
                )
            elif cutlass.const_expr(self.prq2_rows):
                self._load_decode_prq2_rows_fragment(
                    b_frag, smem_base, tid, pipe, Int32(kk), jj
                )
            elif cutlass.const_expr(self.prq2):
                self._load_decode_prq2_fragment(
                    b_frag, smem_base, tid, pipe, Int32(kk), jj
                )
            elif cutlass.const_expr(self.weight_layout_block):
                q0, q1, base_pair, subscale_pair = self._load_iq2_xs_fragment(
                    smem_base, tid, pipe, Int32(kk), jj
                )
                self._scaled_dequant_b_fragment_iq2_xs(
                    b_frag,
                    q0,
                    q1,
                    base_pair,
                    subscale_pair,
                    trellis_lut_addr,
                    tid,
                )
            elif cutlass.const_expr(self.weight_layout_trellis256):
                if cutlass.const_expr(self.weight_layout_trellis256_pair):
                    if cutlass.const_expr(int(dynamic_pair_override) == 0):
                        self._scaled_dequant_b_fragment_trellis256_bits(
                            b_frag,
                            b_scale_cur[0, jj],
                            b_scale_cur[1, jj],
                            trellis_lut_addr,
                            3,
                        )
                    elif cutlass.const_expr(int(dynamic_pair_override) == 1):
                        self._scaled_dequant_b_fragment_trellis256_p24(
                            b_frag,
                            b_scale_cur[0, jj],
                            b_scale_cur[1, jj],
                            trellis_lut_addr,
                            tid,
                            jj,
                            tile_idx,
                            kk,
                        )
                    elif cutlass.const_expr(int(dynamic_pair_override) == 2):
                        self._scaled_dequant_b_fragment_trellis256_p43(
                            b_frag,
                            b_scale_cur[0, jj],
                            b_scale_cur[1, jj],
                            trellis_lut_addr,
                            tid,
                            jj,
                            tile_idx,
                            kk,
                        )
                    else:
                        self._scaled_dequant_b_fragment_trellis256_pair(
                            b_frag,
                            b_scale_cur[0, jj],
                            b_scale_cur[1, jj],
                            trellis_lut_addr,
                            tid,
                            jj,
                            tile_idx,
                            kk,
                        )
                else:
                    self._scaled_dequant_b_fragment_trellis256(
                        b_frag,
                        b_scale_cur[0, jj],
                        b_scale_cur[1, jj],
                        trellis_lut_addr,
                    )
            else:
                q, s = self._select_b_scale_register(jj, b_scale_cur)
                self._scaled_dequant_b_fragment(b_frag, q, s)
            if cutlass.const_expr(uses_m_block_8):
                self._mma_accumulate_m8(acc0, jj, a_regs_cur, b_frag)
            elif cutlass.const_expr(self.skip_empty_m_blocks and self.cta_m_blocks > 1):
                self._mma_accumulate_large_m(acc0, a_regs_cur, 0, jj, b_frag)
                if live_m_blocks > Int32(1):
                    self._mma_accumulate_large_m(acc1, a_regs_cur, 1, jj, b_frag)
                if cutlass.const_expr(self.cta_m_blocks > 2):
                    if live_m_blocks > Int32(2):
                        self._mma_accumulate_large_m(acc2, a_regs_cur, 2, jj, b_frag)
                if cutlass.const_expr(self.cta_m_blocks > 3):
                    if live_m_blocks > Int32(3):
                        self._mma_accumulate_large_m(acc3, a_regs_cur, 3, jj, b_frag)
            else:
                for mb in cutlass.range_constexpr(self.cta_m_blocks):
                    if cutlass.const_expr(mb == 0):
                        self._mma_accumulate_large_m(acc0, a_regs_cur, mb, jj, b_frag)
                    elif cutlass.const_expr(mb == 1):
                        self._mma_accumulate_large_m(acc1, a_regs_cur, mb, jj, b_frag)
                    elif cutlass.const_expr(mb == 2):
                        self._mma_accumulate_large_m(acc2, a_regs_cur, mb, jj, b_frag)
                    else:
                        self._mma_accumulate_large_m(acc3, a_regs_cur, mb, jj, b_frag)

    @cute.jit
    def _finish_tile(
        self,
        acc0,
        acc1,
        acc2,
        acc3,
        c_bf16_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_n_tile: Int32,
        block_valid_rows: Int32,
        global_scale_f32: cutlass.Float32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
        uses_m_block_8: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.prq2_a4 and self.prq2_a4_rows == 16):
            # PRQ2 A4 M16 (whole tiles, no split-K): fold and store each 8-row
            # half with the M8 epilogue. Before the second half, rows 8..15 of the
            # block's routes and FP32 route weights move to slots 0..7.
            for h in cutlass.range_constexpr(2):
                part = acc0[16 * h : 16 * h + 16]
                if cutlass.const_expr(h == 1):
                    self._prq2_a4_second_half_routes(smem_base, tid)
                if cutlass.const_expr(not self.prq2_a4_seq):
                    self._fold_cta_partials_m8(part, smem_base, tid)
                self._store_tile_m8(
                    part,
                    c_bf16_flat,
                    smem_base,
                    tid,
                    output_n_tile,
                    block_valid_rows - Int32(8 * h),
                    global_scale_f32,
                )
            return
        if cutlass.const_expr(self.prq2_a4_seq):
            pass  # each warp owns whole-K outputs
        elif cutlass.const_expr(uses_m_block_8):
            self._fold_cta_partials_m8(acc0, smem_base, tid)
        else:
            self._fold_cta_partials_large_m(
                acc0,
                acc1,
                acc2,
                acc3,
                smem_base,
                tid,
            )

        if reduce_slice_count > Int32(1):
            if cutlass.const_expr(self.weight_layout_block and uses_m_block_8):
                self._combine_iq2_xs_splitk_partials(
                    acc0,
                    c_tmp_f32_flat,
                    locks_i32_flat,
                    lock_slot,
                    reduce_slice_idx,
                    reduce_slice_count,
                    tid,
                )
            else:
                self._wait_for_reduction_turn(
                    locks_i32_flat, lock_slot, reduce_slice_idx, tid
                )
                self._combine_splitk_accumulators(
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    c_tmp_f32_flat,
                    block_valid_rows,
                    lock_slot,
                    reduce_slice_idx,
                    reduce_slice_count,
                    tid,
                    uses_m_block_8,
                )
                self._publish_reduction_turn(
                    locks_i32_flat,
                    lock_slot,
                    reduce_slice_idx == reduce_slice_count - Int32(1),
                    tid,
                )

        if reduce_slice_idx == reduce_slice_count - Int32(1):
            if cutlass.const_expr(uses_m_block_8):
                self._store_tile_m8(
                    acc0,
                    c_bf16_flat,
                    smem_base,
                    tid,
                    output_n_tile,
                    block_valid_rows,
                    global_scale_f32,
                )
            else:
                self._store_tile_large_m(
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    c_bf16_flat,
                    smem_base,
                    tid,
                    output_n_tile,
                    block_valid_rows,
                    global_scale_f32,
                )

    @cute.jit
    def _combine_iq2_xs_splitk_partials(
        self,
        acc,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        lock_slot: Int32,
        reduce_slice_idx: Int32,
        reduce_slice_count: Int32,
        tid: Int32,
    ):
        cta, _, _ = cute.arch.block_idx()
        active_threads = Int32(32 * self.tb_n_warps)
        tile_elements = Int64(8 * self.tile_n)
        lock_addr = get_ptr_as_int64(locks_i32_flat, Int64(lock_slot))
        # A stripe publishes at most its first partial tile. Its final partial
        # is the reducer, so one scratch slot per CTA remains live until read.
        if reduce_slice_idx != reduce_slice_count - Int32(1):
            if tid < active_threads:
                for jj in cutlass.range_constexpr(4):
                    offset = Int64(cta) * tile_elements + (
                        Int64(active_threads) * Int64(jj) + Int64(tid)
                    ) * Int64(4)
                    st_global_v4_f32(
                        get_ptr_as_int64(c_tmp_f32_flat, offset),
                        acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                    )
            cute.arch.sync_threads()
            if tid == Int32(0):
                red_add_global_release_i32(lock_addr, Int32(1))
        else:
            if tid == Int32(0):
                arrived = Int32(-1)
                while arrived != reduce_slice_count - Int32(1):
                    arrived = ld_global_acquire_i32(lock_addr)
            cute.arch.sync_threads()
            if tid < active_threads:
                for jj in cutlass.range_constexpr(4):
                    s0 = cutlass.Float32(0.0)
                    s1 = cutlass.Float32(0.0)
                    s2 = cutlass.Float32(0.0)
                    s3 = cutlass.Float32(0.0)
                    for part in cutlass.range(reduce_slice_count - Int32(1), unroll=1):
                        source_cta = Int64(cta) + Int64(
                            reduce_slice_count - Int32(1) - part
                        )
                        offset = source_cta * tile_elements + (
                            Int64(active_threads) * Int64(jj) + Int64(tid)
                        ) * Int64(4)
                        v0, v1, v2, v3 = ld_global_v4_f32(
                            get_ptr_as_int64(c_tmp_f32_flat, offset)
                        )
                        s0 = v0 + s0
                        s1 = v1 + s1
                        s2 = v2 + s2
                        s3 = v3 + s3
                    acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] += s0
                    acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] += s1
                    acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] += s2
                    acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] += s3
            cute.arch.sync_threads()
            if tid == Int32(0):
                st_global_i32(lock_addr, Int32(0))

    @cute.jit
    def _wait_for_reduction_turn(
        self,
        locks_i32_flat: cute.Tensor,
        lock_slot: Int32,
        count: Int32,
        tid: Int32,
    ):
        lock_addr = get_ptr_as_int64(locks_i32_flat, lock_slot)
        if tid == Int32(0):
            state = Int32(-1)
            while state != count:
                state = ld_global_acquire_i32(lock_addr)
        cute.arch.sync_threads()

    @cute.jit
    def _publish_reduction_turn(
        self,
        locks_i32_flat: cute.Tensor,
        lock_slot: Int32,
        reset,
        tid: Int32,
    ):
        lock_addr = get_ptr_as_int64(locks_i32_flat, lock_slot)
        cute.arch.sync_threads()
        if tid == Int32(0):
            if reset:
                st_global_i32(lock_addr, Int32(0))
            else:
                red_add_global_release_i32(lock_addr, Int32(1))

    @cute.jit
    def _merge_splitk_vec4(
        self,
        c_tmp_f32_flat: cute.Tensor,
        f32_off: Int32,
        reduce_slice_idx: Int32,
        reduce_slice_count: Int32,
        c0: cutlass.Float32,
        c1: cutlass.Float32,
        c2: cutlass.Float32,
        c3: cutlass.Float32,
    ):
        if reduce_slice_idx != Int32(0):
            r0, r1, r2, r3 = ld_global_v4_f32(get_ptr_as_int64(c_tmp_f32_flat, f32_off))
            c0 = c0 + r0
            c1 = c1 + r1
            c2 = c2 + r2
            c3 = c3 + r3
        if reduce_slice_idx != reduce_slice_count - Int32(1):
            st_global_v4_f32(
                get_ptr_as_int64(c_tmp_f32_flat, f32_off),
                c0,
                c1,
                c2,
                c3,
            )
        return c0, c1, c2, c3

    @cute.jit
    def _combine_splitk_accumulators(
        self,
        acc0,
        acc1,
        acc2,
        acc3,
        c_tmp_f32_flat: cute.Tensor,
        block_valid_rows: Int32,
        lock_slot: Int32,
        reduce_slice_idx: Int32,
        reduce_slice_count: Int32,
        tid: Int32,
        uses_m_block_8: cutlass.Constexpr[bool],
    ):
        active_threads = Int32(32 * self.tb_n_warps)
        c_size_int4 = Int32((self.cta_m_blocks * 16 * self.cta_n_blocks * 16) // 4)
        c_cur_offset = lock_slot * c_size_int4
        if cutlass.const_expr(uses_m_block_8):
            if tid < active_threads:
                for jj in cutlass.range_constexpr(4):
                    k = jj * 2
                    (
                        acc0[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc0[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc0[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc0[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                    ) = self._merge_splitk_slot(
                        c_tmp_f32_flat,
                        c_cur_offset,
                        active_threads,
                        Int32(k),
                        tid,
                        reduce_slice_idx,
                        reduce_slice_count,
                        acc0[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc0[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc0[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc0[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                    )
        else:
            lane_row = (tid & Int32(31)) // Int32(4)
            if tid < active_threads:
                for mb in cutlass.range_constexpr(self.cta_m_blocks):
                    if cutlass.const_expr(mb == 0):
                        self._combine_splitk_accumulator_block(
                            acc0,
                            mb,
                            c_tmp_f32_flat,
                            c_cur_offset,
                            active_threads,
                            block_valid_rows,
                            lane_row,
                            tid,
                            reduce_slice_idx,
                            reduce_slice_count,
                        )
                    elif cutlass.const_expr(mb == 1):
                        self._combine_splitk_accumulator_block(
                            acc1,
                            mb,
                            c_tmp_f32_flat,
                            c_cur_offset,
                            active_threads,
                            block_valid_rows,
                            lane_row,
                            tid,
                            reduce_slice_idx,
                            reduce_slice_count,
                        )
                    elif cutlass.const_expr(mb == 2):
                        self._combine_splitk_accumulator_block(
                            acc2,
                            mb,
                            c_tmp_f32_flat,
                            c_cur_offset,
                            active_threads,
                            block_valid_rows,
                            lane_row,
                            tid,
                            reduce_slice_idx,
                            reduce_slice_count,
                        )
                    else:
                        self._combine_splitk_accumulator_block(
                            acc3,
                            mb,
                            c_tmp_f32_flat,
                            c_cur_offset,
                            active_threads,
                            block_valid_rows,
                            lane_row,
                            tid,
                            reduce_slice_idx,
                            reduce_slice_count,
                        )

    @cute.jit
    def _combine_splitk_accumulator_block(
        self,
        acc,
        mb: cutlass.Constexpr[int],
        c_tmp_f32_flat: cute.Tensor,
        c_cur_offset: Int32,
        active_threads: Int32,
        block_valid_rows: Int32,
        lane_row: Int32,
        tid: Int32,
        reduce_slice_idx: Int32,
        reduce_slice_count: Int32,
    ):
        for flat_j in cutlass.range_constexpr(8):
            row_valid = Int32(mb * 16) + lane_row < block_valid_rows
            if row_valid:
                (
                    acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                ) = self._merge_splitk_slot(
                    c_tmp_f32_flat,
                    c_cur_offset,
                    active_threads,
                    Int32(mb * 8 + flat_j),
                    tid,
                    reduce_slice_idx,
                    reduce_slice_count,
                    acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                )

    @cute.jit
    def _merge_splitk_slot(
        self,
        c_tmp_f32_flat: cute.Tensor,
        c_cur_offset: Int32,
        active_threads: Int32,
        slot: Int32,
        tid: Int32,
        reduce_slice_idx: Int32,
        reduce_slice_count: Int32,
        c0: cutlass.Float32,
        c1: cutlass.Float32,
        c2: cutlass.Float32,
        c3: cutlass.Float32,
    ):
        int4_off = c_cur_offset + active_threads * slot + tid
        return self._merge_splitk_vec4(
            c_tmp_f32_flat,
            int4_off * Int32(4),
            reduce_slice_idx,
            reduce_slice_count,
            c0,
            c1,
            c2,
            c3,
        )

    @cute.jit
    def _load_a_registers_large_m(
        self,
        smem_base: Int32,
        a_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
        m_block: Int32,
    ):
        a_addr = self._int4_addr(
            smem_base,
            Int32(self.sh_a_off)
            + pipe * Int32(self.a_sh_stage)
            + self._activation_smem_permuted_offset(
                Int32(2) * kk + m_block * Int32(self.a_sh_rd_delta_i) + a_sh_rd
            ),
        )
        return ldmatrix_m8n8x4_b16(a_addr)

    @cute.jit
    def _load_a_registers_m8(
        self,
        smem_base: Int32,
        a_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
    ):
        if cutlass.const_expr(self.prq1_a16_perm):
            # K-permuted fragment (see _load_decode_prq1_perm_fragment): with
            # a[0..7] = K 8q..8q+7 of the lane's chunk, step kk takes
            # b0 = (a[4kk], a[4kk + 1]) and b1 = (a[4kk + 2], a[4kk + 3]).
            a_addr = (
                self._int4_addr(
                    smem_base,
                    Int32(self.sh_a_off)
                    + pipe * Int32(self.a_sh_stage)
                    + self._activation_smem_permuted_offset(a_sh_rd),
                )
                + Int32(8) * kk
            )
            return ld_shared_u32(a_addr), ld_shared_u32(a_addr + Int32(4))
        a_addr = self._int4_addr(
            smem_base,
            Int32(self.sh_a_off)
            + pipe * Int32(self.a_sh_stage)
            + self._activation_smem_permuted_offset(Int32(2) * kk + a_sh_rd),
        )
        return ldmatrix_m8n8x2_b16(a_addr)

    @cute.jit
    def _load_a_registers_large_m_bundle(
        self,
        regs: cute.Tensor,
        smem_base: Int32,
        a_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
    ):
        for mb in cutlass.range_constexpr(self.cta_m_blocks):
            a0, a1, a2, a3 = self._load_a_registers_large_m(
                smem_base,
                a_sh_rd,
                pipe,
                kk,
                Int32(mb),
            )
            regs[mb, 0] = a0
            regs[mb, 1] = a1
            regs[mb, 2] = a2
            regs[mb, 3] = a3

    @cute.jit
    def _load_a_registers_m8_bundle(
        self,
        regs: cute.Tensor,
        smem_base: Int32,
        a_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
    ):
        a0, a1 = self._load_a_registers_m8(smem_base, a_sh_rd, pipe, kk)
        regs[0] = a0
        regs[1] = a1

    @cute.jit
    def _clear_a_register_bundle_large_m(self, regs: cute.Tensor):
        for mb in cutlass.range_constexpr(self.cta_m_blocks):
            for reg in cutlass.range_constexpr(4):
                regs[mb, reg] = Uint32(0)

    @cute.jit
    def _clear_a_register_bundle_m8(self, regs: cute.Tensor):
        for reg in cutlass.range_constexpr(2):
            regs[reg] = Uint32(0)

    @cute.jit
    def _copy_a_register_bundle_large_m(self, dst: cute.Tensor, src: cute.Tensor):
        for mb in cutlass.range_constexpr(self.cta_m_blocks):
            for reg in cutlass.range_constexpr(4):
                dst[mb, reg] = src[mb, reg]

    @cute.jit
    def _copy_a_register_bundle_m8(self, dst: cute.Tensor, src: cute.Tensor):
        for reg in cutlass.range_constexpr(2):
            dst[reg] = src[reg]

    @cute.jit
    def _load_a_register_bundle(
        self,
        regs: cute.Tensor,
        smem_base: Int32,
        a_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
        uses_m_block_8: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.prq2_a4):
            # A4 reads its token fragments directly in _prq2_a4_k64_step.
            return
        if cutlass.const_expr(uses_m_block_8):
            self._load_a_registers_m8_bundle(regs, smem_base, a_sh_rd, pipe, kk)
        else:
            self._load_a_registers_large_m_bundle(regs, smem_base, a_sh_rd, pipe, kk)

    @cute.jit
    def _clear_a_register_bundle(
        self,
        regs: cute.Tensor,
        uses_m_block_8: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(uses_m_block_8):
            self._clear_a_register_bundle_m8(regs)
        else:
            self._clear_a_register_bundle_large_m(regs)

    @cute.jit
    def _copy_a_register_bundle(
        self,
        dst: cute.Tensor,
        src: cute.Tensor,
        uses_m_block_8: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(uses_m_block_8):
            self._copy_a_register_bundle_m8(dst, src)
        else:
            self._copy_a_register_bundle_large_m(dst, src)

    @cute.jit
    def _stage_prq2(
        self, weights, scales, smem_base, tid, pipe, tile_idx, expert_idx, output_n_tile
    ):
        # Seeds: [E,K/16,N/16,8,2] uint32. Scales: [E,K/G,N/16,8,2] uint8.
        region = (
            smem_base + Int32(self.sh_b_off * 16) + pipe * Int32(self.b_sh_stage_bytes)
        )
        for i in cutlass.range_constexpr(
            self.tile_k * self.tile_n // (4 * 16 * self.cta_threads)
        ):
            chunk = Int32(i * self.cta_threads) + tid
            kt = chunk // Int32(self.cta_n_blocks * 4)
            nt = chunk // Int32(4) % Int32(self.cta_n_blocks)
            part = chunk % Int32(4)
            offset = (
                (
                    Int64(expert_idx) * Int64(self.size_k // 16)
                    + Int64(tile_idx) * Int64(self.cta_k_blocks)
                    + Int64(kt)
                )
                * Int64(self.size_n // 16)
                + Int64(output_n_tile) * Int64(self.cta_n_blocks)
                + Int64(nt)
            ) * Int64(16) + Int64(part) * Int64(4)
            cp_async4_shared_global(
                region + chunk * Int32(16), get_ptr_as_int64(weights, offset)
            )
        scale_chunks = _covering_count(self.tile_k, self.block_k) * self.cta_n_blocks
        for i in cutlass.range_constexpr(
            _covering_count(scale_chunks, self.cta_threads)
        ):
            chunk = Int32(i * self.cta_threads) + tid
            if chunk < Int32(scale_chunks):
                # Two consecutive K64 tiles share one G128 scale group.
                group = tile_idx * Int32(self.tile_k) // Int32(
                    self.block_k
                ) + chunk // Int32(self.cta_n_blocks)
                nt = output_n_tile * Int32(self.cta_n_blocks) + chunk % Int32(
                    self.cta_n_blocks
                )
                offset = (
                    (
                        Int64(expert_idx) * Int64(self.size_k // self.block_k)
                        + Int64(group)
                    )
                    * Int64(self.size_n // 16)
                    + Int64(nt)
                ) * Int64(4)
                cp_async4_shared_global(
                    region + Int32(self.tile_k * self.tile_n // 4) + chunk * Int32(16),
                    get_ptr_as_int64(scales, offset),
                )

    @cute.jit
    def _prq2_rows_stage_region(self, smem_base, pipe):
        # The per-stage scale words, byte offsets and descriptor follow the two slots.
        return (
            smem_base
            + Int32(self.sh_b_off * 16 + 2 * self.rows_slot_bytes * self.tile_n)
            + pipe * Int32(self.b_sh_stage_bytes)
        )

    @cute.jit
    def _prq2_rows_word_offset(self, n_local, chunk, word):
        # A slot row holds one 128-byte block of the seed row (eight 16-byte
        # chunks). Chunks are XOR-swizzled by (n & 7) so that rows r = 0..7 of
        # one fragment load hit distinct banks.
        if cutlass.const_expr(self.rows_slot_bytes < _PRQ2_ROWS_SLOT_BYTES):
            # 64-byte slot rows (P1 A16 half slots): four chunks, swizzled by
            # (n / 2) % 4 so that rows 0..7 (16 words apart) hit distinct banks.
            return (
                n_local * Int32(self.rows_slot_bytes)
                + (chunk ^ ((n_local >> Int32(1)) & Int32(3))) * Int32(16)
                + word * Int32(4)
            )
        return (
            n_local * Int32(_PRQ2_ROWS_SLOT_BYTES)
            + (chunk ^ (n_local & Int32(7))) * Int32(16)
            + word * Int32(4)
        )

    @cute.jit
    def _prq2_row_shift(self, source_n: Int32) -> Int32:
        """16-byte units by which a seed row starts after a 128-byte line.
        Expert strides are whole lines (N % 8 == 0), so only the row counts."""
        if cutlass.const_expr(self.prq1):
            # P1: 8-byte halves (K64) after a slot window (128 or 64 bytes).
            return (source_n * Int32(self.size_k // 64)) & Int32(
                self.rows_slot_bytes // 8 - 1
            )
        if cutlass.const_expr(self.prq3):
            # P3: 8-byte units by which a row starts after a 64-byte window, 0..7.
            # Expert strides are whole windows (N % 16 == 0, rows of 8k bytes).
            return (source_n * Int32(self.prq3_row_units)) & Int32(7)
        return (source_n * Int32(self.size_k // 64)) & Int32(7)

    @cute.jit
    def _stage_prq2_rows_aligned(
        self,
        weights,
        scales,
        smem_base,
        tid,
        pipe,
        tile_idx,
        expert_idx,
        output_n_tile,
        range_start,
        range_end,
    ):
        """PRQ2 A4 seed staging in 128-byte windows aligned to absolute lines.

        Row r with shift s reads K64 unit u from window (u + s) // 8, position
        (u + s) % 8, in slot window % 2. A row loads its next window at the
        first stage that needs it (or at the start of the K range), so rows
        whose length is not a multiple of 128 bytes (odd K128 counts, for
        example K 2688 or 640) still read whole lines. A stage reads units
        2t and 2t + 1, which never straddle a window when s is even (even K64
        counts per row). With an odd K64 count (FC2 G64, K 704) s can be odd;
        then the stage also loads the window that its second unit starts.
        The stage keeps the scale words and their byte offsets as in
        _stage_prq2_rows; bits 2..4 of an offset byte hold the row shift."""
        region = self._prq2_rows_stage_region(smem_base, pipe)
        if cutlass.const_expr(self.prq1):
            self._stage_prq1_seeds(
                weights,
                smem_base,
                tid,
                pipe,
                tile_idx,
                expert_idx,
                output_n_tile,
                range_start,
            )
        elif cutlass.const_expr(self.prq3):
            self._stage_prq3_seeds(
                weights,
                smem_base,
                tid,
                pipe,
                tile_idx,
                expert_idx,
                output_n_tile,
                range_start,
            )
        else:
            self._stage_prq2_seeds_aligned(
                weights,
                smem_base,
                tid,
                tile_idx,
                expert_idx,
                output_n_tile,
                range_start,
                range_end,
            )
        group = tile_idx * Int32(self.tile_k) // Int32(self.block_k)
        for i in cutlass.range_constexpr(
            _covering_count(self.tile_n, self.cta_threads)
        ):
            n_local = Int32(i * self.cta_threads) + tid
            if n_local < Int32(self.tile_n):
                source_n = self._source_n_from_logical(
                    output_n_tile * Int32(self.tile_n) + n_local
                )
                nt = n_local >> Int32(4)
                pair_slot = (
                    nt * Int32(16)
                    + (n_local & Int32(7)) * Int32(2)
                    + ((n_local >> Int32(3)) & Int32(1))
                )
                # G64/G32/G16 rows (prq2_rows_two_scales): one scale set per
                # K64 slice of the stage, set s at region + s * tile_n * 5; the
                # slice's 64 / G groups start at group + s * 64 / G. A missing
                # second slice of a half last tile reads the row's last slice
                # (unused).
                slice_groups = max(1, 64 // self.block_k)
                for set_idx in cutlass.range_constexpr(
                    2 if self.prq2_rows_two_scales else 1
                ):
                    set_group = group + Int32(set_idx * slice_groups)
                    if cutlass.const_expr(set_idx == 1):
                        if set_group > Int32(self.scale_k_groups - slice_groups):
                            set_group = Int32(self.scale_k_groups - slice_groups)
                    set_region = region + Int32(set_idx * self.tile_n * 5)
                    byte_index = (
                        Int64(expert_idx) * Int64(self.size_n) + Int64(source_n)
                    ) * Int64(self.scale_k_groups) + Int64(set_group)
                    cp_async_u32_shared_global(
                        set_region + n_local * Int32(4),
                        get_ptr_as_int64(scales, byte_index >> Int64(2)),
                    )
                    st_shared_u8(
                        set_region + Int32(self.tile_n * 4) + pair_slot,
                        cutlass.Uint8(
                            (byte_index & Int64(3)).to(Int32)
                            | (self._prq2_row_shift(source_n) << Int32(2))
                        ),
                    )

    @cute.jit
    def _stage_prq2_seeds_aligned(
        self,
        weights,
        smem_base,
        tid,
        tile_idx,
        expert_idx,
        output_n_tile,
        range_start,
        range_end,
    ):
        """P2 seed windows of _stage_prq2_rows_aligned (own scope: CuTe DSL joins)."""
        units = Int32(self.size_k // 64)
        for i in cutlass.range_constexpr(
            self.tile_n * (_PRQ2_ROWS_SLOT_BYTES // 16) // self.cta_threads
        ):
            chunk_id = Int32(i * self.cta_threads) + tid
            n_local = chunk_id // Int32(_PRQ2_ROWS_SLOT_BYTES // 16)
            chunk = chunk_id % Int32(_PRQ2_ROWS_SLOT_BYTES // 16)
            source_n = self._source_n_from_logical(
                output_n_tile * Int32(self.tile_n) + n_local
            )
            shift = self._prq2_row_shift(source_n)
            first = Int32(2) * tile_idx + shift
            window = first >> Int32(3)
            load = (first & Int32(7)) == Int32(0) or tile_idx == range_start
            if cutlass.const_expr(self.prq2_a4_whole_rows):
                # Small-capacity FC1 with rows of two windows (K 1024): read both
                # windows at the tile's first stage, one contiguous panel per tile.
                load = tile_idx == range_start
                if (first & Int32(7)) == Int32(0) and tile_idx != range_start:
                    window = window - Int32(1)
                if load:
                    unit2 = (window + Int32(1)) * Int32(8) + chunk - shift
                    offset2 = (
                        Int64(expert_idx) * Int64(self.size_n) + Int64(source_n)
                    ) * Int64(self.size_k // 16) + Int64(unit2) * Int64(4)
                    cp_async4_shared_global_pred(
                        smem_base
                        + Int32(self.sh_b_off * 16)
                        + ((window + Int32(1)) & Int32(1))
                        * Int32(_PRQ2_ROWS_SLOT_BYTES * self.tile_n)
                        + self._prq2_rows_word_offset(n_local, chunk, Int32(0)),
                        get_ptr_as_int64(weights, offset2),
                        (unit2 >= Int32(0)).to(Int32)
                        * (unit2 < units).to(Int32)
                        * ((unit2 >> Int32(1)) < range_end).to(Int32),
                    )
            if load:
                unit = window * Int32(8) + chunk - shift
                unit_tile = unit >> Int32(1)
                offset = (
                    Int64(expert_idx) * Int64(self.size_n) + Int64(source_n)
                ) * Int64(self.size_k // 16) + Int64(unit) * Int64(4)
                cp_async4_shared_global_pred(
                    smem_base
                    + Int32(self.sh_b_off * 16)
                    + (window & Int32(1)) * Int32(_PRQ2_ROWS_SLOT_BYTES * self.tile_n)
                    + self._prq2_rows_word_offset(n_local, chunk, Int32(0)),
                    get_ptr_as_int64(weights, offset),
                    (unit >= Int32(0)).to(Int32)
                    * (unit < units).to(Int32)
                    * (unit_tile >= tile_idx).to(Int32)
                    * (unit_tile < range_end).to(Int32),
                )
            if cutlass.const_expr((self.size_k // 64) % 2 == 1):
                # Odd K64 counts per row (FC2 G64, K 704): the shift s can be odd,
                # so the stage's second unit 2t + 1 + s can start the next window.
                # Load that window at this stage (the loop above loads the window
                # of the first unit only).
                second = first + Int32(1)
                if (second & Int32(7)) == Int32(0):
                    window2 = second >> Int32(3)
                    unit2 = window2 * Int32(8) + chunk - shift
                    unit2_tile = unit2 >> Int32(1)
                    offset2 = (
                        Int64(expert_idx) * Int64(self.size_n) + Int64(source_n)
                    ) * Int64(self.size_k // 16) + Int64(unit2) * Int64(4)
                    cp_async4_shared_global_pred(
                        smem_base
                        + Int32(self.sh_b_off * 16)
                        + (window2 & Int32(1))
                        * Int32(_PRQ2_ROWS_SLOT_BYTES * self.tile_n)
                        + self._prq2_rows_word_offset(n_local, chunk, Int32(0)),
                        get_ptr_as_int64(weights, offset2),
                        (unit2 >= Int32(0)).to(Int32)
                        * (unit2 < units).to(Int32)
                        * (unit2_tile >= tile_idx).to(Int32)
                        * (unit2_tile < range_end).to(Int32),
                    )

    @cute.jit
    def _stage_prq1_seeds(
        self,
        weights,
        smem_base,
        tid,
        pipe,
        tile_idx,
        expert_idx,
        output_n_tile,
        range_start,
    ):
        """P1 seed staging in slot windows (128 bytes, or 64 for P1 A16 half
        slots: H = 8 halves, C = 4 chunks below) aligned to absolute memory.

        A row of L = K / 64 halves (8 bytes, 4 seeds, K64 each) starts at
        half s = (n * L) % 16 of a line. Tile t reads row halves hpt * t ..
        hpt * t + hpt - 1 (hpt = tile_k / 64), at absolute half a = half + s:
        window a / 16 (slot window % 2), 16-byte chunk (a / 2) % 8, byte
        (a % 2) * 8. A window loads at the first stage that needs it, or at
        the start of the K range. Chunks outside the row are not copied. The
        stage descriptor holds tile_idx (the A16 decode reads it)."""
        halves = Int32(self.size_k // 64)
        hpt = self.tile_k // 64
        win_halves = self.rows_slot_bytes // 8  # H: 8-byte halves per window
        win_shift = win_halves.bit_length() - 1
        chunks = self.rows_slot_bytes // 16  # C: 16-byte chunks per window
        for i in cutlass.range_constexpr(self.tile_n * chunks // self.cta_threads):
            chunk_id = Int32(i * self.cta_threads) + tid
            n_local = chunk_id // Int32(chunks)
            chunk = chunk_id % Int32(chunks)
            source_n = self._source_n_from_logical(
                output_n_tile * Int32(self.tile_n) + n_local
            )
            shift = self._prq2_row_shift(source_n)
            for j in cutlass.range_constexpr(hpt):
                a = Int32(hpt) * tile_idx + shift + Int32(j)
                load = (a & Int32(win_halves - 1)) == Int32(0)
                if cutlass.const_expr(j == 0):
                    load = load or tile_idx == range_start
                if load:
                    window = a >> Int32(win_shift)
                    h0 = window * Int32(win_halves) + chunk * Int32(2) - shift
                    offset = (
                        (Int64(expert_idx) * Int64(self.size_n) + Int64(source_n))
                        * Int64(self.size_k // 64)
                        + Int64(h0)
                    ) * Int64(2)
                    cp_async4_shared_global_pred(
                        smem_base
                        + Int32(self.sh_b_off * 16)
                        + (window & Int32(1))
                        * Int32(self.rows_slot_bytes * self.tile_n)
                        + self._prq2_rows_word_offset(n_local, chunk, Int32(0)),
                        get_ptr_as_int64(weights, offset),
                        (h0 >= Int32(-1)).to(Int32) * (h0 < halves).to(Int32),
                    )
        if tid == Int32(0):
            st_shared_u32(
                self._prq2_rows_stage_region(smem_base, pipe)
                + Int32(self.b_sh_stage_bytes - 16),
                Uint32(tile_idx),
            )

    @cute.jit
    def _prq1_seed_addr(self, slots, n_local, half, shift):
        """Shared address of row-relative half `half` (8 bytes) of row n_local."""
        a = half + shift
        win_halves = self.rows_slot_bytes // 8
        return (
            slots
            + ((a >> Int32(win_halves.bit_length() - 1)) & Int32(1))
            * Int32(self.rows_slot_bytes * self.tile_n)
            + self._prq2_rows_word_offset(
                n_local, (a >> Int32(1)) & Int32(win_halves // 2 - 1), Int32(0)
            )
            + (a & Int32(1)) * Int32(8)
        )

    @cute.jit
    def _stage_prq3_seeds(
        self,
        weights,
        smem_base,
        tid,
        pipe,
        tile_idx,
        expert_idx,
        output_n_tile,
        range_start,
    ):
        """P3 seed staging in whole 64-byte aligned memory windows (tune C4).

        Row bytes start at absolute byte A (row start) = W0 * 64 + 8 s (s =
        _prq2_row_shift). Tile t covers row bytes [B t, B t + B) (B =
        P3.seed_bytes(tile_k)) and needs windows (8 s + B t) >> 6 .. (8 s + B t +
        B - 1) >> 6 relative to W0. A tile loads its last window when the tile
        before did not need it, and the first tile of the range also loads its
        first window. Window w goes to slot w % 4 of the row ([4][tile_n][64],
        16-byte chunks XOR-swizzled by (n >> 1) & 3). Only chunks inside the row
        are copied (16-byte chunks when rows are 16-byte aligned, else 8-byte
        units), so no copy reads past the tensor. The stage descriptor holds
        tile_idx (the A16 decode reads it)."""
        slots = smem_base + Int32(self.sh_b_off * 16)
        piece = 16 if self.prq3_copy16 else 8
        per_window = _PRQ3_WINDOW_BYTES // piece
        row_bytes = Int32(self.prq3_row_units * 8)
        tile_bytes = Int32(self.prq3_tile_bytes)
        copies = self.tile_n * 2 * per_window
        for i in cutlass.range_constexpr(_covering_count(copies, self.cta_threads)):
            copy_id = Int32(i * self.cta_threads) + tid
            if copy_id < Int32(copies):
                n_local = copy_id // Int32(2 * per_window)
                first = (copy_id // Int32(per_window)) & Int32(
                    1
                )  # 1: the tile's first window
                piece_idx = copy_id % Int32(per_window)
                source_n = self._source_n_from_logical(
                    output_n_tile * Int32(self.tile_n) + n_local
                )
                shift = self._prq2_row_shift(source_n) * Int32(8)
                rel = shift + tile_bytes * tile_idx  # tile start, bytes after window 0
                last_w = (rel + tile_bytes - Int32(1)) >> Int32(6)
                window = last_w
                load = (
                    tile_idx == range_start or ((rel - Int32(1)) >> Int32(6)) < last_w
                )
                if first == Int32(1):
                    window = rel >> Int32(6)
                    load = tile_idx == range_start and window < last_w
                # Row byte of this piece (may be negative or past the row end).
                row_byte = (
                    window * Int32(_PRQ3_WINDOW_BYTES)
                    + piece_idx * Int32(piece)
                    - shift
                )
                inside = row_byte >= Int32(0) and row_byte < row_bytes
                if load and inside:
                    offset = (
                        (Int64(expert_idx) * Int64(self.size_n) + Int64(source_n))
                        * Int64(self.prq3_row_units * 8)
                        + Int64(row_byte)
                    ) >> Int64(2)  # int32 words
                    dst = self._prq3_byte_addr(
                        slots,
                        n_local,
                        window * Int32(_PRQ3_WINDOW_BYTES) + piece_idx * Int32(piece),
                    )
                    if cutlass.const_expr(self.prq3_copy16):
                        cp_async4_shared_global(dst, get_ptr_as_int64(weights, offset))
                    else:
                        cp_async_u64_shared_global(
                            dst, get_ptr_as_int64(weights, offset)
                        )
        if tid == Int32(0):
            st_shared_u32(
                self._prq2_rows_stage_region(smem_base, pipe)
                + Int32(self.b_sh_stage_bytes - 16),
                Uint32(tile_idx),
            )

    @cute.jit
    def _prq3_container(self, slots, n_local, shift, group, c):
        """24-bit container c (0..3) of K32 group `group` of row n_local.

        A group is 12 bytes (row words 3g .. 3g + 2). Container c starts at
        byte 3c: low word 3g + 3c / 4, high word 3g + [1, 1, 2, 2][c] (word
        remap), then PRMT shifts by (3c) % 4 bytes. Bits 24..31 are don't-care
        (prq3_fp4_word reads bits 0..23)."""
        lo = Int32(3) * group + ((Int32(3) * c) >> Int32(2))
        hi = Int32(3) * group + (c >> Int32(1)) + Int32(1)
        lo_word = ld_shared_u32(self._prq3_word_addr(slots, n_local, shift, lo))
        hi_word = ld_shared_u32(self._prq3_word_addr(slots, n_local, shift, hi))
        return byte_perm(
            lo_word,
            hi_word,
            Int32(0x3210) + ((Int32(3) * c) & Int32(3)) * Int32(0x1111),
        )

    @cute.jit
    def _prq3_word_addr(self, slots, n_local, shift, word):
        """Shared address of row-relative int32 word `word` of row n_local whose
        bytes start `shift` 8-byte units into its first window."""
        return self._prq3_byte_addr(slots, n_local, shift * Int32(8) + word * Int32(4))

    @cute.jit
    def _prq3_byte_addr(self, slots, n_local, rel):
        """Shared address of byte `rel` (from the row's first window) in the window
        ring: slot (rel >> 6) % 4, row n_local, 16-byte chunk XOR (n_local >> 1) & 3
        (8 rows of a fragment load hit 8 distinct bank groups)."""
        pos = rel & Int32(_PRQ3_WINDOW_BYTES - 1)
        return (
            slots
            + ((rel >> Int32(6)) & Int32(_PRQ3_WINDOW_SLOTS - 1))
            * Int32(self.tile_n * _PRQ3_WINDOW_BYTES)
            + n_local * Int32(_PRQ3_WINDOW_BYTES)
            + (((pos >> Int32(4)) ^ ((n_local >> Int32(1)) & Int32(3))) << Int32(4))
            + (pos & Int32(15))
        )

    @cute.jit
    def _stage_prq2_rows(
        self,
        weights,
        scales,
        smem_base,
        tid,
        pipe,
        tile_idx,
        expert_idx,
        output_n_tile,
        range_start,
        range_end,
    ):
        if cutlass.const_expr(self.prq2_a4 or self.prq1 or self.prq3):
            self._stage_prq2_rows_aligned(
                weights,
                scales,
                smem_base,
                tid,
                pipe,
                tile_idx,
                expert_idx,
                output_n_tile,
                range_start,
                range_end,
            )
            return
        region = self._prq2_rows_stage_region(smem_base, pipe)
        # Row-major A4 planes: seeds [E,N,K/16] int32, scales [E,N,K/128] uint8.
        # A K tile gives only tile_k/4 contiguous bytes of a row. Stage instead
        # the K tiles of one 128-byte block of every row in one go, at the first
        # tile of the block that this CTA computes, so that 8 lanes read one
        # whole 128-byte line. Blocks alternate between two slots that all
        # stages share. The MMA fragments and order do not change.
        tiles_per_block = _PRQ2_ROWS_SLOT_BYTES * 4 // self.tile_k
        chunks_per_tile = self.tile_k // 64
        block = tile_idx // Int32(tiles_per_block)
        block_tile0 = block * Int32(tiles_per_block)
        slot = block & Int32(1)
        slot_region = (
            smem_base
            + Int32(self.sh_b_off * 16)
            + slot * Int32(_PRQ2_ROWS_SLOT_BYTES * self.tile_n)
        )
        if tile_idx == block_tile0 or tile_idx == range_start:  # noqa: SIM109 (DSL Int32 compare)
            for i in cutlass.range_constexpr(
                self.tile_n * (_PRQ2_ROWS_SLOT_BYTES // 16) // self.cta_threads
            ):
                chunk_id = Int32(i * self.cta_threads) + tid
                n_local = chunk_id // Int32(_PRQ2_ROWS_SLOT_BYTES // 16)
                chunk = chunk_id % Int32(_PRQ2_ROWS_SLOT_BYTES // 16)
                chunk_tile = block_tile0 + chunk // Int32(chunks_per_tile)
                offset = (
                    Int64(expert_idx) * Int64(self.size_n)
                    + Int64(
                        self._source_n_from_logical(
                            output_n_tile * Int32(self.tile_n) + n_local
                        )
                    )
                ) * Int64(self.size_k // 16) + (
                    Int64(block_tile0) * Int64(self.tile_k // 16)
                    + Int64(chunk) * Int64(4)
                )
                if cutlass.const_expr(self.prq_rows_a16_k_half_tail):
                    # K % 128 == 64: no chunk past the row's last K64 unit.
                    cp_async4_shared_global_pred(
                        slot_region
                        + self._prq2_rows_word_offset(n_local, chunk, Int32(0)),
                        get_ptr_as_int64(weights, offset),
                        (chunk_tile >= tile_idx).to(Int32)
                        * (chunk_tile < range_end).to(Int32)
                        * (
                            block_tile0 * Int32(chunks_per_tile) + chunk
                            < Int32(self.size_k // 64)
                        ).to(Int32),
                    )
                else:
                    cp_async4_shared_global_pred(
                        slot_region
                        + self._prq2_rows_word_offset(n_local, chunk, Int32(0)),
                        get_ptr_as_int64(weights, offset),
                        (chunk_tile >= tile_idx).to(Int32)
                        * (chunk_tile < range_end).to(Int32),
                    )
        if tid == Int32(0):
            # Descriptor of this stage: the slot and its first chunk.
            st_shared_u32(
                region + Int32(self.b_sh_stage_bytes - 16),
                Uint32(
                    slot * Int32(16) + (tile_idx - block_tile0) * Int32(chunks_per_tile)
                ),
            )
        # One G128 scale byte per row. Rows are not 4-byte aligned for every K,
        # so copy the aligned word that holds the byte and record its offset.
        # G32/G16 rows (prq2_rows_two_scales on K128 tiles): one set per K64 slice,
        # set s at region + s * tile_n * 5, as _stage_prq2_rows_aligned.
        scale_region = region
        group = tile_idx * Int32(self.tile_k) // Int32(self.block_k)
        slice_groups = max(1, 64 // self.block_k)
        for i in cutlass.range_constexpr(
            _covering_count(self.tile_n, self.cta_threads)
        ):
            n_local = Int32(i * self.cta_threads) + tid
            if n_local < Int32(self.tile_n):
                row_index = Int64(expert_idx) * Int64(self.size_n) + Int64(
                    self._source_n_from_logical(
                        output_n_tile * Int32(self.tile_n) + n_local
                    )
                )
                # Offsets use the paired [N/16,8,2] byte order of the A16 path.
                nt = n_local >> Int32(4)
                pair_slot = (
                    nt * Int32(16)
                    + (n_local & Int32(7)) * Int32(2)
                    + ((n_local >> Int32(3)) & Int32(1))
                )
                for set_idx in cutlass.range_constexpr(
                    2 if self.prq2_rows_two_scales else 1
                ):
                    set_group = group + Int32(set_idx * slice_groups)
                    if cutlass.const_expr(set_idx == 1):
                        if set_group > Int32(self.scale_k_groups - slice_groups):
                            set_group = Int32(self.scale_k_groups - slice_groups)
                    set_region = scale_region + Int32(set_idx * self.tile_n * 5)
                    byte_index = row_index * Int64(self.scale_k_groups) + Int64(
                        set_group
                    )
                    cp_async_u32_shared_global(
                        set_region + n_local * Int32(4),
                        get_ptr_as_int64(scales, byte_index >> Int64(2)),
                    )
                    st_shared_u8(
                        set_region + Int32(self.tile_n * 4) + pair_slot,
                        cutlass.Uint8((byte_index & Int64(3)).to(Int32)),
                    )

    @cute.jit
    def _prq2_scale_pair_of(self, pair):
        """_prq2_scale_pair of a word whose two low bytes already hold the same E4M3
        scale byte (G32/G16 A16: built with one PRMT)."""
        if cutlass.const_expr(self.prq2_native_bf16_cvt):
            return Uint32(
                llvm.inline_asm(
                    T.i32(),
                    [Uint32(pair).ir_value()],
                    "{ .reg .b16 sf; mov.b32 {sf, _}, $1; "
                    "cvt.rn.bf16x2.e4m3x2 $0, sf; }",
                    "=r,r",
                    has_side_effects=False,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                )
            )
        return self._prq2_scale_pair(pair & Uint32(255))

    @cute.jit
    def _prq2_scale_pair(self, byte):
        if cutlass.const_expr(self.prq2_native_bf16_cvt):
            pair = (byte & Uint32(255)) * Uint32(0x0101)
            return Uint32(
                llvm.inline_asm(
                    T.i32(),
                    [pair.ir_value()],
                    "{ .reg .b16 sf; mov.b32 {sf, _}, $1; "
                    "cvt.rn.bf16x2.e4m3x2 $0, sf; }",
                    "=r,r",
                    has_side_effects=False,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                )
            )
        # Exact E4M3 -> BF16 conversion, including signed zeros and subnormals.
        normal = ((byte & Uint32(127)) << 4) + Uint32(0x3C00)
        selector = byte & Uint32(7)
        low = cute.arch.prmt(Uint32(0xC0800000), Uint32(0x60402000), selector) & Uint32(
            255
        )
        high = cute.arch.prmt(
            Uint32(0x3B3B3B00), Uint32(0x3C3C3C3C), selector
        ) & Uint32(255)
        subnormal = low | (high << 8)
        mask = Uint32(0) - Uint32((byte & Uint32(0x78)) != 0)
        bits = (subnormal ^ ((normal ^ subnormal) & mask)) | ((byte & Uint32(128)) << 8)
        return bits * Uint32(0x00010001)

    @cute.jit
    def _prq2_e2m1_pair(self, byte):
        if cutlass.const_expr(self.prq2_native_bf16_cvt):
            return Uint32(
                llvm.inline_asm(
                    T.i32(),
                    [Uint32(byte).ir_value()],
                    "{ .reg .b8 packed; mov.b32 {packed, _, _, _}, $1; "
                    "cvt.rn.bf16x2.e2m1x2 $0, packed; }",
                    "=r,r",
                    has_side_effects=False,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                )
            )
        selector = (byte & Uint32(7)) | ((byte & Uint32(0x70)) << 4)
        low = cute.arch.prmt(Uint32(0xC0800000), Uint32(0xC0804000), selector)
        high = cute.arch.prmt(Uint32(0x3F3F3F00), Uint32(0x40404040), selector)
        signs = ((byte & Uint32(8)) << 12) | ((byte & Uint32(128)) << 24)
        return Uint32(low | (high << 8) | signs)

    @cute.jit
    def _prq2_pair(self, seed, shift, scale):
        # LCG wraps in uint32. Each seed defines eight E2M1 nibbles.
        word = Uint32(1664525) * seed + Uint32(1013904223)
        return bfloat2_mul(self._prq2_e2m1_pair(word >> shift), scale)

    @cute.jit
    def _load_decode_prq2_rows_fragment(
        self, frag, smem_base, tid, pipe, kk, jj: cutlass.Constexpr[int]
    ):
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        kt = Int32(self.b_sh_wr_iters) * (warp // Int32(self.tb_n_warps)) + kk
        nt = Int32(4) * (warp % Int32(self.tb_n_warps)) + Int32(jj)
        row = lane // Int32(4)
        region = self._prq2_rows_stage_region(smem_base, pipe)
        n0 = nt * Int32(16) + row
        desc = ld_shared_i32_relaxed(region + Int32(self.b_sh_stage_bytes - 16))
        slot_region = (
            smem_base
            + Int32(self.sh_b_off * 16)
            + (desc >> Int32(4)) * Int32(_PRQ2_ROWS_SLOT_BYTES * self.tile_n)
        )
        if cutlass.const_expr(self.prq1 or self.prq3):
            pass  # P1 and P3 seeds are read below.
        else:
            chunk = (desc & Int32(15)) + (kt >> Int32(2))
            word = kt & Int32(3)
            q0 = ld_shared_u32(
                slot_region + self._prq2_rows_word_offset(n0, chunk, word)
            )
            q1 = ld_shared_u32(
                slot_region + self._prq2_rows_word_offset(n0 + Int32(8), chunk, word)
            )
        scale_region = region
        if cutlass.const_expr(self.prq2_rows_g16 > 0 and self.prq2_rows_two_scales):
            # K128 tile: K16 steps 0..3 read set 0, steps 4..7 set 1 (per K64 slice).
            scale_region = region + (kt >> Int32(2)) * Int32(self.tile_n * 5)
        offsets = Uint32(
            ld_shared_u16_zx(
                scale_region + Int32(self.tile_n * 4) + nt * Int32(16) + row * Int32(2)
            )
        )
        w0 = ld_shared_u32(scale_region + n0 * Int32(4))
        w1 = ld_shared_u32(scale_region + (n0 + Int32(8)) * Int32(4))
        b0 = (w0 >> ((offsets & Uint32(3)) * Uint32(8))) & Uint32(255)
        b1 = (w1 >> (((offsets >> Uint32(8)) & Uint32(3)) * Uint32(8))) & Uint32(255)
        if cutlass.const_expr(self.prq2_rows_g16 > 0):
            # G32/G16 A16: K16 step kt uses group (kt % 4) / (G / 16) of its K64
            # slice's aligned scale word (one slice per K64 tile, two per K128).
            # One PRMT puts that byte in both low bytes (the pair the E4M3x2 cvt
            # reads), instead of shift, mask and multiply. G16 slices start at byte
            # 0 of their word (K % 64 == 0), so no offset arithmetic; G32 slices
            # start at byte 0 or 2.
            step = Int32((kt & Int32(3)) // Int32(self.prq2_rows_g16))
            if cutlass.const_expr(self.prq2_rows_g16 == 1):
                sel0 = step * Int32(0x11)
                sel1 = sel0
            else:
                sel0 = (Int32(offsets & Uint32(3)) + step) * Int32(0x11)
                sel1 = (Int32((offsets >> Uint32(8)) & Uint32(3)) + step) * Int32(0x11)
            s0 = self._prq2_scale_pair_of(byte_perm(w0, Uint32(0), sel0))
            s1 = self._prq2_scale_pair_of(byte_perm(w1, Uint32(0), sel1))
        else:
            s0 = self._prq2_scale_pair(b0)
            s1 = self._prq2_scale_pair(b1)
        shift = (lane & Int32(3)) * Int32(8)
        if cutlass.const_expr(self.prq1):
            # P1: K16 step kt of tile desc (= tile_idx) is seed kt % 4 of row
            # half (tile_k / 64) * tile + kt / 4 (_stage_prq1_seeds).
            half = desc * Int32(self.tile_k // 64) + (kt >> Int32(2))
            slots = smem_base + Int32(self.sh_b_off * 16)
            seed = (kt & Int32(3)) * Int32(2)
            p0 = Uint32(
                ld_shared_u16_zx(
                    self._prq1_seed_addr(
                        slots, n0, half, Int32((offsets >> Uint32(2)) & Uint32(15))
                    )
                    + seed
                )
            )
            p1 = Uint32(
                ld_shared_u16_zx(
                    self._prq1_seed_addr(
                        slots,
                        n0 + Int32(8),
                        half,
                        Int32((offsets >> Uint32(10)) & Uint32(15)),
                    )
                    + seed
                )
            )
            lo0, hi0 = prq1_seed_words(p0, self.p1_codebook)
            lo1, hi1 = prq1_seed_words(p1, self.p1_codebook)
            frag[0, 0] = bfloat2_mul(self._prq2_e2m1_pair(lo0 >> shift), s0)
            frag[0, 1] = bfloat2_mul(self._prq2_e2m1_pair(hi0 >> shift), s0)
            frag[1, 0] = bfloat2_mul(self._prq2_e2m1_pair(lo1 >> shift), s1)
            frag[1, 1] = bfloat2_mul(self._prq2_e2m1_pair(hi1 >> shift), s1)
        elif cutlass.const_expr(self.prq3):
            # P3: K16 step kt of tile desc (= tile_idx) is containers 2k, 2k + 1
            # (k = (tile_k / 16) * tile + kt) = containers 0, 1 (even k) or 2, 3
            # (odd k) of K32 group k / 2: row words w, w + 1 with w = 3 (k / 2)
            # + k % 2, PRMT byte shift 0, 3 (even) or 2, 5 (odd). Selector
            # 0x8765 replicates a sign into bits 24..31 (don't-care).
            k16 = desc * Int32(self.tile_k // 16) + kt
            odd = k16 & Int32(1)
            word = Int32(3) * (k16 >> Int32(1)) + odd
            sel = Int32(0x3210) + odd * Int32(0x2222)
            slots = smem_base + Int32(self.sh_b_off * 16)
            r0 = Int32((offsets >> Uint32(2)) & Uint32(7))
            r1 = Int32((offsets >> Uint32(10)) & Uint32(7))
            l0 = ld_shared_u32(self._prq3_word_addr(slots, n0, r0, word))
            h0 = ld_shared_u32(self._prq3_word_addr(slots, n0, r0, word + Int32(1)))
            l1 = ld_shared_u32(self._prq3_word_addr(slots, n0 + Int32(8), r1, word))
            h1 = ld_shared_u32(
                self._prq3_word_addr(slots, n0 + Int32(8), r1, word + Int32(1))
            )
            frag[0, 0] = bfloat2_mul(
                self._prq2_e2m1_pair(
                    prq3_fp4_word(byte_perm(l0, h0, sel), Uint32(0)) >> shift
                ),
                s0,
            )
            frag[0, 1] = bfloat2_mul(
                self._prq2_e2m1_pair(
                    prq3_fp4_word(byte_perm(l0, h0, sel + Int32(0x3333)), Uint32(0))
                    >> shift
                ),
                s0,
            )
            frag[1, 0] = bfloat2_mul(
                self._prq2_e2m1_pair(
                    prq3_fp4_word(byte_perm(l1, h1, sel), Uint32(0)) >> shift
                ),
                s1,
            )
            frag[1, 1] = bfloat2_mul(
                self._prq2_e2m1_pair(
                    prq3_fp4_word(byte_perm(l1, h1, sel + Int32(0x3333)), Uint32(0))
                    >> shift
                ),
                s1,
            )
        else:
            frag[0, 0] = self._prq2_pair(q0 & Uint32(65535), shift, s0)
            frag[0, 1] = self._prq2_pair(q0 >> 16, shift, s0)
            frag[1, 0] = self._prq2_pair(q1 & Uint32(65535), shift, s1)
            frag[1, 1] = self._prq2_pair(q1 >> 16, shift, s1)

    @cute.jit
    def _load_decode_prq1_perm_fragment(
        self,
        frag,
        smem_base,
        tid,
        pipe,
        kk: cutlass.Constexpr[int],
        jj: cutlass.Constexpr[int],
    ):
        """P1 A16 M8 fragment with the K permutation of _load_a_registers_m8.

        The warp's K32 of a stage holds seed 0 (K 0..15) and seed 1 (K 16..31)
        of each row; a seed's low and high words hold its K 0..7 and 8..15.
        Lane q of a quad expands word q % 2 of seed q / 2 (one IMAD for
        dual32): K 8q + j for nibble j. Step kk takes byte 2kk (K 8q + 4kk,
        + 1) into frag[r, 0] and byte 2kk + 1 (K 8q + 4kk + 2, + 3) into
        frag[r, 1], each as bfloat2_mul(E2M1 pair, scale) as in the unpermuted
        decode. Words and scales are made at kk == 0 and kept in
        frag[r, 2 + jj] and frag[r, 6 + jj] for kk == 1."""
        if cutlass.const_expr(kk == 0):
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            nt = Int32(4) * (warp % Int32(self.tb_n_warps)) + Int32(jj)
            row = lane >> Int32(2)
            n0 = nt * Int32(16) + row
            region = self._prq2_rows_stage_region(smem_base, pipe)
            desc = ld_shared_i32_relaxed(region + Int32(self.b_sh_stage_bytes - 16))
            # K16 step of the lane's seed in the stage (warp K32 + seed q / 2).
            kt = Int32(self.b_sh_wr_iters) * (warp // Int32(self.tb_n_warps)) + (
                (lane >> Int32(1)) & Int32(1)
            )
            scale_region = region
            if cutlass.const_expr(self.prq2_rows_two_scales):
                # G64 rows: the K64 slice's own scale set (_stage_prq2_rows_aligned).
                scale_region = region + (kt >> Int32(2)) * Int32(self.tile_n * 5)
            offsets = Uint32(
                ld_shared_u16_zx(
                    scale_region
                    + Int32(self.tile_n * 4)
                    + nt * Int32(16)
                    + row * Int32(2)
                )
            )
            w0 = ld_shared_u32(scale_region + n0 * Int32(4))
            w1 = ld_shared_u32(scale_region + (n0 + Int32(8)) * Int32(4))
            b0 = (w0 >> ((offsets & Uint32(3)) * Uint32(8))) & Uint32(255)
            b1 = (w1 >> (((offsets >> Uint32(8)) & Uint32(3)) * Uint32(8))) & Uint32(
                255
            )
            s0 = self._prq2_scale_pair(b0)
            s1 = self._prq2_scale_pair(b1)
            half = desc * Int32(self.tile_k // 64) + (kt >> Int32(2))
            seed = (kt & Int32(3)) * Int32(2)
            slots = smem_base + Int32(self.sh_b_off * 16)
            p0 = Uint32(
                ld_shared_u16_zx(
                    self._prq1_seed_addr(
                        slots, n0, half, Int32((offsets >> Uint32(2)) & Uint32(15))
                    )
                    + seed
                )
            )
            p1 = Uint32(
                ld_shared_u16_zx(
                    self._prq1_seed_addr(
                        slots,
                        n0 + Int32(8),
                        half,
                        Int32((offsets >> Uint32(10)) & Uint32(15)),
                    )
                    + seed
                )
            )
            odd = Uint32(0) - (Uint32(lane) & Uint32(1))
            frag[0, 2 + jj] = prq1_fp4_word_sel(p0, Uint32(0), odd, self.p1_codebook)
            frag[1, 2 + jj] = prq1_fp4_word_sel(p1, Uint32(0), odd, self.p1_codebook)
            frag[0, 6 + jj] = s0
            frag[1, 6 + jj] = s1
        for r in cutlass.range_constexpr(2):
            frag[r, 0] = bfloat2_mul(
                self._prq2_e2m1_pair(frag[r, 2 + jj] >> Uint32(16 * kk)),
                frag[r, 6 + jj],
            )
            frag[r, 1] = bfloat2_mul(
                self._prq2_e2m1_pair(frag[r, 2 + jj] >> Uint32(16 * kk + 8)),
                frag[r, 6 + jj],
            )

    @cute.jit
    def _load_decode_prq2_fragment(
        self, frag, smem_base, tid, pipe, kk, jj: cutlass.Constexpr[int]
    ):
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        kt = Int32(self.b_sh_wr_iters) * (warp // Int32(self.tb_n_warps)) + kk
        nt = Int32(4) * (warp % Int32(self.tb_n_warps)) + Int32(jj)
        row = lane // Int32(4)
        region = (
            smem_base + Int32(self.sh_b_off * 16) + pipe * Int32(self.b_sh_stage_bytes)
        )
        q0, q1 = ld_shared_v2_u32(
            region
            + ((kt * Int32(self.cta_n_blocks) + nt) * Int32(16) + row * Int32(2))
            * Int32(4)
        )
        scale_addr = (
            region
            + Int32(self.tile_k * self.tile_n // 4)
            + (
                (kt // Int32(self.block_k // 16) * Int32(self.cta_n_blocks) + nt)
                * Int32(16)
                + row * Int32(2)
            )
        )
        scale_bytes = Uint32(ld_shared_u16_zx(scale_addr))
        s0 = self._prq2_scale_pair(scale_bytes & Uint32(255))
        s1 = self._prq2_scale_pair(scale_bytes >> 8)
        shift = (lane & Int32(3)) * Int32(8)
        frag[0, 0] = self._prq2_pair(q0 & Uint32(65535), shift, s0)
        frag[0, 1] = self._prq2_pair(q0 >> 16, shift, s0)
        frag[1, 0] = self._prq2_pair(q1 & Uint32(65535), shift, s1)
        frag[1, 1] = self._prq2_pair(q1 >> 16, shift, s1)

    @cute.jit
    def _load_iq2_xs_fragment(
        self,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        kk: Int32,
        jj: cutlass.Constexpr[int],
    ):
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        warp_row = warp_id // Int32(self.tb_n_warps)
        warp_n = warp_id % Int32(self.tb_n_warps)
        kt_local = Int32(self.b_sh_wr_iters) * warp_row + kk
        tc_col = lane // Int32(4)
        b_region = (
            smem_base + Int32(self.sh_b_off * 16) + pipe * Int32(self.b_sh_stage_bytes)
        )
        base_region = b_region + Int32(
            self.cta_k_blocks * self.cta_n_blocks * self.block_tile_bytes
        )
        scale_region = base_region + Int32(
            _covering_count(self.cta_k_blocks * 16, self.block_k)
            * self.cta_n_blocks
            * 32
        )
        local_n16 = Int32(4) * warp_n + Int32(jj)
        base_addr = base_region + (
            (
                kt_local // Int32(self.block_k // 16) * Int32(self.cta_n_blocks)
                + local_n16
            )
            * Int32(8)
            + tc_col
        ) * Int32(4)
        base_pair = ld_shared_u32(base_addr)
        if cutlass.const_expr(self.q8):
            tile_base = (kt_local * Int32(self.cta_n_blocks) + local_n16) * Int32(16)
            addr = (
                b_region
                + (tile_base + tc_col * Int32(2)) * Int32(16)
                + (tid & Int32(3)) * Int32(2)
            )
            q0 = Uint32(ld_shared_u16_offset(addr, 0)) | (
                Uint32(ld_shared_u16_offset(addr, 8)) << 16
            )
            q1 = Uint32(ld_shared_u16_offset(addr, 16)) | (
                Uint32(ld_shared_u16_offset(addr, 24)) << 16
            )
            subscale_pair = Uint32(0)
        elif cutlass.const_expr(self.iq2_xxs):
            tile_base = (
                (kt_local // Int32(2) * Int32(2)) * Int32(self.cta_n_blocks) + local_n16
            ) * Int32(16)
            record_addr = b_region + (tile_base + tc_col * Int32(2)) * Int32(4)
            grid0, grid1 = ld_shared_v2_u32(record_addr)
            signs0, signs1 = ld_shared_v2_u32(
                record_addr + Int32(self.cta_n_blocks * self.block_tile_bytes)
            )
            q0 = iq2_xxs_descriptor_pair(grid0, signs0, kt_local % Int32(2))
            q1 = iq2_xxs_descriptor_pair(grid1, signs1, kt_local % Int32(2))
            subscale_pair = (signs0 >> 28) | ((signs1 >> 28) << 8)
        else:
            scale_addr = scale_region + (
                (kt_local // Int32(2) * Int32(self.cta_n_blocks) + local_n16)
                * Int32(16)
                + tc_col // Int32(2) * Int32(4)
            )
            shift = (tc_col % Int32(2)) * Int32(16) + (kt_local % Int32(2)) * Int32(4)
            scale_pair = ld_shared_u32(scale_addr)
            tile_base = (kt_local * Int32(self.cta_n_blocks) + local_n16) * Int32(16)
            q0, q1 = ld_shared_v2_u32(
                b_region + (tile_base + tc_col * Int32(2)) * Int32(4)
            )
            subscale_pair = scale_pair >> shift
        return q0, q1, base_pair, subscale_pair

    @cute.jit
    def _load_b_scale_registers(
        self,
        smem_base: Int32,
        tid: Int32,
        b_sh_rd: Int32,
        s_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
        tile_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.weight_layout_trellis256):
            # TRELLIS-256: no per-weight scale; the (2,4) bundle carries the 4
            # jj-tiles' pre-funnelled windows -> regs[0,jj]=win_a, regs[1,jj]=win_b.
            return self._load_b_registers_trellis256(
                smem_base, tid, pipe, kk, tile_idx, dynamic_pair_override
            )
        if cutlass.const_expr(self.weight_layout == "modelopt"):
            q0, q1, q2, q3 = self._load_b_registers_modelopt_shared(
                smem_base,
                b_sh_rd,
                pipe,
                kk,
            )
        else:
            b_addr = self._int4_addr(
                smem_base,
                Int32(self.sh_b_off)
                + pipe * Int32(self.b_sh_stage)
                + Int32(self.b_sh_stride) * kk
                + b_sh_rd,
            )
            q0, q1, q2, q3 = ld_shared_v4_u32(b_addr)

        warp_id = tid // Int32(32)
        warp_row = warp_id // Int32(self.tb_n_warps)
        cur_group_id = Int32(self.b_sh_wr_iters) * warp_row + kk
        if cutlass.const_expr(self.scale_k32):
            scale_group_id = cur_group_id // Int32(2)
        else:
            scale_group_id = cur_group_id
        s_addr = (
            smem_base
            + Int32(self.sh_s_off * 16)
            + pipe * Int32(self.s_sh_stage * 16)
            + (s_sh_rd + scale_group_id * Int32(2 * self.s_sh_stride)) * Int32(8)
        )
        if cutlass.const_expr(self.native_nvfp4_scales):
            words = cute.make_rmem_tensor((2, 4), Uint32)
            local_n = (warp_id % Int32(self.tb_n_warps)) * Int32(64) + (
                (tid & Int32(31)) // Int32(4)
            )
            stage_base = (
                smem_base
                + Int32(self.sh_s_off * 16)
                + pipe * Int32(self.s_sh_stage * 16)
            )
            vector_n = (
                128
                if self.tile_n % 128 == 0 and self.source_n_rotation % 128 == 0
                else 64
            )
            vector_words = vector_n // 32
            for i in cutlass.range_constexpr(4):
                n0 = local_n + Int32(i * 8)
                word0, word1 = ld_shared_v2_u32(
                    stage_base
                    + (
                        (scale_group_id // Int32(4)) * Int32(self.tile_n)
                        + (n0 // Int32(vector_n) * Int32(32) + n0 % Int32(32))
                        * Int32(vector_words)
                        + n0 % Int32(vector_n) // Int32(32)
                    )
                    * Int32(4)
                )
                words[0, i] = word0
                words[1, i] = word1
            byte = Uint32(scale_group_id % Int32(4))
            s_pack0 = _gather_native_scale_bytes(
                words[0, 0], words[0, 1], words[0, 2], words[0, 3], byte
            )
            s_pack1 = _gather_native_scale_bytes(
                words[1, 0], words[1, 1], words[1, 2], words[1, 3], byte
            )
        else:
            s_pack0, s_pack1 = ld_shared_v2_u32(s_addr)
        s0, s1 = self._dequant_scale_x4_to_elem2x2(s_pack0)
        s2, s3 = self._dequant_scale_x4_to_elem2x2(s_pack1)
        return q0, q1, q2, q3, s0, s1, s2, s3

    @cute.jit
    def _load_b_scale_register_bundle(
        self,
        regs: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        b_sh_rd: Int32,
        s_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
        tile_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.weight_layout_block or self.prq2_a4):
            return
        q0, q1, q2, q3, s0, s1, s2, s3 = self._load_b_scale_registers(
            smem_base,
            tid,
            b_sh_rd,
            s_sh_rd,
            pipe,
            kk,
            tile_idx,
            dynamic_pair_override,
        )
        regs[0, 0] = q0
        regs[0, 1] = q1
        regs[0, 2] = q2
        regs[0, 3] = q3
        regs[1, 0] = s0
        regs[1, 1] = s1
        regs[1, 2] = s2
        regs[1, 3] = s3

    @cute.jit
    def _clear_b_scale_register_bundle(self, regs: cute.Tensor):
        for row in cutlass.range_constexpr(self.b_bundle_rows):
            for col in cutlass.range_constexpr(4):
                regs[row, col] = Uint32(0)

    @cute.jit
    def _copy_b_scale_register_bundle(self, dst: cute.Tensor, src: cute.Tensor):
        for row in cutlass.range_constexpr(self.b_bundle_rows):
            for col in cutlass.range_constexpr(4):
                dst[row, col] = src[row, col]

    @cute.jit
    def _select_b_scale_register(self, jj: cutlass.Constexpr[int], regs: cute.Tensor):
        return regs[0, jj], regs[1, jj]

    @cute.jit
    def _load_next_fragment_bundle(
        self,
        b_scale_next: cute.Tensor,
        a_regs_next: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        b_sh_rd: Int32,
        s_sh_rd: Int32,
        a_sh_rd: Int32,
        pipe: Int32,
        kk: cutlass.Constexpr[int],
        tile_idx: Int32,
        k_tiles: Int32,
        reduce_k_tile: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
        uses_m_block_8: cutlass.Constexpr[bool],
    ):
        self._clear_b_scale_register_bundle(b_scale_next)
        self._clear_a_register_bundle(a_regs_next, uses_m_block_8)

        if cutlass.const_expr(kk + 1 < self.b_sh_wr_iters):
            if tile_idx < k_tiles:
                self._load_b_scale_register_bundle(
                    b_scale_next,
                    smem_base,
                    tid,
                    b_sh_rd,
                    s_sh_rd,
                    Int32(pipe),
                    Int32(kk + 1),
                    reduce_k_tile + tile_idx,
                    dynamic_pair_override,
                )
                self._load_a_register_bundle(
                    a_regs_next,
                    smem_base,
                    a_sh_rd,
                    Int32(pipe),
                    Int32(kk + 1),
                    uses_m_block_8,
                )
        else:
            next_tile = tile_idx + Int32(1)
            if next_tile < k_tiles:
                if cutlass.const_expr(self.csf_scales):
                    self._expand_csf_warp(
                        smem_base,
                        tid,
                        Int32((pipe + 1) % self.stages),
                        reduce_k_tile + next_tile,
                    )
                self._load_b_scale_register_bundle(
                    b_scale_next,
                    smem_base,
                    tid,
                    b_sh_rd,
                    s_sh_rd,
                    Int32((pipe + 1) % self.stages),
                    Int32(0),
                    reduce_k_tile + next_tile,
                    dynamic_pair_override,
                )
                self._load_a_register_bundle(
                    a_regs_next,
                    smem_base,
                    a_sh_rd,
                    Int32((pipe + 1) % self.stages),
                    Int32(0),
                    uses_m_block_8,
                )

    @cute.jit
    def _scaled_dequant_b_fragment(self, frag: cute.Tensor, q: Uint32, s: Uint32):
        if cutlass.const_expr(self.native_nvfp4_scales and self.is_fp16):
            b0_0, b0_1, b1_0, b1_1 = _dequant_native_fp4_word(q, self.is_fp16)
        else:
            bq1 = q
            bq0 = bq1 << Uint32(8)
            b0_0, b0_1 = self._dequant_e2m1x4_to_elem2x2(bq0)
            b1_0, b1_1 = self._dequant_e2m1x4_to_elem2x2(bq1)
        s_lane0 = bfloat2_broadcast_lane(s, Int32(0))
        s_lane1 = bfloat2_broadcast_lane(s, Int32(1))
        b0_0 = self._elem2_mul(b0_0, s_lane0)
        b0_1 = self._elem2_mul(b0_1, s_lane0)
        b1_0 = self._elem2_mul(b1_0, s_lane1)
        b1_1 = self._elem2_mul(b1_1, s_lane1)
        frag[0, 0] = b0_0
        frag[0, 1] = b0_1
        frag[1, 0] = b1_0
        frag[1, 1] = b1_1

    @cute.jit
    def _scaled_dequant_b_fragment_iq2_xs(
        self,
        frag: cute.Tensor,
        q_row0: Uint32,
        q_row1: Uint32,
        base_pair: Uint32,
        subscale_pair: Uint32,
        execution_lut_addr: Int64,
        tid: Int32,
    ):
        if cutlass.const_expr(self.q8):
            b0_0 = q8_0_pair_to_bf16x2(q_row0, base_pair)
            b0_1 = q8_0_pair_to_bf16x2(q_row0 >> 16, base_pair)
            b1_0 = q8_0_pair_to_bf16x2(q_row1, base_pair >> 16)
            b1_1 = q8_0_pair_to_bf16x2(q_row1 >> 16, base_pair >> 16)
        else:
            pair_byte_offset = (tid & Int32(3)) * Int32(2)
            b0_0, b0_1, b1_0, b1_1 = packed_decode_iq2_xs_to_bfloat2x4(
                q_row0,
                q_row1,
                base_pair,
                subscale_pair,
                execution_lut_addr,
                pair_byte_offset,
                shared_lut=self.iq2_xs_smem_lut,
                selector_lut=True,
            )
        frag[0, 0] = b0_0
        frag[0, 1] = b0_1
        frag[1, 0] = b1_0
        frag[1, 1] = b1_1

    @cute.jit
    def _trellis256_lane_geom_bits(
        self,
        lane: Int32,
        weight_offset: cutlass.Constexpr[int],
        weight_count: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
    ):
        return _trellis_ring_lane_geom_bits(lane, weight_offset, weight_count, bits)

    @cute.jit
    def _trellis256_lane_geom(
        self,
        lane: Int32,
        weight_offset: cutlass.Constexpr[int],
        weight_count: cutlass.Constexpr[int],
    ):
        return self._trellis256_lane_geom_bits(
            lane, weight_offset, weight_count, self.trellis_bits
        )

    @cute.jit
    def _trellis_funnel256(self, a: Uint32, b: Uint32, s2: Int32):
        merged = (Int64(a) << Int64(32)) | Int64(b)
        return Uint32(merged >> Int64(s2))

    @cute.jit
    def _scaled_dequant_b_fragment_trellis256_bits(
        self,
        frag: cute.Tensor,
        win_a: Uint32,
        win_b: Uint32,
        trellis_lut_addr: Int64,
        bits: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.trellis_codebook == "mcg"):
            if cutlass.const_expr(int(bits) == 6):
                if cutlass.const_expr(self.is_fp16):
                    o0, o1, o2, o3 = packed_dequant_trellis_stream_to_half2x4(
                        win_a, win_b, int(bits)
                    )
                else:
                    o0, o1, o2, o3 = packed_dequant_trellis_stream_to_bfloat2x4(
                        win_a, win_b, int(bits)
                    )
            elif cutlass.const_expr(self.is_fp16):
                o0, o1, o2, o3 = packed_dequant_trellis_to_half2x4(
                    win_a, win_b, int(bits)
                )
            else:
                o0, o1, o2, o3 = packed_dequant_trellis_to_bfloat2x4(
                    win_a, win_b, int(bits)
                )
        elif cutlass.const_expr(self.trellis_codebook == LUT_FP16):
            if cutlass.const_expr(self.is_fp16):
                o0, o1, o2, o3 = packed_decode_lut_fp16_to_half2x4(
                    win_a, win_b, trellis_lut_addr, int(bits)
                )
            else:
                o0, o1, o2, o3 = packed_decode_lut_fp16_to_bfloat2x4(
                    win_a, win_b, trellis_lut_addr, int(bits)
                )
        else:
            if cutlass.const_expr(self.trellis_direct_lut):
                e_lo, e_hi = packed_decode_lut_e4m3_direct_to_e4m3x8(
                    win_a,
                    win_b,
                    trellis_lut_addr,
                    int(bits),
                    in_shared=self.lut_e4m3_smem,
                )
            else:
                e_lo, e_hi = packed_decode_lut_e4m3_to_e4m3x8(
                    win_a,
                    win_b,
                    trellis_lut_addr,
                    int(bits),
                    value_table_in_shared=self.lut_e4m3_smem,
                )
            if cutlass.const_expr(self.is_fp16):
                o0, o1 = fp8x4_e4m3_to_half2x2(e_lo)
                o2, o3 = fp8x4_e4m3_to_half2x2(e_hi)
            else:
                o0, o1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(e_lo)
                o2, o3 = fp8x4_e4m3_to_bfloat2x2_native_sm120(e_hi)
        frag[0, 0] = o0
        frag[0, 1] = o1
        frag[1, 0] = o2
        frag[1, 1] = o3

    @cute.jit
    def _scaled_dequant_b_fragment_trellis256(
        self,
        frag: cute.Tensor,
        win_a: Uint32,
        win_b: Uint32,
        trellis_lut_addr: Int64,
    ):
        self._scaled_dequant_b_fragment_trellis256_bits(
            frag, win_a, win_b, trellis_lut_addr, self.trellis_bits
        )

    @cute.jit
    def _scaled_dequant_b_fragment_trellis256_pair(
        self,
        frag: cute.Tensor,
        win_a: Uint32,
        win_b: Uint32,
        trellis_lut_addr: Int64,
        tid: Int32,
        jj: cutlass.Constexpr[int],
        tile_idx: Int32,
        kk: cutlass.Constexpr[int],
    ):
        # Dynamic pair kernels dispatch to bitrate-specific arms before entering
        # the MMA loop. This fallback serves compile-time static pair rates.
        if cutlass.const_expr(self.trellis_pair_kind == "P33"):
            self._scaled_dequant_b_fragment_trellis256_bits(
                frag, win_a, win_b, trellis_lut_addr, 3
            )
            return
        self._scaled_dequant_b_fragment_trellis256_pair_rates(
            frag,
            win_a,
            win_b,
            trellis_lut_addr,
            tid,
            jj,
            tile_idx,
            kk,
            self.trellis_pair_low_bits,
            self.trellis_pair_high_bits,
        )

    @cute.jit
    def _scaled_dequant_b_fragment_trellis256_p24(
        self,
        frag: cute.Tensor,
        win_a: Uint32,
        win_b: Uint32,
        trellis_lut_addr: Int64,
        tid: Int32,
        jj: cutlass.Constexpr[int],
        tile_idx: Int32,
        kk: cutlass.Constexpr[int],
    ):
        self._scaled_dequant_b_fragment_trellis256_pair_rates(
            frag, win_a, win_b, trellis_lut_addr, tid, jj, tile_idx, kk, 2, 4
        )

    @cute.jit
    def _scaled_dequant_b_fragment_trellis256_p43(
        self,
        frag: cute.Tensor,
        win_a: Uint32,
        win_b: Uint32,
        trellis_lut_addr: Int64,
        tid: Int32,
        jj: cutlass.Constexpr[int],
        tile_idx: Int32,
        kk: cutlass.Constexpr[int],
    ):
        self._scaled_dequant_b_fragment_trellis256_pair_rates(
            frag, win_a, win_b, trellis_lut_addr, tid, jj, tile_idx, kk, 4, 3
        )

    @cute.jit
    def _scaled_dequant_b_fragment_trellis256_pair_rates(
        self,
        frag: cute.Tensor,
        win_a: Uint32,
        win_b: Uint32,
        trellis_lut_addr: Int64,
        tid: Int32,
        jj: cutlass.Constexpr[int],
        tile_idx: Int32,
        kk: cutlass.Constexpr[int],
        low_bits: cutlass.Constexpr[int],
        high_bits: cutlass.Constexpr[int],
    ):
        warp_id = tid >> Int32(5)
        if cutlass.const_expr(self.trellis_rate_axis == "n"):
            # The MMA work is striped LLHH inside each four-N16 warp slab so
            # every warp executes two K2 and two K4 fragments.  The epilogue
            # scatters these accumulator fragments back to the reference
            # record0 || record1 channel order before the outer Hadamard.
            if cutlass.const_expr(jj < 2):
                self._scaled_dequant_b_fragment_trellis256_bits(
                    frag, win_a, win_b, trellis_lut_addr, low_bits
                )
            else:
                self._scaled_dequant_b_fragment_trellis256_bits(
                    frag, win_a, win_b, trellis_lut_addr, high_bits
                )
        else:
            warp_row = warp_id // Int32(self.tb_n_warps)
            kt_local = Int32(self.b_sh_wr_iters) * warp_row + Int32(kk)
            logical_k16 = tile_idx * Int32(self.cta_k_blocks) + kt_local
            if logical_k16 < Int32(8):
                self._scaled_dequant_b_fragment_trellis256_bits(
                    frag, win_a, win_b, trellis_lut_addr, low_bits
                )
            else:
                self._scaled_dequant_b_fragment_trellis256_bits(
                    frag, win_a, win_b, trellis_lut_addr, high_bits
                )

    @cute.jit
    def _load_trellis256_pair_tile_windows(
        self,
        b_region: Int32,
        tile_base_u32: Int32,
        lane: Int32,
        bits: cutlass.Constexpr[int],
    ):
        ia, ib, s2, _ = self._trellis256_lane_geom_bits(lane, 0, 8, bits)
        a = ld_shared_u32(b_region + (tile_base_u32 + ia) * Int32(4))
        b = ld_shared_u32(b_region + (tile_base_u32 + ib) * Int32(4))
        return (
            self._trellis_funnel256(a, b, s2),
            self._trellis_funnel256(a, b, s2 + Int32(4 * int(bits))),
        )

    @cute.jit
    def _load_b_registers_trellis256_pair(
        self,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        kk: Int32,
        tile_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        regs = cute.make_rmem_tensor((2, 4), Uint32)
        if cutlass.const_expr(
            self.trellis_pair_kind == "P24"
            or (self.trellis_pair_dynamic and int(dynamic_pair_override) == 1)
        ):
            self._load_b_registers_trellis256_pair_bits(
                regs, smem_base, tid, pipe, kk, tile_idx, 2, 4
            )
        elif cutlass.const_expr(
            self.trellis_pair_kind == "P43"
            or (self.trellis_pair_dynamic and int(dynamic_pair_override) == 2)
        ):
            self._load_b_registers_trellis256_pair_bits(
                regs, smem_base, tid, pipe, kk, tile_idx, 4, 3
            )
        elif cutlass.const_expr(self.trellis_pair_kind == "P44"):
            self._load_b_registers_trellis256_pair_bits(
                regs, smem_base, tid, pipe, kk, tile_idx, 4, 4
            )
        else:
            self._load_b_registers_trellis256_pair_bits(
                regs, smem_base, tid, pipe, kk, tile_idx, 3, 3
            )
        return (
            regs[0, 0],
            regs[0, 1],
            regs[0, 2],
            regs[0, 3],
            regs[1, 0],
            regs[1, 1],
            regs[1, 2],
            regs[1, 3],
        )

    @cute.jit
    def _load_b_registers_trellis256_pair_bits(
        self,
        regs: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        kk: Int32,
        tile_idx: Int32,
        low_bits: cutlass.Constexpr[int],
        high_bits: cutlass.Constexpr[int],
    ):
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        warp_row = warp_id // Int32(self.tb_n_warps)
        w_n = warp_id % Int32(self.tb_n_warps)
        kt_local = Int32(self.b_sh_wr_iters) * warp_row + kk
        b_region = (
            smem_base + Int32(self.sh_b_off * 16) + pipe * Int32(self.b_sh_stage_bytes)
        )
        wa = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        wb = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        if cutlass.const_expr(self.trellis_rate_axis == "n"):
            pair_span_u32 = 8 * 8 * (low_bits + high_bits)
            high_base_u32 = 8 * 8 * low_bits
            for jj in cutlass.range_constexpr(4):
                # Reference storage remains record0 || record1.  MMA register
                # assignment is LLHH within a warp; the epilogue restores the
                # original contiguous output-channel order.
                if cutlass.const_expr(jj < 2):
                    record_n16 = Int32(2) * w_n + Int32(jj)
                    tile_base = kt_local * Int32(pair_span_u32) + record_n16 * Int32(
                        8 * low_bits
                    )
                    wa[jj], wb[jj] = self._load_trellis256_pair_tile_windows(
                        b_region, tile_base, lane, low_bits
                    )
                else:
                    record_n16 = Int32(2) * w_n + Int32(jj - 2)
                    tile_base = (
                        kt_local * Int32(pair_span_u32)
                        + Int32(high_base_u32)
                        + record_n16 * Int32(8 * high_bits)
                    )
                    wa[jj], wb[jj] = self._load_trellis256_pair_tile_windows(
                        b_region, tile_base, lane, high_bits
                    )
        else:
            # Each K16 row owns a max-K4 shared slot.  K2/K3 rows occupy only
            # the compact prefix; the remainder is intentionally untouched.
            logical_k16 = tile_idx * Int32(self.cta_k_blocks) + kt_local
            tile_slot_u32 = self.cta_n_blocks * 8 * 4
            kt_base_u32 = kt_local * Int32(tile_slot_u32)
            for jj in cutlass.range_constexpr(4):
                local_n16 = Int32(4) * w_n + Int32(jj)
                tile_base = Int32(0)
                # CuTe must specialize the payload width before evaluating the
                # device-side row predicate, so these equal bodies cannot be
                # combined into one Python boolean expression.
                if cutlass.const_expr(int(low_bits) == int(high_bits)):  # noqa: SIM114
                    tile_base = kt_base_u32 + local_n16 * Int32(8 * low_bits)
                    wa[jj], wb[jj] = self._load_trellis256_pair_tile_windows(
                        b_region, tile_base, lane, low_bits
                    )
                elif logical_k16 < Int32(8):
                    tile_base = kt_base_u32 + local_n16 * Int32(8 * low_bits)
                    wa[jj], wb[jj] = self._load_trellis256_pair_tile_windows(
                        b_region, tile_base, lane, low_bits
                    )
                else:
                    tile_base = kt_base_u32 + local_n16 * Int32(8 * high_bits)
                    wa[jj], wb[jj] = self._load_trellis256_pair_tile_windows(
                        b_region, tile_base, lane, high_bits
                    )
        for jj in cutlass.range_constexpr(4):
            regs[0, jj] = wa[jj]
            regs[1, jj] = wb[jj]

    @cute.jit
    def _load_b_registers_trellis256(
        self,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        kk: Int32,
        tile_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.weight_layout_trellis256_pair):
            return self._load_b_registers_trellis256_pair(
                smem_base,
                tid,
                pipe,
                kk,
                tile_idx,
                dynamic_pair_override,
            )
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        warp_row = warp_id // Int32(self.tb_n_warps)
        w_n = warp_id % Int32(self.tb_n_warps)
        kt_local = Int32(self.b_sh_wr_iters) * warp_row + kk
        b_region = (
            smem_base + Int32(self.sh_b_off * 16) + pipe * Int32(self.b_sh_stage_bytes)
        )
        tile_u32 = 8 * self.trellis_bits
        base_u32 = (kt_local * Int32(self.cta_n_blocks) + Int32(4) * w_n) * Int32(
            tile_u32
        )
        wa = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        wb = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        if cutlass.const_expr(self.trellis_bits <= 4):
            ia, ib, s2, _ = self._trellis256_lane_geom(lane, 0, 8)
            for jj in cutlass.range_constexpr(4):
                tbase = base_u32 + Int32(jj * tile_u32)
                a = ld_shared_u32(b_region + (tbase + ia) * Int32(4))
                b = ld_shared_u32(b_region + (tbase + ib) * Int32(4))
                wa[jj] = self._trellis_funnel256(a, b, s2)
                wb[jj] = self._trellis_funnel256(
                    a, b, s2 + Int32(4 * self.trellis_bits)
                )
        elif cutlass.const_expr(self.trellis_bits == 5):
            ib0, ib1, sb, _ = self._trellis256_lane_geom(lane, 0, 4)
            ia0, ia1, sa, _ = self._trellis256_lane_geom(lane, 4, 4)
            for jj in cutlass.range_constexpr(4):
                tbase = base_u32 + Int32(jj * tile_u32)
                b0 = ld_shared_u32(b_region + (tbase + ib0) * Int32(4))
                b1 = ld_shared_u32(b_region + (tbase + ib1) * Int32(4))
                a0 = ld_shared_u32(b_region + (tbase + ia0) * Int32(4))
                a1 = ld_shared_u32(b_region + (tbase + ia1) * Int32(4))
                wb[jj] = self._trellis_funnel256(b0, b1, sb)
                wa[jj] = self._trellis_funnel256(a0, a1, sa)
        else:
            i0, i2, s2, delta = self._trellis256_lane_geom(lane, 0, 8)
            i1 = i0 + Int32(1)
            i1 = i1 - Int32(tile_u32) * (i1 >= Int32(tile_u32)).to(Int32)
            for jj in cutlass.range_constexpr(4):
                tbase = base_u32 + Int32(jj * tile_u32)
                z0 = ld_shared_u32(b_region + (tbase + i0) * Int32(4))
                z1 = ld_shared_u32(b_region + (tbase + i1) * Int32(4))
                z2 = ld_shared_u32(b_region + (tbase + i2) * Int32(4))
                wa[jj], wb[jj] = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
        return wa[0], wa[1], wa[2], wa[3], wb[0], wb[1], wb[2], wb[3]

    @cute.jit
    def _mma_accumulate_m8(
        self,
        acc,
        jj: cutlass.Constexpr[int],
        a_regs: cute.Tensor,
        b_frag: cute.Tensor,
    ):
        d0, d1, d2, d3 = self._mma_rhs_fragments_as_mma_a_m16n8k16_f32(
            acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            b_frag[0, 0],
            b_frag[1, 0],
            b_frag[0, 1],
            b_frag[1, 1],
            a_regs[0],
            a_regs[1],
        )
        acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d0
        acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d1
        acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d2
        acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d3

    @cute.jit
    def _mma_accumulate_large_m(
        self,
        acc,
        a_regs: cute.Tensor,
        mb: cutlass.Constexpr[int],
        jj: cutlass.Constexpr[int],
        b_frag: cute.Tensor,
    ):
        d0, d1, d2, d3 = self._mma_m16n8k16_f32(
            acc[(jj * 8) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 8 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 8 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 8 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            a_regs[mb, 0],
            a_regs[mb, 1],
            a_regs[mb, 2],
            a_regs[mb, 3],
            b_frag[0, 0],
            b_frag[0, 1],
        )
        acc[(jj * 8) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d0
        acc[(jj * 8 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d1
        acc[(jj * 8 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d2
        acc[(jj * 8 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d3
        d0, d1, d2, d3 = self._mma_m16n8k16_f32(
            acc[(jj * 8 + 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8 + 4) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 8 + 5) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8 + 5) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 8 + 6) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8 + 6) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            acc[(jj * 8 + 7) // _SCALAR_ACC_FRAGMENT_WIDTH][
                (jj * 8 + 7) % _SCALAR_ACC_FRAGMENT_WIDTH
            ],
            a_regs[mb, 0],
            a_regs[mb, 1],
            a_regs[mb, 2],
            a_regs[mb, 3],
            b_frag[1, 0],
            b_frag[1, 1],
        )
        acc[(jj * 8 + 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8 + 4) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d0
        acc[(jj * 8 + 5) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8 + 5) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d1
        acc[(jj * 8 + 6) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8 + 6) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d2
        acc[(jj * 8 + 7) // _SCALAR_ACC_FRAGMENT_WIDTH][
            (jj * 8 + 7) % _SCALAR_ACC_FRAGMENT_WIDTH
        ] = d3

    @cute.jit
    def _source_n_from_logical(self, logical_n: Int32) -> Int32:
        if cutlass.const_expr(self.prq2_a4_silu):
            # Paired PRQ2 A4 tile t: columns 0..63 are gate rows I + 64t + j of the
            # up-first [up, gate] planes, columns 64..127 the up rows 64t + j.
            half = Int32(self.size_n // 2)
            pair = logical_n >> Int32(7)
            j = logical_n & Int32(127)
            source = pair * Int32(64) + (j & Int32(63))
            if j < Int32(64):
                source += half
            return source
        source_n = logical_n
        if cutlass.const_expr(self.source_n_rotation != 0):
            source_n += Int32(self.source_n_rotation)
            if source_n >= Int32(self.size_n):
                source_n -= Int32(self.size_n)
        return source_n

    @cute.jit
    def _modelopt_smem_permuted_offset(self, byte_offset: Int32) -> Int32:
        # Distribute row gathers across banks while preserving 16-byte alignment.
        return byte_offset ^ ((byte_offset >> Int32(3)) & Int32(0x70))

    @cute.jit
    def _stage_modelopt_scales(
        self,
        scales_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        tile_idx: Int32,
    ):
        words_per_row = self.s_tb_groups // 4
        vector_n = (
            128 if self.tile_n % 128 == 0 and self.source_n_rotation % 128 == 0 else 64
        )
        vector_words = vector_n // 32
        vectors_per_k_word = self.tile_n // vector_words
        scale_cols = _covering_count(self.size_k // 16, 4) * 4
        expert_words = _covering_count(self.size_n, 128) * 128 * scale_cols // 4
        stage_base = (
            smem_base + Int32(self.sh_s_off * 16) + pipe * Int32(self.s_sh_stage * 16)
        )
        for i in cutlass.range_constexpr(
            _covering_count(self.s_sh_stage * 4 // vector_words, self.cta_threads)
        ):
            vector_idx = tid + Int32(i * self.cta_threads)
            if vector_idx < Int32(self.s_sh_stage * 4 // vector_words):
                n_group = vector_idx % Int32(vectors_per_k_word)
                local_n = (n_group // Int32(32)) * Int32(vector_n) + n_group % Int32(32)
                local_k_word = vector_idx // Int32(vectors_per_k_word)
                k_word = tile_idx * Int32(words_per_row) + local_k_word
                logical_n = output_n_tile * Int32(self.tile_n) + local_n
                source_n = self._source_n_from_logical(logical_n)
                offset = (
                    Int64(expert_idx) * Int64(expert_words)
                    + Int64(source_n // Int32(128)) * Int64(scale_cols * 32)
                    + Int64(k_word) * Int64(128)
                    + Int64(source_n % Int32(32)) * Int64(4)
                    + Int64((source_n % Int32(128)) // Int32(32))
                )
                if logical_n < Int32(self.size_n) and k_word < Int32(scale_cols // 4):
                    if cutlass.const_expr(vector_words == 4):
                        cp_async4_shared_global(
                            stage_base + vector_idx * Int32(16),
                            get_ptr_as_int64(scales_i32_flat, offset),
                        )
                    else:
                        cp_async_u64_shared_global(
                            stage_base + vector_idx * Int32(8),
                            get_ptr_as_int64(scales_i32_flat, offset),
                        )
                else:
                    for word in cutlass.range_constexpr(vector_words):
                        st_shared_u32(
                            stage_base
                            + (vector_idx * Int32(vector_words) + Int32(word))
                            * Int32(4),
                            Uint32(0),
                        )

    @cute.jit
    def _stage_b_tile_modelopt_native(
        self,
        b_u8_flat: cute.Tensor,
        smem_addr: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        tile_idx: Int32,
        local_int4: Int32,
    ):
        chunks_per_row = Int32(self.tile_k // 32)
        local_n = local_int4 // chunks_per_row
        local_k_vec = local_int4 - local_n * chunks_per_row
        logical_n = output_n_tile * Int32(self.tile_n) + local_n
        source_n = self._source_n_from_logical(logical_n)
        packed_cols = Int32(self.size_k // 2)
        tile_byte = tile_idx * Int32(self.tile_k // 2) + local_k_vec * Int32(16)
        byte_offset = (
            Int64(expert_idx) * Int64(self.size_n * (self.size_k // 2))
            + Int64(source_n) * Int64(packed_cols)
            + Int64(tile_byte)
        )
        if cutlass.const_expr(self.modelopt_row_prefetch):
            # Rows of K/2 bytes with K % 128 == 64 start 32-byte aligned, so each
            # 64-byte row chunk of a K128 tile spans two 64-byte DRAM bursts and
            # uses half of each. Prefetching the row's next chunk into L2 lets
            # those bursts serve both tiles (GB10 Gemma 4 FC2: 76 -> 95 % of
            # triad at 8 tokens).
            if (
                local_k_vec == Int32(0)
                and tile_byte + Int32(64) < packed_cols
                and logical_n < Int32(self.size_n)
            ):
                prefetch_global_l2(get_ptr_as_int64(b_u8_flat, byte_offset + Int64(64)))
        if cutlass.const_expr(self.has_logical_tail):
            valid_n = logical_n < Int32(self.size_n)
            valid_bytes = packed_cols - tile_byte
            if valid_bytes > Int32(16):
                valid_bytes = Int32(16)
            if (
                valid_n
                and valid_bytes >= Int32(16)
                and cutlass.const_expr(not self.has_scale_k_tail)
            ):
                cp_async4_shared_global(
                    smem_addr,
                    get_ptr_as_int64(b_u8_flat, byte_offset),
                )
            else:
                v0 = Uint32(0)
                v1 = Uint32(0)
                v2 = Uint32(0)
                v3 = Uint32(0)
                if valid_n and valid_bytes > Int32(0):
                    src = get_ptr_as_int64(b_u8_flat, byte_offset)
                    if valid_bytes >= Int32(4):
                        v0 = ld_global_nc_u32(src)
                    if valid_bytes >= Int32(8):
                        v1 = ld_global_nc_u32(src + Int64(4))
                    if valid_bytes >= Int32(12):
                        v2 = ld_global_nc_u32(src + Int64(8))
                    if valid_bytes >= Int32(16):
                        v3 = ld_global_nc_u32(src + Int64(12))
                st_shared_v4_u32(smem_addr, v0, v1, v2, v3)
        else:
            cp_async4_shared_global(
                smem_addr,
                get_ptr_as_int64(b_u8_flat, byte_offset),
            )

    @cute.jit
    def _load_modelopt_shared_packed_word_for_lane(
        self,
        smem_base: Int32,
        pipe: Int32,
        n_tile: Int32,
        k_tile: Int32,
        warp_id: Int32,
        tc_col: Int32,
        tc_row: Int32,
    ) -> Uint32:
        local_n = n_tile * Int32(64) + warp_id * Int32(16) + tc_col
        byte_offset = local_n * Int32(self.tile_k // 2) + k_tile * Int32(8)
        stage_base = (
            smem_base + Int32(self.sh_b_off * 16) + pipe * Int32(self.b_sh_stage * 16)
        )
        a0, a1 = ld_shared_v2_u32(
            stage_base + self._modelopt_smem_permuted_offset(byte_offset)
        )
        b0, b1 = ld_shared_v2_u32(
            stage_base
            + self._modelopt_smem_permuted_offset(
                byte_offset + Int32(8 * (self.tile_k // 2))
            )
        )
        return _pack_modelopt_words(a0, a1, b0, b1, Uint32(tc_row // Int32(2)))

    @cute.jit
    def _load_b_registers_modelopt_shared(
        self,
        smem_base: Int32,
        b_sh_rd: Int32,
        pipe: Int32,
        kk: Int32,
    ):
        packed_word_index = (Int32(self.b_sh_stride) * kk + b_sh_rd) * Int32(4)
        words_per_k_tile = Int32((self.tile_n // 64) * 128)
        k_tile = packed_word_index // words_per_k_tile
        pos_in_k_tile = packed_word_index - k_tile * words_per_k_tile
        n_tile = pos_in_k_tile // Int32(128)
        pos = pos_in_k_tile - n_tile * Int32(128)
        th_id = pos // Int32(4)
        tc_col = th_id // Int32(4)
        tc_row = (th_id - tc_col * Int32(4)) * Int32(2)
        q0 = self._load_modelopt_shared_packed_word_for_lane(
            smem_base, pipe, n_tile, k_tile, Int32(0), tc_col, tc_row
        )
        q1 = self._load_modelopt_shared_packed_word_for_lane(
            smem_base, pipe, n_tile, k_tile, Int32(1), tc_col, tc_row
        )
        q2 = self._load_modelopt_shared_packed_word_for_lane(
            smem_base, pipe, n_tile, k_tile, Int32(2), tc_col, tc_row
        )
        q3 = self._load_modelopt_shared_packed_word_for_lane(
            smem_base, pipe, n_tile, k_tile, Int32(3), tc_col, tc_row
        )
        return q0, q1, q2, q3

    @cute.jit
    def _stage_k_tile_async(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        tile_idx: Int32,
        block_valid_rows: Int32,
        a_gl_stride: Int32,
        b_gl_stride: Int32,
        s_gl_stride: Int32,
        scales_expert_off: Int32,
        b_gl_rd_base: Int32,
        a_gl_rd_row: Int32,
        a_gl_rd_col0: Int32,
        a_sh_wr: Int32,
        a_rows_per_iter: Int32,
        output_n_tile: Int32,
        expert_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
        csf_heads: Int32,
        range_start: Int32,
        range_end: Int32,
        stage_b: cutlass.Constexpr[bool] = True,
    ):
        # range_start/range_end: the absolute K tiles [start, end) of this CTA's
        # current mn-tile (used by the PRQ2 row-major staging only).
        for i in cutlass.range_constexpr(self.a_sh_wr_iters):
            row = a_rows_per_iter * Int32(i) + a_gl_rd_row
            route_index = Int32(0)
            if row < Int32(self.moe_block_size):
                route_index = ld_shared_i32_relaxed(
                    smem_base + Int32(self.sh_rd_route_off * 16) + row * Int32(4)
                )
            a_int4 = (
                Int64(route_index) * Int64(a_gl_stride)
                + Int64(tile_idx) * Int64(self.a_gl_rd_delta_o)
                + Int64(a_gl_rd_col0)
            )
            a_dst = self._int4_addr(
                smem_base,
                Int32(self.sh_a_off)
                + pipe * Int32(self.a_sh_stage)
                + self._activation_smem_permuted_offset(
                    Int32(i * self.a_sh_wr_delta) + a_sh_wr
                ),
            )
            a_src = get_ptr_as_int64(a_bf16_flat, a_int4 * Int64(8))
            if cutlass.const_expr(self.dual_a):
                # Projection-major FC1 validates that each CTA N tile is wholly
                # gate or wholly up.  Select the matching pre-rotated A operand
                # with the same logical projection boundary used by B staging.
                # The selected source still lands in the one existing A SMEM
                # stage, so this adds neither shared memory nor MMA work.
                if output_n_tile >= Int32(self.n_tiles // 2):
                    a_src = get_ptr_as_int64(a_alt_bf16_flat, a_int4 * Int32(8))
            if cutlass.const_expr(self.has_k_tile_tail):
                a_k_int4 = tile_idx * Int32(self.a_gl_rd_delta_o) + a_gl_rd_col0
                if row < block_valid_rows and a_k_int4 < a_gl_stride:
                    cp_async4_shared_global(
                        a_dst,
                        a_src,
                    )
                elif cutlass.const_expr(
                    self.a_sh_wr_iters * self.a_sh_wr_delta > self.a_sh_stage
                ):
                    # Three-stage M8 plans keep 8 A rows per stage, fewer than one
                    # write pass covers: zero only the rows inside the stage.
                    if row < Int32(self.a_sh_stage // self.a_sh_stride):
                        st_shared_v4_u32(
                            a_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                else:
                    st_shared_v4_u32(a_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            elif cutlass.const_expr(self.prq_rows_a16_k_half_tail):
                # PRQ rows, K % 128 == 64: zero the activations past K.
                a_k_int4 = tile_idx * Int32(self.a_gl_rd_delta_o) + a_gl_rd_col0
                if row < block_valid_rows and a_k_int4 < a_gl_stride:
                    cp_async4_shared_global(a_dst, a_src)
                elif cutlass.const_expr(
                    self.a_sh_wr_iters * self.a_sh_wr_delta > self.a_sh_stage
                ):
                    # Three-stage M8 plans: zero only the rows inside the stage.
                    if row < Int32(self.a_sh_stage // self.a_sh_stride):
                        st_shared_v4_u32(
                            a_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                else:
                    st_shared_v4_u32(a_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            elif cutlass.const_expr(self.prq2_a4):
                # The NVFP4 A tile uses 72 of the 256 bytes of a K128 unit
                # (_prq2_a4_quantize_input): copy its first five 16-byte units.
                cp_async4_shared_global_pred(
                    a_dst,
                    a_src,
                    (row < block_valid_rows).to(Int32)
                    * (a_gl_rd_col0 < Int32(5)).to(Int32),
                )
            else:
                cp_async4_shared_global_pred(
                    a_dst,
                    a_src,
                    (row < block_valid_rows).to(Int32),
                )

        if cutlass.const_expr(self.prq2_rows):
            if cutlass.const_expr(stage_b):
                self._stage_prq2_rows(
                    b_i32_flat,
                    scales_i32_flat,
                    smem_base,
                    tid,
                    pipe,
                    tile_idx,
                    expert_idx,
                    output_n_tile,
                    range_start,
                    range_end,
                )
        elif cutlass.const_expr(self.prq2):
            self._stage_prq2(
                b_i32_flat,
                scales_i32_flat,
                smem_base,
                tid,
                pipe,
                tile_idx,
                expert_idx,
                output_n_tile,
            )
        elif cutlass.const_expr(self.weight_layout_block):
            n16_total = self.size_n // 16
            chunks_per_k16 = self.cta_n_blocks * (self.block_tile_bytes // 16)
            total_chunks = self.cta_k_blocks * chunks_per_k16
            b_region = (
                smem_base
                + Int32(self.sh_b_off * 16)
                + pipe * Int32(self.b_sh_stage_bytes)
            )
            packed_tile = Int64(0)
            if cutlass.const_expr(self.tile_n == 64 and self.tile_k == 128):
                packed_tile = (
                    Int64(expert_idx) * Int64(self.size_n // 64) + Int64(output_n_tile)
                ) * Int64(self.size_k // 128) + Int64(tile_idx)
            for i in cutlass.range_constexpr(
                _covering_count(total_chunks, self.cta_threads)
            ):
                chunk = Int32(i * self.cta_threads) + tid
                local_tile = chunk // Int32(self.block_tile_bytes // 16)
                local_k16 = local_tile // Int32(self.cta_n_blocks)
                local_n16 = local_tile % Int32(self.cta_n_blocks)
                tile_chunk = chunk % Int32(self.block_tile_bytes // 16)
                global_k16 = tile_idx * Int32(self.cta_k_blocks) + local_k16
                global_n16 = output_n_tile * Int32(self.cta_n_blocks) + local_n16
                if cutlass.const_expr(self.tile_n == 64 and self.tile_k == 128):
                    source_u32 = packed_tile * Int64(
                        32 * self.block_tile_bytes // 4
                    ) + Int64(chunk) * Int64(4)
                else:
                    source_u32 = self._iq2_xs_descriptor_offset(
                        expert_idx, global_k16, global_n16
                    ) + Int64(tile_chunk) * Int64(4)
                cp_async4_shared_global_pred(
                    b_region + chunk * Int32(16),
                    get_ptr_as_int64(b_i32_flat, source_u32),
                    (chunk < Int32(total_chunks)).to(Int32),
                )
            metadata_addr = get_ptr_as_int64(scales_i32_flat, Int64(0))
            expert_count = Int64(cute.size(b_i32_flat)) // Int64(
                self.size_k * self.size_n // (4 * self.block_pack_factor)
            )
            base_plane_bytes = expert_count * Int64(
                self.size_k // self.block_k * self.size_n * 2
            )
            base_chunks = (
                _covering_count(self.cta_k_blocks * 16, self.block_k)
                * self.cta_n_blocks
                * 2
            )
            base_region = b_region + Int32(
                self.cta_k_blocks * self.cta_n_blocks * self.block_tile_bytes
            )
            scale_region = base_region + Int32(base_chunks * 16)
            for i in cutlass.range_constexpr(
                _covering_count(base_chunks, self.cta_threads)
            ):
                chunk = Int32(i * self.cta_threads) + tid
                if chunk < Int32(base_chunks):
                    if cutlass.const_expr(
                        not self.q8 and self.tile_n == 64 and self.tile_k == 128
                    ):
                        base_tile = (
                            Int64(expert_idx) * Int64(self.size_k // self.block_k)
                            + Int64(tile_idx // Int32(2))
                        ) * Int64(self.size_n // 64) + Int64(output_n_tile)
                        base_offset = base_tile * Int64(128) + Int64(chunk) * Int64(16)
                    else:
                        local_tile = chunk // Int32(2)
                        global_k256 = tile_idx * Int32(self.cta_k_blocks) // Int32(
                            self.block_k // 16
                        ) + local_tile // Int32(self.cta_n_blocks)
                        global_n16 = output_n_tile * Int32(
                            self.cta_n_blocks
                        ) + local_tile % Int32(self.cta_n_blocks)
                        block = (
                            Int64(expert_idx) * Int64(self.size_k // self.block_k)
                            + Int64(global_k256)
                        ) * Int64(n16_total) + Int64(global_n16)
                        base_offset = block * Int64(32) + Int64(
                            chunk % Int32(2)
                        ) * Int64(16)
                    cp_async4_shared_global(
                        base_region + chunk * Int32(16),
                        metadata_addr + base_offset,
                    )
            scale_chunks = (
                0
                if self.iq2_xxs or self.q8
                else self.cta_k_blocks // 2 * self.cta_n_blocks
            )
            for i in cutlass.range_constexpr(
                _covering_count(scale_chunks, self.cta_threads)
            ):
                chunk = Int32(i * self.cta_threads) + tid
                if chunk < Int32(scale_chunks):
                    if cutlass.const_expr(self.tile_n == 64 and self.tile_k == 128):
                        scale_chunk = packed_tile * Int64(16) + Int64(chunk)
                    else:
                        global_k32 = tile_idx * Int32(
                            self.cta_k_blocks // 2
                        ) + chunk // Int32(self.cta_n_blocks)
                        global_n16 = output_n_tile * Int32(
                            self.cta_n_blocks
                        ) + chunk % Int32(self.cta_n_blocks)
                        scale_tile = (
                            Int64(expert_idx) * Int64(self.size_n // 64)
                            + Int64(global_n16 // Int32(4))
                        ) * Int64(self.size_k // 128) + Int64(global_k32 // Int32(4))
                        scale_chunk = (
                            scale_tile * Int64(16)
                            + Int64(global_k32 % Int32(4)) * Int64(4)
                            + Int64(global_n16 % Int32(4))
                        )
                    cp_async4_shared_global(
                        scale_region + chunk * Int32(16),
                        metadata_addr + base_plane_bytes + scale_chunk * Int64(16),
                    )

        if cutlass.const_expr(self.weight_layout_trellis256):
            t256_n16 = self.size_n // 16
            if cutlass.const_expr(self.weight_layout_trellis256_pair):
                low_bits = 3
                high_bits = 3
                if cutlass.const_expr(
                    self.trellis_pair_kind == "P24"
                    or (self.trellis_pair_dynamic and int(dynamic_pair_override) == 1)
                ):
                    low_bits = 2
                    high_bits = 4
                elif cutlass.const_expr(
                    self.trellis_pair_kind == "P43"
                    or (self.trellis_pair_dynamic and int(dynamic_pair_override) == 2)
                ):
                    low_bits = 4
                    high_bits = 3
                elif cutlass.const_expr(self.trellis_pair_kind == "P44"):
                    low_bits = 4
                    high_bits = 4
                if cutlass.const_expr(self.trellis_rate_axis == "n"):
                    # Preparation swizzles the reference record-major payload
                    # into one fixed-size compact pair span per K16 row.
                    pair_u32_per_k16 = Int32(8 * 8 * (low_bits + high_bits))
                    t256_chunks_per_kt = self.cta_n_blocks * (low_bits + high_bits)
                    t256_total_chunks = self.cta_k_blocks * t256_chunks_per_kt
                    t256_pair_u32 = (self.size_k // 16) * pair_u32_per_k16
                    for i in cutlass.range_constexpr(self.b_sh_wr_iters_var):
                        t256_chunk = Int32(i * self.cta_threads) + tid
                        t256_kt = t256_chunk // Int32(t256_chunks_per_kt)
                        t256_in_kt = t256_chunk - t256_kt * Int32(t256_chunks_per_kt)
                        b_dst = (
                            smem_base
                            + Int32(self.sh_b_off * 16)
                            + pipe * Int32(self.b_sh_stage_bytes)
                            + t256_chunk * Int32(16)
                        )
                        pair_base_i64 = Int64(0)
                        if cutlass.const_expr(self.weight_layout_trellis256_proj):
                            # Projection-major FC1 payload: [projection, E,
                            # K16, compact-pair-row].  TP12 has exactly one
                            # 256-channel pair per gate/up projection.
                            pair_plane_u32 = Int64(cute.size(b_i32_flat)) // Int64(2)
                            if cutlass.const_expr(self.trellis_pair_compact_offsets):
                                pair_descriptor = scales_i32_flat[expert_idx].to(Int64)
                                pair_base_i64 = Int64(
                                    output_n_tile
                                ) * pair_plane_u32 + (pair_descriptor >> Int64(1))
                            else:
                                pair_base_i64 = Int64(
                                    output_n_tile
                                ) * pair_plane_u32 + Int64(expert_idx) * Int64(
                                    t256_pair_u32
                                )
                        else:
                            # Dense/expert-major payload: [E, pair, K16,
                            # compact-pair-row].
                            if cutlass.const_expr(self.trellis_pair_compact_offsets):
                                pair_descriptor = scales_i32_flat[expert_idx].to(Int64)
                                pair_base_i64 = (pair_descriptor >> Int64(1)) + Int64(
                                    output_n_tile
                                ) * Int64(t256_pair_u32)
                            else:
                                pair_base_i64 = (
                                    Int64(expert_idx) * Int64(self.size_n // 256)
                                    + Int64(output_n_tile)
                                ) * Int64(t256_pair_u32)
                        b_src_i64 = (
                            pair_base_i64
                            + (
                                Int64(tile_idx) * Int64(self.cta_k_blocks)
                                + Int64(t256_kt)
                            )
                            * Int64(pair_u32_per_k16)
                            + Int64(t256_in_kt) * Int64(4)
                        )
                        cp_async4_shared_global_pred(
                            b_dst,
                            get_ptr_as_int64(b_i32_flat, b_src_i64),
                            (t256_chunk < Int32(t256_total_chunks)).to(Int32),
                        )
                else:
                    # The two source records remain contiguous in both payload
                    # and physical K.  Reserve K4-sized shared slots, then copy
                    # each compact K2/K3/K4 source tile into its K16 slot's
                    # prefix.
                    max_chunks_per_kt = self.cta_n_blocks * 8
                    t256_expert_u32 = (
                        (self.size_k // 16) * t256_n16 * 4 * (low_bits + high_bits)
                    )
                    low_record_u32 = Int32(8 * t256_n16 * 8 * low_bits)
                    for i in cutlass.range_constexpr(self.b_sh_wr_iters_var):
                        t256_chunk = Int32(i * self.cta_threads) + tid
                        t256_kt = t256_chunk // Int32(max_chunks_per_kt)
                        t256_in_kt = t256_chunk - t256_kt * Int32(max_chunks_per_kt)
                        logical_k16 = tile_idx * Int32(self.cta_k_blocks) + t256_kt
                        high_record = (logical_k16 >= Int32(8)).to(Int32)
                        local_k16 = logical_k16 - high_record * Int32(8)
                        record_bits = Int32(low_bits)
                        if high_record != Int32(0):
                            record_bits = Int32(high_bits)
                        record_base_u32 = high_record * low_record_u32
                        actual_chunks = Int32(self.cta_n_blocks * 2) * record_bits
                        b_dst = (
                            smem_base
                            + Int32(self.sh_b_off * 16)
                            + pipe * Int32(self.b_sh_stage_bytes)
                            + t256_chunk * Int32(16)
                        )
                        expert_base_u32 = Int64(t256_expert_u32) * Int64(expert_idx)
                        if cutlass.const_expr(self.trellis_pair_compact_offsets):
                            pair_descriptor = scales_i32_flat[expert_idx].to(Int64)
                            expert_base_u32 = pair_descriptor >> Int64(1)
                        b_src_i64 = (
                            expert_base_u32
                            + Int64(record_base_u32)
                            + Int64(local_k16)
                            * Int64(t256_n16 * 8)
                            * Int64(record_bits)
                            + Int64(output_n_tile)
                            * Int64(self.cta_n_blocks * 8)
                            * Int64(record_bits)
                            + Int64(t256_in_kt) * Int64(4)
                        )
                        cp_async4_shared_global_pred(
                            b_dst,
                            get_ptr_as_int64(b_i32_flat, b_src_i64),
                            (t256_in_kt < actual_chunks).to(Int32),
                        )
            else:
                t256_tile_u32 = 8 * self.trellis_bits
                t256_expert_u32 = (self.size_k // 16) * t256_n16 * t256_tile_u32
                t256_chunks_per_kt = self.cta_n_blocks * (2 * self.trellis_bits)
                t256_total_chunks = self.cta_k_blocks * t256_chunks_per_kt
                for i in cutlass.range_constexpr(self.b_sh_wr_iters_var):
                    t256_chunk = Int32(i * self.cta_threads) + tid
                    t256_kt = t256_chunk // Int32(t256_chunks_per_kt)
                    t256_in_kt = t256_chunk - t256_kt * Int32(t256_chunks_per_kt)
                    b_dst = (
                        smem_base
                        + Int32(self.sh_b_off * 16)
                        + pipe * Int32(self.b_sh_stage_bytes)
                        + t256_chunk * Int32(16)
                    )
                    if cutlass.const_expr(self.weight_layout_trellis256_proj):
                        t256_half_n16 = t256_n16 // 2
                        t256_out_n16 = output_n_tile * Int32(self.cta_n_blocks)
                        t256_proj = (t256_out_n16 >= Int32(t256_half_n16)).to(Int32)
                        t256_local_n16 = t256_out_n16 - t256_proj * Int32(t256_half_n16)
                        t256_proj_expert_u32 = (
                            (self.size_k // 16) * t256_half_n16 * t256_tile_u32
                        )
                        # Projection-major W13 is physically [2, E, ...].
                        t256_plane_u32 = Int64(cute.size(b_i32_flat)) // Int64(2)
                        b_src_i64 = (
                            Int64(t256_proj) * t256_plane_u32
                            + Int64(expert_idx) * Int64(t256_proj_expert_u32)
                            + (
                                Int64(tile_idx) * Int64(self.cta_k_blocks)
                                + Int64(t256_kt)
                            )
                            * Int64(t256_half_n16 * t256_tile_u32)
                            + Int64(t256_local_n16) * Int64(t256_tile_u32)
                            + Int64(t256_in_kt) * Int64(4)
                        )
                    else:
                        b_src_i64 = (
                            Int64(t256_expert_u32) * Int64(expert_idx)
                            + (
                                Int64(tile_idx) * Int64(self.cta_k_blocks)
                                + Int64(t256_kt)
                            )
                            * Int64(t256_n16 * t256_tile_u32)
                            + Int64(output_n_tile)
                            * Int64(self.cta_n_blocks * t256_tile_u32)
                            + Int64(t256_in_kt) * Int64(4)
                        )
                    cp_async4_shared_global_pred(
                        b_dst,
                        get_ptr_as_int64(b_i32_flat, b_src_i64),
                        (t256_chunk < Int32(t256_total_chunks)).to(Int32),
                    )

        for i in cutlass.range_constexpr(
            0 if self.b_region_variable else self.b_sh_wr_iters
        ):
            b_src_int4 = (
                b_gl_rd_base
                + tile_idx * Int32(self.cta_k_blocks) * b_gl_stride
                + Int32(i * (self.cta_threads // self.b_sh_stride)) * b_gl_stride
            )
            b_dst = self._int4_addr(
                smem_base,
                Int32(self.sh_b_off)
                + pipe * Int32(self.b_sh_stage)
                + Int32(i * self.cta_threads)
                + tid,
            )
            if cutlass.const_expr(self.packed_n_tail):
                # A packed row holds all N of one K16 block (b_gl_stride int4s).
                # Only the last N tile can run past it.
                if output_n_tile < Int32(self.n_tiles - 1):
                    cp_async4_shared_global(
                        b_dst,
                        get_ptr_as_int64(b_i32_flat, b_src_int4 * Int32(4)),
                    )
                else:
                    b_col = Int32(self.b_sh_stride) * output_n_tile
                    if cutlass.const_expr(self.cta_threads > self.b_sh_stride):
                        b_col += tid % Int32(self.b_sh_stride)
                    else:
                        b_col += tid
                    if b_col < b_gl_stride:
                        cp_async4_shared_global(
                            b_dst,
                            get_ptr_as_int64(b_i32_flat, b_src_int4 * Int32(4)),
                        )
                    else:
                        st_shared_v4_u32(
                            b_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
            elif cutlass.const_expr(self.weight_layout == "packed"):
                cp_async4_shared_global(
                    b_dst,
                    get_ptr_as_int64(b_i32_flat, b_src_int4 * Int32(4)),
                )
            else:
                b_dst = (
                    smem_base
                    + Int32(self.sh_b_off * 16)
                    + pipe * Int32(self.b_sh_stage * 16)
                    + self._modelopt_smem_permuted_offset(
                        (Int32(i * self.cta_threads) + tid) * Int32(16)
                    )
                )
                self._stage_b_tile_modelopt_native(
                    b_i32_flat,
                    b_dst,
                    expert_idx,
                    output_n_tile,
                    tile_idx,
                    Int32(i * self.cta_threads) + tid,
                )

        # trellis_t256 has no per-weight scale and its register-load arm returns
        # before touching scale SMEM.  Const-expr-elide the otherwise dead HBM
        # reads so every layer can share a four-byte aligned dummy scale tensor
        # instead of retaining 54 MiB of packed ones.
        if cutlass.const_expr(self.csf_scales):
            self._stage_csf_scales(
                scales_i32_flat,
                smem_base,
                tid,
                pipe,
                tile_idx,
                expert_idx,
                output_n_tile,
                csf_heads,
            )
        elif cutlass.const_expr(self.native_nvfp4_scales):
            self._stage_modelopt_scales(
                scales_i32_flat,
                smem_base,
                tid,
                pipe,
                expert_idx,
                output_n_tile,
                tile_idx,
            )
        elif cutlass.const_expr(
            not self.weight_layout_trellis256 and not self.weight_layout_block
        ):
            if tid < Int32(self.s_sh_stage):
                s_k_group = tile_idx * Int32(self.s_tb_groups) + tid // Int32(
                    self.s_sh_stride
                )
                s_n_group = Int32(self.s_sh_stride) * output_n_tile + (
                    tid % Int32(self.s_sh_stride)
                )
                s_src_int4 = scales_expert_off + s_gl_stride * s_k_group + s_n_group
                s_dst = self._int4_addr(
                    smem_base,
                    Int32(self.sh_s_off) + pipe * Int32(self.s_sh_stage) + tid,
                )
                if cutlass.const_expr(self.has_logical_tail):
                    if s_k_group < Int32(self.scale_k_groups) and s_n_group < Int32(
                        self.scale_n_groups
                    ):
                        cp_async4_shared_global(
                            s_dst,
                            get_ptr_as_int64(scales_i32_flat, s_src_int4 * Int32(4)),
                        )
                    else:
                        st_shared_v4_u32(
                            s_dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                else:
                    cp_async4_shared_global(
                        s_dst,
                        get_ptr_as_int64(scales_i32_flat, s_src_int4 * Int32(4)),
                    )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _csf_stage_addr(self, smem_base: Int32, pipe: Int32) -> Int32:
        return smem_base + Int32(self.sh_csf_off * 16) + pipe * Int32(self.csf.bytes)

    @cute.jit
    def _csf_expert_block(
        self, scales_i32_flat: cute.Tensor, expert_idx: Int32
    ) -> Int64:
        """Global address of an expert's compressed-scale block."""
        return (
            get_ptr_as_int64(scales_i32_flat, Int64(0))
            + Int64(_CSF_HEADER_BYTES)
            + Int64(expert_idx) * Int64(self.csf_block_bytes)
        )

    @cute.jit
    def _csf_record(self, block: Int64, slab: Int32, atom: Int32) -> Int64:
        return (
            block
            + Int64(self.csf_records_in_block)
            + (Int64(slab) * Int64(self.csf_atoms_per_slab) + Int64(atom)) * Int64(32)
        )

    @cute.jit
    def _csf_bounds(self, heads: Int32, slab: Int32, sub: Int32):
        """Replacement-word range of one slab of a stage, from the stage's record heads.

        A K32 stage covers half an atom: its k-groups start at ``sub`` (0 or 2).
        """
        first = heads + slab * Int32(self.csf.atoms * 16)
        start = ld_shared_u32(first)
        prefixes = ld_shared_u32(first + Int32(4))
        begin = start + ((prefixes >> (sub.to(Uint32) * Uint32(8))) & Uint32(255))
        end = ld_shared_u32(first + Int32((self.csf.atoms - 1) * 16 + 8))
        if cutlass.const_expr(self.csf.groups < 4):
            if sub == Int32(0):
                end = start + ((prefixes >> Uint32(16)) & Uint32(255))
        return begin, end

    @cute.jit
    def _stage_csf_scales(
        self,
        scales_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        tile_idx: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
        heads: Int32,
    ):
        """Issue one stage of compressed scales into the current commit group.

        Copies the row bases and codes of the stage's k-groups, its exception
        records, the record heads of the stage ``stages - 1`` later (whose
        replacement words are issued from them), and this stage's replacement
        words, whose bounds come from ``heads``.
        """
        csf = self.csf
        block = self._csf_expert_block(scales_i32_flat, expert_idx)
        storage = get_ptr_as_int64(scales_i32_flat, Int64(0))
        stage = self._csf_stage_addr(smem_base, pipe)
        group0 = tile_idx * Int32(csf.groups)
        atom0 = group0 // Int32(4)
        sub = group0 % Int32(4)
        ahead = tile_idx + Int32(self.stages - 1)
        atom_ahead = (ahead * Int32(csf.groups)) // Int32(4)
        slab0 = output_n_tile * Int32(csf.slabs)
        window = (csf.cap + 4) // 4
        end_bases = 8 * csf.slabs
        end_codes = end_bases + 4 * csf.groups * csf.slabs
        end_records = end_codes + 2 * csf.atoms * csf.slabs
        end_heads = end_records + csf.atoms * csf.slabs
        total = end_heads + window * csf.slabs
        for i in cutlass.range_constexpr(_covering_count(total, self.cta_threads)):
            chunk = tid + Int32(i * self.cta_threads)
            if chunk < Int32(end_bases):
                slab = chunk // Int32(8)
                part = chunk % Int32(8)
                cp_async4_shared_global(
                    stage + Int32(csf.bases) + slab * Int32(128) + part * Int32(16),
                    block
                    + Int64(slab0 + slab) * Int64(self.csf_slab_bytes)
                    + Int64(part) * Int64(16),
                )
            elif chunk < Int32(end_codes):
                c = chunk - Int32(end_bases)
                slab = c // Int32(4 * csf.groups)
                part = c % Int32(4 * csf.groups)
                cp_async4_shared_global(
                    stage
                    + Int32(csf.codes)
                    + slab * Int32(64 * csf.groups)
                    + part * Int32(16),
                    block
                    + Int64(slab0 + slab) * Int64(self.csf_slab_bytes)
                    + Int64(128)
                    + Int64(group0) * Int64(64)
                    + Int64(part) * Int64(16),
                )
            elif chunk < Int32(end_records):
                c = chunk - Int32(end_codes)
                slab = c // Int32(2 * csf.atoms)
                part = c % Int32(2 * csf.atoms)
                cp_async4_shared_global(
                    stage
                    + Int32(csf.records)
                    + (slab * Int32(csf.atoms) + part // Int32(2)) * Int32(32)
                    + (part % Int32(2)) * Int32(16),
                    self._csf_record(block, slab0 + slab, atom0 + part // Int32(2))
                    + Int64(part % Int32(2)) * Int64(16),
                )
            elif chunk < Int32(end_heads):
                c = chunk - Int32(end_records)
                slab = c // Int32(csf.atoms)
                part = c % Int32(csf.atoms)
                if ahead < Int32(self.k_tiles):
                    cp_async4_shared_global(
                        stage
                        + Int32(csf.heads)
                        + (slab * Int32(csf.atoms) + part) * Int32(16),
                        self._csf_record(block, slab0 + slab, atom_ahead + part),
                    )
            elif chunk < Int32(total):
                c = chunk - Int32(end_heads)
                slab = c // Int32(window)
                part = c % Int32(window)
                begin, end = self._csf_bounds(heads, slab, sub)
                aligned = begin & Uint32(0xFFFFFFFC)
                if (part * Int32(4)).to(Uint32) < end - aligned:
                    cp_async4_shared_global(
                        stage
                        + Int32(csf.words)
                        + slab * Int32(4 * (csf.cap + 4))
                        + part * Int32(16),
                        storage
                        + aligned.to(Int64) * Int64(4)
                        + Int64(part) * Int64(16),
                    )

    @cute.jit
    def _stage_csf_prologue(
        self,
        scales_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        first_k_tile: Int32,
        expert_idx: Int32,
        output_n_tile: Int32,
    ):
        """Copy the storage address and the record heads of the stages issued at tile start."""
        csf = self.csf
        block = self._csf_expert_block(scales_i32_flat, expert_idx)
        storage = get_ptr_as_int64(scales_i32_flat, Int64(0))
        slab0 = output_n_tile * Int32(csf.slabs)
        heads_per_stage = csf.atoms * csf.slabs
        total = (self.stages - 1) * heads_per_stage
        if tid == Int32(0):
            st_shared_u64(
                smem_base + Int32(self.sh_csf_address_off * 16), storage.to(Uint64)
            )
        for i in cutlass.range_constexpr(_covering_count(total, self.cta_threads)):
            c = tid + Int32(i * self.cta_threads)
            if c < Int32(total):
                stage = c // Int32(heads_per_stage)
                rest = c % Int32(heads_per_stage)
                slab = rest // Int32(csf.atoms)
                part = rest % Int32(csf.atoms)
                k_tile = first_k_tile + stage
                if k_tile < Int32(self.k_tiles):
                    atom = (k_tile * Int32(csf.groups)) // Int32(4) + part
                    cp_async4_shared_global(
                        smem_base
                        + Int32(self.sh_csf_prologue_off * 16)
                        + c * Int32(16),
                        self._csf_record(block, slab0 + slab, atom),
                    )

    @cute.jit
    def _csf_scale_word(
        self,
        stage: Int32,
        slab: Int32,
        group: Int32,
        lane: Int32,
        sub: Int32,
        smem_base: Int32,
    ) -> Uint32:
        """One packed scale word (rows 4 lane to 4 lane + 3 of k-group ``group``) of a staged stage.

        The word is its rows' biased bases plus four 4-bit codes, already in
        W4A16's packed scale encoding, unless the word's mask bit selects a
        complete replacement word: from the staged window, or from global memory
        past it.
        """
        csf = self.csf
        codes = ld_shared_u16_zx(
            stage
            + Int32(csf.codes)
            + slab * Int32(64 * csf.groups)
            + group * Int32(64)
            + lane * Int32(2)
        )
        codes = (codes | (codes << Uint32(12))) & Uint32(0x0F0F0F0F)
        value = codes + ld_shared_u32(
            stage + Int32(csf.bases) + slab * Int32(128) + lane * Int32(4)
        )
        position = sub + group
        record = (
            stage
            + Int32(csf.records)
            + (slab * Int32(csf.atoms) + position // Int32(4)) * Int32(32)
        )
        mask = ld_shared_u32(record + Int32(16) + (position % Int32(4)) * Int32(4))
        bit = Uint32(1) << lane.to(Uint32)
        if (mask & bit) != Uint32(0):
            prefixes = ld_shared_u32(record + Int32(4))
            index = (
                ld_shared_u32(record)
                + (
                    (prefixes >> ((position % Int32(4)).to(Uint32) * Uint32(8)))
                    & Uint32(255)
                )
                + cute.arch.popc(mask & (bit - Uint32(1))).to(Uint32)
            )
            first = stage + Int32(csf.records) + slab * Int32(csf.atoms * 32)
            begin = ld_shared_u32(first) + (
                (ld_shared_u32(first + Int32(4)) >> (sub.to(Uint32) * Uint32(8)))
                & Uint32(255)
            )
            offset = index - (begin & Uint32(0xFFFFFFFC))
            if offset < Uint32(csf.cap + 4):
                value = ld_shared_u32(
                    stage
                    + Int32(csf.words)
                    + slab * Int32(4 * (csf.cap + 4))
                    + offset.to(Int32) * Int32(4)
                )
            else:
                slot = smem_base + Int32(self.sh_csf_address_off * 16)
                address = ld_shared_u32(slot).to(Uint64) | (
                    ld_shared_u32(slot + Int32(4)).to(Uint64) << Uint64(32)
                )
                value = ld_global_nc_u32(address.to(Int64) + index.to(Int64) * Int64(4))
        return value

    @cute.jit
    def _expand_csf_warp(
        self, smem_base: Int32, tid: Int32, pipe: Int32, tile_idx: Int32
    ):
        """Rebuild the packed scale words this warp reads from one staged k-tile.

        A warp reads ``b_sh_wr_iters`` k-groups of its 64 output columns, one
        four-byte word per lane for the usual two groups. Warps own disjoint
        words, so a warp barrier orders the rebuild before its register loads.
        """
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        warp_row = warp // Int32(self.tb_n_warps)
        warp_col = warp % Int32(self.tb_n_warps)
        stage = self._csf_stage_addr(smem_base, pipe)
        slot = (
            smem_base + Int32(self.sh_s_off * 16) + pipe * Int32(self.s_sh_stage * 16)
        )
        sub = (tile_idx * Int32(self.csf.groups)) % Int32(4)
        words = 16 * self.b_sh_wr_iters
        for i in cutlass.range_constexpr(_covering_count(words, 32)):
            word = lane + Int32(32 * i)
            if word < Int32(words):
                group = Int32(self.b_sh_wr_iters) * warp_row + word // Int32(16)
                column = warp_col * Int32(16) + word % Int32(16)
                st_shared_u32(
                    slot + group * Int32(self.tile_n) + column * Int32(4),
                    self._csf_scale_word(
                        stage,
                        column // Int32(32),
                        group,
                        column % Int32(32),
                        sub,
                        smem_base,
                    ),
                )
        cute.arch.sync_warp()

    @cute.jit
    def _prefetch_pipeline_step(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        kk: cutlass.Constexpr[int],
        tile_idx: Int32,
        k_tiles: Int32,
        reduce_k_tile: Int32,
        block_valid_rows: Int32,
        a_gl_stride: Int32,
        b_gl_stride: Int32,
        s_gl_stride: Int32,
        scales_expert_off: Int32,
        b_gl_rd_base: Int32,
        a_gl_rd_row: Int32,
        a_gl_rd_col0: Int32,
        a_sh_wr: Int32,
        a_rows_per_iter: Int32,
        output_n_tile: Int32,
        expert_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.prq2_a4):
            # The K64 step runs at kk 0: issue the refill before it and wait
            # for the next stage after it.
            if cutlass.const_expr(kk <= 1):
                self._prefetch_lookahead_tile(
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    b_i32_flat,
                    scales_i32_flat,
                    smem_base,
                    tid,
                    pipe,
                    tile_idx,
                    k_tiles,
                    reduce_k_tile,
                    block_valid_rows,
                    a_gl_stride,
                    b_gl_stride,
                    s_gl_stride,
                    scales_expert_off,
                    b_gl_rd_base,
                    a_gl_rd_row,
                    a_gl_rd_col0,
                    a_sh_wr,
                    a_rows_per_iter,
                    output_n_tile,
                    expert_idx,
                    dynamic_pair_override,
                    issue=kk == 0,
                    wait=kk == 1,
                )
            return
        if cutlass.const_expr(kk == self.b_sh_wr_iters - 2):
            self._prefetch_lookahead_tile(
                a_bf16_flat,
                a_alt_bf16_flat,
                b_i32_flat,
                scales_i32_flat,
                smem_base,
                tid,
                pipe,
                tile_idx,
                k_tiles,
                reduce_k_tile,
                block_valid_rows,
                a_gl_stride,
                b_gl_stride,
                s_gl_stride,
                scales_expert_off,
                b_gl_rd_base,
                a_gl_rd_row,
                a_gl_rd_col0,
                a_sh_wr,
                a_rows_per_iter,
                output_n_tile,
                expert_idx,
                dynamic_pair_override,
            )

    @cute.jit
    def _prefetch_initial_tiles(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        k_tiles: Int32,
        reduce_k_tile: Int32,
        block_valid_rows: Int32,
        a_gl_stride: Int32,
        b_gl_stride: Int32,
        s_gl_stride: Int32,
        scales_expert_off: Int32,
        b_gl_rd_base: Int32,
        a_gl_rd_row: Int32,
        a_gl_rd_col0: Int32,
        a_sh_wr: Int32,
        a_rows_per_iter: Int32,
        output_n_tile: Int32,
        expert_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
    ):
        if cutlass.const_expr(self.csf_scales):
            # The first stages' replacement words need their record heads first.
            self._stage_csf_prologue(
                scales_i32_flat,
                smem_base,
                tid,
                reduce_k_tile,
                expert_idx,
                output_n_tile,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        for pipe in cutlass.range_constexpr(self.stages - 1):
            csf_heads = Int32(0)
            if cutlass.const_expr(self.csf_scales):
                csf_heads = smem_base + Int32(
                    self.sh_csf_prologue_off * 16
                    + pipe * 16 * self.csf.atoms * self.csf.slabs
                )
            if Int32(pipe) < k_tiles:
                self._stage_k_tile_async(
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    b_i32_flat,
                    scales_i32_flat,
                    smem_base,
                    tid,
                    Int32(pipe),
                    reduce_k_tile + Int32(pipe),
                    block_valid_rows,
                    a_gl_stride,
                    b_gl_stride,
                    s_gl_stride,
                    scales_expert_off,
                    b_gl_rd_base,
                    a_gl_rd_row,
                    a_gl_rd_col0,
                    a_sh_wr,
                    a_rows_per_iter,
                    output_n_tile,
                    expert_idx,
                    dynamic_pair_override,
                    csf_heads,
                    reduce_k_tile,
                    reduce_k_tile + k_tiles,
                    stage_b=not self.prq2_a4,
                )
            else:
                cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(self.stages - 2)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.csf_scales):
            if k_tiles > Int32(0):
                self._expand_csf_warp(smem_base, tid, Int32(0), reduce_k_tile)

    @cute.jit
    def _prefetch_lookahead_tile(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        pipe: Int32,
        tile_idx: Int32,
        k_tiles: Int32,
        reduce_k_tile: Int32,
        block_valid_rows: Int32,
        a_gl_stride: Int32,
        b_gl_stride: Int32,
        s_gl_stride: Int32,
        scales_expert_off: Int32,
        b_gl_rd_base: Int32,
        a_gl_rd_row: Int32,
        a_gl_rd_col0: Int32,
        a_sh_wr: Int32,
        a_rows_per_iter: Int32,
        output_n_tile: Int32,
        expert_idx: Int32,
        dynamic_pair_override: cutlass.Constexpr[int],
        issue: cutlass.Constexpr[bool] = True,
        wait: cutlass.Constexpr[bool] = True,
    ):
        fetch_tile = tile_idx + Int32(self.stages - 1)
        # The stage consumed now staged the record heads of the stage fetched now.
        csf_heads = Int32(0)
        if cutlass.const_expr(self.csf_scales):
            csf_heads = self._csf_stage_addr(smem_base, pipe) + Int32(self.csf.heads)
        if cutlass.const_expr(issue):
            if fetch_tile < k_tiles:
                self._stage_k_tile_async(
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    b_i32_flat,
                    scales_i32_flat,
                    smem_base,
                    tid,
                    Int32((pipe + self.stages - 1) % self.stages),
                    reduce_k_tile + fetch_tile,
                    block_valid_rows,
                    a_gl_stride,
                    b_gl_stride,
                    s_gl_stride,
                    scales_expert_off,
                    b_gl_rd_base,
                    a_gl_rd_row,
                    a_gl_rd_col0,
                    a_sh_wr,
                    a_rows_per_iter,
                    output_n_tile,
                    expert_idx,
                    dynamic_pair_override,
                    csf_heads,
                    reduce_k_tile,
                    reduce_k_tile + k_tiles,
                )
            else:
                cute.arch.cp_async_commit_group()
        if cutlass.const_expr(wait and not self.weight_layout_block):
            cute.arch.cp_async_wait_group(self.stages - 2)
            cute.arch.sync_threads()

    @cute.jit
    def _reduction_offsets(self, tid: Int32):
        red_idx = tid // Int32(self.b_sh_stride_threads)
        red_sh_stride = Int32(self.b_sh_stride_threads * 4 * 2)
        red_sh_delta = Int32(self.b_sh_stride_threads)
        red_sh_rd = red_sh_stride * (tid // Int32(self.b_sh_stride_threads)) + (
            tid % Int32(self.b_sh_stride_threads)
        )
        return red_idx, red_sh_stride, red_sh_delta, red_sh_rd

    @cute.jit
    def _fold_cta_partials_m8(self, acc, smem_base: Int32, tid: Int32):
        red_off = self.cta_threads // self.b_sh_stride_threads // 2
        if cutlass.const_expr(red_off >= 1):
            red_idx, red_sh_stride, red_sh_delta, red_sh_rd = self._reduction_offsets(
                tid
            )
            if cutlass.const_expr(red_off == 2):
                if Int32(2) <= red_idx and red_idx < Int32(4):
                    for jj in cutlass.range_constexpr(4):
                        red_sh_wr = red_sh_delta * Int32(jj * 2) + (
                            red_sh_rd - red_sh_stride * Int32(2)
                        )
                        st_shared_v4_f32(
                            self._int4_addr(
                                smem_base, Int32(self.sh_red_off) + red_sh_wr
                            ),
                            acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ],
                            acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ],
                            acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ],
                            acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ],
                        )
                cute.arch.sync_threads()

            if Int32(1) <= red_idx and red_idx < Int32(2):
                for jj in cutlass.range_constexpr(4):
                    red_sh_wr = red_sh_delta * Int32(jj * 2) + (
                        red_sh_rd - red_sh_stride
                    )
                    if cutlass.const_expr(red_off > 1):
                        rd_addr = self._int4_addr(
                            smem_base,
                            Int32(self.sh_red_off)
                            + red_sh_delta * Int32(jj * 2)
                            + red_sh_rd,
                        )
                        wr_addr = self._int4_addr(
                            smem_base, Int32(self.sh_red_off) + red_sh_wr
                        )
                        r0, r1, r2, r3 = ld_shared_v4_f32(rd_addr)
                        w0, w1, w2, w3 = ld_shared_v4_f32(wr_addr)
                        acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ] = (
                            acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ]
                            + r0
                            + w0
                        )
                        acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ] = (
                            acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ]
                            + r1
                            + w1
                        )
                        acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ] = (
                            acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ]
                            + r2
                            + w2
                        )
                        acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ] = (
                            acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                                (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                            ]
                            + r3
                            + w3
                        )
                    st_shared_v4_f32(
                        self._int4_addr(smem_base, Int32(self.sh_red_off) + red_sh_wr),
                        acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                    )
            cute.arch.sync_threads()

            if red_idx == Int32(0):
                for jj in cutlass.range_constexpr(4):
                    rd_addr = self._int4_addr(
                        smem_base,
                        Int32(self.sh_red_off)
                        + red_sh_delta * Int32(jj * 2)
                        + red_sh_rd,
                    )
                    r0, r1, r2, r3 = ld_shared_v4_f32(rd_addr)
                    acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r0
                    )
                    acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r1
                    )
                    acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r2
                    )
                    acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r3
                    )
            cute.arch.sync_threads()

    @cute.jit
    def _output_store_cursor(self, tid: Int32, output_n_tile: Int32):
        c_gl_stride = Int32(self.size_n // 8)
        c_sh_stride = Int32(2 * self.cta_n_blocks + 1)
        c_gl_wr_delta = c_gl_stride * Int32(self.cta_threads // (2 * self.cta_n_blocks))
        c_sh_rd_delta = c_sh_stride * Int32(self.cta_threads // (2 * self.cta_n_blocks))
        c_gl_wr = (
            c_gl_stride * (tid // Int32(2 * self.cta_n_blocks))
            + (tid % Int32(2 * self.cta_n_blocks))
            + Int32(2 * self.cta_n_blocks) * output_n_tile
        )
        c_sh_rd = c_sh_stride * (tid // Int32(2 * self.cta_n_blocks)) + (
            tid % Int32(2 * self.cta_n_blocks)
        )
        return c_gl_stride, c_sh_stride, c_gl_wr_delta, c_sh_rd_delta, c_gl_wr, c_sh_rd

    @cute.jit
    def _output_store_cursor_tail(self, tid: Int32, output_n_tile: Int32):
        c_gl_stride = Int32(self.size_n // 8)
        c_gl_stride_covered = Int32(self.covered_size_n // 8)
        c_sh_stride = Int32(2 * self.cta_n_blocks + 1)
        c_gl_wr_delta = c_gl_stride_covered * Int32(
            self.cta_threads // (2 * self.cta_n_blocks)
        )
        c_sh_rd_delta = c_sh_stride * Int32(self.cta_threads // (2 * self.cta_n_blocks))
        c_gl_wr = (
            c_gl_stride_covered * (tid // Int32(2 * self.cta_n_blocks))
            + (tid % Int32(2 * self.cta_n_blocks))
            + Int32(2 * self.cta_n_blocks) * output_n_tile
        )
        c_sh_rd = c_sh_stride * (tid // Int32(2 * self.cta_n_blocks)) + (
            tid % Int32(2 * self.cta_n_blocks)
        )
        return (
            c_gl_stride,
            c_gl_stride_covered,
            c_sh_stride,
            c_gl_wr_delta,
            c_sh_rd_delta,
            c_gl_wr,
            c_sh_rd,
        )

    @cute.jit
    def _drain_output_smem(
        self,
        c_bf16_flat: cute.Tensor,
        smem_base: Int32,
        c_gl_stride: Int32,
        c_gl_wr: Int32,
        c_gl_wr_delta: Int32,
        c_sh_rd: Int32,
        c_sh_rd_delta: Int32,
        block_valid_rows: Int32,
        store_iters: cutlass.Constexpr[int],
        apply_topk: cutlass.Constexpr[bool] = True,
    ):
        for _ in cutlass.range_constexpr(store_iters):
            row = c_gl_wr // c_gl_stride
            if row < block_valid_rows:
                route_index = ld_shared_i32_relaxed(
                    smem_base + Int32(self.sh_route_off * 16) + row * Int32(4)
                )
                true_idx = Int64(route_index) * Int64(c_gl_stride) + Int64(
                    c_gl_wr % c_gl_stride
                )
                q0, q1, q2, q3 = ld_shared_v4_u32(
                    self._int4_addr(smem_base, Int32(self.sh_red_off) + c_sh_rd)
                )
                if cutlass.const_expr(self.mul_topk_weights and apply_topk):
                    scale_bf2 = ld_shared_u32(
                        smem_base + Int32(self.sh_topk_off * 16) + row * Int32(4)
                    )
                    q0 = self._elem2_mul(q0, scale_bf2)
                    q1 = self._elem2_mul(q1, scale_bf2)
                    q2 = self._elem2_mul(q2, scale_bf2)
                    q3 = self._elem2_mul(q3, scale_bf2)
                if cutlass.const_expr(self.epilogue_relu2 and not self.prq2_a4):
                    q0 = self._relu2_elem2(q0)
                    q1 = self._relu2_elem2(q1)
                    q2 = self._relu2_elem2(q2)
                    q3 = self._relu2_elem2(q3)
                if cutlass.const_expr(self.fused_topk_sum):
                    # Fold the per-route partials into the per-token output in
                    # the epilogue (drops the separate top-k-sum launch). The
                    # output must be zeroed before launch; each route slot maps
                    # to token = route_index // top_k.  bf16x2 add lands two
                    # consecutive hidden lanes per word.
                    token_idx = route_index // Int32(self.fused_sum_topk)
                    col_word = c_gl_wr % c_gl_stride
                    if cutlass.const_expr(self.fused_sum_fp32):
                        out_elem = Int64(token_idx) * Int64(self.size_n) + Int64(
                            col_word
                        ) * Int64(8)
                        out_addr = get_ptr_as_int64(c_bf16_flat, out_elem)
                        q00, q01 = self._elem2_to_f32x2(q0)
                        q10, q11 = self._elem2_to_f32x2(q1)
                        q20, q21 = self._elem2_to_f32x2(q2)
                        q30, q31 = self._elem2_to_f32x2(q3)
                        red_add_global_v4_f32(out_addr, q00, q01, q10, q11)
                        red_add_global_v4_f32(out_addr + Int64(16), q20, q21, q30, q31)
                    else:
                        out_idx = Int64(token_idx) * Int64(c_gl_stride) + Int64(
                            col_word
                        )
                        out_addr = get_ptr_as_int64(c_bf16_flat, out_idx * Int64(8))
                        red_add_global_bf16x2(out_addr, q0)
                        red_add_global_bf16x2(out_addr + Int64(4), q1)
                        red_add_global_bf16x2(out_addr + Int64(8), q2)
                        red_add_global_bf16x2(out_addr + Int64(12), q3)
                else:
                    st_global_v4_u32(
                        get_ptr_as_int64(c_bf16_flat, true_idx * Int64(8)),
                        q0,
                        q1,
                        q2,
                        q3,
                    )
            c_gl_wr += c_gl_wr_delta
            c_sh_rd += c_sh_rd_delta
        cute.arch.sync_threads()

    @cute.jit
    def _drain_output_smem_tail(
        self,
        c_bf16_flat: cute.Tensor,
        smem_base: Int32,
        c_gl_stride: Int32,
        c_gl_stride_covered: Int32,
        c_gl_wr: Int32,
        c_gl_wr_delta: Int32,
        c_sh_rd: Int32,
        c_sh_rd_delta: Int32,
        block_valid_rows: Int32,
        store_iters: cutlass.Constexpr[int],
    ):
        for _ in cutlass.range_constexpr(store_iters):
            row = c_gl_wr // c_gl_stride_covered
            col_word = c_gl_wr - row * c_gl_stride_covered
            if row < block_valid_rows and col_word < c_gl_stride:
                route_index = ld_shared_i32_relaxed(
                    smem_base + Int32(self.sh_route_off * 16) + row * Int32(4)
                )
                true_idx = Int64(route_index) * Int64(c_gl_stride) + Int64(col_word)
                q0, q1, q2, q3 = ld_shared_v4_u32(
                    self._int4_addr(smem_base, Int32(self.sh_red_off) + c_sh_rd)
                )
                if cutlass.const_expr(self.mul_topk_weights):
                    scale_bf2 = ld_shared_u32(
                        smem_base + Int32(self.sh_topk_off * 16) + row * Int32(4)
                    )
                    q0 = self._elem2_mul(q0, scale_bf2)
                    q1 = self._elem2_mul(q1, scale_bf2)
                    q2 = self._elem2_mul(q2, scale_bf2)
                    q3 = self._elem2_mul(q3, scale_bf2)
                if cutlass.const_expr(self.epilogue_relu2 and not self.prq2_a4):
                    q0 = self._relu2_elem2(q0)
                    q1 = self._relu2_elem2(q1)
                    q2 = self._relu2_elem2(q2)
                    q3 = self._relu2_elem2(q3)
                if cutlass.const_expr(self.fused_topk_sum):
                    token_idx = route_index // Int32(self.fused_sum_topk)
                    if cutlass.const_expr(self.fused_sum_fp32):
                        out_elem = Int64(token_idx) * Int64(self.size_n) + Int64(
                            col_word
                        ) * Int64(8)
                        out_addr = get_ptr_as_int64(c_bf16_flat, out_elem)
                        q00, q01 = self._elem2_to_f32x2(q0)
                        q10, q11 = self._elem2_to_f32x2(q1)
                        q20, q21 = self._elem2_to_f32x2(q2)
                        q30, q31 = self._elem2_to_f32x2(q3)
                        red_add_global_v4_f32(out_addr, q00, q01, q10, q11)
                        red_add_global_v4_f32(out_addr + Int64(16), q20, q21, q30, q31)
                    else:
                        out_idx = Int64(token_idx) * Int64(c_gl_stride) + Int64(
                            col_word
                        )
                        out_addr = get_ptr_as_int64(c_bf16_flat, out_idx * Int64(8))
                        red_add_global_bf16x2(out_addr, q0)
                        red_add_global_bf16x2(out_addr + Int64(4), q1)
                        red_add_global_bf16x2(out_addr + Int64(8), q2)
                        red_add_global_bf16x2(out_addr + Int64(12), q3)
                else:
                    st_global_v4_u32(
                        get_ptr_as_int64(c_bf16_flat, true_idx * Int64(8)),
                        q0,
                        q1,
                        q2,
                        q3,
                    )
            c_gl_wr += c_gl_wr_delta
            c_sh_rd += c_sh_rd_delta
        cute.arch.sync_threads()

    @cute.jit
    def _prq2_a4_silu(self, gate, up):
        """SiLU(gate) * up, or GELU-tanh(gate) * up, of the B12X NVFP4 phase-1
        epilogue (alpha 1, no limit)."""
        sigmoid_arg = gate
        if cutlass.const_expr(self.prq2_a4_gelu):
            sigmoid_arg = cutlass.Float32(GELU_TANH_SIGMOID_SCALE) * (
                gate + cutlass.Float32(GELU_TANH_CUBIC) * gate * gate * gate
            )
        sigmoid = cute.arch.rcp_approx(
            cutlass.Float32(1.0)
            + cute.math.exp(-sigmoid_arg, fastmath=self.activation_fast_math)
        )
        return gate * sigmoid * up

    @cute.jit
    def _store_tile_m8_prq2_a4(
        self,
        acc,
        c_bf16_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_n_tile: Int32,
        block_valid_rows: Int32,
        global_scale_f32: cutlass.Float32,
    ):
        """FC1 epilogue of PRQ2 A4: the activation in FP32 (ReLU2, or SiLU(gate) * up
        of a paired tile), rounded to BF16 (as the B12X A4 phases), then NVFP4 with
        global scale 1 (quantize_block_fp4 arithmetic), stored as the NVFP4 A tile
        of FC2: in each K128 unit (256 bytes of the BF16 row) bytes 0..63 hold the
        E2M1 codes (value k in the low nibble of byte k / 2 for even k) and bytes
        64..71 the eight E4M3 K16 scales.

        Lane (q, c) holds columns q and q + 8 of tokens 2c (acc 0, 2) and 2c + 1
        (acc 1, 3) of each N16 block; the 16 columns of a block are the eight
        lanes of one c. A paired SiLU tile holds its 64 gate columns in warps 0, 1
        and the matching up columns in warps 2, 3 (_source_n_from_logical), so it
        produces 64 intermediate columns, half a K128 unit. Codes go through
        shared memory as one byte per value."""
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        cols = self.tile_n // 2 if self.prq2_a4_silu else self.tile_n
        requant_gs = cutlass.Float32(1.0)
        if cutlass.const_expr(self.prq2_a4_static):
            requant_gs = ld_shared_f32(
                self._int4_addr(smem_base, Int32(self.sh_static_gs_off))
            )
        exchange = smem_base + Int32(self.sh_red_off * 16)
        codes = exchange + Int32(2 * 32 * 8 * 4 if self.prq2_a4_silu else 0)
        scales = codes + Int32(8 * cols)
        zero = cutlass.Float32(0.0)
        # Sequential-K FC1: warp w holds N16 blocks 2w, 2w + 1 (acc 0..7); a paired
        # SiLU tile has its gate blocks 0..3 in warps 0, 1 and the up blocks 4..7
        # in warps 2, 3.
        if cutlass.const_expr(self.prq2_a4_silu):
            if warp >= Int32(2):
                for v in cutlass.range_constexpr(8):
                    st_shared_f32(
                        exchange
                        + (((warp - Int32(2)) * Int32(32) + lane) * Int32(8) + Int32(v))
                        * Int32(4),
                        acc[v // _SCALAR_ACC_FRAGMENT_WIDTH][
                            v % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                    )
            cute.arch.sync_threads()
        active_warps = 2 if self.prq2_a4_silu else 4
        if warp < Int32(active_warps):
            for jj in cutlass.range_constexpr(2):
                block = Int32(2) * warp + Int32(jj)
                act = cute.make_rmem_tensor((4,), cutlass.Float32)
                for v in cutlass.range_constexpr(4):
                    value = (
                        acc[(jj * 4 + v) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (jj * 4 + v) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        * global_scale_f32
                    )
                    if cutlass.const_expr(self.prq2_a4_silu):
                        up = (
                            ld_shared_f32(
                                exchange
                                + (
                                    (warp * Int32(32) + lane) * Int32(8)
                                    + Int32(jj * 4 + v)
                                )
                                * Int32(4)
                            )
                            * global_scale_f32
                        )
                        act[v] = self._prq2_a4_silu(value, up)
                    else:
                        value = fmax_f32(value, zero)
                        act[v] = value * value
                r0, r2 = self._elem2_to_f32x2(pack_f32x2_to_bfloat2(act[0], act[2]))
                r1, r3 = self._elem2_to_f32x2(pack_f32x2_to_bfloat2(act[1], act[3]))
                for token in cutlass.range_constexpr(2):
                    lo = r0
                    hi = r2
                    if cutlass.const_expr(token == 1):
                        lo = r1
                        hi = r3
                    amax = fmax_f32(fabs_f32(lo), fabs_f32(hi))
                    for offset in cutlass.range_constexpr(2, 5):
                        amax = fmax_f32(
                            amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << offset)
                        )
                    pair = Uint32(0)
                    if cutlass.const_expr(self.prq2_a4_static):
                        # quantize_block_fp4 with the static multiplier, as the
                        # staged phase 1 requantizes (thresholds of quantize_and_pack_16).
                        scale_u32 = cvt_f32_to_e4m3(
                            fmin_f32(
                                amax * requant_gs / cutlass.Float32(6.0),
                                cutlass.Float32(448.0),
                            )
                        ) & Uint32(255)
                        quantized = fp8_e4m3_to_f32(scale_u32)
                        if quantized != zero:
                            pair = _nvfp4_threshold_pair(lo, hi, quantized / requant_gs)
                    else:
                        scale_u32 = cvt_f32_to_e4m3(
                            fmin_f32(
                                amax * cutlass.Float32(1.0) / cutlass.Float32(6.0),
                                cutlass.Float32(448.0),
                            )
                        ) & Uint32(255)
                        quantized = fp8_e4m3_to_f32(scale_u32)
                        if quantized != zero:
                            pair = _nvfp4_code_pair(
                                lo, hi, quantized, cutlass.Float32(1.0) / quantized
                            )
                    row = Int32(2) * c + Int32(token)
                    col = block * Int32(16) + q
                    st_shared_u8(
                        codes + row * Int32(cols) + col,
                        cutlass.Uint8(pair & Uint32(15)),
                    )
                    st_shared_u8(
                        codes + row * Int32(cols) + col + Int32(8),
                        cutlass.Uint8(pair >> Uint32(4)),
                    )
                    if q == Int32(0):
                        st_shared_u8(
                            scales + row * Int32(cols // 16) + block,
                            cutlass.Uint8(scale_u32),
                        )
        cute.arch.sync_threads()
        # 8 rows x (cols / 8) code words; the first cols / 64 words of a row also
        # carry its scale words.
        words = cols // 8
        out_row = self.size_n // 2 if self.prq2_a4_silu else self.size_n
        unit_tile = output_n_tile
        code_base = Int32(0)
        if cutlass.const_expr(self.prq2_a4_silu):
            unit_tile = output_n_tile >> Int32(1)
            code_base = (output_n_tile & Int32(1)) * Int32(16)
        for i in cutlass.range_constexpr(_covering_count(8 * words, self.cta_threads)):
            item = tid + Int32(i * self.cta_threads)
            row = item // Int32(words)
            word = item - row * Int32(words)
            if row < block_valid_rows and item < Int32(8 * words):
                b0 = ld_shared_u32(codes + row * Int32(cols) + word * Int32(8))
                b1 = ld_shared_u32(
                    codes + row * Int32(cols) + word * Int32(8) + Int32(4)
                )
                packed = Uint32(0)
                for n in cutlass.range_constexpr(4):
                    packed = packed | (
                        ((b0 >> Uint32(8 * n)) & Uint32(15)) << Uint32(4 * n)
                    )
                    packed = packed | (
                        ((b1 >> Uint32(8 * n)) & Uint32(15)) << Uint32(4 * n + 16)
                    )
                route_index = ld_shared_i32_relaxed(
                    smem_base + Int32(self.sh_route_off * 16) + row * Int32(4)
                )
                unit = Int64(route_index) * Int64(out_row) + Int64(
                    unit_tile * Int32(128)
                )
                st_global_u32(
                    get_ptr_as_int64(
                        c_bf16_flat, unit + Int64(code_base + word * Int32(2))
                    ),
                    packed,
                )
                if word < Int32(cols // 64):
                    st_global_u32(
                        get_ptr_as_int64(
                            c_bf16_flat,
                            unit + Int64(32 + code_base // Int32(8) + word * Int32(2)),
                        ),
                        ld_shared_u32(
                            scales + row * Int32(cols // 16) + word * Int32(4)
                        ),
                    )
        cute.arch.sync_threads()

    @cute.jit
    def _store_tile_m8_prq2_a4_out(
        self,
        acc,
        c_bf16_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_n_tile: Int32,
        block_valid_rows: Int32,
        global_scale_f32: cutlass.Float32,
    ):
        """FC2 epilogue of PRQ2 A4: each FP32 sum times its FP32 route weight,
        rounded to BF16 once (the B12X A4 phase-2 arithmetic), then the shared
        BF16 drain without its BF16 weight multiply."""
        (
            c_gl_stride,
            c_sh_stride,
            c_gl_wr_delta,
            c_sh_rd_delta,
            c_gl_wr,
            c_sh_rd,
        ) = self._output_store_cursor(tid, output_n_tile)
        c_sh_wr = (
            Int32(8) * c_sh_stride * (((tid & Int32(31)) % Int32(4)) * Int32(2))
            + (tid & Int32(31)) // Int32(4)
            + Int32(64) * (tid // Int32(32))
        )
        if tid // Int32(32) < Int32(self.tb_n_warps):
            token = ((tid & Int32(31)) % Int32(4)) * Int32(2)
            w_even = global_scale_f32
            w_odd = global_scale_f32
            if cutlass.const_expr(self.mul_topk_weights):
                w_even = ld_shared_f32(
                    smem_base + Int32(self.sh_topk_off * 16) + token * Int32(4)
                )
                w_odd = ld_shared_f32(
                    smem_base
                    + Int32(self.sh_topk_off * 16)
                    + (token + Int32(1)) * Int32(4)
                )
            for jj in cutlass.range_constexpr(4):
                wr = c_sh_wr + Int32(16 * jj)
                self._st_shared_elem_from_f32(
                    smem_base + Int32(self.sh_red_off * 16) + (wr * Int32(2)),
                    acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * w_even,
                )
                self._st_shared_elem_from_f32(
                    smem_base
                    + Int32(self.sh_red_off * 16)
                    + ((wr + Int32(8) * c_sh_stride) * Int32(2)),
                    acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * w_odd,
                )
                self._st_shared_elem_from_f32(
                    smem_base
                    + Int32(self.sh_red_off * 16)
                    + ((wr + Int32(8)) * Int32(2)),
                    acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * w_even,
                )
                self._st_shared_elem_from_f32(
                    smem_base
                    + Int32(self.sh_red_off * 16)
                    + ((wr + Int32(8) + Int32(8) * c_sh_stride) * Int32(2)),
                    acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * w_odd,
                )
        cute.arch.sync_threads()
        self._drain_output_smem(
            c_bf16_flat,
            smem_base,
            c_gl_stride,
            c_gl_wr,
            c_gl_wr_delta,
            c_sh_rd,
            c_sh_rd_delta,
            block_valid_rows,
            _covering_count(16, self.cta_threads // (2 * self.cta_n_blocks)),
            False,
        )

    @cute.jit
    def _store_tile_m8(
        self,
        acc,
        c_bf16_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_n_tile: Int32,
        block_valid_rows: Int32,
        global_scale_f32: cutlass.Float32,
    ):
        if cutlass.const_expr(
            self.prq2_a4 and (self.epilogue_relu2 or self.prq2_a4_silu)
        ):
            self._store_tile_m8_prq2_a4(
                acc,
                c_bf16_flat,
                smem_base,
                tid,
                output_n_tile,
                block_valid_rows,
                global_scale_f32,
            )
            return
        if cutlass.const_expr(self.prq2_a4):
            self._store_tile_m8_prq2_a4_out(
                acc,
                c_bf16_flat,
                smem_base,
                tid,
                output_n_tile,
                block_valid_rows,
                global_scale_f32,
            )
            return
        if cutlass.const_expr(self.has_n_tile_tail):
            (
                c_gl_stride,
                c_gl_stride_covered,
                c_sh_stride,
                c_gl_wr_delta,
                c_sh_rd_delta,
                c_gl_wr,
                c_sh_rd,
            ) = self._output_store_cursor_tail(tid, output_n_tile)
        else:
            (
                c_gl_stride,
                c_sh_stride,
                c_gl_wr_delta,
                c_sh_rd_delta,
                c_gl_wr,
                c_sh_rd,
            ) = self._output_store_cursor(tid, output_n_tile)
            c_gl_stride_covered = c_gl_stride
        c_sh_wr = (
            Int32(8) * c_sh_stride * (((tid & Int32(31)) % Int32(4)) * Int32(2))
            + (tid & Int32(31)) // Int32(4)
            + Int32(64) * (tid // Int32(32))
        )
        if tid // Int32(32) < Int32(self.tb_n_warps):
            write_scale = cutlass.Float32(1.0)
            if cutlass.const_expr(not self.mul_topk_weights):
                write_scale = global_scale_f32
            for jj in cutlass.range_constexpr(4):
                wr = c_sh_wr + Int32(16 * jj)
                if cutlass.const_expr(
                    self.weight_layout_trellis256_pair and self.trellis_rate_axis == "n"
                ):
                    # MMA register assignment is [L0,L1,H0,H1] per warp for
                    # balanced P24 work.  Scatter the four N16 fragments back
                    # to contiguous [L(0..7),H(0..7)] record order in output
                    # SMEM.  This is a bijection and occurs before the outer
                    # H128, so the public channel/transform semantics do not
                    # change.
                    warp_n = tid // Int32(32)
                    semantic_n16 = Int32(2) * warp_n + Int32(jj)
                    if cutlass.const_expr(jj >= 2):
                        semantic_n16 = Int32(8) + Int32(2) * warp_n + Int32(jj - 2)
                    compute_n16 = Int32(4) * warp_n + Int32(jj)
                    wr += Int32(16) * (semantic_n16 - compute_n16)
                self._st_shared_elem_from_f32(
                    smem_base + Int32(self.sh_red_off * 16) + (wr * Int32(2)),
                    acc[(jj * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * write_scale,
                )
                self._st_shared_elem_from_f32(
                    smem_base
                    + Int32(self.sh_red_off * 16)
                    + ((wr + Int32(8) * c_sh_stride) * Int32(2)),
                    acc[(jj * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * write_scale,
                )
                self._st_shared_elem_from_f32(
                    smem_base
                    + Int32(self.sh_red_off * 16)
                    + ((wr + Int32(8)) * Int32(2)),
                    acc[(jj * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * write_scale,
                )
                self._st_shared_elem_from_f32(
                    smem_base
                    + Int32(self.sh_red_off * 16)
                    + ((wr + Int32(8) + Int32(8) * c_sh_stride) * Int32(2)),
                    acc[(jj * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (jj * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    * write_scale,
                )
        cute.arch.sync_threads()

        store_iters = _covering_count(16, self.cta_threads // (2 * self.cta_n_blocks))
        if cutlass.const_expr(self.has_n_tile_tail):
            self._drain_output_smem_tail(
                c_bf16_flat,
                smem_base,
                c_gl_stride,
                c_gl_stride_covered,
                c_gl_wr,
                c_gl_wr_delta,
                c_sh_rd,
                c_sh_rd_delta,
                block_valid_rows,
                store_iters,
            )
        else:
            self._drain_output_smem(
                c_bf16_flat,
                smem_base,
                c_gl_stride,
                c_gl_wr,
                c_gl_wr_delta,
                c_sh_rd,
                c_sh_rd_delta,
                block_valid_rows,
                store_iters,
            )

    @cute.jit
    def _fold_cta_partials_large_m(
        self,
        acc0,
        acc1,
        acc2,
        acc3,
        smem_base: Int32,
        tid: Int32,
    ):
        red_off = self.cta_threads // self.b_sh_stride_threads // 2
        if cutlass.const_expr(red_off >= 1):
            red_idx, red_sh_stride, red_sh_delta, red_sh_rd = self._reduction_offsets(
                tid
            )

            for mb in cutlass.range_constexpr(self.cta_m_blocks):
                if cutlass.const_expr(mb == 0):
                    self._fold_cta_partials_large_m_block(
                        acc0,
                        smem_base,
                        red_off,
                        red_idx,
                        red_sh_stride,
                        red_sh_delta,
                        red_sh_rd,
                    )
                elif cutlass.const_expr(mb == 1):
                    self._fold_cta_partials_large_m_block(
                        acc1,
                        smem_base,
                        red_off,
                        red_idx,
                        red_sh_stride,
                        red_sh_delta,
                        red_sh_rd,
                    )
                elif cutlass.const_expr(mb == 2):
                    self._fold_cta_partials_large_m_block(
                        acc2,
                        smem_base,
                        red_off,
                        red_idx,
                        red_sh_stride,
                        red_sh_delta,
                        red_sh_rd,
                    )
                else:
                    self._fold_cta_partials_large_m_block(
                        acc3,
                        smem_base,
                        red_off,
                        red_idx,
                        red_sh_stride,
                        red_sh_delta,
                        red_sh_rd,
                    )

    @cute.jit
    def _fold_cta_partials_large_m_block(
        self,
        acc,
        smem_base: Int32,
        red_off: cutlass.Constexpr[int],
        red_idx: Int32,
        red_sh_stride: Int32,
        red_sh_delta: Int32,
        red_sh_rd: Int32,
    ):
        if cutlass.const_expr(red_off == 2):
            if Int32(2) <= red_idx and red_idx < Int32(4):
                for flat_j in cutlass.range_constexpr(8):
                    red_sh_wr = red_sh_delta * Int32(flat_j) + (
                        red_sh_rd - red_sh_stride * Int32(2)
                    )
                    st_shared_v4_f32(
                        self._int4_addr(smem_base, Int32(self.sh_red_off) + red_sh_wr),
                        acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                        acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ],
                    )
            cute.arch.sync_threads()

        if Int32(1) <= red_idx and red_idx < Int32(2):
            for flat_j in cutlass.range_constexpr(8):
                red_sh_wr = red_sh_delta * Int32(flat_j) + (red_sh_rd - red_sh_stride)
                if cutlass.const_expr(red_off > 1):
                    rd_addr = self._int4_addr(
                        smem_base,
                        Int32(self.sh_red_off)
                        + red_sh_delta * Int32(flat_j)
                        + red_sh_rd,
                    )
                    wr_addr = self._int4_addr(
                        smem_base,
                        Int32(self.sh_red_off) + red_sh_wr,
                    )
                    r0, r1, r2, r3 = ld_shared_v4_f32(rd_addr)
                    w0, w1, w2, w3 = ld_shared_v4_f32(wr_addr)
                    acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r0
                        + w0
                    )
                    acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r1
                        + w1
                    )
                    acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r2
                        + w2
                    )
                    acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ] = (
                        acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                            (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                        ]
                        + r3
                        + w3
                    )
                st_shared_v4_f32(
                    self._int4_addr(smem_base, Int32(self.sh_red_off) + red_sh_wr),
                    acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                    acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ],
                )
        cute.arch.sync_threads()

        if red_idx == Int32(0):
            for flat_j in cutlass.range_constexpr(8):
                rd_addr = self._int4_addr(
                    smem_base,
                    Int32(self.sh_red_off) + red_sh_delta * Int32(flat_j) + red_sh_rd,
                )
                r0, r1, r2, r3 = ld_shared_v4_f32(rd_addr)
                acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = (
                    acc[(flat_j * 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    + r0
                )
                acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = (
                    acc[(flat_j * 4 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    + r1
                )
                acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = (
                    acc[(flat_j * 4 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    + r2
                )
                acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                ] = (
                    acc[(flat_j * 4 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                        (flat_j * 4 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                    ]
                    + r3
                )
        cute.arch.sync_threads()

    @cute.jit
    def _write_bf16x2_shared(
        self,
        smem_base: Int32,
        half2_idx: Int32,
        c0: cutlass.Float32,
        c1: cutlass.Float32,
        write_scale: cutlass.Float32,
    ):
        packed = self._pack_f32x2_to_elem2(c0 * write_scale, c1 * write_scale)
        st_shared_u32(
            smem_base + Int32(self.sh_red_off * 16) + half2_idx * Int32(4),
            packed,
        )

    @cute.jit
    def _store_tile_large_m(
        self,
        acc0,
        acc1,
        acc2,
        acc3,
        c_bf16_flat: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        output_n_tile: Int32,
        block_valid_rows: Int32,
        global_scale_f32: cutlass.Float32,
    ):
        if cutlass.const_expr(self.has_n_tile_tail):
            (
                c_gl_stride,
                c_gl_stride_covered,
                c_sh_stride,
                c_gl_wr_delta,
                c_sh_rd_delta,
                c_gl_wr,
                c_sh_rd,
            ) = self._output_store_cursor_tail(tid, output_n_tile)
        else:
            (
                c_gl_stride,
                c_sh_stride,
                c_gl_wr_delta,
                c_sh_rd_delta,
                c_gl_wr,
                c_sh_rd,
            ) = self._output_store_cursor(tid, output_n_tile)
            c_gl_stride_covered = c_gl_stride
        c_sh_wr = (
            Int32(4) * c_sh_stride * ((tid & Int32(31)) // Int32(4))
            + (tid & Int32(31)) % Int32(4)
            + Int32(32) * (tid // Int32(32))
        )

        if tid // Int32(32) < Int32(self.tb_n_warps):
            write_scale = cutlass.Float32(1.0)
            if cutlass.const_expr(not self.mul_topk_weights):
                write_scale = global_scale_f32
            for mb in cutlass.range_constexpr(self.cta_m_blocks):
                if cutlass.const_expr(mb == 0):
                    self._store_tile_large_m_block(
                        acc0,
                        smem_base,
                        c_sh_wr,
                        c_sh_stride,
                        tid // Int32(32),
                        write_scale,
                    )
                elif cutlass.const_expr(mb == 1):
                    self._store_tile_large_m_block(
                        acc1,
                        smem_base,
                        c_sh_wr,
                        c_sh_stride,
                        tid // Int32(32),
                        write_scale,
                    )
                elif cutlass.const_expr(mb == 2):
                    self._store_tile_large_m_block(
                        acc2,
                        smem_base,
                        c_sh_wr,
                        c_sh_stride,
                        tid // Int32(32),
                        write_scale,
                    )
                else:
                    self._store_tile_large_m_block(
                        acc3,
                        smem_base,
                        c_sh_wr,
                        c_sh_stride,
                        tid // Int32(32),
                        write_scale,
                    )
                c_sh_wr += Int32(16 * (4 * (2 * self.cta_n_blocks + 1)))
        cute.arch.sync_threads()

        store_iters = _covering_count(
            16 * self.cta_m_blocks,
            self.cta_threads // (2 * self.cta_n_blocks),
        )
        if cutlass.const_expr(self.has_n_tile_tail):
            self._drain_output_smem_tail(
                c_bf16_flat,
                smem_base,
                c_gl_stride,
                c_gl_stride_covered,
                c_gl_wr,
                c_gl_wr_delta,
                c_sh_rd,
                c_sh_rd_delta,
                block_valid_rows,
                store_iters,
            )
        else:
            self._drain_output_smem(
                c_bf16_flat,
                smem_base,
                c_gl_stride,
                c_gl_wr,
                c_gl_wr_delta,
                c_sh_rd,
                c_sh_rd_delta,
                block_valid_rows,
                store_iters,
            )

    @cute.jit
    def _store_tile_large_m_block(
        self,
        acc,
        smem_base: Int32,
        c_sh_wr: Int32,
        c_sh_stride: Int32,
        warp_n: Int32,
        write_scale: cutlass.Float32,
    ):
        for jj in cutlass.range_constexpr(4):
            wr = c_sh_wr + Int32(8 * jj)
            if cutlass.const_expr(
                self.weight_layout_trellis256_pair and self.trellis_rate_axis == "n"
            ):
                # Match the M<=8 epilogue: restore the reference record order
                # from the balanced LLHH per-warp MMA assignment before H128.
                semantic_n16 = Int32(2) * warp_n + Int32(jj)
                if cutlass.const_expr(jj >= 2):
                    semantic_n16 = Int32(8) + Int32(2) * warp_n + Int32(jj - 2)
                compute_n16 = Int32(4) * warp_n + Int32(jj)
                wr += Int32(8) * (semantic_n16 - compute_n16)
            self._write_bf16x2_shared(
                smem_base,
                wr,
                acc[(jj * 8) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                acc[(jj * 8 + 1) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8 + 1) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                write_scale,
            )
            self._write_bf16x2_shared(
                smem_base,
                wr + (Int32(4) * c_sh_stride) * Int32(8) + Int32(0),
                acc[(jj * 8 + 2) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8 + 2) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                acc[(jj * 8 + 3) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8 + 3) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                write_scale,
            )
            self._write_bf16x2_shared(
                smem_base,
                wr + Int32(4),
                acc[(jj * 8 + 4) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8 + 4) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                acc[(jj * 8 + 5) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8 + 5) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                write_scale,
            )
            self._write_bf16x2_shared(
                smem_base,
                wr + (Int32(4) * c_sh_stride) * Int32(8) + Int32(4),
                acc[(jj * 8 + 6) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8 + 6) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                acc[(jj * 8 + 7) // _SCALAR_ACC_FRAGMENT_WIDTH][
                    (jj * 8 + 7) % _SCALAR_ACC_FRAGMENT_WIDTH
                ],
                write_scale,
            )


class W4A16FusedMoeKernel:
    def __init__(
        self,
        *,
        size_m: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        activation: str,
        apply_router_weight_on_input: bool,
        zero_fc2_output: bool,
        fc1_tile_n: int,
        fc1_tile_k: int,
        fc2_tile_n: int,
        fc2_tile_k: int,
        moe_block_size: int,
        max_m_blocks: int,
        fc2_moe_block_size: int | None = None,
        fc2_schedule_route_block_factor: int = 1,
        element_dtype: str = "bf16",
        fast_math: bool = True,
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        weight_layout: str = "packed",
        scale_format: str = "e4m3_k16",
        w13_layout: str = "w13",
        trellis_bits: int = 3,
        trellis_codebook: str = LUT_E4M3,
        fc1_trellis_pair_kind: str | None = None,
        fc2_trellis_pair_kind: str | None = None,
        direct_topk_routes: bool = False,
        use_expert_map: bool = False,
        tc_decode_fused_sum: bool = False,
        prefill_fused_sum_fp32: bool = False,
        tc_zero_output: bool = True,
        collect_activation_amax: bool = False,
        schedule_whole_tiles: bool = False,
        intermediate_rotation: bool = False,
        full_rotation: bool = False,
        intermediate_hadamard: bool = False,
        rotation_input_dtype: str = "fp16",
        broadcast_suh: bool = False,
        pipeline_stages: int | None = None,
        skip_empty_m_blocks: bool | None = None,
        trellis_decode_table: str = "auto",
        small_m_occupancy: int | None = None,
        prq2_a4: bool = False,
        prq_w2s: bool = False,
        prq2_a4_static: bool = False,
        prq1: bool = False,
        prq3: bool = False,
        p1_codebook: str = "dual32",
    ):
        activation = normalize_moe_activation(activation)
        is_gated = validate_activation(activation)
        swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_activation_swiglu_params(
            activation,
            swiglu_limit,
            swiglu_alpha,
            swiglu_beta,
        )
        if weight_layout not in _WEIGHT_LAYOUTS:
            raise ValueError(f"unsupported W4A16 weight_layout {weight_layout!r}")
        scale_format = _normalize_scale_format(scale_format)
        if weight_layout == "modelopt":
            if w13_layout not in _MODEL_OPT_W13_LAYOUTS:
                raise ValueError(f"unsupported W4A16 w13_layout {w13_layout!r}")
        elif weight_layout == "trellis_t256":
            if w13_layout not in _TRELLIS256_W13_LAYOUTS:
                raise ValueError(f"unsupported trellis_t256 w13_layout {w13_layout!r}")
        else:
            w13_layout = "packed"
        self.tc_decode_fused_sum = bool(tc_decode_fused_sum)
        self.prefill_fused_sum_fp32 = bool(prefill_fused_sum_fp32)
        if self.tc_decode_fused_sum and self.prefill_fused_sum_fp32:
            raise ValueError(
                "TC-decode and large-M FP32 route reduction are mutually exclusive"
            )
        # When two TC-decode launches share one pre-zeroed output, only the
        # first must zero it. Default True preserves single-launch behavior.
        self.tc_zero_output = bool(tc_zero_output)
        self.collect_activation_amax = bool(collect_activation_amax)
        if self.collect_activation_amax and bool(direct_topk_routes):
            raise ValueError("activation amax collection requires route-packed W4A16")
        if self.collect_activation_amax and (
            self.tc_decode_fused_sum or self.prefill_fused_sum_fp32
        ):
            raise ValueError(
                "activation amax collection is incompatible with fused route reduction"
            )
        if self.tc_decode_fused_sum and not bool(direct_topk_routes):
            raise ValueError("tc_decode_fused_sum requires direct_topk_routes")
        if self.tc_decode_fused_sum and element_dtype != "bf16":
            raise ValueError("tc_decode_fused_sum currently requires bf16 activations")
        if self.prefill_fused_sum_fp32 and element_dtype != "bf16":
            raise ValueError("prefill_fused_sum_fp32 requires bf16 activations")
        if self.prefill_fused_sum_fp32 and int(size_m) <= _TC_DECODE_MAX_M:
            raise ValueError(
                "prefill_fused_sum_fp32 requires a token capacity above the decode range"
            )
        fc1_cols = int(intermediate_size) * (2 if is_gated else 1)
        routed_rows = int(size_m) * int(top_k)
        self.size_m = int(size_m)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.fc1_cols = int(fc1_cols)
        self.num_experts = int(num_experts)
        # Compact tier expert counts are artifact data, not launch geometry.
        # Keep the exact count in the plan/result metadata, but exclude it from
        # code specialization for the packed MXFP4 and EXL3 serving layouts.
        # All E-sized tensor views are reconstructed from a runtime scalar at
        # the launch boundary.
        self.dynamic_num_experts = weight_layout in {
            "packed",
            "trellis_t256",
            "iq2_xs",
            "iq2_xxs",
            "q8_0",
            "prq2",
        }
        self.top_k = int(top_k)
        self.moe_block_size = int(moe_block_size)
        # Stripe split-K spreads each mn-tile's K range across many CTAs for
        # decode-heavy small-M phases. It is incompatible with whole-tile
        # scheduling and grouped FC2 route subtiles.
        self.small_m_splitk = (
            weight_layout in _COMPACT_BLOCK_LAYOUTS and moe_block_size == 8
        ) or _w4a16_small_m_splitk_enabled()
        if self.small_m_splitk:
            schedule_whole_tiles = False
            fc2_schedule_route_block_factor = 1
        self.fc2_moe_block_size = int(
            moe_block_size if fc2_moe_block_size is None else fc2_moe_block_size
        )
        self.fc2_schedule_route_block_factor = int(fc2_schedule_route_block_factor)
        if (
            self.fc2_moe_block_size not in _ALLOWED_ROUTED_SIZES
            or self.moe_block_size % self.fc2_moe_block_size != 0
        ):
            raise ValueError(
                "FC2 route subtile must be an allowed divisor of the packed "
                f"route block: packed={self.moe_block_size}, "
                f"fc2={self.fc2_moe_block_size}"
            )
        expected_fc2_schedule_factor = self.moe_block_size // self.fc2_moe_block_size
        if (
            self.fc2_schedule_route_block_factor < 1
            or expected_fc2_schedule_factor % self.fc2_schedule_route_block_factor != 0
        ):
            raise ValueError(
                "FC2 schedule factor must divide one packed route block: "
                f"factor={self.fc2_schedule_route_block_factor}, "
                f"maximum={expected_fc2_schedule_factor}"
            )
        self.activation = activation
        self.activation_is_gated = is_gated
        # PRQ2 A4 gated: FC1 pairs gate/up columns in one tile and quantizes
        # SiLU(gate) * up in its epilogue (no activation phase).
        self.prq2_a4_gated = bool(prq2_a4) and is_gated
        if bool(prq2_a4) and (
            activation not in ("relu2", "silu", GELU_TANH)
            or swiglu_limit is not None
            or swiglu_alpha not in (None, 1.0)
            or swiglu_beta not in (None, 0.0)
        ):
            raise ValueError(
                "PRQ2 A4 supports ReLU2, plain SiLU and GELU-tanh "
                "(no SwiGLU limit or alpha/beta)"
            )
        self.activation_is_situ = activation == SITU
        self.activation_is_swigluoai = activation == SWIGLUOAI_UNINTERLEAVE
        self.activation_is_gelu_tanh = activation == GELU_TANH
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else swiglu_limit
        self.swiglu_alpha = float(swiglu_alpha)
        self.swiglu_beta = float(swiglu_beta)
        self.weight_layout = weight_layout
        self.trellis_bits = int(trellis_bits)
        self.trellis_codebook = str(trellis_codebook).lower()
        if self.weight_layout == "trellis_t256":
            if self.trellis_codebook not in _TRELLIS256_CODEBOOKS:
                raise ValueError(
                    "trellis_t256 codebook must be one of "
                    f"{sorted(_TRELLIS256_CODEBOOKS)}, got {self.trellis_codebook!r}"
                )
        self.fc1_trellis_pair_kind = (
            None
            if fc1_trellis_pair_kind is None
            else str(fc1_trellis_pair_kind).upper()
        )
        self.fc2_trellis_pair_kind = (
            None
            if fc2_trellis_pair_kind is None
            else str(fc2_trellis_pair_kind).upper()
        )
        if (self.fc1_trellis_pair_kind is None) != (self.fc2_trellis_pair_kind is None):
            raise ValueError(
                "fused trellis pair weights require both FC1 and FC2 pair kinds"
            )
        if self.fc1_trellis_pair_kind is not None:
            if weight_layout != "trellis_t256":
                raise ValueError("fused trellis pairs require trellis_t256 weights")
            if self.trellis_bits != 3:
                raise ValueError(
                    "fused trellis pairs require the trellis_bits=3 base specialization"
                )
            dynamic_kinds = {"PDYNAMIC", "P33_P43"}
            static_kinds = {"P24", "P33", "P43", "P44"}
            if (
                self.fc1_trellis_pair_kind in dynamic_kinds
                or self.fc2_trellis_pair_kind in dynamic_kinds
            ):
                if self.fc1_trellis_pair_kind != self.fc2_trellis_pair_kind:
                    raise ValueError("dynamic fused trellis pair kinds must match")
            elif (
                self.fc1_trellis_pair_kind not in static_kinds
                or self.fc2_trellis_pair_kind not in static_kinds
            ):
                raise ValueError("unsupported static fused trellis pair kind")
        self.scale_format = scale_format
        self.w13_layout = w13_layout
        self.apply_router_weight_on_input = bool(apply_router_weight_on_input)
        self.zero_fc2_output = bool(zero_fc2_output)
        self.element_dtype = element_dtype
        self.is_fp16 = element_dtype == "fp16"
        self.fast_math = bool(fast_math)
        self.direct_topk_routes = bool(direct_topk_routes)
        self.use_expert_map = bool(use_expert_map)
        if self.use_expert_map and not self.direct_topk_routes:
            raise ValueError("use_expert_map requires direct_topk_routes")
        self.schedule_whole_tiles = bool(
            (schedule_whole_tiles or weight_layout == "trellis_t256")
            and not self.small_m_splitk
        )
        self.intermediate_rotation = bool(intermediate_rotation)
        if self.intermediate_rotation:
            if weight_layout != "trellis_t256":
                raise ValueError(
                    "intermediate_rotation is only supported for trellis_t256"
                )
            if (
                not is_gated
                or self.activation_is_swigluoai
                or self.activation_is_gelu_tanh
                or self.has_swiglu_limit
            ):
                raise ValueError(
                    "intermediate_rotation requires unclamped gated silu or situ "
                    "(no swiglu limit/oai)"
                )
            if int(intermediate_size) % 128 != 0:
                raise ValueError(
                    "intermediate_rotation requires intermediate_size % 128 == 0"
                )
        self.full_rotation = bool(full_rotation)
        self.intermediate_hadamard = bool(intermediate_hadamard)
        # suh tables hold one row shared by every expert: index them with a
        # zero expert stride.
        self.broadcast_suh = bool(broadcast_suh)
        self.rotation_input_dtype = str(rotation_input_dtype)
        self.rotation_input_is_fp16 = self.rotation_input_dtype == "fp16"
        if self.full_rotation:
            if not self.intermediate_rotation:
                raise ValueError("full_rotation requires intermediate_rotation")
            if element_dtype != "fp16":
                raise ValueError("full_rotation requires fp16 GEMM operands")
            if self.rotation_input_dtype not in {"bf16", "fp16"}:
                raise ValueError("full_rotation input dtype must be 'bf16' or 'fp16'")
            if self.tc_decode_fused_sum or self.prefill_fused_sum_fp32:
                raise ValueError(
                    "full_rotation is incompatible with fused route reduction"
                )
            if self.apply_router_weight_on_input:
                raise ValueError(
                    "full_rotation applies router weights only in the fp32 top-k sum"
                )
            if int(hidden_size) % 128 != 0:
                raise ValueError("full_rotation requires hidden_size % 128 == 0")
        if self.intermediate_hadamard:
            if not self.full_rotation:
                raise ValueError("intermediate Hadamard requires full rotation")
            if int(hidden_size) % 512 != 0:
                raise ValueError(
                    "intermediate Hadamard requires hidden_size % 512 == 0"
                )
            if int(intermediate_size) % 128 != 0:
                raise ValueError(
                    "intermediate Hadamard requires intermediate_size % 128 == 0"
                )
        self.dual_a = bool(
            self.intermediate_rotation
            and weight_layout == "trellis_t256"
            and w13_layout == "trellis_t256_proj"
        )
        # Gated ModelOpt "w13" rows are up-first ([up, gate]). FC1 keeps that
        # order (no source rotation, so the scale path stays 128-row aligned
        # when I % 128 == 64, e.g. Gemma 4 I 704) and the activation reads the
        # gate from the second half.
        # Native NVFP4 (E4M3 K16) scales only: the E8M0 native preparation
        # rotates its packed scale rows by I, which the weight rotation matches.
        self.fc1_up_first = bool(
            is_gated
            and not self.prq2_a4_gated
            and weight_layout == "modelopt"
            and w13_layout == "w13"
            and _normalize_scale_format(scale_format) == "e4m3_k16"
        )
        fc1_source_n_rotation = (
            int(intermediate_size)
            if is_gated
            and not self.prq2_a4_gated
            and (
                (
                    weight_layout == "modelopt"
                    and w13_layout == "w13"
                    and not self.fc1_up_first
                )
                # Gated PRQ2 A4 planes keep up-first ([up, gate]) FC1 rows (G128,
                # and G32/G16: prq2_r32 / prq2_r16).
                or (
                    weight_layout == "prq2"
                    and _split_prq2_scale_format(scale_format)[0]
                    in (
                        _PRQ2_ROWS_SCALE_FORMAT,
                        _PRQ2_ROWS32_SCALE_FORMAT,
                        _PRQ2_ROWS16_SCALE_FORMAT,
                    )
                )
            )
            else 0
        )
        self.fc1 = W4A16GemmKernel(
            size_m=size_m,
            size_n=fc1_cols,
            size_k=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            mul_topk_weights=bool(apply_router_weight_on_input),
            tile_n=fc1_tile_n,
            tile_k=fc1_tile_k,
            moe_block_size=moe_block_size,
            max_m_blocks=max_m_blocks,
            element_dtype=element_dtype,
            epilogue_activation=(
                (GELU_TANH if self.activation_is_gelu_tanh else "silu")
                if self.prq2_a4_gated
                else None
                if is_gated
                else "relu2"
            ),
            weight_layout=weight_layout,
            scale_format=_split_prq2_scale_format(scale_format)[0],
            w13_layout=w13_layout,
            trellis_bits=self.trellis_bits,
            trellis_codebook=self.trellis_codebook,
            trellis_pair_kind=self.fc1_trellis_pair_kind,
            trellis_rate_axis=("n" if self.fc1_trellis_pair_kind is not None else None),
            source_n_rotation=fc1_source_n_rotation,
            single_token_route_fast_path=(
                size_m == 1 and not self.direct_topk_routes and not prq2_a4
            ),
            direct_topk_routes=self.direct_topk_routes,
            dual_a=self.dual_a,
            route_major_a=self.full_rotation,
            schedule_whole_tiles=self.schedule_whole_tiles,
            dynamic_num_experts=self.dynamic_num_experts,
            pipeline_stages=pipeline_stages,
            skip_empty_m_blocks=skip_empty_m_blocks,
            small_m_occupancy=small_m_occupancy,
            prq2_a4=prq2_a4,
            prq_w2s=prq_w2s,
            prq2_a4_static=prq2_a4_static,
            activation_fast_math=bool(fast_math),
            prq2_a4_signal=bool(prq2_a4),
            prq1=prq1,
            prq3=prq3,
            p1_codebook=p1_codebook,
        )
        self.fc2 = W4A16GemmKernel(
            size_m=routed_rows,
            size_n=hidden_size,
            size_k=intermediate_size,
            num_experts=num_experts,
            top_k=1,
            mul_topk_weights=(
                not bool(apply_router_weight_on_input) and not self.full_rotation
            ),
            tile_n=fc2_tile_n,
            tile_k=fc2_tile_k,
            moe_block_size=self.fc2_moe_block_size,
            max_m_blocks=(
                max_m_blocks * self.moe_block_size // self.fc2_moe_block_size
            ),
            element_dtype=element_dtype,
            weight_layout=weight_layout,
            scale_format=_split_prq2_scale_format(scale_format)[1],
            w13_layout=("packed" if weight_layout == "trellis_t256" else w13_layout),
            trellis_bits=self.trellis_bits,
            trellis_codebook=self.trellis_codebook,
            trellis_pair_kind=self.fc2_trellis_pair_kind,
            trellis_rate_axis=("k" if self.fc2_trellis_pair_kind is not None else None),
            single_token_route_fast_path=(
                size_m == 1 and not self.direct_topk_routes and not prq2_a4
            ),
            direct_topk_routes=self.direct_topk_routes,
            fused_topk_sum=(
                (
                    self.tc_decode_fused_sum
                    and weight_layout not in _COMPACT_BLOCK_LAYOUTS
                )
                or self.prefill_fused_sum_fp32
            ),
            fused_sum_fp32=self.prefill_fused_sum_fp32,
            fused_sum_topk=int(top_k),
            schedule_whole_tiles=self.schedule_whole_tiles,
            dynamic_num_experts=self.dynamic_num_experts,
            schedule_route_block_factor=self.fc2_schedule_route_block_factor,
            pipeline_stages=pipeline_stages,
            skip_empty_m_blocks=skip_empty_m_blocks,
            small_m_occupancy=small_m_occupancy,
            prq2_a4=prq2_a4,
            prq_w2s=prq_w2s,
            prq2_a4_static=prq2_a4_static,
            prq2_a4_wait_tiles=(fc1_cols // fc1_tile_n) if prq2_a4 else 0,
            prq1=prq1,
            prq3=prq3,
            p1_codebook=p1_codebook,
        )
        self.cta_threads = max(self.fc1.cta_threads, self.fc2.cta_threads)
        if self.fc1.cta_threads != self.fc2.cta_threads:
            raise ValueError(
                "fused W4A16 kernel expects matching FC1/FC2 thread counts"
            )
        self.sms = self.fc1.sms
        self.blocks_per_sm = min(self.fc1.blocks_per_sm, self.fc2.blocks_per_sm)
        self.shared_words = max(self.fc1.shared_words, self.fc2.shared_words)
        self.iq2_lut_bytes = (
            block_codec(weight_layout).lut_bytes(selectors=True)
            if weight_layout in BLOCK_CODECS
            else 0
        )
        if self.fc1.prq2_a4_seq and self.fc1.prq2_a4_signal:
            # One 16-byte slot past both phases' regions: FC1's pending readiness block.
            self.fc1.prq2_a4_pending_smem_off = self.shared_words * 4
            self.fc2.prq2_a4_pending_smem_off = self.shared_words * 4
            self.shared_words += 4
            # SM12x: per-SM shared memory = opt-in block limit + 1 KiB; each CTA
            # also reserves 1 KiB. The cooperative grid needs blocks_per_sm CTAs.
            if self.blocks_per_sm * (self.shared_words * 4 + 1024) > (
                int(self.fc1.max_shared_mem) + 1024
            ):
                raise ValueError("PRQ2 A4 readiness slot would reduce resident CTAs")
        self.iq2_xs_lut_off = self.shared_words * 4
        if self.weight_layout in IQ2_CODECS:
            self.shared_words += self.iq2_lut_bytes // 4
            self.fc1.iq2_xs_smem_lut = True
            self.fc2.iq2_xs_smem_lut = True
        if trellis_decode_table not in {"auto", "compact", "full"}:
            raise ValueError("trellis decode table must be auto, compact, or full")
        # Only the t256 layout reads the LUT ABI slot as the E4M3 value table
        # (see the launcher). Other layouts pass a different table there (the
        # 2 KB IQ2_XXS selectors) or an unrelated pointer, so staging the 4 KB
        # value table from it would read past the end of that buffer.
        compact_smem = (
            self.weight_layout == "trellis_t256"
            and self.trellis_codebook == LUT_E4M3
            and _lut_e4m3_smem_enabled()
            # PRQ2 A4 never reads the E4M3 value table; at M16 route blocks
            # its 4 KiB would leave room for one CTA per SM only.
            and not (bool(prq2_a4) and self.moe_block_size == 16)
        )
        lut_offset = (self.shared_words * 4 + 15) // 16 * 16
        # The cooperative grid must retain its occupancy contract. A direct
        # table is eligible only when it fits without reducing resident CTAs.
        direct_eligible = (
            self.weight_layout == "trellis_t256"
            and self.trellis_codebook == LUT_E4M3
            and self.intermediate_hadamard
            and self.trellis_bits == 2
            and self.fc1_trellis_pair_kind is None
            and self.fc2_trellis_pair_kind is None
            and self.blocks_per_sm == 1
            and lut_offset + 65536 <= self.fc1.max_shared_mem
        )
        if trellis_decode_table == "full" and not direct_eligible:
            raise ValueError(
                "full trellis decode table is incompatible with the planned kernel geometry"
            )
        self.trellis_direct_lut = direct_eligible and (
            trellis_decode_table == "full"
            or (trellis_decode_table == "auto" and compact_smem and size_m <= 16)
        )
        self.fc1.trellis_direct_lut = self.trellis_direct_lut
        self.fc2.trellis_direct_lut = self.trellis_direct_lut
        self.lut_e4m3_smem = compact_smem or self.trellis_direct_lut
        self.trellis_lut_smem_bytes = (
            65536 if self.trellis_direct_lut else _LUT_E4M3_SMEM_REGION_BYTES
        )
        self.lut_e4m3_smem_off = 0
        if self.lut_e4m3_smem:
            self.lut_e4m3_smem_off = (self.shared_words * 4 + 15) // 16 * 16
            self.shared_words = (
                self.lut_e4m3_smem_off + self.trellis_lut_smem_bytes
            ) // 4
            if self.shared_words * 4 > self.fc1.max_shared_mem:
                raise ValueError(
                    f"full trellis decode table requires {self.shared_words * 4} bytes"
                )
            self.fc1.lut_e4m3_smem = True
            self.fc2.lut_e4m3_smem = True
        self.barrier_count_off = self.sms * 4
        self.barrier_sense_off = self.sms * 4 + 1

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            self.hidden_size,
            self.intermediate_size,
            self.fc1_cols,
            None if self.dynamic_num_experts else self.num_experts,
            self.dynamic_num_experts,
            self.top_k,
            self.activation,
            self.activation_is_gated,
            self.activation_is_situ,
            self.activation_is_swigluoai,
            self.has_swiglu_limit,
            self.swiglu_limit,
            self.swiglu_alpha,
            self.swiglu_beta,
            self.weight_layout,
            self.trellis_bits,
            self.trellis_codebook,
            self.fc1_trellis_pair_kind,
            self.fc2_trellis_pair_kind,
            self.scale_format,
            self.apply_router_weight_on_input,
            self.zero_fc2_output,
            self.element_dtype,
            self.fast_math,
            self.direct_topk_routes,
            self.use_expert_map,
            self.tc_zero_output,
            self.collect_activation_amax,
            self.intermediate_rotation,
            self.dual_a,
            self.full_rotation,
            self.intermediate_hadamard,
            self.broadcast_suh,
            self.rotation_input_dtype,
            self.lut_e4m3_smem,
            self.trellis_direct_lut,
            self.small_m_splitk,
            self.fc1.__cache_key__,
            self.fc2.__cache_key__,
            self.cta_threads,
            self.sms,
            self.shared_words,
            self.blocks_per_sm,
        )

    @cute.jit
    def _cast_elem(self, x: cutlass.Float32):
        if cutlass.const_expr(self.is_fp16):
            return cutlass.Float16(x)
        return cutlass.BFloat16(x)

    @cute.jit
    def _clamp_swiglu_inputs(
        self,
        gate: cutlass.Float32,
        up: cutlass.Float32,
    ):
        if cutlass.const_expr(self.has_swiglu_limit):
            limit = cutlass.Float32(self.swiglu_limit)
            neg_limit = cutlass.Float32(-self.swiglu_limit)
            if gate > limit:
                gate = limit
            if up > limit:
                up = limit
            if up < neg_limit:
                up = neg_limit
        return gate, up

    @cute.jit
    def _emit_expert_map_tile(
        self,
        is_fc1: cutlass.Constexpr,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        b_i32_flat: cute.Tensor,
        c_bf16_flat: cute.Tensor,
        scales_i32_flat: cute.Tensor,
        global_scale: cute.Tensor,
        global_topk_ids_i32_flat: cute.Tensor,
        expert_map_i32_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        trellis_lut_addr: Int64,
        smem_base: Int32,
        tid: Int32,
        active_size_m: Int32,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        route_block_idx: Int32,
        output_n_tile: Int32,
        reduce_k_tile: Int32,
        reduce_tile_count: Int32,
        reduce_slice_count: Int32,
        reduce_slice_idx: Int32,
        lock_slot: Int32,
    ):
        # Direct decode keeps the router's global ids in route-major order.
        # Resolve the compact weight row at the point of use, and reject both
        # invalid global ids and unmapped (-1) entries before any weight access.
        global_expert = global_topk_ids_i32_flat[route_block_idx].to(Int32)
        local_expert = Int32(-1)
        if global_expert >= Int32(0) and global_expert < route_num_experts:
            local_expert = expert_map_i32_flat[global_expert].to(Int32)
        if local_expert >= Int32(0) and local_expert < weight_num_experts:
            if cutlass.const_expr(is_fc1):
                self.fc1._run_tile(
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    b_i32_flat,
                    c_bf16_flat,
                    scales_i32_flat,
                    global_scale,
                    global_topk_ids_i32_flat,
                    topk_weights_flat,
                    c_tmp_f32_flat,
                    locks_i32_flat,
                    trellis_lut_addr,
                    smem_base,
                    tid,
                    route_block_idx,
                    local_expert,
                    output_n_tile,
                    reduce_k_tile,
                    reduce_tile_count,
                    reduce_slice_count,
                    reduce_slice_idx,
                    lock_slot,
                    active_size_m,
                )
            else:
                self.fc2._run_tile(
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    b_i32_flat,
                    c_bf16_flat,
                    scales_i32_flat,
                    global_scale,
                    global_topk_ids_i32_flat,
                    topk_weights_flat,
                    c_tmp_f32_flat,
                    locks_i32_flat,
                    trellis_lut_addr,
                    smem_base,
                    tid,
                    route_block_idx,
                    local_expert,
                    output_n_tile,
                    reduce_k_tile,
                    reduce_tile_count,
                    reduce_slice_count,
                    reduce_slice_idx,
                    lock_slot,
                    active_size_m,
                )

    @cute.jit
    def __call__(
        self,
        a_bf16_ptr: cute.Pointer,
        a_alt_bf16_ptr: cute.Pointer,
        rotation_input_ptr: cute.Pointer,
        w13_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w13_elements: cutlass.Int64,
        w2_elements: cutlass.Int64,
        fc1_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        fc2_bf16_flat: cute.Tensor,
        w13_scales_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        w13_global_scale_ptr: cute.Pointer,
        w2_global_scale_ptr: cute.Pointer,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        activation_amax_flat: cute.Tensor,
        layer_idx: cutlass.Int32,
        topk_weights_ptr: cute.Pointer,
        fc1_c_tmp_f32_flat: cute.Tensor,
        fc2_c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        rot_scales_ptr: cute.Pointer,
        suh_gate_ptr: cute.Pointer,
        suh_up_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer,
        fc1_trellis_lut_ptr: cute.Pointer,
        fc2_trellis_lut_ptr: cute.Pointer,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        expert_count = Int64(weight_num_experts)
        w13_i32_flat = cute.make_tensor(
            w13_ptr,
            layout=cute.make_layout((Int64(w13_elements),), stride=(1,)),
        )
        w2_i32_flat = cute.make_tensor(
            w2_ptr,
            layout=cute.make_layout((Int64(w2_elements),), stride=(1,)),
        )
        w13_metadata_elements = expert_count * Int64(
            self.fc1.size_k
            // self.fc1.block_k
            * self.fc1.size_n
            * self.fc1.block_metadata_bytes
            // 4
        )
        w2_metadata_elements = expert_count * Int64(
            self.fc2.size_k
            // self.fc2.block_k
            * self.fc2.size_n
            * self.fc2.block_metadata_bytes
            // 4
        )
        if cutlass.const_expr(not self.fc1.weight_layout_block):
            w13_metadata_elements = (
                expert_count
                if cutlass.const_expr(self.fc1.trellis_pair_compact_offsets)
                else expert_count
                * Int64(self.fc1.scale_k_groups)
                * Int64(self.fc1.scale_size_n // 4)
            )
        if cutlass.const_expr(not self.fc2.weight_layout_block):
            w2_metadata_elements = (
                expert_count
                if cutlass.const_expr(self.fc2.trellis_pair_compact_offsets)
                else expert_count
                * Int64(self.fc2.scale_k_groups)
                * Int64(self.fc2.scale_size_n // 4)
            )
        if cutlass.const_expr(self.fc1.native_nvfp4_scales):
            w13_metadata_elements = expert_count * Int64(
                _covering_count(self.fc1.size_n, 128)
                * 128
                * _covering_count(self.fc1.size_k // 16, 4)
            )
            w2_metadata_elements = expert_count * Int64(
                _covering_count(self.fc2.size_n, 128)
                * 128
                * _covering_count(self.fc2.size_k // 16, 4)
            )
        w13_scales_i32_flat = cute.make_tensor(
            w13_scales_ptr,
            layout=cute.make_layout((w13_metadata_elements,), stride=(1,)),
        )
        w2_scales_i32_flat = cute.make_tensor(
            w2_scales_ptr,
            layout=cute.make_layout((w2_metadata_elements,), stride=(1,)),
        )
        w13_global_scale = cute.make_tensor(
            w13_global_scale_ptr,
            layout=cute.make_layout((expert_count,), stride=(1,)),
        )
        w2_global_scale = cute.make_tensor(
            w2_global_scale_ptr,
            layout=cute.make_layout((expert_count,), stride=(1,)),
        )
        rot_rows = Int64(active_m) * Int64(self.top_k)
        if cutlass.const_expr(self.full_rotation):
            rot_rows = expert_count
        rot_width = 3 * self.intermediate_size
        if cutlass.const_expr(self.intermediate_hadamard):
            rot_width = 6 * self.intermediate_size
        rot_scales_flat = cute.make_tensor(
            rot_scales_ptr,
            layout=cute.make_layout(
                (rot_rows * Int64(rot_width),),
                stride=(1,),
            ),
        )
        suh_rows = expert_count
        if cutlass.const_expr(self.broadcast_suh):
            suh_rows = Int64(1)
        suh_gate_flat = cute.make_tensor(
            suh_gate_ptr,
            layout=cute.make_layout(
                (suh_rows * Int64(self.hidden_size),),
                stride=(1,),
            ),
        )
        suh_up_flat = cute.make_tensor(
            suh_up_ptr,
            layout=cute.make_layout(
                (suh_rows * Int64(self.hidden_size),),
                stride=(1,),
            ),
        )
        a_rows = Int64(active_m)
        if cutlass.const_expr(self.full_rotation):
            a_rows = Int64(active_m) * Int64(self.top_k)
        a_bf16_flat = cute.make_tensor(
            a_bf16_ptr,
            layout=cute.make_layout((a_rows * Int64(self.hidden_size),), stride=(1,)),
        )
        a_alt_bf16_flat = cute.make_tensor(
            a_alt_bf16_ptr,
            layout=cute.make_layout((a_rows * Int64(self.hidden_size),), stride=(1,)),
        )
        rotation_input_flat = cute.make_tensor(
            rotation_input_ptr,
            layout=cute.make_layout(
                (Int64(active_m) * Int64(self.hidden_size),), stride=(1,)
            ),
        )
        topk_weights_flat = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout(
                (Int64(active_m) * Int64(self.top_k),), stride=(1,)
            ),
        )
        expert_map_flat = cute.make_tensor(
            expert_map_ptr,
            layout=cute.make_layout(
                (Int64(route_num_experts) + Int64(1),), stride=(1,)
            ),
        )
        fc1_trellis_lut_flat = cute.make_tensor(
            fc1_trellis_lut_ptr,
            layout=cute.make_layout(
                (Int64(_LUT_E4M3_VALUE_TABLE_ENTRIES),), stride=(1,)
            ),
        )
        fc2_trellis_lut_flat = cute.make_tensor(
            fc2_trellis_lut_ptr,
            layout=cute.make_layout(
                (Int64(_LUT_E4M3_VALUE_TABLE_ENTRIES),), stride=(1,)
            ),
        )
        grid = (grid_x, 1, 1)
        self.kernel(
            a_bf16_flat,
            a_alt_bf16_flat,
            rotation_input_flat,
            w13_i32_flat,
            w2_i32_flat,
            fc1_bf16_flat,
            activated_bf16_flat,
            fc2_bf16_flat,
            w13_scales_i32_flat,
            w2_scales_i32_flat,
            w13_global_scale,
            w2_global_scale,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            activation_amax_flat,
            layer_idx,
            topk_weights_flat,
            fc1_c_tmp_f32_flat,
            fc2_c_tmp_f32_flat,
            locks_i32_flat,
            rot_scales_flat,
            suh_gate_flat,
            suh_up_flat,
            expert_map_flat,
            fc1_trellis_lut_flat,
            fc2_trellis_lut_flat,
            weight_num_experts,
            route_num_experts,
            active_m,
        ).launch(
            grid=grid,
            block=[self.cta_threads, 1, 1],
            min_blocks_per_mp=self.blocks_per_sm,
            # The fused body crosses software all-CTA barriers between FC1,
            # activation, and FC2. Require whole-grid admission so unrelated
            # work cannot occupy an SM while resident CTAs wait for peers that
            # have not been scheduled yet.
            cooperative=True,
            # Occupancy uses the full SMEM budget. CUTLASS's automatic carveout
            # omits the per-CTA reservation: two 32 KiB Q8_0 CTAs request a
            # 64 KiB carveout but cannot both reside there, rejecting the
            # cooperative launch. Match the budget used by the launch planner.
            preferred_smem_carveout=100 if self.fc1.weight_layout_block else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        rotation_input_flat: cute.Tensor,
        w13_i32_flat: cute.Tensor,
        w2_i32_flat: cute.Tensor,
        fc1_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        fc2_bf16_flat: cute.Tensor,
        w13_scales_i32_flat: cute.Tensor,
        w2_scales_i32_flat: cute.Tensor,
        w13_global_scale: cute.Tensor,
        w2_global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        activation_amax_flat: cute.Tensor,
        layer_idx: cutlass.Int32,
        topk_weights_flat: cute.Tensor,
        fc1_c_tmp_f32_flat: cute.Tensor,
        fc2_c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        rot_scales_flat: cute.Tensor,
        suh_gate_flat: cute.Tensor,
        suh_up_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        fc1_trellis_lut_flat: cute.Tensor,
        fc2_trellis_lut_flat: cute.Tensor,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x_raw, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid_x = Int32(grid_x_raw)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        fc1_trellis_lut_addr = get_ptr_as_int64(fc1_trellis_lut_flat, Int32(0))
        fc2_trellis_lut_addr = get_ptr_as_int64(fc2_trellis_lut_flat, Int32(0))

        # The LUT ABI slot carries the shared byte offset for either the
        # compact value table or the complete 2-bit direct table.
        fc1_phase_lut_addr = fc1_trellis_lut_addr
        fc2_phase_lut_addr = fc2_trellis_lut_addr
        if cutlass.const_expr(self.weight_layout in IQ2_CODECS):
            for i in cutlass.range_constexpr(
                _covering_count(self.iq2_lut_bytes // 16, self.cta_threads)
            ):
                chunk = Int32(i * self.cta_threads) + tid
                if chunk < Int32(self.iq2_lut_bytes // 16):
                    cp_async4_shared_global(
                        smem_base + Int32(self.iq2_xs_lut_off) + chunk * Int32(16),
                        fc1_trellis_lut_addr + Int64(chunk) * Int64(16),
                    )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            table_addr = Int64(smem_base + Int32(self.iq2_xs_lut_off))
            fc1_phase_lut_addr = table_addr
            fc2_phase_lut_addr = table_addr
        if cutlass.const_expr(self.lut_e4m3_smem):
            self._lut_smem_copy(
                fc1_trellis_lut_addr,
                smem_base + Int32(self.lut_e4m3_smem_off),
                self.trellis_lut_smem_bytes,
                tid,
            )
            cute.arch.sync_threads()
            table_addr = Int64(smem_base + Int32(self.lut_e4m3_smem_off))
            fc1_phase_lut_addr = table_addr
            fc2_phase_lut_addr = table_addr

        fc1_emit_tile = None
        fc2_emit_tile = None
        if cutlass.const_expr(self.use_expert_map):
            fc1_emit_tile = partial(
                self._emit_expert_map_tile,
                True,
                a_bf16_flat,
                a_alt_bf16_flat,
                w13_i32_flat,
                fc1_bf16_flat
                if cutlass.const_expr(self.activation_is_gated)
                else activated_bf16_flat,
                w13_scales_i32_flat,
                w13_global_scale,
                packed_route_indices,
                expert_map_flat,
                topk_weights_flat,
                fc1_c_tmp_f32_flat,
                locks_i32_flat,
                fc1_phase_lut_addr,
                smem_base,
                tid,
                active_m,
                weight_num_experts,
                route_num_experts,
            )
            fc2_emit_tile = partial(
                self._emit_expert_map_tile,
                False,
                activated_bf16_flat,
                activated_bf16_flat,
                w2_i32_flat,
                (
                    fc1_bf16_flat
                    if cutlass.const_expr(
                        self.tc_decode_fused_sum
                        and self.weight_layout in _COMPACT_BLOCK_LAYOUTS
                    )
                    else fc2_bf16_flat
                ),
                w2_scales_i32_flat,
                w2_global_scale,
                packed_route_indices,
                expert_map_flat,
                topk_weights_flat,
                fc2_c_tmp_f32_flat,
                locks_i32_flat,
                fc2_phase_lut_addr,
                smem_base,
                tid,
                active_m * Int32(self.top_k),
                weight_num_experts,
                route_num_experts,
            )
        self._moe_body(
            a_bf16_flat,
            a_alt_bf16_flat,
            rotation_input_flat,
            w13_i32_flat,
            w2_i32_flat,
            fc1_bf16_flat,
            activated_bf16_flat,
            fc2_bf16_flat,
            w13_scales_i32_flat,
            w2_scales_i32_flat,
            w13_global_scale,
            w2_global_scale,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            activation_amax_flat,
            layer_idx,
            topk_weights_flat,
            fc1_c_tmp_f32_flat,
            fc2_c_tmp_f32_flat,
            locks_i32_flat,
            rot_scales_flat,
            suh_gate_flat,
            suh_up_flat,
            expert_map_flat,
            fc1_trellis_lut_addr,
            fc2_trellis_lut_addr,
            weight_num_experts,
            route_num_experts,
            smem_base,
            tid,
            cta,
            grid_x,
            active_m,
            fc1_emit_tile,
            fc2_emit_tile,
        )

    @cute.jit
    def _moe_body(
        self,
        a_bf16_flat: cute.Tensor,
        a_alt_bf16_flat: cute.Tensor,
        rotation_input_flat: cute.Tensor,
        w13_i32_flat: cute.Tensor,
        w2_i32_flat: cute.Tensor,
        fc1_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        fc2_bf16_flat: cute.Tensor,
        w13_scales_i32_flat: cute.Tensor,
        w2_scales_i32_flat: cute.Tensor,
        w13_global_scale: cute.Tensor,
        w2_global_scale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        activation_amax_flat: cute.Tensor,
        layer_idx: cutlass.Int32,
        topk_weights_flat: cute.Tensor,
        fc1_c_tmp_f32_flat: cute.Tensor,
        fc2_c_tmp_f32_flat: cute.Tensor,
        locks_i32_flat: cute.Tensor,
        rot_scales_flat: cute.Tensor,
        suh_gate_flat: cute.Tensor,
        suh_up_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        fc1_trellis_lut_addr: Int64,
        fc2_trellis_lut_addr: Int64,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        smem_base: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
        fc1_emit_tile: cutlass.Constexpr = None,
        fc2_emit_tile: cutlass.Constexpr = None,
    ):
        # Phase assembly shared by the single-tier fused kernel and the hybrid
        # multi-tier entry: FC1, activation, FC2, and optional output reduction,
        # with grid barriers between dependent phases. The emit hooks delegate per-tile expert resolution and
        # dispatch (used by the hybrid route map); None keeps the single-tier
        # resolution inside _run_persistent_gemm.
        expert_bound = None
        if cutlass.const_expr(self.direct_topk_routes and not self.use_expert_map):
            expert_bound = weight_num_experts
        # The trellis LUT parameters carry the raw global address unless the
        # single-tier entry staged the value table in shared memory.
        fc1_phase_lut = fc1_trellis_lut_addr
        fc2_phase_lut = fc2_trellis_lut_addr
        if cutlass.const_expr(self.weight_layout in IQ2_CODECS):
            table_addr = Int64(smem_base + Int32(self.iq2_xs_lut_off))
            fc1_phase_lut = table_addr
            fc2_phase_lut = table_addr
        if cutlass.const_expr(self.lut_e4m3_smem):
            table_addr = Int64(smem_base + Int32(self.lut_e4m3_smem_off))
            fc1_phase_lut = table_addr
            fc2_phase_lut = table_addr
        if cutlass.const_expr(self.full_rotation):
            if cutlass.const_expr(self.intermediate_hadamard):
                self._run_input_rotation_intermediate_hadamard(
                    rotation_input_flat,
                    a_bf16_flat,
                    suh_gate_flat,
                    packed_route_indices,
                    block_expert_ids,
                    packed_route_count,
                    expert_map_flat,
                    weight_num_experts,
                    route_num_experts,
                    tid,
                    cta,
                    grid_x,
                    active_m,
                )
            else:
                self._run_input_rotation(
                    rotation_input_flat,
                    a_bf16_flat,
                    a_alt_bf16_flat,
                    suh_gate_flat,
                    suh_up_flat,
                    packed_route_indices,
                    block_expert_ids,
                    packed_route_count,
                    expert_map_flat,
                    weight_num_experts,
                    route_num_experts,
                    tid,
                    cta,
                    grid_x,
                    active_m,
                )
            self._grid_barrier(locks_i32_flat, tid, grid_x)
        if cutlass.const_expr(
            (
                self.tc_decode_fused_sum
                and self.weight_layout not in _COMPACT_BLOCK_LAYOUTS
            )
            or self.prefill_fused_sum_fp32
        ):
            # FC2 route reduction atomically accumulates into one row per token.
            # Every CTA zeroes a grid-strided slice before FC1. The mandatory
            # post-FC1 grid barrier orders these stores before every FC2 atomic.
            # ``tc_zero_output=False`` is valid only when a paired launch has
            # already zeroed the same output and participates in that barrier.
            if cutlass.const_expr(self.tc_zero_output):
                zidx = cta * Int32(self.cta_threads) + tid
                zstride = grid_x * Int32(self.cta_threads)
                zzero = (
                    cutlass.Float32(0.0)
                    if cutlass.const_expr(self.prefill_fused_sum_fp32)
                    else self._cast_elem(cutlass.Float32(0.0))
                )
                if cutlass.const_expr(self.prefill_fused_sum_fp32):
                    zidx_i64 = Int64(zidx)
                    zstride_i64 = Int64(zstride)
                    ztotal_i64 = Int64(active_m) * Int64(self.hidden_size)
                    while zidx_i64 < ztotal_i64:
                        fc2_bf16_flat[zidx_i64] = zzero
                        zidx_i64 += zstride_i64
                else:
                    ztotal = active_m * Int32(self.hidden_size)
                    while zidx < ztotal:
                        fc2_bf16_flat[zidx] = zzero
                        zidx += zstride

        if cutlass.const_expr(self.fc1.prq2_a4):
            # PRQ2 A4 scratch in FC1's split-K buffer, which the whole-tile A4 FC1
            # does not use: the route-block readiness counters (FC1 -> FC2), then
            # the NVFP4 input rows. FC2 starts per route block while other CTAs
            # still run FC1, so neither may live in a buffer that FC2 writes.
            # Compiled kernels are shared across capacities: place the regions by
            # runtime values only, as the host sizes them (prq2_a4_fc1_scratch_words):
            # the NVFP4 input rows first, then one counter per live route block.
            input_words = (active_m * Int32(self.hidden_size) + Int32(1)) // Int32(2)
            input_q_flat = cute.make_tensor(
                cute.recast_ptr(
                    fc1_c_tmp_f32_flat.iterator, dtype=a_bf16_flat.element_type
                ),
                cute.make_layout((active_m * Int32(self.hidden_size),)),
            )
            route_blocks = (
                packed_route_count[Int32(0)].to(Int32) + Int32(self.moe_block_size - 1)
            ) // Int32(self.moe_block_size)
            ready_flat = cute.make_tensor(
                cute.recast_ptr(
                    fc1_c_tmp_f32_flat.iterator
                    + (input_words + Int32(63)) // Int32(64) * Int32(64),
                    dtype=cutlass.Int32,
                ),
                cute.make_layout((route_blocks + Int32(1),)),
            )
            input_gs = cutlass.Float32(1.0)
            if cutlass.const_expr(self.fc1.prq2_a4_static):
                # Row 2 of the FC1 A4 global block: the static input multiplier.
                input_gs = w13_global_scale[
                    Int32(2) * Int32(w13_global_scale.shape[0])
                ].to(cutlass.Float32)
            self._prq2_a4_quantize_input(
                a_bf16_flat, input_q_flat, tid, cta, grid_x, active_m, input_gs
            )
            zidx = cta * Int32(self.cta_threads) + tid
            while zidx <= route_blocks:  # the counters, then the FC2 tile queue
                ready_flat[zidx] = Int32(0)
                zidx += grid_x * Int32(self.cta_threads)
            # The grid barrier's arrival is a relaxed atomic: publish the zeros and
            # the input rows at GPU scope first.
            threadfence()
            self._grid_barrier(locks_i32_flat, tid, grid_x)
            a_bf16_flat = input_q_flat
            a_alt_bf16_flat = input_q_flat
            fc1_phase_lut = get_ptr_as_int64(ready_flat, Int32(0))
            fc2_phase_lut = fc1_phase_lut
            if cutlass.const_expr(self.fc1.prq2_a4_seq and self.fc1.prq2_a4_signal):
                if tid == Int32(0):
                    st_shared_i32(
                        smem_base + Int32(self.fc1.prq2_a4_pending_smem_off), Int32(0)
                    )
        if cutlass.const_expr(self.activation_is_gated and not self.prq2_a4_gated):
            self.fc1._run_persistent_gemm(
                a_bf16_flat,
                a_alt_bf16_flat,
                w13_i32_flat,
                fc1_bf16_flat,
                w13_scales_i32_flat,
                w13_global_scale,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                topk_weights_flat,
                fc1_c_tmp_f32_flat,
                locks_i32_flat,
                fc1_phase_lut,
                smem_base,
                tid,
                cta,
                grid_x,
                active_m,
                fc1_emit_tile,
                expert_bound,
            )
            self._grid_barrier(locks_i32_flat, tid, grid_x)
            if cutlass.const_expr(self.full_rotation):
                if cutlass.const_expr(self.intermediate_hadamard):
                    self._run_activation_intermediate_hadamard(
                        fc1_bf16_flat,
                        activated_bf16_flat,
                        rot_scales_flat,
                        packed_route_indices,
                        block_expert_ids,
                        packed_route_count,
                        expert_map_flat,
                        weight_num_experts,
                        route_num_experts,
                        tid,
                        cta,
                        grid_x,
                        active_m,
                    )
                else:
                    self._run_activation_compact(
                        fc1_bf16_flat,
                        activated_bf16_flat,
                        rot_scales_flat,
                        packed_route_indices,
                        block_expert_ids,
                        packed_route_count,
                        expert_map_flat,
                        weight_num_experts,
                        route_num_experts,
                        tid,
                        cta,
                        grid_x,
                        active_m,
                    )
            else:
                self._run_activation(
                    fc1_bf16_flat,
                    activated_bf16_flat,
                    rot_scales_flat,
                    tid,
                    cta,
                    grid_x,
                    active_m,
                )
        else:
            self.fc1._run_persistent_gemm(
                a_bf16_flat,
                a_alt_bf16_flat,
                w13_i32_flat,
                activated_bf16_flat,
                w13_scales_i32_flat,
                w13_global_scale,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                topk_weights_flat,
                fc1_c_tmp_f32_flat,
                locks_i32_flat,
                fc1_phase_lut,
                smem_base,
                tid,
                cta,
                grid_x,
                active_m,
                fc1_emit_tile,
                expert_bound,
            )
        if cutlass.const_expr(self.fc1.prq2_a4_seq and self.fc1.prq2_a4_signal):
            # The CTA's last FC1 tile (its stores ended with a drain barrier).
            self.fc1._prq2_a4_release_pending(smem_base, tid, fc1_phase_lut)
        if cutlass.const_expr(not self.fc1.prq2_a4):
            # PRQ2 A4: FC2 tiles wait on route-block readiness instead.
            self._grid_barrier(locks_i32_flat, tid, grid_x)
        if cutlass.const_expr(self.collect_activation_amax):
            self._collect_activation_amax_epilogue(
                a_bf16_flat,
                activated_bf16_flat,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                activation_amax_flat,
                layer_idx,
                smem_base,
                tid,
                cta,
                grid_x,
                active_m,
            )
        if cutlass.const_expr(self.zero_fc2_output and not self.prefill_fused_sum_fp32):
            self._zero_fc2_output(fc2_bf16_flat, tid, cta, grid_x, active_m)
            self._grid_barrier(locks_i32_flat, tid, grid_x)
        fc2_store = fc2_bf16_flat
        if cutlass.const_expr(
            self.tc_decode_fused_sum and self.weight_layout in _COMPACT_BLOCK_LAYOUTS
        ):
            # FC1 storage is reusable after the activation handoff.
            fc2_store = fc1_bf16_flat
        self.fc2._run_persistent_gemm(
            activated_bf16_flat,
            activated_bf16_flat,
            w2_i32_flat,
            fc2_store,
            w2_scales_i32_flat,
            w2_global_scale,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            topk_weights_flat,
            fc2_c_tmp_f32_flat,
            locks_i32_flat,
            fc2_phase_lut,
            smem_base,
            tid,
            cta,
            grid_x,
            active_m * Int32(self.top_k),
            fc2_emit_tile,
            expert_bound,
        )
        if cutlass.const_expr(
            self.tc_decode_fused_sum and self.weight_layout in _COMPACT_BLOCK_LAYOUTS
        ):
            self._grid_barrier(locks_i32_flat, tid, grid_x)
            self._sum_iq2_xs_routes(
                fc1_bf16_flat,
                fc2_bf16_flat,
                packed_route_indices,
                expert_map_flat,
                weight_num_experts,
                route_num_experts,
                tid,
                cta,
                grid_x,
                active_m,
            )

    @cute.jit
    def _prq2_a4_quantize_input(
        self,
        a_bf16_flat,
        out_bf16_flat,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: Int32,
        input_gs: cutlass.Float32,
    ):
        """NVFP4 input rows of PRQ2 A4 (the dynamic front-end arithmetic:
        quantize_block_fp4 with the input multiplier: 1, or the static one).
        Row r, K128 unit u occupies
        bytes [256u, 256u + 72) of row r of the BF16-shaped output: 64 bytes of
        E2M1 codes, then the eight E4M3 K16 scales."""
        blocks_per_row = Int32(self.hidden_size // 16)
        total = active_m * blocks_per_row
        idx = cta * Int32(self.cta_threads) + tid
        stride = grid_x * Int32(self.cta_threads)
        while idx < total:
            row = idx // blocks_per_row
            blk = idx - row * blocks_per_row
            src = Int64(row) * Int64(self.hidden_size) + Int64(blk * Int32(16))
            values = cute.make_rmem_tensor((16,), cutlass.Float32)
            for half in cutlass.range_constexpr(2):
                w0, w1, w2, w3 = ld_global_nc_v4_u32(
                    get_ptr_as_int64(a_bf16_flat, src + Int64(8 * half))
                )
                for i, w in enumerate((w0, w1, w2, w3)):
                    v0, v1 = bfloat2_to_float2_scaled(w, cutlass.Float32(1.0))
                    values[8 * half + 2 * i] = v0
                    values[8 * half + 2 * i + 1] = v1
            amax = fabs_f32(values[0])
            for i in cutlass.range_constexpr(1, 16):
                amax = fmax_f32(amax, fabs_f32(values[i]))
            packed, scale_byte = quantize_block_fp4(values, amax, input_gs)
            unit = Int64(row) * Int64(self.hidden_size) + Int64(
                (blk >> Int32(3)) * Int32(128)
            )
            st_global_u64(
                get_ptr_as_int64(
                    out_bf16_flat, unit + Int64((blk & Int32(7)) * Int32(4))
                ),
                packed,
            )
            st_global_u8(
                get_ptr_as_int64(out_bf16_flat, unit + Int64(32))
                + Int64(blk & Int32(7)),
                scale_byte,
            )
            idx += stride

    @cute.jit
    def _sum_iq2_xs_routes(
        self,
        route_output: cute.Tensor,
        output: cute.Tensor,
        topk_ids: cute.Tensor,
        expert_map: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: Int32,
    ):
        idx = Int64(cta) * Int64(self.cta_threads) + Int64(tid)
        stride = Int64(grid_x) * Int64(self.cta_threads)
        total = Int64(active_m) * Int64(self.hidden_size)
        while idx < total:
            token = idx // Int64(self.hidden_size)
            col = idx % Int64(self.hidden_size)
            value = cutlass.Float32(0.0)
            partials = cute.make_rmem_tensor((4,), cutlass.Float32)
            for group in cutlass.range(self.top_k // 4, unroll=1):
                partials.fill(0.0)
                for j in cutlass.range_constexpr(4):
                    slot = group * Int32(4) + Int32(j)
                    route = token * Int64(self.top_k) + Int64(slot)
                    expert = topk_ids[route].to(Int32)
                    if cutlass.const_expr(self.use_expert_map):
                        global_expert = expert
                        expert = Int32(-1)
                        if (
                            global_expert >= Int32(0)
                            and global_expert < route_num_experts
                        ):
                            expert = expert_map[global_expert].to(Int32)
                    if expert >= Int32(0) and expert < weight_num_experts:
                        offset = route * Int64(self.hidden_size) + col
                        partials[j] = route_output[offset].to(cutlass.Float32)
                for j in cutlass.range_constexpr(4):
                    value += partials[j]
            for slot in cutlass.range_constexpr(self.top_k // 4 * 4, self.top_k):
                route = token * Int64(self.top_k) + Int64(slot)
                expert = topk_ids[route].to(Int32)
                if cutlass.const_expr(self.use_expert_map):
                    global_expert = expert
                    expert = Int32(-1)
                    if global_expert >= Int32(0) and global_expert < route_num_experts:
                        expert = expert_map[global_expert].to(Int32)
                if expert >= Int32(0) and expert < weight_num_experts:
                    offset = route * Int64(self.hidden_size) + col
                    value += route_output[offset].to(cutlass.Float32)
            if cutlass.const_expr(not self.tc_zero_output):
                value += output[idx].to(cutlass.Float32)
            output[idx] = cutlass.BFloat16(value)
            idx += stride

    @cute.jit
    def _lut_smem_copy(
        self,
        src_addr: Int64,
        dst_off: Int32,
        nbytes: cutlass.Constexpr[int],
        tid: Int32,
    ):
        chunks = Int32(int(nbytes) // 16)
        i = tid
        while i < chunks:
            v0, v1, v2, v3 = ld_global_nc_v4_u32(src_addr + Int64(i) * Int64(16))
            st_shared_v4_u32(dst_off + i * Int32(16), v0, v1, v2, v3)
            i += Int32(self.cta_threads)

    @cute.jit
    def _grid_barrier(
        self,
        locks_i32_flat: cute.Tensor,
        tid: Int32,
        grid_x: Int32,
    ):
        cute.arch.sync_threads()
        if tid == Int32(0):
            count_addr = get_ptr_as_int64(locks_i32_flat, Int32(self.barrier_count_off))
            sense_addr = get_ptr_as_int64(locks_i32_flat, Int32(self.barrier_sense_off))
            old_sense = ld_global_acquire_i32(sense_addr)
            old_count = atomic_add_global_i32(count_addr, Int32(1))
            if old_count == grid_x - Int32(1):
                st_global_i32(count_addr, Int32(0))
                threadfence()
                red_add_global_release_i32(sense_addr, Int32(1))
            else:
                sense = old_sense
                while sense == old_sense:
                    sense = ld_global_acquire_i32(sense_addr)
        cute.arch.sync_threads()

    @cute.jit
    def _run_input_rotation(
        self,
        x_input_flat: cute.Tensor,
        a_gate_flat: cute.Tensor,
        a_up_flat: cute.Tensor,
        suh_gate_flat: cute.Tensor,
        suh_up_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_map_flat: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
    ):
        # One warp owns one (packed route, H128 block).  The packed route id is
        # the logical flattened top-k route, so route//top_k is the source token
        # and route is the row in each projection-specific A scratch.  Padding
        # slots carry the live-route sentinel and are skipped.  Both scale
        # multiplies are rounded to fp16 before the existing fp32-register
        # H128 butterfly, and each H128 result is rounded to fp16 on store.
        lane = tid & Int32(31)
        warp_in_cta = tid >> Int32(5)
        warps_per_cta = Int32(self.cta_threads // 32)
        nblk = Int32(self.hidden_size // 128)
        live_routes = active_m * Int32(self.top_k)
        route_count = packed_route_count[Int32(0)].to(Int32)
        if cutlass.const_expr(self.direct_topk_routes):
            route_count = live_routes
        gwarp = cta * warps_per_cta + warp_in_cta
        gw_stride = grid_x * warps_per_cta
        total_units = route_count * nblk
        elem = lane * Int32(4)
        unit = gwarp
        while unit < total_units:
            route_pos = unit // nblk
            blk = unit - route_pos * nblk
            route = packed_route_indices[route_pos].to(Int32)
            expert = block_expert_ids[route_pos // Int32(self.moe_block_size)].to(Int32)
            if cutlass.const_expr(self.direct_topk_routes):
                route = route_pos
                expert = packed_route_indices[route_pos].to(Int32)
                if cutlass.const_expr(self.use_expert_map):
                    global_expert = expert
                    expert = Int32(-1)
                    if global_expert >= Int32(0) and global_expert < route_num_experts:
                        expert = expert_map_flat[global_expert].to(Int32)
            if (
                route >= Int32(0)
                and route < live_routes
                and expert >= Int32(0)
                and expert < weight_num_experts
            ):
                token = route // Int32(self.top_k)
                col0 = blk * Int32(128) + elem
                x_base = token * Int32(self.hidden_size) + col0
                if cutlass.const_expr(self.broadcast_suh):
                    s_base = col0
                else:
                    s_base = expert * Int32(self.hidden_size) + col0
                out_base = route * Int32(self.hidden_size) + col0

                x0 = cutlass.Float16(
                    x_input_flat[x_base + Int32(0)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x1 = cutlass.Float16(
                    x_input_flat[x_base + Int32(1)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x2 = cutlass.Float16(
                    x_input_flat[x_base + Int32(2)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x3 = cutlass.Float16(
                    x_input_flat[x_base + Int32(3)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                sg0 = suh_gate_flat[s_base + Int32(0)].to(cutlass.Float32)
                sg1 = suh_gate_flat[s_base + Int32(1)].to(cutlass.Float32)
                sg2 = suh_gate_flat[s_base + Int32(2)].to(cutlass.Float32)
                sg3 = suh_gate_flat[s_base + Int32(3)].to(cutlass.Float32)
                su0 = suh_up_flat[s_base + Int32(0)].to(cutlass.Float32)
                su1 = suh_up_flat[s_base + Int32(1)].to(cutlass.Float32)
                su2 = suh_up_flat[s_base + Int32(2)].to(cutlass.Float32)
                su3 = suh_up_flat[s_base + Int32(3)].to(cutlass.Float32)

                g0 = cutlass.Float16(x0 * sg0).to(cutlass.Float32)
                g1 = cutlass.Float16(x1 * sg1).to(cutlass.Float32)
                g2 = cutlass.Float16(x2 * sg2).to(cutlass.Float32)
                g3 = cutlass.Float16(x3 * sg3).to(cutlass.Float32)
                u0 = cutlass.Float16(x0 * su0).to(cutlass.Float32)
                u1 = cutlass.Float16(x1 * su1).to(cutlass.Float32)
                u2 = cutlass.Float16(x2 * su2).to(cutlass.Float32)
                u3 = cutlass.Float16(x3 * su3).to(cutlass.Float32)
                gh0, gh1, gh2, gh3 = self._had128_quad(g0, g1, g2, g3, lane)
                uh0, uh1, uh2, uh3 = self._had128_quad(u0, u1, u2, u3, lane)
                a_gate_flat[out_base + Int32(0)] = cutlass.Float16(gh0)
                a_gate_flat[out_base + Int32(1)] = cutlass.Float16(gh1)
                a_gate_flat[out_base + Int32(2)] = cutlass.Float16(gh2)
                a_gate_flat[out_base + Int32(3)] = cutlass.Float16(gh3)
                a_up_flat[out_base + Int32(0)] = cutlass.Float16(uh0)
                a_up_flat[out_base + Int32(1)] = cutlass.Float16(uh1)
                a_up_flat[out_base + Int32(2)] = cutlass.Float16(uh2)
                a_up_flat[out_base + Int32(3)] = cutlass.Float16(uh3)
            unit += gw_stride

    @cute.jit
    def _run_input_rotation_intermediate_hadamard(
        self,
        x_input_flat: cute.Tensor,
        a_shared_flat: cute.Tensor,
        suh_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_map_flat: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
    ):
        """Apply the shared H512 boundary followed by ordinary H128 inputs."""

        lane = tid & Int32(31)
        warp_in_cta = tid >> Int32(5)
        warps_per_cta = Int32(self.cta_threads // 32)
        nblk = Int32(self.hidden_size // 512)
        live_routes = active_m * Int32(self.top_k)
        route_count = packed_route_count[Int32(0)].to(Int32)
        if cutlass.const_expr(self.direct_topk_routes):
            route_count = live_routes
        gwarp = cta * warps_per_cta + warp_in_cta
        gw_stride = grid_x * warps_per_cta
        total_units = route_count * nblk
        elem = lane * Int32(4)
        unit = gwarp
        while unit < total_units:
            route_pos = unit // nblk
            blk = unit - route_pos * nblk
            route = packed_route_indices[route_pos].to(Int32)
            expert = block_expert_ids[route_pos // Int32(self.moe_block_size)].to(Int32)
            if cutlass.const_expr(self.direct_topk_routes):
                route = route_pos
                expert = packed_route_indices[route_pos].to(Int32)
                if cutlass.const_expr(self.use_expert_map):
                    global_expert = expert
                    expert = Int32(-1)
                    if global_expert >= Int32(0) and global_expert < route_num_experts:
                        expert = expert_map_flat[global_expert].to(Int32)
            if (
                route >= Int32(0)
                and route < live_routes
                and expert >= Int32(0)
                and expert < weight_num_experts
            ):
                token = route // Int32(self.top_k)
                col0 = blk * Int32(512) + elem
                x_base = token * Int32(self.hidden_size) + col0

                x00 = cutlass.Float16(
                    x_input_flat[x_base + Int32(0)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x01 = cutlass.Float16(
                    x_input_flat[x_base + Int32(1)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x02 = cutlass.Float16(
                    x_input_flat[x_base + Int32(2)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x03 = cutlass.Float16(
                    x_input_flat[x_base + Int32(3)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x10 = cutlass.Float16(
                    x_input_flat[x_base + Int32(128)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x11 = cutlass.Float16(
                    x_input_flat[x_base + Int32(129)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x12 = cutlass.Float16(
                    x_input_flat[x_base + Int32(130)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x13 = cutlass.Float16(
                    x_input_flat[x_base + Int32(131)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x20 = cutlass.Float16(
                    x_input_flat[x_base + Int32(256)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x21 = cutlass.Float16(
                    x_input_flat[x_base + Int32(257)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x22 = cutlass.Float16(
                    x_input_flat[x_base + Int32(258)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x23 = cutlass.Float16(
                    x_input_flat[x_base + Int32(259)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x30 = cutlass.Float16(
                    x_input_flat[x_base + Int32(384)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x31 = cutlass.Float16(
                    x_input_flat[x_base + Int32(385)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x32 = cutlass.Float16(
                    x_input_flat[x_base + Int32(386)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                x33 = cutlass.Float16(
                    x_input_flat[x_base + Int32(387)].to(cutlass.Float32)
                ).to(cutlass.Float32)

                h00, h01, h02, h03 = self._had128_quad(x00, x01, x02, x03, lane)
                h10, h11, h12, h13 = self._had128_quad(x10, x11, x12, x13, lane)
                h20, h21, h22, h23 = self._had128_quad(x20, x21, x22, x23, lane)
                h30, h31, h32, h33 = self._had128_quad(x30, x31, x32, x33, lane)
                c00, c10, c20, c30 = self._had4_normalized(h00, h10, h20, h30)
                c01, c11, c21, c31 = self._had4_normalized(h01, h11, h21, h31)
                c02, c12, c22, c32 = self._had4_normalized(h02, h12, h22, h32)
                c03, c13, c23, c33 = self._had4_normalized(h03, h13, h23, h33)

                if cutlass.const_expr(self.broadcast_suh):
                    s_base = col0
                else:
                    s_base = expert * Int32(self.hidden_size) + col0
                out_base = route * Int32(self.hidden_size) + col0
                for group in cutlass.range_constexpr(4):
                    offset = Int32(group * 128)
                    if cutlass.const_expr(group == 0):
                        c0, c1, c2, c3 = c00, c01, c02, c03
                    elif cutlass.const_expr(group == 1):
                        c0, c1, c2, c3 = c10, c11, c12, c13
                    elif cutlass.const_expr(group == 2):
                        c0, c1, c2, c3 = c20, c21, c22, c23
                    else:
                        c0, c1, c2, c3 = c30, c31, c32, c33
                    s0 = suh_flat[s_base + offset + Int32(0)].to(cutlass.Float32)
                    s1 = suh_flat[s_base + offset + Int32(1)].to(cutlass.Float32)
                    s2 = suh_flat[s_base + offset + Int32(2)].to(cutlass.Float32)
                    s3 = suh_flat[s_base + offset + Int32(3)].to(cutlass.Float32)
                    c0 = cutlass.Float16(c0 * s0).to(cutlass.Float32)
                    c1 = cutlass.Float16(c1 * s1).to(cutlass.Float32)
                    c2 = cutlass.Float16(c2 * s2).to(cutlass.Float32)
                    c3 = cutlass.Float16(c3 * s3).to(cutlass.Float32)
                    o0, o1, o2, o3 = self._had128_quad(c0, c1, c2, c3, lane)
                    a_shared_flat[out_base + offset + Int32(0)] = cutlass.Float16(o0)
                    a_shared_flat[out_base + offset + Int32(1)] = cutlass.Float16(o1)
                    a_shared_flat[out_base + offset + Int32(2)] = cutlass.Float16(o2)
                    a_shared_flat[out_base + offset + Int32(3)] = cutlass.Float16(o3)
            unit += gw_stride

    @cute.jit
    def _load_intermediate_hadamard_pre_quad(
        self,
        fc1_flat: cute.Tensor,
        rotations_flat: cute.Tensor,
        row: Int32,
        expert: Int32,
        pre_block: Int32,
        lane: Int32,
    ):
        """Decode one logical 128-coordinate intermediate-Hadamard preactivation record."""

        if cutlass.const_expr(self.fc1_trellis_pair_kind is None):
            # The uniform-rate layout divides one interleaved intermediate-Hadamard window
            # across the two physical FC1 slots.
            chunk = lane >> Int32(3)
            chunk_lane = lane & Int32(7)
            channel_group = pre_block * Int32(2) + (chunk >> Int32(1))
            slot = chunk & Int32(1)
            coord = channel_group * Int32(32) + chunk_lane * Int32(4)
        else:
            # A fixed-rate pair slot contains two complete 128-coordinate
            # records.  Apply the record-local output Hadamard before the
            # intermediate Hadamard by selecting one physical slot and half.
            slot = pre_block & Int32(1)
            half = pre_block >> Int32(1)
            if cutlass.const_expr(self.fc1_trellis_pair_kind == "P43"):
                half = half ^ Int32(1)
            coord = half * Int32(128) + lane * Int32(4)
        isz = Int32(self.intermediate_size)
        fc1_base = row * Int32(2 * self.intermediate_size) + slot * isz + coord
        rot_base = expert * Int32(6 * self.intermediate_size)
        scale_base = rot_base + slot * isz + coord
        v0 = fc1_flat[fc1_base + Int32(0)].to(cutlass.Float32)
        v1 = fc1_flat[fc1_base + Int32(1)].to(cutlass.Float32)
        v2 = fc1_flat[fc1_base + Int32(2)].to(cutlass.Float32)
        v3 = fc1_flat[fc1_base + Int32(3)].to(cutlass.Float32)
        h0, h1, h2, h3 = self._had128_quad(v0, v1, v2, v3, lane)
        h0 *= rotations_flat[scale_base + Int32(0)].to(cutlass.Float32)
        h1 *= rotations_flat[scale_base + Int32(1)].to(cutlass.Float32)
        h2 *= rotations_flat[scale_base + Int32(2)].to(cutlass.Float32)
        h3 *= rotations_flat[scale_base + Int32(3)].to(cutlass.Float32)
        h0, h1, h2, h3 = self._had128_quad(h0, h1, h2, h3, lane)
        sign_base = (
            rot_base
            + Int32(3 * self.intermediate_size)
            + pre_block * Int32(128)
            + lane * Int32(4)
        )
        h0 *= rotations_flat[sign_base + Int32(0)].to(cutlass.Float32)
        h1 *= rotations_flat[sign_base + Int32(1)].to(cutlass.Float32)
        h2 *= rotations_flat[sign_base + Int32(2)].to(cutlass.Float32)
        h3 *= rotations_flat[sign_base + Int32(3)].to(cutlass.Float32)
        return h0, h1, h2, h3

    @cute.jit
    def _run_activation_intermediate_hadamard(
        self,
        fc1_flat: cute.Tensor,
        activated_flat: cute.Tensor,
        rotations_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_map_flat: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
    ):
        """Recover interleaved gate/up, evaluate SiTU, and prepare FC2."""

        lane = tid & Int32(31)
        warp_in_cta = tid >> Int32(5)
        warps_per_cta = Int32(self.cta_threads // 32)
        nblk = Int32(self.intermediate_size // 128)
        live_routes = active_m * Int32(self.top_k)
        route_count = packed_route_count[Int32(0)].to(Int32)
        if cutlass.const_expr(self.direct_topk_routes):
            route_count = live_routes
        gwarp = cta * warps_per_cta + warp_in_cta
        gw_stride = grid_x * warps_per_cta
        total_units = route_count * nblk
        unit = gwarp
        while unit < total_units:
            route_pos = unit // nblk
            post_block = unit - route_pos * nblk
            row = packed_route_indices[route_pos].to(Int32)
            expert = block_expert_ids[route_pos // Int32(self.moe_block_size)].to(Int32)
            if cutlass.const_expr(self.direct_topk_routes):
                row = route_pos
                expert = packed_route_indices[route_pos].to(Int32)
                if cutlass.const_expr(self.use_expert_map):
                    global_expert = expert
                    expert = Int32(-1)
                    if global_expert >= Int32(0) and global_expert < route_num_experts:
                        expert = expert_map_flat[global_expert].to(Int32)
            if (
                row >= Int32(0)
                and row < live_routes
                and expert >= Int32(0)
                and expert < weight_num_experts
            ):
                p0 = post_block * Int32(2)
                a0, a1, a2, a3 = self._load_intermediate_hadamard_pre_quad(
                    fc1_flat, rotations_flat, row, expert, p0, lane
                )
                b0, b1, b2, b3 = self._load_intermediate_hadamard_pre_quad(
                    fc1_flat, rotations_flat, row, expert, p0 + Int32(1), lane
                )
                if cutlass.const_expr(self.activation_is_situ):
                    beta = cutlass.Float32(SITU_DEFAULT_BETA)
                    linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
                    aa0 = (
                        beta
                        * cute.math.tanh(a0 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(a0)
                        * linear_beta
                        * cute.math.tanh(a1 / linear_beta, fastmath=self.fast_math)
                    )
                    aa1 = (
                        beta
                        * cute.math.tanh(a2 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(a2)
                        * linear_beta
                        * cute.math.tanh(a3 / linear_beta, fastmath=self.fast_math)
                    )
                    bb0 = (
                        beta
                        * cute.math.tanh(b0 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(b0)
                        * linear_beta
                        * cute.math.tanh(b1 / linear_beta, fastmath=self.fast_math)
                    )
                    bb1 = (
                        beta
                        * cute.math.tanh(b2 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(b2)
                        * linear_beta
                        * cute.math.tanh(b3 / linear_beta, fastmath=self.fast_math)
                    )
                else:
                    aa0 = self._silu_f32(a0) * a1
                    aa1 = self._silu_f32(a2) * a3
                    bb0 = self._silu_f32(b0) * b1
                    bb1 = self._silu_f32(b2) * b3

                source0 = (lane & Int32(15)) << Int32(1)
                source1 = source0 + Int32(1)
                av0 = cute.arch.shuffle_sync(aa0, source0)
                av1 = cute.arch.shuffle_sync(aa1, source0)
                av2 = cute.arch.shuffle_sync(aa0, source1)
                av3 = cute.arch.shuffle_sync(aa1, source1)
                bv0 = cute.arch.shuffle_sync(bb0, source0)
                bv1 = cute.arch.shuffle_sync(bb1, source0)
                bv2 = cute.arch.shuffle_sync(bb0, source1)
                bv3 = cute.arch.shuffle_sync(bb1, source1)
                v0, v1, v2, v3 = av0, av1, av2, av3
                if lane >= Int32(16):
                    v0, v1, v2, v3 = bv0, bv1, bv2, bv3

                isz = Int32(self.intermediate_size)
                col0 = post_block * Int32(128) + lane * Int32(4)
                rot_base = expert * Int32(6 * self.intermediate_size)
                sign_base = rot_base + Int32(5 * self.intermediate_size) + col0
                v0 *= rotations_flat[sign_base + Int32(0)].to(cutlass.Float32)
                v1 *= rotations_flat[sign_base + Int32(1)].to(cutlass.Float32)
                v2 *= rotations_flat[sign_base + Int32(2)].to(cutlass.Float32)
                v3 *= rotations_flat[sign_base + Int32(3)].to(cutlass.Float32)
                v0, v1, v2, v3 = self._had128_quad(v0, v1, v2, v3, lane)

                down_base = rot_base + Int32(2 * self.intermediate_size) + col0
                v0 *= rotations_flat[down_base + Int32(0)].to(cutlass.Float32)
                v1 *= rotations_flat[down_base + Int32(1)].to(cutlass.Float32)
                v2 *= rotations_flat[down_base + Int32(2)].to(cutlass.Float32)
                v3 *= rotations_flat[down_base + Int32(3)].to(cutlass.Float32)
                v0, v1, v2, v3 = self._had128_quad(v0, v1, v2, v3, lane)
                out_base = row * isz + col0
                activated_flat[out_base + Int32(0)] = self._cast_elem(v0)
                activated_flat[out_base + Int32(1)] = self._cast_elem(v1)
                activated_flat[out_base + Int32(2)] = self._cast_elem(v2)
                activated_flat[out_base + Int32(3)] = self._cast_elem(v3)
            unit += gw_stride

    @cute.jit
    def _run_activation_compact(
        self,
        fc1_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        rot_scales_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        expert_map_flat: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
    ):
        # A9: traverse the already-packed expert blocks and index the persistent
        # [E,3I] table directly.  FC1/activation rows stay at their logical
        # flattened route ids, so packing order cannot change arithmetic or the
        # per-row output location.
        lane = tid & Int32(31)
        warp_in_cta = tid >> Int32(5)
        warps_per_cta = Int32(self.cta_threads // 32)
        nblk = Int32(self.intermediate_size // 128)
        live_routes = active_m * Int32(self.top_k)
        route_count = packed_route_count[Int32(0)].to(Int32)
        if cutlass.const_expr(self.direct_topk_routes):
            route_count = live_routes
        fc1_cols = Int32(self.fc1_cols)
        isz = Int32(self.intermediate_size)
        rot_row = Int32(3 * self.intermediate_size)
        gwarp = cta * warps_per_cta + warp_in_cta
        gw_stride = grid_x * warps_per_cta
        total_units = route_count * nblk
        elem = lane * Int32(4)
        unit = gwarp
        while unit < total_units:
            route_pos = unit // nblk
            blk = unit - route_pos * nblk
            row = packed_route_indices[route_pos].to(Int32)
            expert = block_expert_ids[route_pos // Int32(self.moe_block_size)].to(Int32)
            if cutlass.const_expr(self.direct_topk_routes):
                row = route_pos
                expert = packed_route_indices[route_pos].to(Int32)
                if cutlass.const_expr(self.use_expert_map):
                    global_expert = expert
                    expert = Int32(-1)
                    if global_expert >= Int32(0) and global_expert < route_num_experts:
                        expert = expert_map_flat[global_expert].to(Int32)
            if (
                row >= Int32(0)
                and row < live_routes
                and expert >= Int32(0)
                and expert < weight_num_experts
            ):
                col0 = blk * Int32(128) + elem
                g_base = row * fc1_cols + col0
                u_base = g_base + isz
                s_base = expert * rot_row + col0
                g0 = fc1_bf16_flat[g_base + Int32(0)].to(cutlass.Float32)
                g1 = fc1_bf16_flat[g_base + Int32(1)].to(cutlass.Float32)
                g2 = fc1_bf16_flat[g_base + Int32(2)].to(cutlass.Float32)
                g3 = fc1_bf16_flat[g_base + Int32(3)].to(cutlass.Float32)
                u0 = fc1_bf16_flat[u_base + Int32(0)].to(cutlass.Float32)
                u1 = fc1_bf16_flat[u_base + Int32(1)].to(cutlass.Float32)
                u2 = fc1_bf16_flat[u_base + Int32(2)].to(cutlass.Float32)
                u3 = fc1_bf16_flat[u_base + Int32(3)].to(cutlass.Float32)
                gh0, gh1, gh2, gh3 = self._had128_quad(g0, g1, g2, g3, lane)
                uh0, uh1, uh2, uh3 = self._had128_quad(u0, u1, u2, u3, lane)
                svg0 = rot_scales_flat[s_base + Int32(0)].to(cutlass.Float32)
                svg1 = rot_scales_flat[s_base + Int32(1)].to(cutlass.Float32)
                svg2 = rot_scales_flat[s_base + Int32(2)].to(cutlass.Float32)
                svg3 = rot_scales_flat[s_base + Int32(3)].to(cutlass.Float32)
                svu0 = rot_scales_flat[s_base + isz + Int32(0)].to(cutlass.Float32)
                svu1 = rot_scales_flat[s_base + isz + Int32(1)].to(cutlass.Float32)
                svu2 = rot_scales_flat[s_base + isz + Int32(2)].to(cutlass.Float32)
                svu3 = rot_scales_flat[s_base + isz + Int32(3)].to(cutlass.Float32)
                ig0 = gh0 * svg0
                ig1 = gh1 * svg1
                ig2 = gh2 * svg2
                ig3 = gh3 * svg3
                iu0 = uh0 * svu0
                iu1 = uh1 * svu1
                iu2 = uh2 * svu2
                iu3 = uh3 * svu3
                down = isz + isz
                sd0 = rot_scales_flat[s_base + down + Int32(0)].to(cutlass.Float32)
                sd1 = rot_scales_flat[s_base + down + Int32(1)].to(cutlass.Float32)
                sd2 = rot_scales_flat[s_base + down + Int32(2)].to(cutlass.Float32)
                sd3 = rot_scales_flat[s_base + down + Int32(3)].to(cutlass.Float32)
                if cutlass.const_expr(self.activation_is_situ):
                    beta = cutlass.Float32(SITU_DEFAULT_BETA)
                    linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
                    a0 = (
                        beta
                        * cute.math.tanh(ig0 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(ig0)
                        * linear_beta
                        * cute.math.tanh(iu0 / linear_beta, fastmath=self.fast_math)
                        * sd0
                    )
                    a1 = (
                        beta
                        * cute.math.tanh(ig1 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(ig1)
                        * linear_beta
                        * cute.math.tanh(iu1 / linear_beta, fastmath=self.fast_math)
                        * sd1
                    )
                    a2 = (
                        beta
                        * cute.math.tanh(ig2 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(ig2)
                        * linear_beta
                        * cute.math.tanh(iu2 / linear_beta, fastmath=self.fast_math)
                        * sd2
                    )
                    a3 = (
                        beta
                        * cute.math.tanh(ig3 / beta, fastmath=self.fast_math)
                        * self._sigmoid_f32(ig3)
                        * linear_beta
                        * cute.math.tanh(iu3 / linear_beta, fastmath=self.fast_math)
                        * sd3
                    )
                else:
                    a0 = self._silu_f32(ig0) * iu0 * sd0
                    a1 = self._silu_f32(ig1) * iu1 * sd1
                    a2 = self._silu_f32(ig2) * iu2 * sd2
                    a3 = self._silu_f32(ig3) * iu3 * sd3
                o0, o1, o2, o3 = self._had128_quad(a0, a1, a2, a3, lane)
                out_base = row * isz + col0
                activated_bf16_flat[out_base + Int32(0)] = self._cast_elem(o0)
                activated_bf16_flat[out_base + Int32(1)] = self._cast_elem(o1)
                activated_bf16_flat[out_base + Int32(2)] = self._cast_elem(o2)
                activated_bf16_flat[out_base + Int32(3)] = self._cast_elem(o3)
            unit += gw_stride

    @cute.jit
    def _zero_fc2_output(
        self,
        fc2_bf16_flat: cute.Tensor,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
    ):
        idx = cta * Int32(self.cta_threads) + tid
        stride = grid_x * Int32(self.cta_threads)
        total = active_m * Int32(self.top_k * self.hidden_size)
        zero = self._cast_elem(cutlass.Float32(0.0))
        while idx < total:
            fc2_bf16_flat[idx] = zero
            idx += stride

    @cute.jit
    def _reduce_and_red_activation_amax(
        self,
        local_max: cutlass.Float32,
        activation_amax_flat: cute.Tensor,
        layer_idx: cutlass.Int32,
        expert_idx: Int32,
        slot: Int32,
        smem_base: Int32,
        tid: Int32,
    ):
        lane = tid & Int32(31)
        warp_idx = tid // Int32(32)
        warp_amax = warp_reduce(local_max, fmax_f32)
        if lane == Int32(0):
            st_shared_f32(smem_base + warp_idx * Int32(4), warp_amax)
        cute.arch.sync_threads()

        if warp_idx == Int32(0):
            block_amax = cutlass.Float32(0.0)
            if lane < Int32(self.cta_threads // 32):
                block_amax = ld_shared_f32(smem_base + lane * Int32(4))
            block_amax = warp_reduce(block_amax, fmax_f32)
            if lane == Int32(0) and block_amax > cutlass.Float32(0.0):
                out_idx = (layer_idx * Int32(self.num_experts) + expert_idx) * Int32(
                    2
                ) + slot
                red_max_global_f32_nonnegative(
                    get_ptr_as_int64(activation_amax_flat, out_idx),
                    block_amax,
                )
        cute.arch.sync_threads()

    @cute.jit
    def _collect_activation_amax_epilogue(
        self,
        a_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        activation_amax_flat: cute.Tensor,
        layer_idx: cutlass.Int32,
        smem_base: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
    ):
        live_routes = active_m * Int32(self.top_k)
        route_count = packed_route_count[Int32(0)].to(Int32)
        route_blocks = (route_count + Int32(self.moe_block_size) - Int32(1)) // Int32(
            self.moe_block_size
        )
        expert_idx = cta
        while expert_idx < Int32(self.num_experts):
            local_fc1 = cutlass.Float32(0.0)
            local_fc2 = cutlass.Float32(0.0)
            has_route_block = Int32(0)
            block_idx = Int32(0)
            while block_idx < route_blocks:
                block_expert = block_expert_ids[block_idx].to(Int32)
                if block_expert == expert_idx:
                    has_route_block = Int32(1)
                    route_pos = block_idx * Int32(self.moe_block_size)
                    route_stop = route_pos + Int32(self.moe_block_size)
                    if route_stop > route_count:
                        route_stop = route_count
                    while route_pos < route_stop:
                        route_idx = packed_route_indices[route_pos].to(Int32)
                        if route_idx >= Int32(0) and route_idx < live_routes:
                            token_idx = route_idx // Int32(self.top_k)
                            fc1_col = tid
                            while fc1_col < Int32(self.hidden_size):
                                v1 = a_bf16_flat[
                                    token_idx * Int32(self.hidden_size) + fc1_col
                                ].to(cutlass.Float32)
                                local_fc1 = fmax_f32(local_fc1, fabs_f32(v1))
                                fc1_col += Int32(self.cta_threads)

                            fc2_col = tid
                            while fc2_col < Int32(self.intermediate_size):
                                v2 = activated_bf16_flat[
                                    route_idx * Int32(self.intermediate_size) + fc2_col
                                ].to(cutlass.Float32)
                                local_fc2 = fmax_f32(local_fc2, fabs_f32(v2))
                                fc2_col += Int32(self.cta_threads)
                        route_pos += Int32(1)
                block_idx += Int32(1)

            if has_route_block != Int32(0):
                self._reduce_and_red_activation_amax(
                    local_fc1,
                    activation_amax_flat,
                    layer_idx,
                    expert_idx,
                    Int32(0),
                    smem_base,
                    tid,
                )
                self._reduce_and_red_activation_amax(
                    local_fc2,
                    activation_amax_flat,
                    layer_idx,
                    expert_idx,
                    Int32(1),
                    smem_base,
                    tid,
                )
            expert_idx += grid_x

    @cute.jit
    def _had128_quad(
        self,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
        lane: Int32,
    ):
        # Blockwise-128 Walsh-Hadamard (Sylvester/natural order) across ONE warp,
        # bit-identical in structure to exllamav3 had_hf_r_128_inner: lane `t`
        # owns the 4 consecutive elements [4t..4t+3], so element index within the
        # 128-block is 4*lane + reg.  H_128 = H_4(reg, in-register) (x) H_32(lane,
        # warp butterfly), then * r_scale = 1/sqrt(128).
        s0 = v0 + v1
        d0 = v0 - v1
        s1 = v2 + v3
        d1 = v2 - v3
        h0 = s0 + s1
        h1 = d0 + d1
        h2 = s0 - s1
        h3 = d0 - d1
        for i in cutlass.range_constexpr(5):
            st = 1 << i
            p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
            p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
            p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
            p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
            if (lane & Int32(st)) != Int32(0):
                h0 = p0 - h0
                h1 = p1 - h1
                h2 = p2 - h2
                h3 = p3 - h3
            else:
                h0 = p0 + h0
                h1 = p1 + h1
                h2 = p2 + h2
                h3 = p3 + h3
        rs = cutlass.Float32(0.088388347648)  # scale / sqrt(128), scale = 1
        return h0 * rs, h1 * rs, h2 * rs, h3 * rs

    @cute.jit
    def _had4_normalized(
        self,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
    ):
        """Normalized natural-order H4 over four H128 subblocks."""
        s0 = v0 + v1
        d0 = v0 - v1
        s1 = v2 + v3
        d1 = v2 - v3
        rs = cutlass.Float32(0.5)
        return (
            (s0 + s1) * rs,
            (d0 + d1) * rs,
            (s0 - s1) * rs,
            (d0 - d1) * rs,
        )

    @cute.jit
    def _sigmoid_f32(self, x: cutlass.Float32) -> cutlass.Float32:
        if cutlass.const_expr(self.fast_math):
            e = cute.math.exp(-x, fastmath=True)
        else:
            e = cute.math.exp(-x, fastmath=False)
        return cutlass.Float32(1.0) / (cutlass.Float32(1.0) + e)

    @cute.jit
    def _silu_f32(self, x: cutlass.Float32) -> cutlass.Float32:
        return x * self._sigmoid_f32(x)

    @cute.jit
    def _run_activation(
        self,
        fc1_bf16_flat: cute.Tensor,
        activated_bf16_flat: cute.Tensor,
        rot_scales_flat: cute.Tensor,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: cutlass.Int32,
    ):
        if cutlass.const_expr(self.intermediate_rotation):
            # Rotation-aware epilogue (trellis_t256 tail).  Warp-cooperative over
            # (routed-row, 128-block) units; each warp owns one 128-wide block of
            # a row's intermediate.  Per row r the FC1 output is [gate(I) | up(I)]
            # (fc1_cols = 2I) and rot_scales_flat[r] = [svh_gate(I)|svh_up(I)|
            # suh_down(I)] (3I fp16).  Applies:
            #   ig2 = had128(gate) * svh_gate ;  iu2 = had128(up) * svh_up
            #   ia  = silu(ig2) * iu2
            #   ia2 = had128(ia * suh_down)           -> activated[r, block]
            lane = tid & Int32(31)
            warp_in_cta = tid >> Int32(5)
            warps_per_cta = Int32(self.cta_threads // 32)
            nblk = Int32(self.intermediate_size // 128)
            fc1_cols = Int32(self.fc1_cols)
            isz = Int32(self.intermediate_size)
            rot_row = Int32(3 * self.intermediate_size)
            gwarp = cta * warps_per_cta + warp_in_cta
            gw_stride = grid_x * warps_per_cta
            total_units = active_m * Int32(self.top_k) * nblk
            e = lane * Int32(4)
            unit = gwarp
            while unit < total_units:
                row = unit // nblk
                blk = unit - row * nblk
                col0 = blk * Int32(128) + e
                g_base = row * fc1_cols + col0
                u_base = g_base + isz
                s_base = row * rot_row + col0
                # load 4 gate + 4 up
                g0 = fc1_bf16_flat[g_base + Int32(0)].to(cutlass.Float32)
                g1 = fc1_bf16_flat[g_base + Int32(1)].to(cutlass.Float32)
                g2 = fc1_bf16_flat[g_base + Int32(2)].to(cutlass.Float32)
                g3 = fc1_bf16_flat[g_base + Int32(3)].to(cutlass.Float32)
                u0 = fc1_bf16_flat[u_base + Int32(0)].to(cutlass.Float32)
                u1 = fc1_bf16_flat[u_base + Int32(1)].to(cutlass.Float32)
                u2 = fc1_bf16_flat[u_base + Int32(2)].to(cutlass.Float32)
                u3 = fc1_bf16_flat[u_base + Int32(3)].to(cutlass.Float32)
                # blockwise-128 Hadamard on gate and up (pre-silu, output side)
                gh0, gh1, gh2, gh3 = self._had128_quad(g0, g1, g2, g3, lane)
                uh0, uh1, uh2, uh3 = self._had128_quad(u0, u1, u2, u3, lane)
                # post-scale svh_gate / svh_up
                svg0 = rot_scales_flat[s_base + Int32(0)].to(cutlass.Float32)
                svg1 = rot_scales_flat[s_base + Int32(1)].to(cutlass.Float32)
                svg2 = rot_scales_flat[s_base + Int32(2)].to(cutlass.Float32)
                svg3 = rot_scales_flat[s_base + Int32(3)].to(cutlass.Float32)
                svu0 = rot_scales_flat[s_base + isz + Int32(0)].to(cutlass.Float32)
                svu1 = rot_scales_flat[s_base + isz + Int32(1)].to(cutlass.Float32)
                svu2 = rot_scales_flat[s_base + isz + Int32(2)].to(cutlass.Float32)
                svu3 = rot_scales_flat[s_base + isz + Int32(3)].to(cutlass.Float32)
                ig2_0 = gh0 * svg0
                ig2_1 = gh1 * svg1
                ig2_2 = gh2 * svg2
                ig2_3 = gh3 * svg3
                iu2_0 = uh0 * svu0
                iu2_1 = uh1 * svu1
                iu2_2 = uh2 * svu2
                iu2_3 = uh3 * svu3
                # silu(gate) * up, then pre-scale suh_down
                d2 = isz + isz
                sd0 = rot_scales_flat[s_base + d2 + Int32(0)].to(cutlass.Float32)
                sd1 = rot_scales_flat[s_base + d2 + Int32(1)].to(cutlass.Float32)
                sd2 = rot_scales_flat[s_base + d2 + Int32(2)].to(cutlass.Float32)
                sd3 = rot_scales_flat[s_base + d2 + Int32(3)].to(cutlass.Float32)
                a0 = self._silu_f32(ig2_0) * iu2_0 * sd0
                a1 = self._silu_f32(ig2_1) * iu2_1 * sd1
                a2 = self._silu_f32(ig2_2) * iu2_2 * sd2
                a3 = self._silu_f32(ig2_3) * iu2_3 * sd3
                # blockwise-128 Hadamard on the activation (post-silu, input side)
                o0, o1, o2, o3 = self._had128_quad(a0, a1, a2, a3, lane)
                out_base = row * isz + col0
                activated_bf16_flat[out_base + Int32(0)] = self._cast_elem(o0)
                activated_bf16_flat[out_base + Int32(1)] = self._cast_elem(o1)
                activated_bf16_flat[out_base + Int32(2)] = self._cast_elem(o2)
                activated_bf16_flat[out_base + Int32(3)] = self._cast_elem(o3)
                unit += gw_stride
            return
        idx = cta * Int32(self.cta_threads) + tid
        stride = grid_x * Int32(self.cta_threads)
        total = active_m * Int32(self.top_k * self.intermediate_size)
        while idx < total:
            if cutlass.const_expr(self.activation_is_gated):
                row = idx // Int32(self.intermediate_size)
                col = idx - row * Int32(self.intermediate_size)
                base = row * Int32(self.fc1_cols)
                gate_col = base + col
                up_col = base + Int32(self.intermediate_size) + col
                if cutlass.const_expr(self.fc1_up_first):
                    gate_col, up_col = up_col, gate_col
                gate = fc1_bf16_flat[gate_col].to(cutlass.Float32)
                up = fc1_bf16_flat[up_col].to(cutlass.Float32)
                gate, up = self._clamp_swiglu_inputs(gate, up)
                sigmoid_arg = gate
                up_term = up
                if cutlass.const_expr(self.activation_is_swigluoai):
                    sigmoid_arg = cutlass.Float32(self.swiglu_alpha) * gate
                    up_term = up + cutlass.Float32(self.swiglu_beta)
                if cutlass.const_expr(self.activation_is_gelu_tanh):
                    # GELU-tanh(g) = g * sigmoid(2 sqrt(2/pi) (g + 0.044715 g^3)).
                    sigmoid_arg = cutlass.Float32(GELU_TANH_SIGMOID_SCALE) * (
                        gate + cutlass.Float32(GELU_TANH_CUBIC) * gate * gate * gate
                    )
                if cutlass.const_expr(self.fast_math):
                    exp_neg_gate = cute.math.exp(-sigmoid_arg, fastmath=True)
                else:
                    exp_neg_gate = cute.math.exp(-sigmoid_arg, fastmath=False)
                sigmoid = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + exp_neg_gate)
                silu = gate * sigmoid
                if cutlass.const_expr(self.activation_is_situ):
                    beta = cutlass.Float32(SITU_DEFAULT_BETA)
                    linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
                    situ_gate = (
                        beta
                        * cute.math.tanh(gate / beta, fastmath=self.fast_math)
                        * sigmoid
                    )
                    situ_up = linear_beta * cute.math.tanh(
                        up / linear_beta,
                        fastmath=self.fast_math,
                    )
                    activated_bf16_flat[idx] = self._cast_elem(situ_gate * situ_up)
                elif cutlass.const_expr(self.activation_is_swigluoai):
                    activated_bf16_flat[idx] = self._cast_elem(silu * up_term)
                else:
                    activated_bf16_flat[idx] = self._cast_elem(
                        self._cast_elem(silu) * self._cast_elem(up_term)
                    )
            else:
                x = fc1_bf16_flat[idx].to(cutlass.Float32)
                if x < cutlass.Float32(0.0):
                    x = cutlass.Float32(0.0)
                activated_bf16_flat[idx] = self._cast_elem(x * x)
            idx += stride


class W4A16ActivationKernel:
    def __init__(
        self,
        *,
        rows: int,
        intermediate_size: int,
        activation: str,
        element_dtype: str = "bf16",
        fast_math: bool = True,
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
    ):
        activation = normalize_moe_activation(activation)
        is_gated = validate_activation(activation)
        swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_activation_swiglu_params(
            activation,
            swiglu_limit,
            swiglu_alpha,
            swiglu_beta,
        )
        if element_dtype not in {"bf16", "fp16"}:
            raise ValueError(f"unsupported element_dtype {element_dtype!r}")
        if rows <= 0 or intermediate_size <= 0:
            raise ValueError("rows and intermediate_size must be positive")
        self.rows = int(rows)
        self.intermediate_size = int(intermediate_size)
        self.activation = activation
        self.is_gated = is_gated
        self.is_situ = activation == SITU
        self.is_swigluoai = activation == SWIGLUOAI_UNINTERLEAVE
        self.is_gelu_tanh = activation == GELU_TANH
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else swiglu_limit
        self.swiglu_alpha = float(swiglu_alpha)
        self.swiglu_beta = float(swiglu_beta)
        self.element_dtype = element_dtype
        self.is_fp16 = element_dtype == "fp16"
        self.fast_math = bool(fast_math)
        self.cta_threads = 256

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            self.intermediate_size,
            self.activation,
            self.is_gated,
            self.is_situ,
            self.is_swigluoai,
            self.has_swiglu_limit,
            self.swiglu_limit,
            self.swiglu_alpha,
            self.swiglu_beta,
            self.element_dtype,
            self.fast_math,
            self.cta_threads,
        )

    @cute.jit
    def _cast_elem(self, x: cutlass.Float32):
        if cutlass.const_expr(self.is_fp16):
            return cutlass.Float16(x)
        return cutlass.BFloat16(x)

    @cute.jit
    def _clamp_swiglu_inputs(
        self,
        gate: cutlass.Float32,
        up: cutlass.Float32,
    ):
        if cutlass.const_expr(self.has_swiglu_limit):
            limit = cutlass.Float32(self.swiglu_limit)
            neg_limit = cutlass.Float32(-self.swiglu_limit)
            if gate > limit:
                gate = limit
            if up > limit:
                up = limit
            if up < neg_limit:
                up = neg_limit
        return gate, up

    @cute.jit
    def __call__(
        self,
        fc1_flat: cute.Tensor,
        activated_flat: cute.Tensor,
        active_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        total = active_rows * Int32(self.intermediate_size)
        grid = (_covering_count(total, self.cta_threads), 1, 1)
        self.kernel(fc1_flat, activated_flat, active_rows).launch(
            grid=grid,
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        fc1_flat: cute.Tensor,
        activated_flat: cute.Tensor,
        active_rows: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        idx = Int32(bidx) * Int32(self.cta_threads) + Int32(tidx)
        total = Int32(active_rows) * Int32(self.intermediate_size)
        if idx < total:
            if cutlass.const_expr(self.is_gated):
                row = idx // Int32(self.intermediate_size)
                col = idx - row * Int32(self.intermediate_size)
                base = row * Int32(2 * self.intermediate_size)
                gate = fc1_flat[base + col].to(cutlass.Float32)
                up = fc1_flat[base + Int32(self.intermediate_size) + col].to(
                    cutlass.Float32
                )
                gate, up = self._clamp_swiglu_inputs(gate, up)
                sigmoid_arg = gate
                up_term = up
                if cutlass.const_expr(self.is_swigluoai):
                    sigmoid_arg = cutlass.Float32(self.swiglu_alpha) * gate
                    up_term = up + cutlass.Float32(self.swiglu_beta)
                if cutlass.const_expr(self.is_gelu_tanh):
                    sigmoid_arg = cutlass.Float32(GELU_TANH_SIGMOID_SCALE) * (
                        gate + cutlass.Float32(GELU_TANH_CUBIC) * gate * gate * gate
                    )
                if cutlass.const_expr(self.fast_math):
                    exp_neg_gate = cute.math.exp(-sigmoid_arg, fastmath=True)
                else:
                    exp_neg_gate = cute.math.exp(-sigmoid_arg, fastmath=False)
                sigmoid = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + exp_neg_gate)
                silu = gate * sigmoid
                if cutlass.const_expr(self.is_situ):
                    beta = cutlass.Float32(SITU_DEFAULT_BETA)
                    linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
                    situ_gate = (
                        beta
                        * cute.math.tanh(gate / beta, fastmath=self.fast_math)
                        * sigmoid
                    )
                    situ_up = linear_beta * cute.math.tanh(
                        up / linear_beta,
                        fastmath=self.fast_math,
                    )
                    activated_flat[idx] = self._cast_elem(situ_gate * situ_up)
                elif cutlass.const_expr(self.is_swigluoai):
                    activated_flat[idx] = self._cast_elem(silu * up_term)
                else:
                    activated_flat[idx] = self._cast_elem(
                        self._cast_elem(silu) * self._cast_elem(up_term)
                    )
            else:
                x = fc1_flat[idx].to(cutlass.Float32)
                if x < cutlass.Float32(0.0):
                    x = cutlass.Float32(0.0)
                activated_flat[idx] = self._cast_elem(x * x)


class W4A16TopKSumKernel:
    def __init__(
        self,
        *,
        topk: int,
        hidden_size: int,
        element_dtype: str = "bf16",
        full_rotation: bool = False,
        intermediate_hadamard: bool = False,
        num_experts: int = 0,
        route_num_experts: int = 0,
        use_expert_map: bool = False,
        broadcast_svh: bool = False,
        float32_output: bool = False,
    ):
        if element_dtype not in {"bf16", "fp16"}:
            raise ValueError(f"unsupported element_dtype {element_dtype!r}")
        if topk <= 0 or hidden_size <= 0:
            raise ValueError("topk and hidden_size must be positive")
        self.topk = int(topk)
        self.hidden_size = int(hidden_size)
        self.element_dtype = element_dtype
        self.is_fp16 = element_dtype == "fp16"
        self.full_rotation = bool(full_rotation)
        self.intermediate_hadamard = bool(intermediate_hadamard)
        self.num_experts = int(num_experts)
        self.route_num_experts = int(route_num_experts)
        self.use_expert_map = bool(use_expert_map)
        # svh_table holds a single row shared by every expert; index it with a
        # zero expert stride.
        self.broadcast_svh = bool(broadcast_svh)
        self.float32_output = bool(float32_output)
        if self.use_expert_map:
            if self.route_num_experts <= 0:
                raise ValueError("expert-map top-k sum requires route_num_experts > 0")
            if self.num_experts <= 0:
                raise ValueError("expert-map top-k sum requires num_experts > 0")
        if self.full_rotation:
            if self.element_dtype != "fp16":
                raise ValueError("full-rotation top-k sum requires fp16 route values")
            if self.hidden_size % 128 != 0:
                raise ValueError(
                    "full-rotation top-k sum requires hidden_size % 128 == 0"
                )
            if self.num_experts <= 0:
                raise ValueError("full-rotation top-k sum requires num_experts > 0")
        if self.intermediate_hadamard:
            if not self.full_rotation:
                raise ValueError(
                    "intermediate-Hadamard top-k sum requires full rotation"
                )
            if self.hidden_size % 512 != 0:
                raise ValueError(
                    "intermediate-Hadamard top-k sum requires hidden_size % 512 == 0"
                )
        self.route_warps = 8
        self.cta_threads = 256

    @cute.jit
    def _cast_elem(self, x: cutlass.Float32):
        if cutlass.const_expr(self.float32_output):
            return x
        if cutlass.const_expr(self.is_fp16):
            return cutlass.Float16(x)
        return cutlass.BFloat16(x)

    @cute.jit
    def _route_expert_id(self, route_expert_ids_flat: cute.Tensor, row):
        # An int64 id that int32 cannot hold (such as 1 << 32) is invalid (-1);
        # narrowing it would select a valid expert that route packing dropped.
        stored = route_expert_ids_flat[row]
        raw_expert = stored.to(Int32)
        if cutlass.const_expr(route_expert_ids_flat.element_type == Int64):
            if Int64(raw_expert) != stored:
                raw_expert = Int32(-1)
        return raw_expert

    @cute.jit
    def __call__(
        self,
        fc2_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        route_expert_ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer,
        svh_ptr: cute.Pointer,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        fc2_flat = cute.make_tensor(
            fc2_ptr,
            layout=cute.make_layout(
                (active_m * Int32(self.topk * self.hidden_size),), stride=(1,)
            ),
        )
        output_flat = cute.make_tensor(
            output_ptr,
            layout=cute.make_layout((active_m * Int32(self.hidden_size),), stride=(1,)),
        )
        topk_weights_flat = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((active_m * Int32(self.topk),), stride=(1,)),
        )
        route_expert_ids_flat = cute.make_tensor(
            route_expert_ids_ptr,
            layout=cute.make_layout((active_m * Int32(self.topk),), stride=(1,)),
        )
        expert_map_flat = cute.make_tensor(
            expert_map_ptr,
            layout=cute.make_layout(
                (Int64(route_num_experts) + Int64(1),), stride=(1,)
            ),
        )
        svh_rows = Int64(weight_num_experts)
        if cutlass.const_expr(self.broadcast_svh):
            svh_rows = Int64(1)
        svh_flat = cute.make_tensor(
            svh_ptr,
            layout=cute.make_layout((svh_rows * Int64(self.hidden_size),), stride=(1,)),
        )
        if cutlass.const_expr(self.full_rotation):
            if cutlass.const_expr(self.intermediate_hadamard):
                total = active_m * Int32(self.hidden_size // 512)
            else:
                total = active_m * Int32(self.hidden_size // 128)
            # One CTA owns one H128 output slab.  The full-rotation kernel
            # parallelizes the top-k routes across its eight warps, then has
            # warp zero accumulate the staged route values in router order.
            # The previous launch assigned one slab to one warp; K3 decode
            # consequently launched only 28 active warps and serialized all
            # 16 routes in each of them.
            grid = (total, 1, 1)
        else:
            total = active_m * Int32(self.hidden_size)
            grid = (_covering_count(total, self.cta_threads), 1, 1)
        self.kernel(
            fc2_flat,
            output_flat,
            topk_weights_flat,
            route_expert_ids_flat,
            expert_map_flat,
            svh_flat,
            weight_num_experts,
            route_num_experts,
            active_m,
        ).launch(
            grid=grid,
            block=[self.cta_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.intermediate_hadamard and self.broadcast_svh):
            # The output scale is shared by every expert.  Linearity therefore
            # permits route reduction before the ordinary H128 cancellation:
            #
            #   sum_r w_r * (H128(v_r) * s)
            #     = H128(sum_r w_r * v_r) * s.
            #
            # This applies the two H128 transforms once per output subblock
            # instead of applying the first transform once per routed expert.
            tid = Int32(tidx)
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            unit = Int32(bidx)
            nblk = Int32(self.hidden_size // 512)
            total_units = active_m * nblk
            if unit < total_units:
                token = unit // nblk
                blk = unit - token * nblk
                block_col = blk * Int32(512)
                reduced_ptr = cute.arch.alloc_smem(cutlass.Float32, 512)
                reduced = cute.make_tensor(reduced_ptr, cute.make_layout(512))

                if warp < Int32(4):
                    sub = warp
                    col0 = block_col + sub * Int32(128) + lane * Int32(4)
                    acc0 = cutlass.Float32(0.0)
                    acc1 = cutlass.Float32(0.0)
                    acc2 = cutlass.Float32(0.0)
                    acc3 = cutlass.Float32(0.0)
                    for route in cutlass.range_constexpr(self.topk):
                        row = token * Int32(self.topk) + Int32(route)
                        raw_expert = self._route_expert_id(route_expert_ids_flat, row)
                        expert = raw_expert
                        if cutlass.const_expr(self.use_expert_map):
                            expert = Int32(-1)
                            if raw_expert >= Int32(0) and raw_expert < Int32(
                                route_num_experts
                            ):
                                expert = expert_map_flat[raw_expert].to(Int32)
                        if expert >= Int32(0) and expert < Int32(weight_num_experts):
                            weight = topk_weights_flat[row].to(cutlass.Float32)
                            base = row * Int32(self.hidden_size) + col0
                            acc0 += (
                                fc2_flat[base + Int32(0)].to(cutlass.Float32) * weight
                            )
                            acc1 += (
                                fc2_flat[base + Int32(1)].to(cutlass.Float32) * weight
                            )
                            acc2 += (
                                fc2_flat[base + Int32(2)].to(cutlass.Float32) * weight
                            )
                            acc3 += (
                                fc2_flat[base + Int32(3)].to(cutlass.Float32) * weight
                            )
                    acc0, acc1, acc2, acc3 = self._had128_quad(
                        acc0, acc1, acc2, acc3, lane
                    )
                    acc0 *= svh_flat[col0 + Int32(0)].to(cutlass.Float32)
                    acc1 *= svh_flat[col0 + Int32(1)].to(cutlass.Float32)
                    acc2 *= svh_flat[col0 + Int32(2)].to(cutlass.Float32)
                    acc3 *= svh_flat[col0 + Int32(3)].to(cutlass.Float32)
                    acc0, acc1, acc2, acc3 = self._had128_quad(
                        acc0, acc1, acc2, acc3, lane
                    )
                    reduced_base = sub * Int32(128) + lane * Int32(4)
                    reduced[reduced_base + Int32(0)] = acc0
                    reduced[reduced_base + Int32(1)] = acc1
                    reduced[reduced_base + Int32(2)] = acc2
                    reduced[reduced_base + Int32(3)] = acc3
                cute.arch.sync_threads()

                if warp == Int32(0):
                    elem = lane * Int32(4)
                    for reg in cutlass.range_constexpr(4):
                        off = elem + Int32(reg)
                        o0, o1, o2, o3 = self._had4_normalized(
                            reduced[off + Int32(0)],
                            reduced[off + Int32(128)],
                            reduced[off + Int32(256)],
                            reduced[off + Int32(384)],
                        )
                        out_base = token * Int32(self.hidden_size) + block_col + off
                        output_flat[out_base + Int32(0)] = o0
                        output_flat[out_base + Int32(128)] = o1
                        output_flat[out_base + Int32(256)] = o2
                        output_flat[out_base + Int32(384)] = o3
            return
        if cutlass.const_expr(self.intermediate_hadamard):
            tid = Int32(tidx)
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            unit = Int32(bidx)
            nblk = Int32(self.hidden_size // 512)
            total_units = active_m * nblk
            if unit < total_units:
                token = unit // nblk
                blk = unit - token * nblk
                block_col = blk * Int32(512)
                route_values_ptr = cute.arch.alloc_smem(
                    cutlass.Float32, self.topk * 512
                )
                route_values = cute.make_tensor(
                    route_values_ptr, cute.make_layout(self.topk * 512)
                )
                route_weights_ptr = cute.arch.alloc_smem(cutlass.Float32, self.topk)
                route_weights = cute.make_tensor(
                    route_weights_ptr, cute.make_layout(self.topk)
                )

                # Each task is one (route, H128 subblock).  Eight warps cover
                # the 4*topk tasks while retaining the existing independent
                # warp-local H128 implementation.
                for task_group in cutlass.range_constexpr(
                    (self.topk * 4 + self.route_warps - 1) // self.route_warps
                ):
                    task = warp + Int32(task_group * self.route_warps)
                    route = task >> Int32(2)
                    sub = task & Int32(3)
                    valid_route = Int32(0)
                    expert = Int32(-1)
                    row = token * Int32(self.topk) + route
                    if route < Int32(self.topk):
                        raw_expert = self._route_expert_id(route_expert_ids_flat, row)
                        expert = raw_expert
                        if cutlass.const_expr(self.use_expert_map):
                            expert = Int32(-1)
                            if raw_expert >= Int32(0) and raw_expert < Int32(
                                route_num_experts
                            ):
                                expert = expert_map_flat[raw_expert].to(Int32)
                        if expert >= Int32(0) and expert < Int32(weight_num_experts):
                            valid_route = Int32(1)

                    hs0 = cutlass.Float32(0.0)
                    hs1 = cutlass.Float32(0.0)
                    hs2 = cutlass.Float32(0.0)
                    hs3 = cutlass.Float32(0.0)
                    col0 = block_col + sub * Int32(128) + lane * Int32(4)
                    if valid_route != Int32(0):
                        base = row * Int32(self.hidden_size) + col0
                        v0 = fc2_flat[base + Int32(0)].to(cutlass.Float32)
                        v1 = fc2_flat[base + Int32(1)].to(cutlass.Float32)
                        v2 = fc2_flat[base + Int32(2)].to(cutlass.Float32)
                        v3 = fc2_flat[base + Int32(3)].to(cutlass.Float32)
                        h0, h1, h2, h3 = self._had128_quad(v0, v1, v2, v3, lane)
                        if cutlass.const_expr(self.broadcast_svh):
                            sbase = col0
                        else:
                            sbase = expert * Int32(self.hidden_size) + col0
                        hs0 = h0 * svh_flat[sbase + Int32(0)].to(cutlass.Float32)
                        hs1 = h1 * svh_flat[sbase + Int32(1)].to(cutlass.Float32)
                        hs2 = h2 * svh_flat[sbase + Int32(2)].to(cutlass.Float32)
                        hs3 = h3 * svh_flat[sbase + Int32(3)].to(cutlass.Float32)
                    value_base = route * Int32(512) + sub * Int32(128) + lane * Int32(4)
                    if route < Int32(self.topk):
                        route_values[value_base + Int32(0)] = hs0
                        route_values[value_base + Int32(1)] = hs1
                        route_values[value_base + Int32(2)] = hs2
                        route_values[value_base + Int32(3)] = hs3
                        if lane == Int32(0) and sub == Int32(0):
                            weight = cutlass.Float32(0.0)
                            if valid_route != Int32(0):
                                weight = topk_weights_flat[row].to(cutlass.Float32)
                            route_weights[route] = weight
                cute.arch.sync_threads()

                # Four warps reduce one H128 subblock each.  The first 512
                # shared values become the weighted, ordinary-unrotated H512
                # vector, ready for the exact intermediate-Hadamard residual transform.
                if warp < Int32(4):
                    sub = warp
                    acc0 = cutlass.Float32(0.0)
                    acc1 = cutlass.Float32(0.0)
                    acc2 = cutlass.Float32(0.0)
                    acc3 = cutlass.Float32(0.0)
                    for route in cutlass.range_constexpr(self.topk):
                        value_base = (
                            Int32(route * 512) + sub * Int32(128) + lane * Int32(4)
                        )
                        weight = route_weights[Int32(route)]
                        acc0 += route_values[value_base + Int32(0)] * weight
                        acc1 += route_values[value_base + Int32(1)] * weight
                        acc2 += route_values[value_base + Int32(2)] * weight
                        acc3 += route_values[value_base + Int32(3)] * weight
                    acc0, acc1, acc2, acc3 = self._had128_quad(
                        acc0, acc1, acc2, acc3, lane
                    )
                    reduced_base = sub * Int32(128) + lane * Int32(4)
                    route_values[reduced_base + Int32(0)] = acc0
                    route_values[reduced_base + Int32(1)] = acc1
                    route_values[reduced_base + Int32(2)] = acc2
                    route_values[reduced_base + Int32(3)] = acc3
                cute.arch.sync_threads()

                if warp == Int32(0):
                    elem = lane * Int32(4)
                    for reg in cutlass.range_constexpr(4):
                        off = elem + Int32(reg)
                        o0, o1, o2, o3 = self._had4_normalized(
                            route_values[off + Int32(0)],
                            route_values[off + Int32(128)],
                            route_values[off + Int32(256)],
                            route_values[off + Int32(384)],
                        )
                        out_base = token * Int32(self.hidden_size) + block_col + off
                        output_flat[out_base + Int32(0)] = o0
                        output_flat[out_base + Int32(128)] = o1
                        output_flat[out_base + Int32(256)] = o2
                        output_flat[out_base + Int32(384)] = o3
            return
        if cutlass.const_expr(self.full_rotation):
            tid = Int32(tidx)
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            unit = Int32(bidx)
            nblk = Int32(self.hidden_size // 128)
            total_units = active_m * nblk
            if unit < total_units:
                token = unit // nblk
                blk = unit - token * nblk
                col0 = blk * Int32(128) + lane * Int32(4)
                route_values_ptr = cute.arch.alloc_smem(
                    cutlass.Float32, self.topk * 128
                )
                route_values = cute.make_tensor(
                    route_values_ptr, cute.make_layout(self.topk * 128)
                )
                route_weights_ptr = cute.arch.alloc_smem(cutlass.Float32, self.topk)
                route_weights = cute.make_tensor(
                    route_weights_ptr, cute.make_layout(self.topk)
                )
                for route_group in cutlass.range_constexpr(
                    (self.topk + self.route_warps - 1) // self.route_warps
                ):
                    route = warp + Int32(route_group * self.route_warps)
                    valid_route = Int32(0)
                    expert = Int32(-1)
                    row = token * Int32(self.topk) + route
                    if route < Int32(self.topk):
                        raw_expert = self._route_expert_id(route_expert_ids_flat, row)
                        expert = raw_expert
                        if cutlass.const_expr(self.use_expert_map):
                            expert = Int32(-1)
                            if raw_expert >= Int32(0) and raw_expert < Int32(
                                route_num_experts
                            ):
                                expert = expert_map_flat[raw_expert].to(Int32)
                        if expert >= Int32(0) and expert < Int32(weight_num_experts):
                            valid_route = Int32(1)

                    hs0 = cutlass.Float32(0.0)
                    hs1 = cutlass.Float32(0.0)
                    hs2 = cutlass.Float32(0.0)
                    hs3 = cutlass.Float32(0.0)
                    if valid_route != Int32(0):
                        base = row * Int32(self.hidden_size) + col0
                        v0 = fc2_flat[base + Int32(0)].to(cutlass.Float32)
                        v1 = fc2_flat[base + Int32(1)].to(cutlass.Float32)
                        v2 = fc2_flat[base + Int32(2)].to(cutlass.Float32)
                        v3 = fc2_flat[base + Int32(3)].to(cutlass.Float32)
                        h0, h1, h2, h3 = self._had128_quad(v0, v1, v2, v3, lane)
                        if cutlass.const_expr(self.broadcast_svh):
                            sbase = col0
                        else:
                            sbase = expert * Int32(self.hidden_size) + col0
                        s0 = svh_flat[sbase + Int32(0)].to(cutlass.Float32)
                        s1 = svh_flat[sbase + Int32(1)].to(cutlass.Float32)
                        s2 = svh_flat[sbase + Int32(2)].to(cutlass.Float32)
                        s3 = svh_flat[sbase + Int32(3)].to(cutlass.Float32)
                        hs0 = h0 * s0
                        hs1 = h1 * s1
                        hs2 = h2 * s2
                        hs3 = h3 * s3
                    value_base = route * Int32(128) + lane * Int32(4)
                    if route < Int32(self.topk):
                        route_values[value_base + Int32(0)] = hs0
                        route_values[value_base + Int32(1)] = hs1
                        route_values[value_base + Int32(2)] = hs2
                        route_values[value_base + Int32(3)] = hs3
                        if lane == Int32(0):
                            weight = cutlass.Float32(0.0)
                            if valid_route != Int32(0):
                                weight = topk_weights_flat[row].to(cutlass.Float32)
                            route_weights[route] = weight
                cute.arch.sync_threads()

                if warp == Int32(0):
                    acc0 = cutlass.Float32(0.0)
                    acc1 = cutlass.Float32(0.0)
                    acc2 = cutlass.Float32(0.0)
                    acc3 = cutlass.Float32(0.0)
                    for route in cutlass.range_constexpr(self.topk):
                        value_base = Int32(route * 128) + lane * Int32(4)
                        weight = route_weights[Int32(route)]
                        acc0 += route_values[value_base + Int32(0)] * weight
                        acc1 += route_values[value_base + Int32(1)] * weight
                        acc2 += route_values[value_base + Int32(2)] * weight
                        acc3 += route_values[value_base + Int32(3)] * weight
                    out_base = token * Int32(self.hidden_size) + col0
                    output_flat[out_base + Int32(0)] = acc0
                    output_flat[out_base + Int32(1)] = acc1
                    output_flat[out_base + Int32(2)] = acc2
                    output_flat[out_base + Int32(3)] = acc3
            return
        idx = Int32(bidx) * Int32(self.cta_threads) + Int32(tidx)
        total = active_m * Int32(self.hidden_size)
        if idx < total:
            token = idx // Int32(self.hidden_size)
            col = idx - token * Int32(self.hidden_size)
            acc = cutlass.Float32(0.0)
            for route in cutlass.range_constexpr(self.topk):
                row = token * Int32(self.topk) + Int32(route)
                valid_route = Int32(1)
                raw_expert = self._route_expert_id(route_expert_ids_flat, row)
                if cutlass.const_expr(self.use_expert_map):
                    expert = Int32(-1)
                    if raw_expert >= Int32(0) and raw_expert < route_num_experts:
                        expert = expert_map_flat[raw_expert].to(Int32)
                    if expert < Int32(0) or expert >= weight_num_experts:
                        valid_route = Int32(0)
                elif raw_expert < Int32(0) or (
                    route_num_experts > Int32(0) and raw_expert >= route_num_experts
                ):
                    # Route packing drops negative (unrouted) ids and, without
                    # an expert map, ids at or above the route expert count
                    # (runtime route_num_experts; 0 = no bound), so FC2 never
                    # writes their rows; summing them would add stale scratch.
                    valid_route = Int32(0)
                if valid_route != Int32(0):
                    route_value = fc2_flat[
                        Int64(row) * Int64(self.hidden_size) + Int64(col)
                    ].to(cutlass.Float32)
                    acc += _materialize_w4a16_topk_route_f32(route_value)
            output_flat[idx] = self._cast_elem(acc)

    @cute.jit
    def _had128_quad(
        self,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
        lane: Int32,
    ):
        s0 = v0 + v1
        d0 = v0 - v1
        s1 = v2 + v3
        d1 = v2 - v3
        h0 = s0 + s1
        h1 = d0 + d1
        h2 = s0 - s1
        h3 = d0 - d1
        for i in cutlass.range_constexpr(5):
            st = 1 << i
            p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
            p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
            p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
            p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
            if (lane & Int32(st)) != Int32(0):
                h0 = p0 - h0
                h1 = p1 - h1
                h2 = p2 - h2
                h3 = p3 - h3
            else:
                h0 = p0 + h0
                h1 = p1 + h1
                h2 = p2 + h2
                h3 = p3 + h3
        rs = cutlass.Float32(0.088388347648)
        return h0 * rs, h1 * rs, h2 * rs, h3 * rs

    @cute.jit
    def _had4_normalized(
        self,
        v0: cutlass.Float32,
        v1: cutlass.Float32,
        v2: cutlass.Float32,
        v3: cutlass.Float32,
    ):
        s0 = v0 + v1
        d0 = v0 - v1
        s1 = v2 + v3
        d1 = v2 - v3
        rs = cutlass.Float32(0.5)
        return (
            (s0 + s1) * rs,
            (d0 + d1) * rs,
            (s0 - s1) * rs,
            (d0 - d1) * rs,
        )


_CACHE: dict[tuple, W4A16GemmCompileResult] = {}
_FUSED_CACHE: dict[tuple, W4A16FusedMoeCompileResult] = {}
_ACTIVATION_CACHE: dict[tuple, W4A16ActivationCompileResult] = {}
_SUM_CACHE: dict[tuple, W4A16TopKSumCompileResult] = {}
_SMALL_M_DIRECT_CACHE: dict[tuple, _W4A16SmallMDirectLaunch] = {}
_FC2_DIRECT_CACHE: dict[tuple, _W4A16FC2DirectLaunch] = {}
register_program_cache(_CACHE)
register_program_cache(_FUSED_CACHE)
register_program_cache(_ACTIVATION_CACHE)
register_program_cache(_SUM_CACHE)
register_program_cache(_SMALL_M_DIRECT_CACHE)
register_program_cache(_FC2_DIRECT_CACHE)


def _normalize_element_dtype(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    raise TypeError(f"unsupported W4A16 activation dtype {dtype}")


def _normalize_scale_format(scale_format: str) -> str:
    try:
        return _SCALE_FORMATS[scale_format.lower()]
    except KeyError as exc:
        raise ValueError(
            "scale_format must be one of 'e4m3_k16', 'e8m0_k32', "
            "'e4m3_k32', or 'iq2_xs', "
            f"got {scale_format!r}"
        ) from exc


def _scale_group_size(scale_format: str) -> int:
    scale_format = split_p1_rows_scale_format(_normalize_scale_format(scale_format))[1]
    if scale_format.endswith("_w2g64"):
        raise ValueError(f"split {scale_format} into its FC1 and FC2 formats first")
    # P3 rows share the P2 row groups (the kernels read them as prq2_r*).
    scale_format = scale_format.replace("prq3_r", "prq2_r")
    if scale_format in (_PRQ2_ROWS_SCALE_FORMAT, _PRQ1_ROWS_SCALE_FORMAT):
        return 128
    if scale_format == _PRQ2_ROWS64_SCALE_FORMAT:
        return 64
    if scale_format in (_PRQ2_ROWS32_SCALE_FORMAT, "prq1_r32"):
        return 32
    if scale_format in (_PRQ2_ROWS16_SCALE_FORMAT, "prq1_r16"):
        return 16
    if scale_format.startswith("prq2_g"):
        return int(scale_format.removeprefix("prq2_g"))
    if scale_format.startswith("prq"):
        raise ValueError(f"no scale group size for {scale_format!r}")
    return (
        32
        if _normalize_scale_format(scale_format)
        in (
            "e8m0_k32",
            "e4m3_k32",
        )
        else 16
    )


def _scale_fake_int32_elements(
    *,
    num_experts: int,
    size_k: int,
    size_n: int,
    scale_format: str,
    allow_k_tail: bool = False,
    allow_n_tail: bool = False,
) -> int:
    group_size = _scale_group_size(scale_format)
    if int(size_n) % 16 != 0:
        raise ValueError(f"W4A16 {scale_format} scales require size_n divisible by 16")
    if int(size_k) % group_size != 0 and not allow_k_tail:
        raise ValueError(
            f"W4A16 {scale_format} scales require size_k divisible by {group_size}, "
            f"got {size_k}"
        )
    groups_k = (
        _covering_count(int(size_k), group_size)
        if allow_k_tail
        else int(size_k) // group_size
    )
    scale_size_n = (
        _e8m0_logical_tail_scale_n(int(size_n)) if allow_n_tail else int(size_n)
    )
    return int(num_experts) * groups_k * (scale_size_n // 4)


def _cutlass_element_dtype(element_dtype: str):
    if element_dtype == "bf16":
        return cutlass.BFloat16
    if element_dtype == "fp16":
        return cutlass.Float16
    raise ValueError(f"unsupported element_dtype {element_dtype!r}")


def _small_m_direct_supported(
    *,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    apply_router_weight_on_input: bool,
    swiglu_limit: float | None,
    swiglu_alpha: float,
    swiglu_beta: float,
    element_dtype: str,
    weight_layout: str,
    w13_layout: str,
    scale_format: str = "e4m3_k16",
    expert_map: torch.Tensor | None = None,
) -> bool:
    if os.environ.get("B12X_W4A16_SMALL_M_DIRECT", "1") == "0":
        return False
    activation = normalize_moe_activation(activation)
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_activation_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    if activation == SWIGLUOAI_UNINTERLEAVE and swiglu_limit is None:
        return False
    return (
        element_dtype == "bf16"
        # Packed serving weights use the W4A16 TC-decode path for small M.
        # The direct micro kernel is kept limited to native ModelOpt weights.
        and weight_layout == "modelopt"
        and w13_layout in ("w13", "w31")
        # The micro kernel has no GELU-tanh in W4A16 mode; the TC-decode path has it.
        and activation != "gelu_tanh"
        and not bool(apply_router_weight_on_input)
        and (swiglu_limit is None or activation in ("silu", SWIGLUOAI_UNINTERLEAVE))
        and expert_map is None
        and MoEMicroKernelW4A16SmallMDirect.is_supported(
            m=m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            topk=topk,
            num_experts=num_experts,
            scale_format=scale_format,
        )
    )


def _small_m_direct_host_barrier_reset_enabled() -> bool:
    """Whether to clear reusable small-M grid-barrier state before launch.

    The micro-kernel barrier resets its arrival counter and advances its epoch
    before releasing the grid, so completed launches can safely reuse both
    scalars.  Keep the historical host reset as the default while the
    persistent-epoch path is evaluated independently and end-to-end.
    """
    return os.environ.get("B12X_W4A16_SMALL_M_HOST_BARRIER_RESET", "1") != "0"


def _compile_w4a16_small_m_direct(
    *,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    fast_math: bool,
    topk_ids_dtype: torch.dtype,
    device: torch.device | None,
    scale_format: str = "e4m3_k16",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    w13_layout: str = "w13",
) -> _W4A16SmallMDirectLaunch:
    if topk_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("small-M W4A16 direct path requires int32/int64 topk_ids")
    activation = normalize_moe_activation(activation)
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_activation_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    cache_key = (
        "w4a16_small_m_direct",
        None if device is None else int(device.index or 0),
        int(m),
        int(hidden_size),
        int(intermediate_size),
        int(num_experts),
        int(topk),
        activation,
        bool(fast_math),
        topk_ids_dtype,
        scale_format,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
        w13_layout,
    )
    cached = _SMALL_M_DIRECT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    kernel = MoEMicroKernelW4A16SmallMDirect(
        activation=activation,
        fast_math=bool(fast_math),
        share_input_across_experts=(int(m) == 1),
        share_expert_scales=True,
        single_token=(int(m) == 1),
        scale_format=scale_format,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        w13_layout=w13_layout,
    )
    kernel.configure(
        int(m),
        int(hidden_size),
        int(intermediate_size),
        int(topk),
        int(num_experts),
        device=device,
    )

    def dummy(dt):
        return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=16)

    ids_dtype = cutlass.Int32 if topk_ids_dtype == torch.int32 else cutlass.Int64
    barrier_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        dummy(cutlass.BFloat16),
        dummy(cutlass.Uint8),
        dummy(cutlass.Uint8),
        dummy(cutlass.Float32),
        dummy(cutlass.Float32),
        dummy(cutlass.Float32),
        dummy(cutlass.Uint32),
        dummy(cutlass.Uint8),
        dummy(cutlass.Uint8),
        dummy(cutlass.Float32),
        dummy(ids_dtype),
        dummy(cutlass.Float32),
        dummy(cutlass.BFloat16),
        barrier_fake,
        barrier_fake,
        Int32(num_experts),
        Int32(m),
        Int32(kernel.grid_x),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_facts(
            "moe.w4a16.small_m_direct",
            3,
            ("device_index", None if device is None else int(device.index or 0)),
            ("m", int(m)),
            ("hidden_size", int(hidden_size)),
            ("intermediate_size", int(intermediate_size)),
            ("num_experts", int(num_experts)),
            ("topk", int(topk)),
            ("activation", activation),
            ("fast_math", bool(fast_math)),
            ("topk_ids_dtype", str(topk_ids_dtype)),
            ("scale_format", scale_format),
            ("swiglu_limit", swiglu_limit),
            ("swiglu_alpha", swiglu_alpha),
            ("swiglu_beta", swiglu_beta),
            ("w13_layout", w13_layout),
            ("grid_x", int(kernel.grid_x)),
        ),
    )
    launch = _W4A16SmallMDirectLaunch(
        compiled=compiled,
        grid_x=int(kernel.grid_x),
        m=int(m),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_experts=int(num_experts),
        topk=int(topk),
        activation=activation,
        fast_math=bool(fast_math),
        topk_ids_dtype=topk_ids_dtype,
    )
    _SMALL_M_DIRECT_CACHE[cache_key] = launch
    return launch


def _w4a16_fc2_direct_expert_capacity(num_experts: int) -> int:
    """Return the compile-time capacity bucket for FC2-only X4T endpoints.

    The resident endpoint count is runtime artifact data. Keeping a bounded
    power-of-two capacity in the CuTe tensor type avoids one compilation per
    layer without changing route-ID based address arithmetic.
    """

    num_experts = int(num_experts)
    if num_experts < 1:
        raise ValueError("W4A16 FC2-only execution requires at least one expert")
    return max(
        _FC2_DIRECT_MIN_EXPERT_CAPACITY,
        1 << (num_experts - 1).bit_length(),
    )


def _compile_w4a16_fc2_direct(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk_ids_dtype: torch.dtype,
    device: torch.device,
) -> _W4A16FC2DirectLaunch:
    """Compile the runtime-M native-MXFP4 FC2-only microkernel."""

    if topk_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("W4A16 FC2-only route IDs must be int32 or int64")
    # Expert count changes the fake tensor extent used by CuTe, but it does
    # not change the FC2 address arithmetic: every access is based on the
    # runtime route ID and fixed per-expert strides.  Compiling the exact
    # resident count made a model with matrix-granular endpoints JIT one
    # otherwise-identical kernel per layer.  Use a capacity bucket instead;
    # route validation still guarantees IDs are within the actual tensors.
    expert_capacity = _w4a16_fc2_direct_expert_capacity(num_experts)
    cache_key = (
        "w4a16_fc2_direct",
        int(device.index or 0),
        int(hidden_size),
        int(intermediate_size),
        int(expert_capacity),
        topk_ids_dtype,
    )
    cached = _FC2_DIRECT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    kernel = MoEMicroKernelW4A16SmallMDirect(
        activation="silu",
        fast_math=False,
        share_input_across_experts=False,
        share_expert_scales=True,
        single_token=False,
        scale_format="e8m0_k32",
        compile_time_phase=2,
    )
    # m=2 selects the runtime-M body. FC2 does not retain token activations in
    # registers, so the compiled loop remains valid above the fused kernel's
    # ordinary eight-token ceiling.
    kernel.configure(
        2,
        int(hidden_size),
        int(intermediate_size),
        1,
        int(expert_capacity),
        device=device,
    )

    def dummy(dt):
        return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=16)

    ids_dtype = cutlass.Int32 if topk_ids_dtype == torch.int32 else cutlass.Int64
    barrier_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        dummy(cutlass.BFloat16),
        dummy(cutlass.Uint8),
        dummy(cutlass.Uint8),
        dummy(cutlass.Float32),
        dummy(cutlass.Float32),
        dummy(cutlass.Float32),
        dummy(cutlass.Uint32),
        dummy(cutlass.Uint8),
        dummy(cutlass.Uint8),
        dummy(cutlass.Float32),
        dummy(ids_dtype),
        dummy(cutlass.Float32),
        dummy(cutlass.BFloat16),
        barrier_fake,
        barrier_fake,
        Int32(expert_capacity),
        Int32(2),
        Int32(kernel.grid_x),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_facts(
            "moe.w4a16.fc2_direct",
            5,
            ("device_index", int(device.index or 0)),
            ("hidden_size", int(hidden_size)),
            ("intermediate_size", int(intermediate_size)),
            ("expert_capacity", int(expert_capacity)),
            ("topk_ids_dtype", str(topk_ids_dtype)),
            ("grid_x", int(kernel.grid_x)),
        ),
    )
    launch = _W4A16FC2DirectLaunch(
        compiled=compiled,
        grid_x=int(kernel.grid_x),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_experts=int(expert_capacity),
        topk_ids_dtype=topk_ids_dtype,
    )
    _FC2_DIRECT_CACHE[cache_key] = launch
    return launch


def compile_w4a16_gemm(
    *,
    size_m: int,
    size_n: int,
    size_k: int,
    num_experts: int,
    top_k: int,
    mul_topk_weights: bool,
    tile_n: int,
    tile_k: int,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str = "bf16",
    weight_layout: str = "packed",
    scale_format: str = "e4m3_k16",
    w13_layout: str = "packed",
    trellis_bits: int = 3,
    trellis_codebook: str = LUT_E4M3,
    trellis_pair_kind: str | None = None,
    trellis_rate_axis: str | None = None,
    dense_route_fast_path: bool = False,
    schedule_whole_tiles: bool | None = None,
) -> W4A16GemmCompileResult:
    """Compile one standalone W4A16 GEMM.

    ``schedule_whole_tiles=None`` keeps the layout default: ``trellis_t256``
    computes every mn-tile over the full K in one CTA (m-invariant row bits).
    ``False`` compiles the stripe split-K schedule instead, whose launch grid
    sets how many CTAs share each tile's K range.
    """
    scale_format = _normalize_scale_format(scale_format)
    cutlass_dtype = _cutlass_element_dtype(element_dtype)
    if schedule_whole_tiles is None:
        schedule_whole_tiles = weight_layout == "trellis_t256"
    if torch.cuda.is_available():
        device = int(torch.cuda.current_device())
    else:
        device = None
    kernel = W4A16GemmKernel(
        size_m=size_m,
        size_n=size_n,
        size_k=size_k,
        num_experts=num_experts,
        top_k=top_k,
        mul_topk_weights=mul_topk_weights,
        tile_n=tile_n,
        tile_k=tile_k,
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        element_dtype=element_dtype,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        trellis_bits=trellis_bits,
        trellis_codebook=trellis_codebook,
        trellis_pair_kind=trellis_pair_kind,
        trellis_rate_axis=trellis_rate_axis,
        dense_route_fast_path=bool(dense_route_fast_path),
        schedule_whole_tiles=bool(schedule_whole_tiles),
    )
    cache_key = (
        "w4a16_gemm",
        device,
        kernel.__cache_key__,
    )
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(
            replace(
                cached, max_m_blocks=max_m_blocks, blocks_per_sm=kernel.blocks_per_sm
            ),
            cached.compiled,
        )

    compile_size_m = _fake_m_for_specialization(size_m)
    compile_route_blocks = 1
    compile_route_slots = compile_route_blocks * int(moe_block_size)
    a_fake = make_ptr(cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    if weight_layout == "trellis_t256":
        b_fake_elements = (
            num_experts * (size_k // 16) * (size_n // 16) * (8 * int(trellis_bits))
        )
    else:
        b_fake_elements = num_experts * (size_k // 16) * (size_n // 16 * 32)
    b_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (b_fake_elements,),
        assumed_align=16,
    )
    c_fake = make_ptr(cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    scales_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (
            _scale_fake_int32_elements(
                num_experts=num_experts,
                size_k=size_k,
                size_n=size_n,
                scale_format=scale_format,
                # PRQ row planes: a partial last scale group (K % G != 0).
                allow_k_tail=weight_layout == "prq2"
                and scale_format in _PRQ2_ROWS_SCALE_FORMATS,
            ),
        ),
        assumed_align=16,
    )
    global_scale_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (num_experts,),
        assumed_align=16,
    )
    packed_routes_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (compile_route_slots,),
        assumed_align=16,
    )
    block_experts_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (compile_route_blocks,),
        assumed_align=16,
    )
    route_count_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    topk_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (compile_size_m * top_k,),
        assumed_align=4,
    )
    c_tmp_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (
            max(
                size_n * compile_route_slots,
                4 * 256 * moe_block_size * 256,
            ),
        ),
        assumed_align=16,
    )
    locks_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (4 * 256,),
        assumed_align=16,
    )
    trellis_lut_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8,
        (_LUT_E4M3_VALUE_TABLE_ENTRIES,),
        assumed_align=16,
    )

    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        a_fake,
        a_fake,
        b_fake,
        c_fake,
        scales_fake,
        global_scale_fake,
        packed_routes_fake,
        block_experts_fake,
        route_count_fake,
        topk_fake,
        c_tmp_fake,
        locks_fake,
        trellis_lut_fake,
        Int32(compile_size_m),
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.gemm",
            4,
            cache_key,
        ),
    )
    result = W4A16GemmCompileResult(
        compiled=compiled,
        tile_n=tile_n,
        tile_k=tile_k,
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        blocks_per_sm=kernel.blocks_per_sm,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        dense_route_fast_path=bool(dense_route_fast_path),
        trellis_bits=int(trellis_bits),
        trellis_codebook=str(trellis_codebook).lower(),
        trellis_pair_kind=trellis_pair_kind,
        trellis_rate_axis=trellis_rate_axis,
        schedule_whole_tiles=kernel.schedule_whole_tiles,
    )
    attach_programs(result, compiled)
    _CACHE[cache_key] = result
    return result


def compile_w4a16_fused_moe(
    *,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    activation: str,
    apply_router_weight_on_input: bool,
    zero_fc2_output: bool,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str = "bf16",
    fast_math: bool = True,
    sms: int,
    max_shared_mem: int,
    direct_token_capacity: int | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    weight_layout: str = "packed",
    scale_format: str = "e4m3_k16",
    w13_layout: str = "w13",
    trellis_bits: int = 3,
    trellis_codebook: str = LUT_E4M3,
    fc1_trellis_pair_kind: str | None = None,
    fc2_trellis_pair_kind: str | None = None,
    direct_topk_routes: bool = False,
    use_expert_map: bool = False,
    tc_decode_fused_sum: bool = False,
    prefill_fused_sum_fp32: bool = False,
    collect_activation_amax: bool = False,
    force_tile_config: tuple[int, int, int, int] | None = None,
    pipeline_stages: int | None = None,
    skip_empty_m_blocks: bool | None = None,
    intermediate_rotation: bool = False,
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    rotation_input_dtype: str | None = None,
    broadcast_suh: bool = False,
    trellis_decode_table: str = "auto",
    _require_cached: bool = False,
    small_m_occupancy: int | None = None,
    prq2_a4: bool = False,
    prq_w2s: bool = False,
    prq2_a4_static: bool = False,
) -> W4A16FusedMoeCompileResult:
    if small_m_occupancy is None:
        small_m_occupancy = _w4a16_small_m_occupancy()
    scale_format = _normalize_scale_format(scale_format)
    prq1 = scale_format in P1_ROWS_SCALE_FORMATS
    prq3 = scale_format in (
        _PRQ3_ROWS_SCALE_FORMAT,
        _PRQ3_ROWS_W2G64_SCALE_FORMAT,
        *_PRQ3_ROWS_SMALL_GROUP_SCALE_FORMATS,
    )
    requested_scale_format = scale_format
    # The P1 seed codebook rides in the scale format (prq1_knuth64_r128, ...).
    p1_codebook, scale_format = split_p1_rows_scale_format(scale_format)
    if prq1:
        if weight_layout != "prq2":
            raise ValueError("prq1 scales require PRQ2-layout (row-plane) weights")
        # P1 runs the prq2_r128[_w2g64] tile and stage choices with the GEMM prq1 flag.
        scale_format = scale_format.replace("prq1_", "prq2_")
    if prq3:
        if weight_layout != "prq2":
            raise ValueError("prq3 scales require PRQ2-layout (row-plane) weights")
        # P3 runs the prq2_r128[_w2g64] tile and stage choices with the GEMM prq3 flag.
        scale_format = scale_format.replace("prq3_", "prq2_")
    fc1_scale_format, fc2_scale_format = _split_prq2_scale_format(scale_format)
    intermediate_rotation = bool(intermediate_rotation)
    full_rotation = bool(full_rotation)
    intermediate_hadamard = bool(intermediate_hadamard)
    rotation_input_dtype = (
        element_dtype if rotation_input_dtype is None else str(rotation_input_dtype)
    )
    cutlass_dtype = _cutlass_element_dtype(element_dtype)
    device = int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    activation = normalize_moe_activation(activation)
    is_gated = validate_activation(activation)
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_activation_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    if weight_layout not in _WEIGHT_LAYOUTS:
        raise ValueError(f"unsupported W4A16 weight_layout {weight_layout!r}")
    trellis_bits = int(trellis_bits)
    if weight_layout == "trellis_t256":
        if trellis_bits not in _TRELLIS256_BITS:
            raise ValueError(
                f"trellis_t256 bits must be one of {_TRELLIS256_BITS}, got {trellis_bits}"
            )
    elif trellis_bits != 3:
        raise ValueError("trellis_bits is only valid for trellis_t256 weights")
    # Existing 3-bpw scheduling was conservatively planned as 4 bpw. Keep that
    # grid contract stable for D6; widen only the 5/6-bpw specializations.
    weight_bits = max(4, trellis_bits) if weight_layout == "trellis_t256" else 4
    # GATE 5: the PRODUCTION 256-weight-tile fused-megakernel B-staging is now
    # wired (per-warp native [K/16,N/16,8*bits u32] tile staging + the per-lane
    # bitrate-specialized read) and ADMITTED at 3 bpw against a full-GEMM
    # numeric oracle (megakernel FC1->silu->FC2 vs a torch reference over tiles;
    # tests/test_trellis256_fullgemm_oracle.py, max rel-err <= 2^-6).  The GATE-4
    # NotImplementedError gate is therefore lifted.  See GATE5_RESULT.md.
    if weight_layout == "modelopt":
        if w13_layout not in _MODEL_OPT_W13_LAYOUTS:
            raise ValueError(f"unsupported W4A16 w13_layout {w13_layout!r}")
    elif weight_layout == "trellis_t256":
        if w13_layout not in _TRELLIS256_W13_LAYOUTS:
            raise ValueError(f"unsupported trellis_t256 w13_layout {w13_layout!r}")
    else:
        w13_layout = "packed"
    direct_topk_routes = bool(direct_topk_routes)
    use_expert_map = bool(use_expert_map)
    tc_decode_fused_sum = bool(tc_decode_fused_sum)
    prefill_fused_sum_fp32 = bool(prefill_fused_sum_fp32)
    if tc_decode_fused_sum and prefill_fused_sum_fp32:
        raise ValueError(
            "TC-decode and large-M FP32 route reduction are mutually exclusive"
        )
    if use_expert_map and not direct_topk_routes:
        raise ValueError("use_expert_map requires direct_topk_routes")
    collect_activation_amax = bool(collect_activation_amax)
    if collect_activation_amax and (
        direct_topk_routes or tc_decode_fused_sum or prefill_fused_sum_fp32
    ):
        raise ValueError(
            "W4A16 activation amax collection requires the route-packed fused path"
        )
    if collect_activation_amax and intermediate_rotation:
        raise ValueError(
            "W4A16 activation amax collection is incompatible with intermediate rotation"
        )
    if full_rotation:
        if not intermediate_rotation:
            raise ValueError("full_rotation requires intermediate_rotation")
        if weight_layout != "trellis_t256":
            raise ValueError("full_rotation is only supported for trellis_t256")
        if element_dtype != "fp16":
            raise ValueError("full_rotation requires element_dtype='fp16'")
        if rotation_input_dtype not in {"bf16", "fp16"}:
            raise ValueError(
                "rotation_input_dtype must be 'bf16' or 'fp16' for full_rotation"
            )
        if tc_decode_fused_sum or prefill_fused_sum_fp32:
            raise ValueError("full_rotation is incompatible with fused route reduction")
        if apply_router_weight_on_input:
            raise ValueError(
                "full_rotation requires apply_router_weight_on_input=False"
            )
    if intermediate_hadamard and not full_rotation:
        raise ValueError("intermediate_hadamard requires full_rotation")
    if collect_activation_amax and weight_layout == "trellis_t256":
        raise NotImplementedError(
            "trellis_t256 activation-amax collection is not exposed through the "
            "registered launch ABI; refusing to compile a bitrate-ambiguous kernel"
        )
    # The TC-decode path validates M in {1,2,4,8} itself and uses direct-topk
    # routing for the whole {1,2,4,8} range, so it lifts the default decode cap.
    direct_topk_m_cap = (
        _W4A16_SMALL_M_DIRECT_MAX_M
        if tc_decode_fused_sum or use_expert_map
        else _MAX_DIRECT_TOPK_ROUTE_M
    )
    direct_weight_layout_ok = weight_layout in {
        "packed",
        "iq2_xs",
        "iq2_xxs",
        "q8_0",
        "prq2",
    } or (full_rotation and weight_layout == "trellis_t256")
    if direct_topk_routes and (
        int(size_m) > direct_topk_m_cap
        or not direct_weight_layout_ok
        or bool(zero_fc2_output)
    ):
        raise ValueError(
            "direct_topk_routes is only valid for supported small-M W4A16 decode"
        )
    fc1_cols = int(intermediate_size) * (2 if is_gated else 1)
    routed_rows = int(size_m) * int(top_k)
    # Logical K/N tails are needed for every shard the tile table can't
    # divide, not just sub-32 ones: 2048/TP6 = 352 and 3072/TP16 = 192 are
    # 32-aligned yet have no dividing tile_k/tile_n. %32 shards are the
    # ceil-scale-grid subset of the same machinery (%32 != 0 implies
    # %128 != 0).
    allow_native_logical_tail = (
        weight_layout == "modelopt"
        and scale_format == "e8m0_k32"
        and int(intermediate_size) % 128 != 0
    )
    # Each extra FC1 N tile re-reads the expert's input rows, so a gated FC1
    # with N = 64 mod 128 runs tile_n >= 128 tiles with a logical N tail.
    allow_fc1_logical_tail = allow_native_logical_tail or packed_e4m3_fc1_n_tail(
        fc1_cols,
        weight_layout=weight_layout,
        scale_format=scale_format,
        is_gated=is_gated,
    )
    if prq2_a4:
        # PRQ2 A4 pins its tile below; skip the generic selection (it has no
        # candidate for every A4 geometry, for example FC2 G64 rows).
        fc1_tile_k = fc1_tile_n = fc2_tile_k = fc2_tile_n = 128
        fc1_cta_threads = fc2_cta_threads = 128
    else:
        fc1_tile_k, fc1_tile_n, fc1_cta_threads, _ = _select_tile_config(
            problem_m=size_m,
            problem_n=fc1_cols,
            problem_k=hidden_size,
            top_k=top_k,
            moe_block_size=moe_block_size,
            sms=sms,
            max_shared_mem=max_shared_mem,
            scale_format=fc1_scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_fc1_logical_tail,
            small_m_occupancy=small_m_occupancy,
        )
        fc2_tile_k, fc2_tile_n, fc2_cta_threads, _ = _select_tile_config(
            problem_m=routed_rows,
            problem_n=hidden_size,
            problem_k=intermediate_size,
            top_k=1,
            moe_block_size=moe_block_size,
            sms=sms,
            max_shared_mem=max_shared_mem,
            scale_format=fc2_scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_native_logical_tail,
            small_m_occupancy=small_m_occupancy,
        )
        if fc1_cta_threads != fc2_cta_threads:
            common_cta_threads = min(fc1_cta_threads, fc2_cta_threads)
            fc1_tile_k, fc1_tile_n, fc1_cta_threads, _ = _select_tile_config(
                problem_m=size_m,
                problem_n=fc1_cols,
                problem_k=hidden_size,
                top_k=top_k,
                moe_block_size=moe_block_size,
                sms=sms,
                max_shared_mem=max_shared_mem,
                required_cta_threads=common_cta_threads,
                scale_format=fc1_scale_format,
                weight_layout=weight_layout,
                weight_bits=weight_bits,
                allow_logical_tail=allow_fc1_logical_tail,
                small_m_occupancy=small_m_occupancy,
            )
            fc2_tile_k, fc2_tile_n, fc2_cta_threads, _ = _select_tile_config(
                problem_m=routed_rows,
                problem_n=hidden_size,
                problem_k=intermediate_size,
                top_k=1,
                moe_block_size=moe_block_size,
                sms=sms,
                max_shared_mem=max_shared_mem,
                required_cta_threads=common_cta_threads,
                scale_format=fc2_scale_format,
                weight_layout=weight_layout,
                weight_bits=weight_bits,
                allow_logical_tail=allow_native_logical_tail,
                small_m_occupancy=small_m_occupancy,
            )
            if fc1_cta_threads != fc2_cta_threads:
                raise ValueError(
                    "fused W4A16 FC1/FC2 selected different thread counts: "
                    f"{fc1_cta_threads} vs {fc2_cta_threads}"
                )
        # PRQ2 row-major A4 planes at M <= 2: 128x64 tiles double the mn-tile count,
        # which balances the persistent waves at one CTA per SM (GB10 screen:
        # Nemotron-H E432/I2304 M1 +4.4% -> +1.2% against IQ2; no shape slower at M <= 2).
        if (
            weight_layout == "prq2"
            and scale_format in _PRQ2_ROWS_A16_TILE_FORMATS
            and int(moe_block_size) == 8
            and int(size_m) <= _PRQ2_ROWS_NARROW_MAX_M
            and all(
                _candidate_tile_fits(
                    problem_n=n,
                    problem_k=k,
                    cta_m_blocks=1,
                    tile_n=64,
                    tile_k=128,
                    cta_threads=128,
                    max_shared_mem=int(max_shared_mem) - 512,
                    scale_format=(
                        fc1_scale_format if k == hidden_size else fc2_scale_format
                    ),
                    weight_layout=weight_layout,
                    weight_bits=weight_bits,
                    uses_m_block_8=True,
                    small_m_occupancy=small_m_occupancy,
                )
                for n, k in ((fc1_cols, hidden_size), (hidden_size, intermediate_size))
            )
        ):
            fc1_tile_k, fc1_tile_n, fc1_cta_threads = 128, 64, 128
            fc2_tile_k, fc2_tile_n, fc2_cta_threads = 128, 64, 128
        # TC-decode FC1 wide-N override (single-wave-collapse sizes only): in the m8
        # fused path the host right-sizes grid_x to the FC1 mn-tile count and forces
        # one whole mn-tile per CTA over the full K. With the default fc1_tile_n=128,
        # FC1 (N=fc1_cols=2*intermediate_size) produces size_m*top_k*(fc1_cols/128)
        # mn-tiles. For TP=2 I_tp=1024 (fc1_cols=2048 => 16 n-tiles/route) bs=1 is
        # 96 tiles (<= 188 SMs, one wave); bs=2 is 192 -- JUST over the single-wave
        # SM cap -- forcing a 2-wave launch of grid_x=96 (half the machine idle per
        # wave, a serialized second FC1 wave of pure tail latency on the bandwidth-
        # bound decode). Widening FC1 to tile_n=256 (256-wide N slab per CTA over
        # full K; tile_k=64 keeps cta_threads=256) HALVES FC1's mn-tile count, so
        # bs=2 collapses to 96 tiles = exactly ONE wave, removing that whole second
        # FC1 wave. The narrower tile_k=64 is slower per-tile, so we apply this ONLY
        # where it turns a 2-wave launch into a 1-wave launch: the default 128-wide
        # FC1 spans 2 waves (sms < default_mn_tiles <= 2*sms) AND the wide tile fits
        # in one (default/2 <= sms). bs=1 (one wave already) and bs>=4 (still multi-
        # wave after halving) keep the faster default 128x128 tile.
        # Guarded by fc1_cols%256==0, smem-fit, and 256-thread geometry so the fused
        # FC1/FC2 single-thread-geometry contract is preserved.
        default_fc1_mn_tiles = (
            int(size_m) * int(top_k) * (int(fc1_cols) // int(fc1_tile_n))
            if fc1_tile_n > 0
            else 0
        )
        if (
            bool(tc_decode_fused_sum)
            and weight_layout not in _COMPACT_BLOCK_LAYOUTS
            and int(fc1_cols) % 256 == 0
            and fc1_tile_n == 128
            and (fc1_tile_n * fc1_tile_k) // 64 == 256
            and int(sms) < default_fc1_mn_tiles <= 2 * int(sms)
            and (default_fc1_mn_tiles // 2) <= int(sms)
        ):
            wide_fc1_tile_k = 64
            if _candidate_tile_fits(
                problem_n=fc1_cols,
                problem_k=hidden_size,
                cta_m_blocks=_covering_count(moe_block_size, 16),
                tile_n=256,
                tile_k=wide_fc1_tile_k,
                cta_threads=256,
                max_shared_mem=int(max_shared_mem) - 512,
                scale_format=fc1_scale_format,
                weight_layout=weight_layout,
                weight_bits=weight_bits,
                small_m_occupancy=small_m_occupancy,
            ):
                fc1_tile_n = 256
                fc1_tile_k = wide_fc1_tile_k
                fc1_cta_threads = 256
        # Packed decode FC2 wide-N override: the direct path right-sizes grid_x to
        # the FC1 mn-tile count, while the expert-packed path uses the same
        # persistent cap with a device-known live block count. FC2
        # (N=hidden_size, K=intermediate_size) with the default tile_n=128 produces
        # route_blocks*(hidden_size/128) mn-tiles -- roughly double FC1's count --
        # so FC2 would need ~2 persistent waves while FC1 fits in 1; that second
        # FC2 wave is pure serialized tail latency on the bandwidth-bound decode.
        # Selecting tile_n=256 for FC2 (a 256-wide N slab per CTA over full K)
        # halves FC2's mn-tile count so it also fits one wave. Guarded by smem-fit,
        # hidden_size%256==0, and matching cta_threads so the fused single
        # thread-geometry contract is preserved.
        if (
            weight_layout == "packed"
            and int(moe_block_size) == 8
            and int(size_m) <= _TC_DECODE_MAX_M
            and int(hidden_size) % 256 == 0
            and fc2_tile_n == 128
            and fc1_cta_threads == 256
        ):
            wide_fc2_tile_k = 64
            if _candidate_tile_fits(
                problem_n=hidden_size,
                problem_k=intermediate_size,
                cta_m_blocks=_covering_count(moe_block_size, 16),
                tile_n=256,
                tile_k=wide_fc2_tile_k,
                cta_threads=256,
                max_shared_mem=int(max_shared_mem) - 512,
                scale_format=fc2_scale_format,
                weight_layout=weight_layout,
                weight_bits=weight_bits,
                small_m_occupancy=small_m_occupancy,
            ):
                fc2_tile_n = 256
                fc2_tile_k = wide_fc2_tile_k
                fc2_cta_threads = 256
        # TC-decode FC2 ultra-wide override (perfect wave-balance with FC1): the
        # persistent grid_x is right-sized to FC1's mn-tile count. After the FC1/FC2
        # wide-N (tile_n=256) overrides, bs=2 still has FC1=route_blocks*8 tiles vs
        # FC2=route_blocks*16 tiles -- FC2 is DOUBLE FC1 and thus needs a second
        # persistent wave at grid_x sized to FC1. That FC2 second wave is pure
        # serialized tail latency on the bandwidth-bound decode. Widening FC2 to
        # tile_n=512 (a 512-wide N slab per CTA over full K) halves FC2's mn-tile
        # count again so FC2 == FC1's tile count and fits the SAME single wave. A
        # 512-wide N tile needs tile_k=32 to keep cta_threads=256 (512*32/64); that
        # is below the generic tile_k>=64 fits-floor, so we validate the footprint
        # directly here. tile_k=32 == the e8m0_k32 scale group, so cta_k_blocks=2
        # with one e8m0 scale group per k-tile -- the existing scale layout is a
        # clean covering. Fire ONLY when it drops FC2 from >1 wave to FC1's wave
        # count (bs=2). Numerically identical: only the FC2 output-tile width changes.
        fc1_mn_after = (
            int(size_m) * int(top_k) * (int(fc1_cols) // int(fc1_tile_n))
            if fc1_tile_n > 0
            else 0
        )
        fc2_mn_after = (
            int(size_m) * int(top_k) * (int(hidden_size) // int(fc2_tile_n))
            if fc2_tile_n > 0
            else 0
        )
        if (
            bool(tc_decode_fused_sum)
            and int(hidden_size) % 512 == 0
            and fc2_tile_n == 256
            and fc1_cta_threads == 256
            and fc1_mn_after > 0
            and fc2_mn_after > fc1_mn_after
            and (fc2_mn_after // 2) <= fc1_mn_after
            and fc1_mn_after <= int(sms)
        ):
            ultra_fc2_tile_k = 32
            if _candidate_tile_fits(
                problem_n=hidden_size,
                problem_k=intermediate_size,
                cta_m_blocks=_covering_count(moe_block_size, 16),
                tile_n=512,
                tile_k=ultra_fc2_tile_k,
                cta_threads=256,
                max_shared_mem=int(max_shared_mem) - 512,
                scale_format=fc2_scale_format,
                weight_layout=weight_layout,
                weight_bits=weight_bits,
                allow_qualified_fc2_tile=True,
                small_m_occupancy=small_m_occupancy,
            ):
                fc2_tile_n = 512
                fc2_tile_k = ultra_fc2_tile_k
                fc2_cta_threads = 256
    if prq2_a4:
        # PRQ2 A4: the 128x128 PRQ2 row tile with 128 threads (one K64 per warp).
        if force_tile_config is not None:
            raise ValueError(
                "PRQ2 A4 uses a fixed tile; force_tile_config is not supported"
            )
        if (
            direct_topk_routes
            or use_expert_map
            or tc_decode_fused_sum
            or collect_activation_amax
            or intermediate_rotation
            or full_rotation
            or intermediate_hadamard
        ):
            raise ValueError(
                "PRQ2 A4 runs packed routes only, without activation amax or rotations"
            )
        fc1_tile_k, fc1_tile_n, fc1_cta_threads = 128, 128, 128
        fc2_tile_k, fc2_tile_n, fc2_cta_threads = 128, 128, 128
        if pipeline_stages is None:
            # Three stages fit two CTAs per SM (GB10, Nemotron-H N 8-128: faster
            # than one CTA with four stages). One token with a long FC1 K (hidden
            # >= 2048): four stages keep more of each tile's K in flight (GB10
            # screen: E512/I640 N1 75.4 -> 70.7 us; top-22 with K 1024
            # was 1.7% slower, so K 1024 keeps three).
            pipeline_stages = int(
                os.environ.get(
                    "B12X_PRQ2_A4_STAGES",
                    "4"
                    if int(size_m) == 1
                    and scale_format in _PRQ2_ROWS_A16_TILE_FORMATS
                    and int(hidden_size) >= 2048
                    else "3",
                )
            )
    # PRQ2 A16 (elif: not prq2_a4) on the row-major A4 planes at route blocks
    # of 16 to 64 rows. The generic occupancy pick falls back to 128x64 tiles with 128 threads here: the two
    # 128-byte seed slots per row make 64x256 too large at 4 stages and block 64,
    # and FC1 N = 2688 (E512/I2688) has no 256-wide tile. Use 128x128 with 4 stages at
    # blocks 16 and 32, and 64x256 (else 128x128) with 3 stages at block 64.
    # GB10 cold-L2 screen (A16 time, IQ2 A16 time): Nemotron-H E432/I2304 N=512
    # 3536 -> 2688 us (IQ2 3107), N=4096 12037 -> 7915 us (IQ2 7928); E512/I2688
    # E512/I2688 N=512 5493 -> 4353 us (IQ2 4350), N=4096 25508 -> 18634 us
    # (IQ2 18885). An explicit stage pin skips this choice. An explicit tile pin
    # keeps its tiles but takes these stages, so that the calibrated custom op,
    # which re-pins the selected tiles, compiles the same launch.
    elif (
        weight_layout == "prq2"
        and scale_format in _PRQ2_ROWS_A16_TILE_FORMATS
        and int(moe_block_size) > 8
        and pipeline_stages is None
    ):
        cta_m_blocks = _covering_count(moe_block_size, 16)
        rows_stages = 4 if cta_m_blocks <= 2 else 3
        rows_tiles = ((64, 256), (128, 128)) if cta_m_blocks > 2 else ((128, 128),)
        if force_tile_config is not None and {
            tuple(force_tile_config[:2]),
            tuple(force_tile_config[2:]),
        } <= set(rows_tiles):
            pipeline_stages = rows_stages

        def _prq2_rows_tile(problem_n: int, problem_k: int):
            for tile_k, tile_n in rows_tiles:
                if _candidate_tile_fits(
                    problem_n=problem_n,
                    problem_k=problem_k,
                    cta_m_blocks=cta_m_blocks,
                    tile_n=tile_n,
                    tile_k=tile_k,
                    cta_threads=256,
                    max_shared_mem=int(max_shared_mem) - 512,
                    scale_format=scale_format,
                    weight_layout=weight_layout,
                    weight_bits=weight_bits,
                    pipeline_stages=rows_stages,
                    small_m_occupancy=small_m_occupancy,
                ):
                    return tile_k, tile_n
            return None

        rows_fc1 = rows_fc2 = None
        if force_tile_config is None:
            rows_fc1 = _prq2_rows_tile(fc1_cols, hidden_size)
            rows_fc2 = _prq2_rows_tile(hidden_size, intermediate_size)
        if rows_fc1 is not None and rows_fc2 is not None:
            fc1_tile_k, fc1_tile_n = rows_fc1
            fc2_tile_k, fc2_tile_n = rows_fc2
            fc1_cta_threads = fc2_cta_threads = 256
            pipeline_stages = rows_stages
    if (
        not prq2_a4
        and weight_layout == "prq2"
        and scale_format in _PRQ2_ROWS_A16_TILE_FORMATS
        and direct_topk_routes
        and int(size_m) == 1
        and pipeline_stages is None
        and force_tile_config is None
        and not prq1
        and (fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n) == (128, 64, 128, 64)
    ):
        # PRQ2 A16 one-token direct routes: four stages on the 128x64 tiles
        # (GB10 sweep: Nemotron-H N1 65.5 -> 63.4 us, E512/I640 83.2 -> 80.9 us).
        # P1 keeps the automatic choice (three stages, several CTAs per SM; see
        # W4A16GemmKernel.prq1_a16_double_occupancy).
        pipeline_stages = 4
    if force_tile_config is not None:
        # Some weight layouts are packed for a specific CTA N-tile. An explicit
        # (fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n) tuple therefore pins
        # one geometry across every M regime. Tile values are part of the GEMM
        # cache key, so distinct packed layouts cannot collide.
        fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n = (
            int(v) for v in force_tile_config
        )
        fc1_cta_threads = (fc1_tile_n * fc1_tile_k) // 64
        fc2_cta_threads = (fc2_tile_n * fc2_tile_k) // 64
        if fc1_cta_threads != fc2_cta_threads:
            raise ValueError(
                "force_tile_config FC1/FC2 thread counts must match, got "
                f"{fc1_cta_threads} vs {fc2_cta_threads}"
            )
        for name, forced_pn, forced_pk, forced_tn, forced_tk in (
            ("fc1", fc1_cols, hidden_size, fc1_tile_n, fc1_tile_k),
            ("fc2", hidden_size, intermediate_size, fc2_tile_n, fc2_tile_k),
        ):
            if not _candidate_tile_fits(
                problem_n=forced_pn,
                problem_k=forced_pk,
                cta_m_blocks=_covering_count(moe_block_size, 16),
                tile_n=forced_tn,
                tile_k=forced_tk,
                cta_threads=fc1_cta_threads,
                max_shared_mem=int(max_shared_mem) - 512,
                scale_format=(fc2_scale_format if name == "fc2" else fc1_scale_format),
                weight_layout=weight_layout,
                weight_bits=weight_bits,
                allow_logical_tail=(
                    allow_fc1_logical_tail
                    if name == "fc1"
                    else allow_native_logical_tail
                ),
                allow_qualified_fc2_tile=name == "fc2",
                uses_m_block_8=moe_block_size == 8,
                pipeline_stages=pipeline_stages,
                small_m_occupancy=small_m_occupancy,
            ):
                raise ValueError(
                    f"force_tile_config {name} tile "
                    f"(tile_k={forced_tk}, tile_n={forced_tn}) does not fit "
                    f"problem N/K={forced_pn}/{forced_pk} at "
                    f"moe_block_size={moe_block_size}"
                )
    kernel = W4A16FusedMoeKernel(
        size_m=size_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        zero_fc2_output=zero_fc2_output,
        fc1_tile_n=fc1_tile_n,
        fc1_tile_k=fc1_tile_k,
        fc2_tile_n=fc2_tile_n,
        fc2_tile_k=fc2_tile_k,
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        element_dtype=element_dtype,
        fast_math=fast_math,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        trellis_bits=trellis_bits,
        trellis_codebook=trellis_codebook,
        fc1_trellis_pair_kind=fc1_trellis_pair_kind,
        fc2_trellis_pair_kind=fc2_trellis_pair_kind,
        direct_topk_routes=direct_topk_routes,
        use_expert_map=use_expert_map,
        tc_decode_fused_sum=tc_decode_fused_sum,
        prefill_fused_sum_fp32=prefill_fused_sum_fp32,
        collect_activation_amax=collect_activation_amax,
        intermediate_rotation=intermediate_rotation,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        rotation_input_dtype=rotation_input_dtype,
        broadcast_suh=broadcast_suh,
        pipeline_stages=pipeline_stages,
        skip_empty_m_blocks=skip_empty_m_blocks,
        trellis_decode_table=trellis_decode_table,
        small_m_occupancy=small_m_occupancy,
        prq2_a4=bool(prq2_a4),
        prq_w2s=bool(prq_w2s),
        prq2_a4_static=bool(prq2_a4_static),
        prq1=prq1,
        prq3=prq3,
        p1_codebook=p1_codebook,
    )
    cache_key = (
        "w4a16_fused_moe",
        device,
        kernel.__cache_key__,
    )
    cached = _FUSED_CACHE.get(cache_key)
    if cached is None and _require_cached:
        raise RuntimeError(
            "W4A16 fused MoE launch is not resolved for CUDA graph capture "
            f"(m={size_m}, moe_block_size={moe_block_size}, "
            f"max_m_blocks={max_m_blocks}); run an eager warmup at this token "
            "count before capturing"
        )

    # Packed routes use rounded storage capacity; native direct launches use
    # the exact planned row count, which may be smaller than that bucket.
    direct_m = size_m if direct_token_capacity is None else int(direct_token_capacity)
    if not 0 < direct_m <= size_m:
        raise ValueError("direct token capacity must be within packed capacity")
    small_m_direct_launches = []
    if (not collect_activation_amax) and _small_m_direct_supported(
        m=direct_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        topk=top_k,
        activation=activation,
        apply_router_weight_on_input=bool(apply_router_weight_on_input),
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        element_dtype=element_dtype,
        weight_layout=weight_layout,
        w13_layout=w13_layout,
        scale_format=scale_format,
    ):
        for ids_dtype in (torch.int32, torch.int64):
            direct = _compile_w4a16_small_m_direct(
                m=direct_m,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                topk=top_k,
                activation=activation,
                fast_math=fast_math,
                topk_ids_dtype=ids_dtype,
                scale_format=scale_format,
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                w13_layout=w13_layout,
                device=torch.device("cuda", device) if device is not None else None,
            )
            small_m_direct_launches.append(direct)

    if cached is not None:
        return attach_programs(
            replace(
                cached,
                size_m=size_m,
                num_experts=num_experts,
                max_m_blocks=max_m_blocks,
                blocks_per_sm=kernel.blocks_per_sm,
                small_m_direct_launches=tuple(small_m_direct_launches),
            ),
            cached.compiled,
            *(launch.compiled for launch in small_m_direct_launches),
        )

    compile_size_m = _fake_m_for_specialization(size_m)
    compile_routed_rows = int(compile_size_m) * int(top_k)
    compile_route_blocks = compile_routed_rows if direct_topk_routes else 1
    compile_route_slots = compile_route_blocks * int(moe_block_size)
    packed_route_fake_elements = (
        compile_routed_rows if direct_topk_routes else compile_route_slots
    )
    a_fake = make_ptr(cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    rotation_input_fake = make_ptr(
        _cutlass_element_dtype(rotation_input_dtype),
        16,
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    weight_cutlass_dtype = (
        cutlass.Uint8 if weight_layout == "modelopt" else cutlass.Int32
    )
    # Weight and E-sized metadata tensors are pointer-only launch arguments.
    # Their runtime views are reconstructed inside W4A16FusedMoeKernel.__call__
    # from weight_num_experts, keeping the compiled ABI independent of a
    # layer's compact tier expert count.
    w13_fake = make_ptr(
        weight_cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    w2_fake = make_ptr(
        weight_cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    fc1_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype,
        (compile_routed_rows * fc1_cols,),
        assumed_align=16,
    )
    activated_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype,
        (compile_routed_rows * intermediate_size,),
        assumed_align=16,
    )
    fc2_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32 if kernel.prefill_fused_sum_fp32 else cutlass_dtype,
        (
            (compile_size_m if kernel.prefill_fused_sum_fp32 else compile_routed_rows)
            * hidden_size,
        ),
        assumed_align=16,
    )
    pair_metadata_cutlass_dtype = (
        cutlass.Int64 if fc1_trellis_pair_kind == "P33_P43" else cutlass.Int32
    )
    w13_scales_fake = make_ptr(
        pair_metadata_cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    w2_scales_fake = make_ptr(
        pair_metadata_cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    w13_global_fake = make_ptr(
        cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    w2_global_fake = make_ptr(
        cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    packed_routes_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (packed_route_fake_elements,),
        assumed_align=16,
    )
    block_experts_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (compile_route_blocks,),
        assumed_align=16,
    )
    route_count_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    activation_amax_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (num_experts * 2,),
        assumed_align=4,
    )
    topk_fake = make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
    fc1_c_tmp_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (
            max(
                w4a16_fc1_scratch_cols(
                    fc1_cols,
                    weight_layout=weight_layout,
                    scale_format=scale_format,
                    is_gated=is_gated,
                )
                * compile_route_slots,
                4 * 256 * moe_block_size * 256,
            ),
        ),
        assumed_align=16,
    )
    fc2_c_tmp_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (
            max(
                hidden_size * compile_route_slots,
                4 * 256 * moe_block_size * 256,
            ),
        ),
        assumed_align=16,
    )
    locks_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (4 * 256 + 2,),
        assumed_align=16,
    )
    rot_scales_fake = make_ptr(
        cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    suh_gate_fake = make_ptr(
        cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    suh_up_fake = make_ptr(
        cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    expert_map_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    trellis_lut_fake = make_ptr(
        cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16
    )

    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        a_fake,
        a_fake,
        rotation_input_fake,
        w13_fake,
        w2_fake,
        Int64(1),
        Int64(1),
        fc1_fake,
        activated_fake,
        fc2_fake,
        w13_scales_fake,
        w2_scales_fake,
        w13_global_fake,
        w2_global_fake,
        packed_routes_fake,
        block_experts_fake,
        route_count_fake,
        activation_amax_fake,
        0,
        topk_fake,
        fc1_c_tmp_fake,
        fc2_c_tmp_fake,
        locks_fake,
        rot_scales_fake,
        suh_gate_fake,
        suh_up_fake,
        expert_map_fake,
        trellis_lut_fake,
        trellis_lut_fake,
        Int32(num_experts),
        Int32(num_experts),
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.fused_moe",
            8,
            cache_key,
        ),
        dsl_compile_options=OptLevel(2),
    )
    result = W4A16FusedMoeCompileResult(
        compiled=compiled,
        size_m=size_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        activation=activation,
        apply_router_weight_on_input=bool(apply_router_weight_on_input),
        zero_fc2_output=bool(zero_fc2_output),
        element_dtype=element_dtype,
        fast_math=bool(fast_math),
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        fc1_tile_n=fc1_tile_n,
        fc1_tile_k=fc1_tile_k,
        fc2_tile_n=fc2_tile_n,
        fc2_tile_k=fc2_tile_k,
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        blocks_per_sm=kernel.blocks_per_sm,
        weight_layout=weight_layout,
        w13_layout=w13_layout,
        direct_topk_routes=kernel.direct_topk_routes,
        use_expert_map=kernel.use_expert_map,
        scale_format=requested_scale_format,
        tc_decode_fused_sum=bool(tc_decode_fused_sum),
        prefill_fused_sum_fp32=bool(prefill_fused_sum_fp32),
        collect_activation_amax=collect_activation_amax,
        schedule_whole_tiles=kernel.schedule_whole_tiles,
        intermediate_rotation=intermediate_rotation,
        dual_a=kernel.dual_a,
        trellis_bits=trellis_bits,
        trellis_codebook=kernel.trellis_codebook,
        fc1_trellis_pair_kind=kernel.fc1_trellis_pair_kind,
        fc2_trellis_pair_kind=kernel.fc2_trellis_pair_kind,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        rotation_input_dtype=rotation_input_dtype,
        cta_threads=kernel.cta_threads,
        shared_memory_bytes=kernel.shared_words * 4,
        prq2_native_bf16_cvt=kernel.fc1.prq2_native_bf16_cvt,
        broadcast_suh=bool(broadcast_suh),
        small_m_direct_launches=tuple(small_m_direct_launches),
        trellis_direct_lut=kernel.trellis_direct_lut,
        fc1_pipeline_stages=kernel.fc1.stages,
        fc2_pipeline_stages=kernel.fc2.stages,
        prq2_a4=bool(prq2_a4),
        prq_w2s=bool(prq_w2s),
        prq2_a4_static=bool(prq2_a4_static),
    )
    attach_programs(
        result, compiled, *(launch.compiled for launch in small_m_direct_launches)
    )
    _FUSED_CACHE[cache_key] = result
    return result


def _w4a16_weight_flat_elements(
    *,
    num_experts: int,
    size_n: int,
    size_k: int,
    weight_layout: str,
) -> int:
    """Flat element count of a packed W4A16 weight tensor (uint8 for modelopt,
    int32 otherwise), matching the compile-time fake construction."""

    if weight_layout == "modelopt":
        return int(num_experts) * int(size_n) * (int(size_k) // 2)
    return int(num_experts) * (int(size_k) // 16) * (int(size_n) // 16 * 32)


def clear_w4a16_kernel_cache() -> None:
    _CACHE.clear()
    _FUSED_CACHE.clear()
    _ACTIVATION_CACHE.clear()
    _SUM_CACHE.clear()
    _SMALL_M_DIRECT_CACHE.clear()
    _FC2_DIRECT_CACHE.clear()


def compile_w4a16_activation(
    *,
    rows: int,
    intermediate_size: int,
    activation: str,
    element_dtype: str = "bf16",
    fast_math: bool = True,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
) -> W4A16ActivationCompileResult:
    cutlass_dtype = _cutlass_element_dtype(element_dtype)
    activation = normalize_moe_activation(activation)
    is_gated = validate_activation(activation)
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_activation_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    kernel = W4A16ActivationKernel(
        rows=rows,
        intermediate_size=intermediate_size,
        activation=activation,
        element_dtype=element_dtype,
        fast_math=fast_math,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )
    cache_key = (
        "w4a16_activation",
        kernel.__cache_key__,
    )
    cached = _ACTIVATION_CACHE.get(cache_key)
    if cached is not None:
        return replace(cached, rows=rows)

    w13_shards = 2 if is_gated else 1
    compile_rows = _fake_m_for_specialization(rows)
    fc1_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype,
        (compile_rows * w13_shards * intermediate_size,),
        assumed_align=16,
    )
    activated_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_dtype,
        (compile_rows * intermediate_size,),
        assumed_align=16,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        fc1_fake,
        activated_fake,
        Int32(compile_rows),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.activation",
            1,
            cache_key,
        ),
    )
    result = W4A16ActivationCompileResult(
        compiled=compiled,
        rows=rows,
        intermediate_size=intermediate_size,
        activation=activation,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )
    _ACTIVATION_CACHE[cache_key] = result
    return result


def compile_w4a16_topk_sum(
    *,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str = "bf16",
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    num_experts: int = 0,
    route_num_experts: int = 0,
    route_ids_dtype: torch.dtype = torch.int32,
    use_expert_map: bool = False,
    broadcast_svh: bool = False,
    float32_output: bool = False,
) -> W4A16TopKSumCompileResult:
    cutlass_dtype = _cutlass_element_dtype(element_dtype)
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k route expert ids must be int32 or int64")
    route_cutlass_dtype = (
        cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    )
    cache_key = (
        "w4a16_topk_sum",
        element_dtype,
        topk,
        hidden_size,
        bool(full_rotation),
        bool(intermediate_hadamard),
        None if full_rotation else int(num_experts),
        None if full_rotation else int(route_num_experts),
        str(route_ids_dtype),
        bool(use_expert_map),
        bool(broadcast_svh),
        bool(float32_output),
    )
    cached = _SUM_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(
            replace(
                cached,
                num_experts=int(num_experts),
                route_num_experts=int(route_num_experts),
            ),
            cached,
        )

    fc2_fake = make_ptr(cutlass_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    output_dtype = cutlass.Float32 if full_rotation or float32_output else cutlass_dtype
    output_fake = make_ptr(output_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    topk_weights_fake = make_ptr(
        cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    route_ids_align = 4 if route_ids_dtype == torch.int32 else 8
    route_ids_fake = make_ptr(
        route_cutlass_dtype,
        route_ids_align,
        cute.AddressSpace.gmem,
        assumed_align=route_ids_align,
    )
    expert_map_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    svh_fake = make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16)
    kernel = W4A16TopKSumKernel(
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=route_num_experts,
        use_expert_map=use_expert_map,
        broadcast_svh=broadcast_svh,
        float32_output=float32_output,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compiled = b12x_compile(
        kernel,
        fc2_fake,
        output_fake,
        topk_weights_fake,
        route_ids_fake,
        expert_map_fake,
        svh_fake,
        Int32(num_experts),
        Int32(route_num_experts),
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.topk_sum",
            4,
            cache_key,
        ),
    )
    result = W4A16TopKSumCompileResult(
        compiled=compiled,
        m=0,
        topk=topk,
        hidden_size=hidden_size,
        full_rotation=bool(full_rotation),
        intermediate_hadamard=bool(intermediate_hadamard),
        num_experts=int(num_experts),
        route_num_experts=int(route_num_experts),
        route_ids_dtype=route_ids_dtype,
        use_expert_map=bool(use_expert_map),
        broadcast_svh=bool(broadcast_svh),
    )
    attach_programs(result, compiled)
    _SUM_CACHE[cache_key] = result
    return result


def _w4a16_small_m_direct_launch_flat(
    a_input: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scale_u8: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    inter_u32: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    fast_math: bool,
    scale_format: str,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    w13_layout: str,
    stream_int: int,
    *,
    launcher: _W4A16SmallMDirectLaunch | None = None,
) -> None:
    swiglu_limit = float(swiglu_limit_value) if has_swiglu_limit else None
    direct_launch = (
        launcher
        if launcher is not None
        else _compile_w4a16_small_m_direct(
            m=m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            topk=topk,
            activation=activation,
            fast_math=bool(fast_math),
            topk_ids_dtype=topk_ids.dtype,
            scale_format=scale_format,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            w13_layout=w13_layout,
            device=a_input.device,
        )
    )

    def ptr(dt, tensor: torch.Tensor):
        return make_ptr(dt, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    ids_dtype = cutlass.Int64 if topk_ids.dtype == torch.int64 else cutlass.Int32
    direct_launch.compiled(
        ptr(cutlass.BFloat16, a_input),
        ptr(cutlass.Uint8, w13_u8),
        ptr(cutlass.Uint8, w13_scale_u8.view(torch.uint8)),
        ptr(cutlass.Float32, w13_global_scale),
        ptr(cutlass.Float32, w13_global_scale),
        ptr(cutlass.Float32, w2_global_scale),
        ptr(cutlass.Uint32, inter_u32.view(torch.uint32)),
        ptr(cutlass.Uint8, w2_u8),
        ptr(cutlass.Uint8, w2_scale_u8.view(torch.uint8)),
        ptr(cutlass.Float32, w2_global_scale),
        ptr(ids_dtype, topk_ids),
        ptr(cutlass.Float32, topk_weights),
        ptr(cutlass.BFloat16, output),
        barrier_count,
        barrier_epoch,
        Int32(num_experts),
        Int32(m),
        Int32(direct_launch.grid_x),
        cuda.CUstream(stream_int),
    )


@torch.library.custom_op(
    "b12x::w4a16_small_m_direct_launch",
    mutates_args="unknown",
)
def _w4a16_small_m_direct_launch_op(
    a_input: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scale_u8: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    inter_u32: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    fast_math: bool,
    scale_format: str,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    w13_layout: str,
    stream_int: int,
) -> None:
    _w4a16_small_m_direct_launch_flat(
        a_input=a_input,
        w13_u8=w13_u8,
        w13_scale_u8=w13_scale_u8,
        w13_global_scale=w13_global_scale,
        w2_global_scale=w2_global_scale,
        inter_u32=inter_u32,
        w2_u8=w2_u8,
        w2_scale_u8=w2_scale_u8,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output=output,
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        m=m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        fast_math=fast_math,
        scale_format=scale_format,
        has_swiglu_limit=has_swiglu_limit,
        swiglu_limit_value=swiglu_limit_value,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        w13_layout=w13_layout,
        stream_int=stream_int,
    )


@_w4a16_small_m_direct_launch_op.register_fake
def _w4a16_small_m_direct_launch_fake(
    a_input: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scale_u8: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    inter_u32: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    fast_math: bool,
    scale_format: str,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    w13_layout: str,
    stream_int: int,
) -> None:
    return None


def _w4a16_fc2_direct_launch_flat(
    intermediate: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    w2_global_scale: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    output: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    stream_int: int,
    *,
    launcher=None,
) -> None:
    launch = (
        launcher
        if launcher is not None
        else _compile_w4a16_fc2_direct(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            topk_ids_dtype=route_ids.dtype,
            device=intermediate.device,
        )
    )

    def ptr(dt, tensor: torch.Tensor):
        return make_ptr(dt, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    ids_dtype = cutlass.Int64 if route_ids.dtype == torch.int64 else cutlass.Int32
    launch.compiled(
        ptr(cutlass.BFloat16, intermediate),
        ptr(cutlass.Uint8, w2_u8),
        ptr(cutlass.Uint8, w2_scale_u8.view(torch.uint8)),
        ptr(cutlass.Float32, w2_global_scale),
        ptr(cutlass.Float32, w2_global_scale),
        ptr(cutlass.Float32, w2_global_scale),
        ptr(cutlass.Uint32, intermediate.view(torch.uint32)),
        ptr(cutlass.Uint8, w2_u8),
        ptr(cutlass.Uint8, w2_scale_u8.view(torch.uint8)),
        ptr(cutlass.Float32, w2_global_scale),
        ptr(ids_dtype, route_ids),
        ptr(cutlass.Float32, route_weights),
        ptr(cutlass.BFloat16, output),
        barrier_count,
        barrier_epoch,
        Int32(num_experts),
        Int32(m),
        Int32(launch.grid_x),
        cuda.CUstream(stream_int),
    )


@torch.library.custom_op(
    "b12x::w4a16_fc2_direct_launch",
    mutates_args="unknown",
)
def _w4a16_fc2_direct_launch_op(
    intermediate: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    w2_global_scale: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    output: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    stream_int: int,
) -> None:
    _w4a16_fc2_direct_launch_flat(
        intermediate=intermediate,
        w2_u8=w2_u8,
        w2_scale_u8=w2_scale_u8,
        w2_global_scale=w2_global_scale,
        route_ids=route_ids,
        route_weights=route_weights,
        output=output,
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        m=m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        stream_int=stream_int,
    )


@_w4a16_fc2_direct_launch_op.register_fake
def _w4a16_fc2_direct_launch_fake(
    intermediate: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale_u8: torch.Tensor,
    w2_global_scale: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    output: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    stream_int: int,
) -> None:
    return None


_ROT_SCALES_DUMMY: dict[object, torch.Tensor] = {}


def _rot_scales_dummy(device: torch.device) -> torch.Tensor:
    """Tiny fp16 placeholder for the rot_scales kernel slot when the
    intermediate-rotation epilogue is disabled (never dereferenced by the
    const_expr-gated kernel; keeps one compiled signature across all layouts)."""
    t = _ROT_SCALES_DUMMY.get(device)
    if t is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "W4A16 rotation placeholder is not initialized for CUDA graph "
                "capture; prewarm the planned launch before capturing"
            )
        t = torch.zeros(1, dtype=torch.float16, device=device)
        _ROT_SCALES_DUMMY[device] = t
    return t


def _w4a16_fused_moe_launch_flat(
    a_input: torch.Tensor,
    w13_arg: torch.Tensor,
    w2_arg: torch.Tensor,
    fc1_out: torch.Tensor,
    activated: torch.Tensor,
    fc2_out: torch.Tensor,
    w13_scale_i32: torch.Tensor,
    w2_scale_i32: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    activation_amax: torch.Tensor | None,
    layer_idx: int,
    topk_weights: torch.Tensor,
    fc1_scratch: torch.Tensor,
    fc2_scratch: torch.Tensor,
    workspace: torch.Tensor,
    m: int,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    apply_router_weight_on_input: bool,
    zero_fc2_output: bool,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str,
    fast_math: bool,
    sms: int,
    max_shared_mem: int,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    weight_layout: str,
    scale_format: str,
    w13_layout: str,
    fc1_tile_k: int,
    fc1_tile_n: int,
    fc2_tile_k: int,
    fc2_tile_n: int,
    direct_topk_routes: bool,
    tc_decode_fused_sum: bool,
    prefill_fused_sum_fp32: bool,
    collect_activation_amax: bool,
    stream_int: int,
    expert_map: torch.Tensor | None = None,
    rot_scales: torch.Tensor | None = None,
    intermediate_rotation: bool = False,
    a_input_up: torch.Tensor | None = None,
    trellis_bits: int = 3,
    trellis_codebook: str = LUT_E4M3,
    fc1_trellis_pair_kind: str | None = None,
    fc2_trellis_pair_kind: str | None = None,
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    rotation_input: torch.Tensor | None = None,
    suh_gate_table: torch.Tensor | None = None,
    suh_up_table: torch.Tensor | None = None,
    launcher: W4A16FusedMoeCompileResult | None = None,
) -> None:
    swiglu_limit = float(swiglu_limit_value) if has_swiglu_limit else None
    collect_activation_amax = bool(collect_activation_amax)
    intermediate_rotation = bool(intermediate_rotation)
    full_rotation = bool(full_rotation)
    intermediate_hadamard = bool(intermediate_hadamard)
    use_expert_map = expert_map is not None
    if use_expert_map:
        if not direct_topk_routes:
            raise ValueError("expert_map launch requires direct_topk_routes")
        assert expert_map is not None
        if (
            expert_map.dtype != torch.int32
            or expert_map.device != a_input.device
            or expert_map.ndim != 1
            or not expert_map.is_contiguous()
        ):
            raise ValueError("expert_map must be contiguous int32 on the input device")
    if collect_activation_amax and activation_amax is None:
        raise ValueError("activation_amax is required for calibrated W4A16 launch")
    activation_amax_arg = (
        activation_amax if activation_amax is not None else w13_global_scale
    ).view(-1)
    if intermediate_rotation:
        if rot_scales is None:
            raise ValueError("intermediate_rotation launch requires rot_scales")
        rot_scales_arg = rot_scales.view(-1)
    else:
        rot_scales_arg = _rot_scales_dummy(w13_global_scale.device)
    if full_rotation and a_input_up is None:
        raise ValueError("full_rotation launch requires a distinct up A scratch")
    if a_input_up is None:
        a_input_up = a_input
    if (
        full_rotation
        and not intermediate_hadamard
        and a_input_up.data_ptr() == a_input.data_ptr()
    ):
        raise ValueError("full_rotation gate/up A scratches must not alias")
    if full_rotation and rotation_input is None:
        raise ValueError("full_rotation launch requires the raw rotation input")
    if rotation_input is None:
        rotation_input = a_input
    broadcast_suh = False
    if full_rotation:
        if suh_gate_table is None or suh_up_table is None:
            raise ValueError(
                "full_rotation launch requires suh_gate_table and suh_up_table"
            )
        suh_gate_arg = suh_gate_table.reshape(-1)
        suh_up_arg = suh_up_table.reshape(-1)
        broadcast_suh = suh_gate_arg.numel() == hidden_size
        if broadcast_suh != (suh_up_arg.numel() == hidden_size):
            raise ValueError(
                "suh gate/up tables must both be per-expert or both broadcast"
            )
        rotation_input_dtype = _normalize_element_dtype(rotation_input.dtype)
    else:
        suh_gate_arg = _rot_scales_dummy(w13_global_scale.device)
        suh_up_arg = suh_gate_arg
        rotation_input_dtype = element_dtype
    if launcher is not None and launcher.broadcast_suh != broadcast_suh:
        raise ValueError(
            "prepared W4A16 input rotation layout differs from the bound tables"
        )
    fused = launcher or compile_w4a16_fused_moe(
        size_m=size_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=topk,
        activation=activation,
        apply_router_weight_on_input=bool(apply_router_weight_on_input),
        zero_fc2_output=bool(zero_fc2_output),
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        element_dtype=element_dtype,
        fast_math=bool(fast_math),
        sms=sms,
        max_shared_mem=max_shared_mem,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        trellis_bits=trellis_bits,
        trellis_codebook=trellis_codebook,
        fc1_trellis_pair_kind=fc1_trellis_pair_kind,
        fc2_trellis_pair_kind=fc2_trellis_pair_kind,
        direct_topk_routes=bool(direct_topk_routes),
        use_expert_map=use_expert_map,
        tc_decode_fused_sum=bool(tc_decode_fused_sum),
        prefill_fused_sum_fp32=bool(prefill_fused_sum_fp32),
        collect_activation_amax=collect_activation_amax,
        # The custom-op boundary cannot carry the compiled launch object. Re-pin
        # its selected geometry so tile-specific packs resolve the
        # identical cache entry instead of silently recompiling with auto tiles.
        force_tile_config=(fc1_tile_k, fc1_tile_n, fc2_tile_k, fc2_tile_n),
        intermediate_rotation=intermediate_rotation,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        rotation_input_dtype=rotation_input_dtype,
        broadcast_suh=broadcast_suh,
    )
    weight_cutlass_dtype = (
        cutlass.Uint8 if weight_layout == "modelopt" else cutlass.Int32
    )
    expert_map_addr = (
        packed_route_indices.data_ptr() if expert_map is None else expert_map.data_ptr()
    )
    route_num_experts = 0 if expert_map is None else int(expert_map.numel())
    if weight_layout in IQ2_CODECS:
        iq2_lut = iq2_xs_execution_lut(
            a_input.device, selectors=True, codec=weight_layout
        )
        fc1_trellis_lut_addr = iq2_lut.data_ptr()
        fc2_trellis_lut_addr = iq2_lut.data_ptr()
    elif weight_layout == "trellis_t256" and trellis_codebook != "mcg":
        trellis_rank_lut = _trellis256_execution_lut(
            a_input.device, trellis_codebook, direct_lut=fused.trellis_direct_lut
        )
        fc1_trellis_lut_addr = trellis_rank_lut.data_ptr()
        fc2_trellis_lut_addr = trellis_rank_lut.data_ptr()
    else:
        # Non-trellis and MCG kernels never dereference this ABI slot.
        fc1_trellis_lut_addr = w13_scale_i32.data_ptr()
        fc2_trellis_lut_addr = w13_scale_i32.data_ptr()
    fused.compiled(
        make_ptr(
            _cutlass_element_dtype(element_dtype),
            a_input.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            _cutlass_element_dtype(element_dtype),
            a_input_up.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            _cutlass_element_dtype(rotation_input_dtype),
            rotation_input.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            weight_cutlass_dtype,
            w13_arg.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            weight_cutlass_dtype,
            w2_arg.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        Int64(w13_arg.numel()),
        Int64(w2_arg.numel()),
        fc1_out,
        activated,
        fc2_out,
        make_ptr(
            cutlass.Int64 if fc1_trellis_pair_kind == "P33_P43" else cutlass.Int32,
            w13_scale_i32.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Int64 if fc2_trellis_pair_kind == "P33_P43" else cutlass.Int32,
            w2_scale_i32.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            w13_global_scale.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            w2_global_scale.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        packed_route_indices,
        block_expert_ids,
        packed_route_count,
        activation_amax_arg,
        int(layer_idx),
        make_ptr(
            cutlass.Float32,
            topk_weights.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        fc1_scratch,
        fc2_scratch,
        workspace,
        make_ptr(
            cutlass.Float16,
            rot_scales_arg.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float16,
            suh_gate_arg.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float16,
            suh_up_arg.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Int32,
            expert_map_addr,
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Uint8,
            fc1_trellis_lut_addr,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Uint8,
            fc2_trellis_lut_addr,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        Int32(num_experts),
        Int32(route_num_experts),
        m,
        _w4a16_fused_persistent_grid_x(
            fused=fused,
            m=m,
            topk=topk,
            intermediate_size=intermediate_size,
            activation=activation,
            direct_topk_routes=bool(direct_topk_routes),
            sms=sms,
        ),
        cuda.CUstream(stream_int),
    )


def _w4a16_fused_persistent_grid_x(
    *,
    fused: W4A16FusedMoeCompileResult,
    m: int,
    topk: int,
    intermediate_size: int,
    activation: str,
    direct_topk_routes: bool,
    sms: int,
) -> int:
    """Right-size the persistent grid for the fused FC1+FC2 launch.

    The default over-subscribes the cooperative grid (sms*blocks_per_sm CTAs)
    and forces the larger GEMM into the cross-CTA split-K tail (lock-serialized
    finalize + c_tmp gmem round-trip) whenever its mn-tile count exceeds the
    grid. For the small-M direct-topk decode the host knows the exact FC1
    mn-tile count, so pick the fewest full persistent waves that fit the
    co-residency cap and set grid_x to that wave's tile count. Then every CTA
    owns whole FC1 (and FC2, whose tile count is an integer multiple) mn-tiles
    over the full K -- no split-K reduction, no lock traffic -- with fewer
    grid-barrier participants, while staying <= the cap so the cooperative
    barrier never deadlocks. Falls back to the default for the route-pack path
    where the host cannot know route_blocks ahead of the launch.
    """
    cap = int(sms) * int(fused.blocks_per_sm)
    if (
        fused.weight_layout in _COMPACT_BLOCK_LAYOUTS and fused.moe_block_size == 8
    ) or _w4a16_small_m_splitk_enabled():
        # Stripe split-K wants the full persistent grid: each small-M FC1
        # column's K range is fanned across many CTAs, so right-sizing the
        # grid to the mn-tile count would recreate the serialization the
        # flag exists to remove.
        return max(cap, 1)
    if not direct_topk_routes or m <= 0:
        return max(cap, 1)
    is_gated = is_gated_moe_activation(activation)
    fc1_cols = int(intermediate_size) * (2 if is_gated else 1)
    fc1_tile_n = int(getattr(fused, "fc1_tile_n", 0))
    if fc1_tile_n <= 0 or fc1_cols % fc1_tile_n != 0:
        return max(cap, 1)
    n_tiles = fc1_cols // fc1_tile_n
    route_blocks = int(m) * int(topk)
    fc1_mn_tiles = route_blocks * n_tiles
    if fc1_mn_tiles <= 0 or cap <= 0:
        return max(cap, 1)
    if bool(getattr(fused, "schedule_whole_tiles", False)):
        # Whole-tile scheduling tolerates ragged waves, so the whole-cover
        # constraint below does not apply. Minimize the FC1+FC2 critical path
        # in whole-tile waves per CTA; ties go to the smaller grid (fewer
        # grid-barrier participants). Measured on the GLM-5.2 TP4 hybrid
        # shard (m=4: FC2 768 tiles), cap=188 CTAs runs FC2 in 5-deep waves
        # vs 6-deep at the FC1-right-sized 128 CTAs: 95.9us vs 107.1us.
        fc2_tile_n = int(getattr(fused, "fc2_tile_n", 0))
        hidden = int(getattr(fused, "hidden_size", 0))
        if fc2_tile_n <= 0 or hidden <= 0 or hidden % fc2_tile_n != 0:
            return max(cap, 1)
        fc2_mn_tiles = route_blocks * (hidden // fc2_tile_n)

        def whole_tile_critical_path(grid: int) -> int:
            return -(-fc1_mn_tiles // grid) + -(-fc2_mn_tiles // grid)

        candidates = sorted({int(cap), min(fc1_mn_tiles, int(cap))})
        return min(candidates, key=lambda g: (whole_tile_critical_path(g), g))
    waves = (fc1_mn_tiles + cap - 1) // cap
    if waves <= 0:
        return max(cap, 1)
    # Only commit to the right-sized grid when every wave is a whole tile cover
    # (no remainder => no split-K tail); otherwise keep the safe default.
    if fc1_mn_tiles % waves != 0:
        return max(cap, 1)
    grid_x = fc1_mn_tiles // waves
    if grid_x < 1 or grid_x > cap:
        return max(cap, 1)
    return grid_x


@torch.library.custom_op(
    "b12x::w4a16_fused_moe_launch",
    mutates_args="unknown",
)
def _w4a16_fused_moe_launch_op(
    a_input: torch.Tensor,
    w13_arg: torch.Tensor,
    w2_arg: torch.Tensor,
    fc1_out: torch.Tensor,
    activated: torch.Tensor,
    fc2_out: torch.Tensor,
    w13_scale_i32: torch.Tensor,
    w2_scale_i32: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    topk_weights: torch.Tensor,
    fc1_scratch: torch.Tensor,
    fc2_scratch: torch.Tensor,
    workspace: torch.Tensor,
    m: int,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    apply_router_weight_on_input: bool,
    zero_fc2_output: bool,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str,
    fast_math: bool,
    sms: int,
    max_shared_mem: int,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    weight_layout: str,
    scale_format: str,
    w13_layout: str,
    fc1_tile_k: int,
    fc1_tile_n: int,
    fc2_tile_k: int,
    fc2_tile_n: int,
    direct_topk_routes: bool,
    tc_decode_fused_sum: bool,
    stream_int: int,
) -> None:
    _w4a16_fused_moe_launch_flat(
        a_input=a_input,
        w13_arg=w13_arg,
        w2_arg=w2_arg,
        fc1_out=fc1_out,
        activated=activated,
        fc2_out=fc2_out,
        w13_scale_i32=w13_scale_i32,
        w2_scale_i32=w2_scale_i32,
        w13_global_scale=w13_global_scale,
        w2_global_scale=w2_global_scale,
        packed_route_indices=packed_route_indices,
        block_expert_ids=block_expert_ids,
        packed_route_count=packed_route_count,
        activation_amax=None,
        layer_idx=0,
        topk_weights=topk_weights,
        fc1_scratch=fc1_scratch,
        fc2_scratch=fc2_scratch,
        workspace=workspace,
        m=m,
        size_m=size_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        zero_fc2_output=zero_fc2_output,
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        element_dtype=element_dtype,
        fast_math=fast_math,
        sms=sms,
        max_shared_mem=max_shared_mem,
        has_swiglu_limit=has_swiglu_limit,
        swiglu_limit_value=swiglu_limit_value,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        fc1_tile_k=fc1_tile_k,
        fc1_tile_n=fc1_tile_n,
        fc2_tile_k=fc2_tile_k,
        fc2_tile_n=fc2_tile_n,
        direct_topk_routes=direct_topk_routes,
        tc_decode_fused_sum=tc_decode_fused_sum,
        prefill_fused_sum_fp32=False,
        collect_activation_amax=False,
        stream_int=stream_int,
    )


@_w4a16_fused_moe_launch_op.register_fake
def _w4a16_fused_moe_launch_fake(
    a_input: torch.Tensor,
    w13_arg: torch.Tensor,
    w2_arg: torch.Tensor,
    fc1_out: torch.Tensor,
    activated: torch.Tensor,
    fc2_out: torch.Tensor,
    w13_scale_i32: torch.Tensor,
    w2_scale_i32: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    topk_weights: torch.Tensor,
    fc1_scratch: torch.Tensor,
    fc2_scratch: torch.Tensor,
    workspace: torch.Tensor,
    m: int,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    apply_router_weight_on_input: bool,
    zero_fc2_output: bool,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str,
    fast_math: bool,
    sms: int,
    max_shared_mem: int,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    weight_layout: str,
    scale_format: str,
    w13_layout: str,
    fc1_tile_k: int,
    fc1_tile_n: int,
    fc2_tile_k: int,
    fc2_tile_n: int,
    direct_topk_routes: bool,
    tc_decode_fused_sum: bool,
    stream_int: int,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::w4a16_fused_moe_calibrated_launch",
    mutates_args="unknown",
)
def _w4a16_fused_moe_calibrated_launch_op(
    a_input: torch.Tensor,
    w13_arg: torch.Tensor,
    w2_arg: torch.Tensor,
    fc1_out: torch.Tensor,
    activated: torch.Tensor,
    fc2_out: torch.Tensor,
    w13_scale_i32: torch.Tensor,
    w2_scale_i32: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    activation_amax: torch.Tensor,
    layer_idx: int,
    topk_weights: torch.Tensor,
    fc1_scratch: torch.Tensor,
    fc2_scratch: torch.Tensor,
    workspace: torch.Tensor,
    m: int,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    apply_router_weight_on_input: bool,
    zero_fc2_output: bool,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str,
    fast_math: bool,
    sms: int,
    max_shared_mem: int,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    weight_layout: str,
    scale_format: str,
    w13_layout: str,
    fc1_tile_k: int,
    fc1_tile_n: int,
    fc2_tile_k: int,
    fc2_tile_n: int,
    stream_int: int,
) -> None:
    _w4a16_fused_moe_launch_flat(
        a_input=a_input,
        w13_arg=w13_arg,
        w2_arg=w2_arg,
        fc1_out=fc1_out,
        activated=activated,
        fc2_out=fc2_out,
        w13_scale_i32=w13_scale_i32,
        w2_scale_i32=w2_scale_i32,
        w13_global_scale=w13_global_scale,
        w2_global_scale=w2_global_scale,
        packed_route_indices=packed_route_indices,
        block_expert_ids=block_expert_ids,
        packed_route_count=packed_route_count,
        activation_amax=activation_amax,
        layer_idx=layer_idx,
        topk_weights=topk_weights,
        fc1_scratch=fc1_scratch,
        fc2_scratch=fc2_scratch,
        workspace=workspace,
        m=m,
        size_m=size_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        zero_fc2_output=zero_fc2_output,
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        element_dtype=element_dtype,
        fast_math=fast_math,
        sms=sms,
        max_shared_mem=max_shared_mem,
        has_swiglu_limit=has_swiglu_limit,
        swiglu_limit_value=swiglu_limit_value,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        fc1_tile_k=fc1_tile_k,
        fc1_tile_n=fc1_tile_n,
        fc2_tile_k=fc2_tile_k,
        fc2_tile_n=fc2_tile_n,
        direct_topk_routes=False,
        tc_decode_fused_sum=False,
        prefill_fused_sum_fp32=False,
        collect_activation_amax=True,
        stream_int=stream_int,
    )


@_w4a16_fused_moe_calibrated_launch_op.register_fake
def _w4a16_fused_moe_calibrated_launch_fake(
    a_input: torch.Tensor,
    w13_arg: torch.Tensor,
    w2_arg: torch.Tensor,
    fc1_out: torch.Tensor,
    activated: torch.Tensor,
    fc2_out: torch.Tensor,
    w13_scale_i32: torch.Tensor,
    w2_scale_i32: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    packed_route_indices: torch.Tensor,
    block_expert_ids: torch.Tensor,
    packed_route_count: torch.Tensor,
    activation_amax: torch.Tensor,
    layer_idx: int,
    topk_weights: torch.Tensor,
    fc1_scratch: torch.Tensor,
    fc2_scratch: torch.Tensor,
    workspace: torch.Tensor,
    m: int,
    size_m: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    apply_router_weight_on_input: bool,
    zero_fc2_output: bool,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str,
    fast_math: bool,
    sms: int,
    max_shared_mem: int,
    has_swiglu_limit: bool,
    swiglu_limit_value: float,
    swiglu_alpha: float,
    swiglu_beta: float,
    weight_layout: str,
    scale_format: str,
    w13_layout: str,
    fc1_tile_k: int,
    fc1_tile_n: int,
    fc2_tile_k: int,
    fc2_tile_n: int,
    stream_int: int,
) -> None:
    return None


def _w4a16_topk_sum_launch_flat(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
    *,
    full_rotation: bool = False,
    intermediate_hadamard: bool = False,
    num_experts: int = 0,
    topk_weights: torch.Tensor | None = None,
    route_expert_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    svh_table: torch.Tensor | None = None,
    launcher: W4A16TopKSumCompileResult | None = None,
    route_bound: int = 0,
) -> None:
    """``route_bound`` (no expert map): the map-free sum also skips route ids at
    or above it. It travels in the runtime route_num_experts argument, so the
    compiled kernel and its cache key stay the same."""
    full_rotation = bool(full_rotation)
    intermediate_hadamard = bool(intermediate_hadamard)
    if route_expert_ids is None:
        # Every top-k sum reads the route ids: negative (unrouted) routes have
        # no FC2 row and must be skipped.
        raise ValueError("W4A16 top-k sum requires route_expert_ids")
    route_ids_dtype = route_expert_ids.dtype
    route_num_experts = 0 if expert_map is None else int(expert_map.numel())
    broadcast_svh = (
        full_rotation and svh_table is not None and svh_table.numel() == hidden_size
    )
    if launcher is not None and launcher.broadcast_svh != broadcast_svh:
        raise ValueError(
            "prepared W4A16 output rotation layout differs from the bound table"
        )
    sum_kernel = launcher or compile_w4a16_topk_sum(
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        full_rotation=full_rotation,
        intermediate_hadamard=intermediate_hadamard,
        num_experts=num_experts,
        route_num_experts=route_num_experts,
        route_ids_dtype=route_ids_dtype,
        use_expert_map=expert_map is not None,
        broadcast_svh=broadcast_svh,
        float32_output=output.dtype == torch.float32,
    )
    dummy_addr = output.data_ptr()
    weights_addr = dummy_addr if topk_weights is None else topk_weights.data_ptr()
    route_ids_addr = (
        dummy_addr if route_expert_ids is None else route_expert_ids.data_ptr()
    )
    expert_map_addr = dummy_addr if expert_map is None else expert_map.data_ptr()
    svh_addr = dummy_addr if svh_table is None else svh_table.data_ptr()
    route_cutlass_dtype = (
        cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    )
    route_align = 4 if route_ids_dtype == torch.int32 else 8
    sum_kernel.compiled(
        make_ptr(
            _cutlass_element_dtype(element_dtype),
            fc2_out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32
            if full_rotation or output.dtype == torch.float32
            else _cutlass_element_dtype(element_dtype),
            output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float32,
            weights_addr,
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            route_cutlass_dtype,
            route_ids_addr,
            cute.AddressSpace.gmem,
            assumed_align=route_align,
        ),
        make_ptr(
            cutlass.Int32,
            expert_map_addr,
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Float16,
            svh_addr,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        Int32(num_experts),
        Int32(route_num_experts if expert_map is not None else route_bound),
        m,
        cuda.CUstream(stream_int),
    )


@torch.library.custom_op(
    "b12x::w4a16_topk_sum_launch",
    mutates_args=("output",),
)
def _w4a16_topk_sum_launch_op(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
    route_expert_ids: torch.Tensor,
    route_bound: int = 0,
) -> None:
    _w4a16_topk_sum_launch_flat(
        fc2_out=fc2_out,
        output=output,
        m=m,
        topk=topk,
        hidden_size=hidden_size,
        element_dtype=element_dtype,
        stream_int=stream_int,
        route_expert_ids=route_expert_ids,
        route_bound=route_bound,
    )


@_w4a16_topk_sum_launch_op.register_fake
def _w4a16_topk_sum_launch_fake(
    fc2_out: torch.Tensor,
    output: torch.Tensor,
    m: int,
    topk: int,
    hidden_size: int,
    element_dtype: str,
    stream_int: int,
    route_expert_ids: torch.Tensor,
    route_bound: int = 0,
) -> None:
    return None


def _get_c_tmp(
    elements: int,
    *,
    device: torch.device,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    if scratch is not None:
        if scratch.dtype != torch.float32:
            raise TypeError("W4A16 c_tmp scratch buffers must be torch.float32")
        if scratch.device != device:
            raise ValueError(f"W4A16 c_tmp scratch buffers must be on {device}")
        if not scratch.is_contiguous():
            raise ValueError("W4A16 c_tmp scratch buffers must be contiguous")
        if int(scratch.numel()) >= int(elements):
            return scratch[: int(elements)]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "W4A16 GEMM scratch is not initialized for CUDA graph capture; "
            "provide a preallocated fc*_c_tmp workspace with sufficient capacity"
        )
    return torch.empty((elements,), dtype=torch.float32, device=device)


def _validate_topk_ids(
    topk_ids: torch.Tensor,
    *,
    require_cuda: bool,
    require_contiguous: bool = True,
) -> None:
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must be torch.int32 or torch.int64")
    if require_cuda and not topk_ids.is_cuda:
        raise ValueError("topk_ids must be a CUDA tensor")
    if require_contiguous and not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous")


def _validate_expert_map(
    expert_map: torch.Tensor | None,
    *,
    device: torch.device | None = None,
    exact_num_experts: int | None = None,
) -> None:
    if expert_map is None:
        return
    if expert_map.dtype != torch.int32:
        raise TypeError("expert_map must be torch.int32")
    if device is None:
        if not expert_map.is_cuda:
            raise ValueError("expert_map must be a CUDA tensor")
    elif expert_map.device != device:
        raise ValueError("expert_map must be on the same device as a_input")
    if exact_num_experts is None:
        if expert_map.ndim != 1 or not expert_map.is_contiguous():
            raise ValueError("expert_map must be a contiguous rank-1 tensor")
        return
    if not expert_map.is_contiguous():
        raise ValueError("expert_map must be contiguous")
    if expert_map.ndim != 1 or int(expert_map.numel()) != int(exact_num_experts):
        raise ValueError(
            f"expert_map must have shape {(int(exact_num_experts),)}, got {tuple(expert_map.shape)}"
        )


def _validate_activation_amax(
    activation_amax: torch.Tensor | None,
    *,
    layer_idx: int | None,
    num_experts: int,
    device: torch.device,
) -> int | None:
    if activation_amax is None:
        if layer_idx is not None:
            raise ValueError("layer_idx requires activation_amax")
        return None
    if layer_idx is None:
        raise ValueError("layer_idx is required when activation_amax is provided")
    if activation_amax.dtype != torch.float32:
        raise TypeError("activation_amax must be torch.float32")
    if activation_amax.device != device:
        raise ValueError("activation_amax must be on the same device as a_input")
    if not activation_amax.is_cuda:
        raise ValueError("activation_amax must be a CUDA tensor")
    if not activation_amax.is_contiguous():
        raise ValueError("activation_amax must be contiguous")
    if activation_amax.ndim != 3 or int(activation_amax.shape[2]) != 2:
        raise ValueError("activation_amax must have shape [num_layers, num_experts, 2]")
    if int(activation_amax.shape[1]) < int(num_experts):
        raise ValueError(
            "activation_amax expert dimension is smaller than the local expert count"
        )
    layer = int(layer_idx)
    if layer < 0 or layer >= int(activation_amax.shape[0]):
        raise ValueError(
            f"layer_idx {layer} is out of bounds for activation_amax with "
            f"{int(activation_amax.shape[0])} layers"
        )
    return layer


def _compile_w4a16_gemm_launch(
    *,
    size_m: int,
    size_n: int,
    size_k: int,
    num_experts: int,
    top_k: int,
    mul_topk_weights: bool,
    moe_block_size: int,
    max_m_blocks: int,
    element_dtype: str,
    packed_route_indices: torch.Tensor | None,
    sms: int,
    max_shared_mem: int,
    device: torch.device,
    c_tmp: torch.Tensor | None = None,
    weight_layout: str = "packed",
    scale_format: str = "e4m3_k16",
    w13_layout: str = "packed",
    trellis_bits: int = 3,
    trellis_codebook: str = LUT_E4M3,
    trellis_pair_kind: str | None = None,
    trellis_rate_axis: str | None = None,
    dense_route_fast_path: bool = False,
    route_slots: int | None = None,
    force_tile_config: tuple[int, int] | None = None,
) -> _W4A16GemmLaunch:
    planner_weight_bits = (
        max(4, int(trellis_bits)) if weight_layout == "trellis_t256" else 4
    )
    if force_tile_config is None:
        tile_k, tile_n, _, _ = _select_tile_config(
            problem_m=size_m,
            problem_n=size_n,
            problem_k=size_k,
            top_k=top_k,
            moe_block_size=moe_block_size,
            sms=sms,
            max_shared_mem=max_shared_mem,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=planner_weight_bits,
        )
    else:
        tile_k, tile_n = (int(v) for v in force_tile_config)
        cta_threads = tile_n * tile_k // 64
        if not _candidate_tile_fits(
            problem_n=size_n,
            problem_k=size_k,
            cta_m_blocks=_covering_count(moe_block_size, 16),
            tile_n=tile_n,
            tile_k=tile_k,
            cta_threads=cta_threads,
            max_shared_mem=max_shared_mem - 512,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=planner_weight_bits,
        ):
            raise ValueError(
                "forced standalone W4A16 tile does not fit: "
                f"tile_k/tile_n={tile_k}/{tile_n}, N/K={size_n}/{size_k}"
            )
    kernel = compile_w4a16_gemm(
        size_m=size_m,
        size_n=size_n,
        size_k=size_k,
        num_experts=num_experts,
        top_k=top_k,
        mul_topk_weights=mul_topk_weights,
        tile_n=tile_n,
        tile_k=tile_k,
        moe_block_size=moe_block_size,
        max_m_blocks=max_m_blocks,
        element_dtype=element_dtype,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        trellis_bits=trellis_bits,
        trellis_codebook=trellis_codebook,
        trellis_pair_kind=trellis_pair_kind,
        trellis_rate_axis=trellis_rate_axis,
        dense_route_fast_path=bool(dense_route_fast_path),
    )
    if route_slots is None:
        if packed_route_indices is None:
            raise ValueError(
                "standalone W4A16 launch requires route_slots or packed_route_indices"
            )
        route_slots = int(packed_route_indices.numel())
    c_tmp = _get_c_tmp(
        packed_gemm_scratch_elements(
            size_n=size_n,
            route_slots=int(route_slots),
            moe_block_size=moe_block_size,
            sms=sms,
            weight_layout=weight_layout,
        ),
        device=device,
        scratch=c_tmp,
    )
    return _W4A16GemmLaunch(kernel=kernel, c_tmp=c_tmp)


def pack_topk_routes_by_expert(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    *,
    expert_map: torch.Tensor | None = None,
    packed_route_indices: torch.Tensor | None = None,
    block_expert_ids: torch.Tensor | None = None,
    packed_route_count: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_counts: torch.Tensor | None = None,
    launches=None,
    stream: cuda.CUstream | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group top-k routes by expert and pad each group to the GEMM M-block size."""
    _validate_topk_ids(topk_ids, require_cuda=True)
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    _validate_expert_map(expert_map, exact_num_experts=int(num_experts))
    del stream
    return _pack_topk_routes_by_expert(
        topk_ids,
        int(block_size),
        int(num_experts),
        expert_map=expert_map,
        packed_route_indices=packed_route_indices,
        block_expert_ids=block_expert_ids,
        packed_route_count=packed_route_count,
        expert_offsets=expert_offsets,
        expert_counts=expert_counts,
        launches=launches,
    )


def _trellis256_dense_tile_config(size_k: int, size_n: int) -> tuple[int, int]:
    """Return an m-invariant t256 tile so dense row bits cannot drift with m."""
    if int(size_k) % 64 != 0:
        raise ValueError(f"trellis_t256 dense K must be divisible by 64, got {size_k}")
    if int(size_n) % 256 == 0:
        return (64, 256)
    if int(size_n) % 128 == 0:
        # With dense M=64, (tile_k=64,tile_n=128) maps to the measured
        # (cta_threads=128, cta_m/n/k_blocks=4/8/4) register specialization.
        # The superficially symmetric 128x128 tile would need a missing
        # 256-thread 4/8/8 register entry and fail before compilation.
        return (64, 128)
    raise ValueError(
        "trellis_t256 dense N must be divisible by 128 (or 256 for the wide tile), "
        f"got N={size_n}"
    )


def _trellis256_dense_launch_geometry(
    *,
    size_m: int,
    size_k: int,
    size_n: int,
    sms: int,
) -> tuple[int, tuple[int, int]]:
    """Avoid short spill waves in the persistent dense-Trellis schedule.

    A default M64/N256 launch can leave only a handful of CTAs in a second or
    third SM wave. Narrow projections benefit from a smaller M tile, while wide
    projections already expose enough N parallelism and only need N128 for a
    two-wave spill. Past three waves the smaller tile's scheduler overhead costs
    more than the remaining imbalance.
    """
    default = (64, (64, 256 if size_n % 256 == 0 else 128))
    if size_n % 256 != 0 or sms <= 0:
        return default
    tasks = _covering_count(int(size_m), 64) * (int(size_n) // 256)
    waves = _covering_count(tasks, int(sms))
    if waves not in (2, 3):
        return default
    spill = tasks - (waves - 1) * int(sms)
    if spill > max(16, int(sms) // 10):
        return default
    n_tiles_256 = int(size_n) // 256
    if n_tiles_256 <= 32:
        return (48, (64, 128 if waves == 2 else 256))
    if waves == 2:
        return (64, (64, 128))
    if int(size_k) <= 4096:
        return (48, (64, 256))
    return default


# Split-K slice-count rule, fitted to RTX PRO 6000 sweeps (K6 MCG; 6144x1024,
# 4096x6144 and 2048x4096 at M = 1..128 with 2..16 slices): the default lands
# within 6% of the fastest slice count in every case.
# - The stripe finalize is lock-ordered, so each extra slice of a tile adds a
#   serial c_tmp read-modify-write: more than 8 slices never won.
# - A slice owns at least 512 of K per two live 16-row blocks; fuller tiles
#   make the per-slice partial larger and favour fewer slices.
# - Slices split a tile's K-tiles evenly; an uneven split leaves a straggler.
_TRELLIS_DENSE_SPLIT_K_MAX_SLICES = 8
_TRELLIS_DENSE_SPLIT_K_MIN_K = 512


def _trellis256_dense_split_k_slices(
    *,
    size_m: int,
    size_k: int,
    size_n: int,
    block_rows: int,
    tile_k: int,
    tile_n: int,
    sms: int,
) -> int | None:
    """Pick K slices per tile for an under-filled dense-Trellis launch.

    The whole-tile schedule launches one CTA per mn-tile. At decode/verify M
    a narrow projection has only a few tiles (N=1024 with N256 tiles is 4
    CTAs), so most SMs idle while each CTA walks the full K range. Return the
    number of CTAs that should share each tile's K range so the launch fills
    about one SM wave, or ``None`` when whole tiles already fill the device.
    """
    if sms <= 0 or block_rows == 8:
        return None
    mn_tiles = _covering_count(int(size_m), int(block_rows)) * (
        int(size_n) // int(tile_n)
    )
    if mn_tiles <= 0:
        return None
    live_blocks = _covering_count(min(int(size_m), int(block_rows)), 16)
    min_k = _TRELLIS_DENSE_SPLIT_K_MIN_K * max(1, live_blocks // 2)
    k_tiles = int(size_k) // int(tile_k)
    limit = min(
        _TRELLIS_DENSE_SPLIT_K_MAX_SLICES,
        int(size_k) // min_k,
        int(sms) // mn_tiles,
    )
    for slices in range(limit, 1, -1):
        if k_tiles % slices == 0:
            return slices
    return None


def _resolve_exl3_hadamard_128(hadamard_128):
    if hadamard_128 is None:
        try:
            import exllamav3_ext
        except ImportError as exc:
            raise RuntimeError(
                "run_trellis256_dense requires exllamav3_ext.had_r_128 for the "
                "EXL3 input/output rotations"
            ) from exc
        hadamard_128 = exllamav3_ext.had_r_128
    elif not callable(hadamard_128):
        hadamard_128 = getattr(hadamard_128, "had_r_128", None)
    if not callable(hadamard_128):
        raise TypeError("hadamard_128 must be callable or expose had_r_128")
    return hadamard_128


def _trellis_dense_buffer(
    name: str,
    buffer: torch.Tensor | None,
    *,
    shape: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Validate caller-owned dense scratch or allocate it before capture."""
    if buffer is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Trellis dense {name} is not initialized for CUDA graph capture; "
                "provide caller-owned storage"
            )
        return torch.empty(shape, dtype=dtype, device=device)
    if (
        tuple(buffer.shape) != shape
        or buffer.dtype != dtype
        or buffer.device != device
        or not buffer.is_contiguous()
        or int(buffer.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"{name} must be contiguous, 16-byte-aligned {dtype} with shape "
            f"{shape} on {device}"
        )
    return buffer


def _run_trellis256_dense_current_device(
    x: torch.Tensor,
    prepared_dense,
    *,
    launch: _W4A16GemmLaunch,
    execution_lut: torch.Tensor | None,
    grid_cap: int,
    output: torch.Tensor | None = None,
    gemm_output: torch.Tensor | None = None,
    input_f16: torch.Tensor | None = None,
    rotated_f16: torch.Tensor | None = None,
    rotated_compute: torch.Tensor | None = None,
    gemm_output_f16: torch.Tensor | None = None,
    output_f16: torch.Tensor | None = None,
    hadamard_128,
    stream: cuda.CUstream | None = None,
    split_k_slices: int | None = None,
    locks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one native EXL3 linear on the already-selected CUDA device.

    This is a true dense entry: E=1 and contiguous row identities are synthesized
    inside the kernel, so no top-k tensors or route-packing kernels are created.
    Outer rotations follow EXL3 order exactly: fp16 ``suh`` multiply before the
    input H128, and fp16 ``svh`` multiply after the output H128.

    ``split_k_slices`` requires a launch compiled with
    ``schedule_whole_tiles=False``; the grid then holds that many CTAs per
    mn-tile (capped at ``grid_cap``) and the kernel's lock-ordered split-K
    finalize combines their partial sums in a fixed order.

    A split-K launch also needs ``locks``: zero-initialized int32 counters, at
    least as many as ``prepared_dense.workspace``, owned by one execution at a
    time. Every complete launch leaves them zero. The weight's own workspace is
    shared by every plan on that weight, so split-K never uses it: two launches
    on different streams would otherwise interleave on the same counters.
    """
    if getattr(prepared_dense, "weight_layout", None) != "trellis_t256":
        raise ValueError("run_trellis256_dense requires prepared trellis_t256 weights")
    if int(getattr(prepared_dense, "num_experts", 0)) != 1:
        raise ValueError("run_trellis256_dense requires an honest E=1 prepared weight")
    trellis_codebook = str(getattr(prepared_dense, "trellis_codebook", "")).lower()
    if trellis_codebook not in _TRELLIS256_CODEBOOKS:
        raise NotImplementedError(
            f"run_trellis256_dense has no decoder for codebook {trellis_codebook!r}"
        )
    trellis_bits = int(getattr(prepared_dense, "trellis_bits", 0))
    if trellis_bits not in _TRELLIS256_BITS:
        raise ValueError(
            f"prepared dense weight has invalid trellis_bits={trellis_bits}"
        )
    trellis_pair_kind = getattr(prepared_dense, "trellis_pair_kind", None)
    trellis_rate_axis = getattr(prepared_dense, "trellis_rate_axis", None)
    if (trellis_pair_kind is None) != (trellis_rate_axis is None):
        raise ValueError("prepared pair weight has incomplete pair metadata")
    compute_dtype = getattr(prepared_dense, "params_dtype", None)
    if compute_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(
            "prepared dense weight must select fp16 or bf16 compute, got "
            f"{compute_dtype}"
        )
    cutlass_dtype = (
        cutlass.Float16 if compute_dtype == torch.float16 else cutlass.BFloat16
    )
    if x.ndim != 2 or int(x.shape[0]) <= 0:
        raise ValueError(f"x must be a non-empty rank-2 tensor, got {tuple(x.shape)}")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x must be fp16 or bf16, got {x.dtype}")
    if not x.is_cuda or not x.is_contiguous():
        raise ValueError("x must be a contiguous CUDA tensor")
    m, size_k = (int(v) for v in x.shape)
    size_n = int(prepared_dense.out_features)
    if size_k != int(prepared_dense.in_features):
        raise ValueError(
            f"x has K={size_k}, prepared dense weight expects {prepared_dense.in_features}"
        )
    if prepared_dense.trellis.device != x.device:
        raise ValueError("x and prepared dense weight must be on the same CUDA device")
    output = _trellis_dense_buffer(
        "output",
        output,
        shape=(m, size_n),
        dtype=x.dtype,
        device=x.device,
    )
    if not callable(hadamard_128):
        raise TypeError("prepared Trellis transform must be callable")

    gemm_output = _trellis_dense_buffer(
        "gemm_output",
        gemm_output,
        shape=(m, size_n),
        dtype=compute_dtype,
        device=x.device,
    )
    if x.dtype == torch.float16:
        x_f16 = x
    else:
        input_f16 = _trellis_dense_buffer(
            "input_f16",
            input_f16,
            shape=(m, size_k),
            dtype=torch.float16,
            device=x.device,
        )
        input_f16.copy_(x)
        x_f16 = input_f16
    rotated_f16 = _trellis_dense_buffer(
        "rotated_f16",
        rotated_f16,
        shape=(m, size_k),
        dtype=torch.float16,
        device=x.device,
    )
    hadamard_128(x_f16, rotated_f16, prepared_dense.suh, None, 1.0)
    if compute_dtype == torch.float16:
        rotated_compute = rotated_f16
    else:
        rotated_compute = _trellis_dense_buffer(
            "rotated_compute",
            rotated_compute,
            shape=(m, size_k),
            dtype=torch.bfloat16,
            device=x.device,
        )
        rotated_compute.copy_(rotated_f16)

    if int(launch.kernel.moe_block_size) <= 0:
        raise ValueError("prepared Trellis launch has invalid block-row geometry")
    moe_block_size = int(launch.kernel.moe_block_size)
    route_blocks = (m + moe_block_size - 1) // moe_block_size
    if int(launch.kernel.max_m_blocks) < route_blocks:
        raise ValueError("prepared Trellis launch cannot cover the requested rows")
    if (
        launch.kernel.trellis_bits,
        launch.kernel.trellis_codebook,
        launch.kernel.trellis_pair_kind,
        launch.kernel.trellis_rate_axis,
    ) != (
        trellis_bits,
        trellis_codebook,
        trellis_pair_kind,
        trellis_rate_axis,
    ):
        raise ValueError("prepared Trellis launcher metadata differs from the weight")
    tile_n = int(launch.kernel.tile_n)
    n_tiles = size_n // tile_n
    mn_tiles = max(route_blocks * n_tiles, 1)
    if split_k_slices is None:
        if not launch.kernel.schedule_whole_tiles:
            raise ValueError(
                "a split-K Trellis launch requires split_k_slices to size its grid"
            )
        grid_x = min(int(grid_cap), mn_tiles)
    else:
        if type(split_k_slices) is not int or split_k_slices < 2:
            raise ValueError(
                f"split_k_slices must be an integer >= 2, got {split_k_slices!r}"
            )
        if launch.kernel.schedule_whole_tiles:
            raise ValueError(
                "split_k_slices requires a launch compiled with "
                "schedule_whole_tiles=False"
            )
        if locks is None:
            raise ValueError(
                "a split-K Trellis launch requires its own lock storage (locks)"
            )
        if (
            locks.dtype != torch.int32
            or locks.device != x.device
            or not locks.is_contiguous()
            or locks.numel() < prepared_dense.workspace.numel()
            or locks.data_ptr() == prepared_dense.workspace.data_ptr()
        ):
            raise ValueError(
                "split-K locks must be contiguous int32 on the input's device, "
                f"hold at least {prepared_dense.workspace.numel()} counters and "
                "not be the prepared weight's shared workspace"
            )
        grid_x = min(int(grid_cap), mn_tiles * split_k_slices)
    if split_k_slices is None and locks is not None:
        raise ValueError("locks apply only to split-K launches")
    if trellis_codebook != "mcg" and execution_lut is None:
        raise ValueError("prepared Trellis decoder is missing its execution LUT")
    stream = current_cuda_stream() if stream is None else stream
    dummy_i32 = prepared_dense.workspace[:1]
    launch.kernel.compiled(
        make_ptr(
            cutlass_dtype,
            rotated_compute.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass_dtype,
            rotated_compute.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        prepared_dense.trellis,
        make_ptr(
            cutlass_dtype,
            gemm_output.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        prepared_dense.scale.view(torch.uint8).view(torch.int32).view(-1),
        prepared_dense.global_scale,
        dummy_i32,
        dummy_i32,
        dummy_i32,
        prepared_dense.global_scale,
        launch.c_tmp,
        # Whole-tile launches never touch the lock slot.
        prepared_dense.workspace if locks is None else locks,
        # MCG kernels never dereference the LUT ABI slot.
        dummy_i32 if trellis_codebook == "mcg" else execution_lut,
        m,
        grid_x,
        stream,
    )

    if compute_dtype == torch.float16:
        gemm_f16 = gemm_output
    else:
        gemm_output_f16 = _trellis_dense_buffer(
            "gemm_output_f16",
            gemm_output_f16,
            shape=(m, size_n),
            dtype=torch.float16,
            device=x.device,
        )
        gemm_output_f16.copy_(gemm_output)
        gemm_f16 = gemm_output_f16
    if output.dtype == torch.float16:
        hadamard_128(gemm_f16, output, None, prepared_dense.svh, 1.0)
    else:
        output_f16 = _trellis_dense_buffer(
            "output_f16",
            output_f16,
            shape=(m, size_n),
            dtype=torch.float16,
            device=x.device,
        )
        hadamard_128(gemm_f16, output_f16, None, prepared_dense.svh, 1.0)
        output.copy_(output_f16)
    return output


def run_trellis256_dense(
    x: torch.Tensor,
    prepared_dense,
    *,
    launch: _W4A16GemmLaunch,
    execution_lut: torch.Tensor | None,
    grid_cap: int,
    output: torch.Tensor | None = None,
    gemm_output: torch.Tensor | None = None,
    input_f16: torch.Tensor | None = None,
    rotated_f16: torch.Tensor | None = None,
    rotated_compute: torch.Tensor | None = None,
    gemm_output_f16: torch.Tensor | None = None,
    output_f16: torch.Tensor | None = None,
    hadamard_128,
    split_k_slices: int | None = None,
    locks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a session-materialized native or compact P24/P33 EXL3 linear."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    with torch.cuda.device(x.device):
        return _run_trellis256_dense_current_device(
            x,
            prepared_dense,
            launch=launch,
            execution_lut=execution_lut,
            grid_cap=grid_cap,
            output=output,
            gemm_output=gemm_output,
            input_f16=input_f16,
            rotated_f16=rotated_f16,
            rotated_compute=rotated_compute,
            gemm_output_f16=gemm_output_f16,
            output_f16=output_f16,
            hadamard_128=hadamard_128,
            stream=None,
            split_k_slices=split_k_slices,
            locks=locks,
        )


def _resolve_route_block_size_m(
    *,
    m: int,
    topk: int,
    route_num_experts: int,
    planned_block_size_m: int | None,
    fused_launch: W4A16FusedMoeCompileResult | None,
) -> int:
    """Resolve one route geometry shared by scratch, packing, and GEMM."""
    planned = None if planned_block_size_m is None else int(planned_block_size_m)
    if planned is not None and planned not in _ALLOWED_ROUTED_SIZES:
        raise ValueError(f"unsupported planned W4A16 moe_block_size={planned}")
    if fused_launch is None:
        return planned or select_route_block_size_m(m, topk, route_num_experts)

    compiled = int(fused_launch.moe_block_size)
    if planned is not None and compiled != planned:
        raise RuntimeError(
            "preplanned W4A16 route geometry does not match the fused launch: "
            f"planned_block_size_m={planned}, launch_block_size_m={compiled}"
        )
    return compiled


def _w4a16_stream_is_capturing(
    stream: cuda.CUstream,
    *,
    current_stream: cuda.CUstream,
) -> bool:
    """Observe capture on either Torch's current stream or an explicit stream."""
    current_capturing = torch.cuda.is_current_stream_capturing()
    if current_capturing or int(stream) == int(current_stream):
        return current_capturing
    result, status = cuda.cuStreamIsCapturing(stream)
    if result != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuStreamIsCapturing failed for the selected W4A16 stream: {result}"
        )
    return int(status) != 0


# Constant route tensors of the one-token PRQ2 A4 launch, per (device, top-k):
# a few bytes each, kept for the life of the process on purpose. A captured M1
# graph reads them by address, so dropping them (e.g. in a kernel-cache clear)
# would let the allocator reuse that memory under a live graph.
_prq2_a4_single_token_route_cache: dict = {}


def _prq2_a4_single_token_routes(device, topk: int, torch_stream):
    """Constant packed routes of one token over top-k M8 blocks: slot 8b holds
    route b, the other slots the packer's unused value (live routes = topk); the
    padded slot count is 8 * topk. Built once per (device, topk) on the launch
    stream, which waits for the copies before it returns."""
    key = (device, int(topk))
    cached = _prq2_a4_single_token_route_cache.get(key)
    if cached is None:
        slots = torch.full((int(topk), 8), int(topk), dtype=torch.int32)
        slots[:, 0] = torch.arange(int(topk), dtype=torch.int32)
        with torch.cuda.stream(torch_stream):
            cached = (
                slots.view(-1).to(device),
                torch.tensor([8 * int(topk)], dtype=torch.int32).to(device),
            )
        torch_stream.synchronize()
        # Keep the first published tensors: a graph may already read them.
        cached = _prq2_a4_single_token_route_cache.setdefault(key, cached)
    return cached


def _int32_route_ids_on_stream(
    topk_ids: torch.Tensor, route_num_experts: int, stream
) -> torch.Tensor:
    """Narrow int64 route ids to int32 on the launch stream.

    Ids are clamped to [-1, route_num_experts] first, so an id such as 1 << 32
    cannot wrap to a valid expert. Every consumer (TC decode, the map-free
    top-k sum, X4T predecode) rejects -1 and route_num_experts."""
    launch_stream = cuda_stream_to_int(stream)
    torch_stream = torch.cuda.current_stream(topk_ids.device)
    if launch_stream != torch_stream.cuda_stream:
        torch_stream = torch.cuda.ExternalStream(launch_stream, device=topk_ids.device)
    with torch.cuda.stream(torch_stream):
        return topk_ids.clamp(-1, route_num_experts).to(torch.int32)


def run_w4a16_moe(
    a_input: torch.Tensor,
    prepared,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str,
    intermediate_cache13: torch.Tensor,
    intermediate_cache2: torch.Tensor,
    output: torch.Tensor,
    prefill_sum_accum: torch.Tensor | None = None,
    fc1_c_tmp: torch.Tensor | None = None,
    fc2_c_tmp: torch.Tensor | None = None,
    packed_route_indices: torch.Tensor | None = None,
    block_expert_ids: torch.Tensor | None = None,
    packed_route_count: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_counts: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    output_expert_map: torch.Tensor | None = None,
    activation_amax: torch.Tensor | None = None,
    layer_idx: int | None = None,
    apply_router_weight_on_input: bool = False,
    fast_math: bool = True,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    fused_launch: W4A16FusedMoeCompileResult | None = None,
    topk_sum_launch: W4A16TopKSumCompileResult | None = None,
    route_block_size_m: int | None = None,
    intermediate_rotation_scales: torch.Tensor | None = None,
    a_input_up: torch.Tensor | None = None,
    full_rotation: bool = False,
    suh_gate_table: torch.Tensor | None = None,
    suh_up_table: torch.Tensor | None = None,
    svh_table: torch.Tensor | None = None,
    rotation_a_gate: torch.Tensor | None = None,
    rotation_a_up: torch.Tensor | None = None,
    route_mode: str = "auto",
    route_pack_launches=None,
    stream: cuda.CUstream | None = None,
    prq2_a4: bool = False,
) -> torch.Tensor:
    activation = normalize_moe_activation(activation)
    is_gated = validate_activation(activation)
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_activation_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    # W2-s: the A4 loop maps its block scales through T_G and uses the prefill globals.
    # PRQ A4 globals (W2-s and/or static activation scales): rows 0 of their A4
    # global blocks (fused_moe._impl.prq_a4_global_block).
    prq_a4_globals = (
        bool(prq2_a4) and getattr(prepared, "a4_w13_global_scale", None) is not None
    )
    prq_w2s = prq_a4_globals and bool(getattr(prepared, "a4_w2s", False))
    prq2_a4_static = prq_a4_globals and bool(
        getattr(prepared, "a4_static_input", False)
    )
    if prq2_a4 and route_block_size_m is None:
        route_block_size_m = 8  # the PRQ2 A4 loop runs M8 route blocks only
    full_rotation = bool(full_rotation)
    route_mode = str(route_mode).lower()
    if route_mode not in {"auto", "direct", "packed"}:
        raise ValueError("W4A16 route_mode must be 'auto', 'direct', or 'packed'")
    if prq2_a4 and route_mode == "auto":
        route_mode = "packed"  # the PRQ2 A4 loop runs packed routes only
    rotation_input_dtype = _normalize_element_dtype(a_input.dtype)
    prepared_dtype = getattr(prepared, "params_dtype", a_input.dtype)
    if full_rotation:
        element_dtype = _normalize_element_dtype(prepared_dtype)
        if element_dtype != "fp16":
            raise TypeError("full_rotation requires fp16 prepared weights/scratch")
        if output.dtype != torch.float32:
            raise TypeError(
                f"full_rotation output must be torch.float32, got {output.dtype}"
            )
    else:
        element_dtype = rotation_input_dtype
        if output.dtype != a_input.dtype:
            raise TypeError(
                f"output must have dtype {a_input.dtype}, got {output.dtype}"
            )
        if prepared_dtype != a_input.dtype:
            raise TypeError(
                f"prepared weights were built for {prepared_dtype}, but a_input has dtype {a_input.dtype}"
            )
    weight_layout = getattr(prepared, "weight_layout", "packed")
    if weight_layout not in _WEIGHT_LAYOUTS:
        raise ValueError(f"unsupported W4A16 weight_layout {weight_layout!r}")
    trellis_bits = int(getattr(prepared, "trellis_bits", 3))
    intermediate_hadamard = bool(getattr(prepared, "intermediate_hadamard", False))
    trellis_codebook = str(
        getattr(prepared, "trellis_codebook", None) or LUT_E4M3
    ).lower()
    fc1_trellis_pair_kind = getattr(prepared, "fc1_trellis_pair_kind", None)
    fc2_trellis_pair_kind = getattr(prepared, "fc2_trellis_pair_kind", None)
    fc1_trellis_pair_modes = getattr(prepared, "fc1_trellis_pair_modes", None)
    fc2_trellis_pair_modes = getattr(prepared, "fc2_trellis_pair_modes", None)
    prepared_tile_config = getattr(prepared, "tile_config", None)
    if (fc1_trellis_pair_kind is None) != (fc2_trellis_pair_kind is None):
        raise ValueError("prepared trellis pair weights have incomplete pair metadata")
    if weight_layout == "trellis_t256":
        if trellis_bits not in _TRELLIS256_BITS:
            raise ValueError(
                f"prepared trellis_t256 bitrate must be in {_TRELLIS256_BITS}, "
                f"got {trellis_bits}"
            )
        if trellis_codebook not in _TRELLIS256_CODEBOOKS:
            raise NotImplementedError(
                "trellis_t256 execution has no decoder for codebook "
                f"{trellis_codebook!r}"
            )
        if fc1_trellis_pair_kind is not None:
            fc1_trellis_pair_kind = str(fc1_trellis_pair_kind).upper()
            fc2_trellis_pair_kind = str(fc2_trellis_pair_kind).upper()
            dynamic_kinds = {"PDYNAMIC", "P33_P43"}
            static_kinds = {"P24", "P33", "P43", "P44"}
            dynamic_pairs = (
                fc1_trellis_pair_kind in dynamic_kinds
                or fc2_trellis_pair_kind in dynamic_kinds
            )
            if dynamic_pairs:
                if fc1_trellis_pair_kind != fc2_trellis_pair_kind:
                    raise ValueError(
                        "prepared dynamic fused trellis pair kinds must match"
                    )
            elif (
                fc1_trellis_pair_kind not in static_kinds
                or fc2_trellis_pair_kind not in static_kinds
            ):
                raise ValueError("unsupported prepared static trellis pair kind")
            pair_metadata_dtype = (
                torch.int64 if fc1_trellis_pair_kind == "P33_P43" else torch.int32
            )
            if trellis_bits != 3:
                raise ValueError(
                    "prepared trellis pairs require the trellis_bits=3 base "
                    "specialization"
                )
            if dynamic_pairs:
                for name, modes in (
                    ("fc1", fc1_trellis_pair_modes),
                    ("fc2", fc2_trellis_pair_modes),
                ):
                    if (
                        modes is None
                        or modes.dtype != pair_metadata_dtype
                        or modes.device != a_input.device
                        or tuple(modes.shape) != (int(prepared.num_experts),)
                        or not modes.is_contiguous()
                    ):
                        raise ValueError(
                            f"prepared dynamic {name} trellis pair metadata must be "
                            f"contiguous {pair_metadata_dtype}[num_experts] on the "
                            "input device"
                        )
        if activation_amax is not None:
            raise NotImplementedError(
                "trellis_t256 activation-amax collection is not exposed through "
                "the registered launch ABI"
            )
    if intermediate_hadamard and not full_rotation:
        raise ValueError(
            "prepared intermediate-Hadamard metadata requires full rotation; "
            f"got intermediate_hadamard={intermediate_hadamard}, full_rotation={full_rotation}"
        )
    scale_format = _normalize_scale_format(
        getattr(prepared, "scale_format", None)
        or (
            "e8m0_k32"
            if getattr(prepared, "source_format", "") == "fp4_e8m0_k32"
            else "e4m3_k16"
        )
    )
    x4t_w13_scale = getattr(prepared, "x4t_w13_scale", None)
    x4t_w2_scale = getattr(prepared, "x4t_w2_scale", None)
    if (x4t_w13_scale is None) != (x4t_w2_scale is None):
        raise ValueError("prepared X4T weights have incomplete scale metadata")
    use_x4t_scale_predecode = x4t_w13_scale is not None
    if use_x4t_scale_predecode and (
        weight_layout not in ("packed", "modelopt") or scale_format != "e8m0_k32"
    ):
        raise ValueError(
            "X4T scale predecode requires native or packed FP4 with E8M0 K/32 scales"
        )
    w13_layout = getattr(
        prepared,
        "w13_layout",
        "w13" if weight_layout == "modelopt" else "packed",
    )
    if weight_layout == "modelopt":
        if w13_layout not in _MODEL_OPT_W13_LAYOUTS:
            raise ValueError(f"unsupported W4A16 w13_layout {w13_layout!r}")
    elif weight_layout == "trellis_t256":
        if w13_layout not in _TRELLIS256_W13_LAYOUTS:
            raise ValueError(f"unsupported trellis_t256 w13_layout {w13_layout!r}")
    else:
        w13_layout = "packed"
    dual_a_required = bool(
        intermediate_rotation_scales is not None
        and weight_layout == "trellis_t256"
        and w13_layout == "trellis_t256_proj"
    )
    if full_rotation and not dual_a_required:
        raise ValueError(
            "full_rotation requires projection-major trellis intermediate rotation"
        )
    if dual_a_required and a_input_up is None and not full_rotation:
        raise ValueError(
            "exact projection-major trellis_t256 rotation requires a_input_up"
        )
    if a_input_up is not None and (not dual_a_required or full_rotation):
        raise ValueError(
            "a_input_up is only valid for exact projection-major trellis_t256 rotation"
        )
    if a_input_up is not None:
        if (
            a_input_up.shape != a_input.shape
            or a_input_up.dtype != a_input.dtype
            or a_input_up.device != a_input.device
        ):
            raise ValueError(
                "a_input_up must match a_input shape, dtype, and device; got "
                f"{tuple(a_input_up.shape)}/{a_input_up.dtype}/{a_input_up.device} "
                f"vs {tuple(a_input.shape)}/{a_input.dtype}/{a_input.device}"
            )
        if not a_input_up.is_contiguous():
            raise ValueError("a_input_up must be contiguous")
    if topk_weights.dtype != torch.float32:
        raise TypeError("topk_weights must be torch.float32")
    _validate_topk_ids(topk_ids, require_cuda=False, require_contiguous=False)
    if (
        not a_input.is_contiguous()
        or not topk_weights.is_contiguous()
        or not topk_ids.is_contiguous()
    ):
        raise ValueError("a_input, topk_weights, and topk_ids must be contiguous")
    _validate_expert_map(expert_map, device=a_input.device)
    _validate_expert_map(output_expert_map, device=a_input.device)
    if (
        getattr(prepared, "x4t_packed_pair_programs", None) is not None
        and expert_map is not None
    ):
        raise NotImplementedError(
            "DS4.1 packed X4T supports local TP expert IDs without expert mapping"
        )
    if output_expert_map is not None and not full_rotation:
        raise ValueError("output_expert_map is only valid with full_rotation")

    m, hidden_size = a_input.shape
    topk = int(topk_ids.shape[1])
    if tuple(topk_weights.shape) != (m, topk):
        raise ValueError(f"topk_weights must have shape {(m, topk)}")
    if int(prepared.hidden_size) != hidden_size:
        raise ValueError("prepared hidden_size does not match a_input")
    if bool(prepared.is_gated) != is_gated:
        raise ValueError("prepared weights do not match activation")
    if tuple(output.shape) != (m, hidden_size):
        raise ValueError(f"output must have shape {(m, hidden_size)}")
    if expert_map is not None and int(expert_map.numel()) < int(prepared.num_experts):
        raise ValueError("expert_map cannot be shorter than the local expert count")
    if output_expert_map is not None and int(output_expert_map.numel()) < int(
        prepared.num_experts
    ):
        raise ValueError(
            "output_expert_map cannot be shorter than the local expert count"
        )
    if full_rotation:
        if apply_router_weight_on_input:
            raise ValueError(
                "full_rotation applies router weights only in the fp32 top-k sum"
            )
        num_local_experts = int(prepared.num_experts)
        intermediate_size_full = int(prepared.intermediate_size)
        # H-side tables may hold a single broadcast row; the kernels index them
        # with a zero expert stride.
        rotation_width = (6 if intermediate_hadamard else 3) * intermediate_size_full
        for name, table, shapes in (
            (
                "suh_gate_table",
                suh_gate_table,
                ((num_local_experts, hidden_size), (1, hidden_size)),
            ),
            (
                "suh_up_table",
                suh_up_table,
                ((num_local_experts, hidden_size), (1, hidden_size)),
            ),
            (
                "svh_table",
                svh_table,
                ((num_local_experts, hidden_size), (1, hidden_size)),
            ),
            (
                "intermediate_rotation_scales",
                intermediate_rotation_scales,
                ((num_local_experts, rotation_width),),
            ),
        ):
            if table is None:
                raise ValueError(f"full_rotation requires {name}")
            if (
                table.dtype != torch.float16
                or table.device != a_input.device
                or tuple(table.shape) not in shapes
                or not table.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be contiguous fp16 {shapes} on {a_input.device}; "
                    f"got {tuple(table.shape)}/{table.dtype}/{table.device}/"
                    f"contiguous={table.is_contiguous()}"
                )
        required_a = m * topk * hidden_size
        for name, scratch in (
            ("rotation_a_gate", rotation_a_gate),
            ("rotation_a_up", rotation_a_up),
        ):
            if scratch is None:
                raise ValueError(f"full_rotation requires preallocated {name}")
            if (
                scratch.dtype != torch.float16
                or scratch.device != a_input.device
                or not scratch.is_contiguous()
                or int(scratch.numel()) < required_a
            ):
                raise ValueError(
                    f"{name} must be contiguous fp16 on {a_input.device} with at least "
                    f"{required_a} elements"
                )
        assert rotation_a_gate is not None and rotation_a_up is not None
        if (
            not intermediate_hadamard
            and rotation_a_gate.data_ptr() == rotation_a_up.data_ptr()
        ):
            raise ValueError("full_rotation gate/up A scratches must not alias")
    elif any(
        value is not None
        for value in (
            suh_gate_table,
            suh_up_table,
            svh_table,
            rotation_a_gate,
            rotation_a_up,
        )
    ):
        raise ValueError("full-rotation tables/scratch require full_rotation=True")
    layer_idx_int = _validate_activation_amax(
        activation_amax,
        layer_idx=layer_idx,
        num_experts=int(prepared.num_experts),
        device=a_input.device,
    )
    collect_activation_amax = activation_amax is not None

    route_num_experts = (
        int(expert_map.numel()) if expert_map is not None else int(prepared.num_experts)
    )
    block_size_m = _resolve_route_block_size_m(
        m=m,
        topk=topk,
        route_num_experts=route_num_experts,
        planned_block_size_m=route_block_size_m,
        fused_launch=fused_launch,
    )
    if block_size_m not in _ALLOWED_ROUTED_SIZES:
        raise ValueError(f"unsupported W4A16 moe_block_size={block_size_m}")

    props = torch.cuda.get_device_properties(a_input.device)
    sms = int(props.multi_processor_count)
    current_stream = current_cuda_stream()
    stream = current_stream if stream is None else stream
    if (
        route_mode != "packed"
        and (not collect_activation_amax)
        and _small_m_direct_supported(
            m=m,
            hidden_size=hidden_size,
            intermediate_size=int(prepared.intermediate_size),
            num_experts=int(prepared.num_experts),
            topk=topk,
            activation=activation,
            apply_router_weight_on_input=bool(apply_router_weight_on_input),
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            element_dtype=element_dtype,
            weight_layout=weight_layout,
            w13_layout=w13_layout,
            scale_format=scale_format,
            expert_map=expert_map,
        )
    ):
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("W4A16 small-M direct path requires int32/int64 topk_ids")
        if not topk_ids.is_cuda:
            raise ValueError("W4A16 small-M direct path requires CUDA topk_ids")
        if not intermediate_cache2.is_contiguous() or not output.is_contiguous():
            raise ValueError(
                "W4A16 small-M direct path requires contiguous intermediate_cache2 and output"
            )
        if intermediate_cache2.dtype != a_input.dtype:
            raise TypeError(f"intermediate_cache2 must be {a_input.dtype}")
        if int(prepared.workspace.numel()) < 2:
            raise ValueError("prepared W4A16 workspace is too small for small-M direct")
        intermediate_size = int(prepared.intermediate_size)
        fc2_n_chunks = ((intermediate_size // 2) + 127) // 128
        inter_u32_per_m = fc2_n_chunks * 128 * topk
        inter_u32 = intermediate_cache2.view(-1).view(torch.uint32)
        if int(inter_u32.numel()) < m * inter_u32_per_m:
            raise ValueError(
                "intermediate_cache2 is smaller than the W4A16 small-M direct scratch "
                f"requirement: have_u32={int(inter_u32.numel())}, "
                f"need_u32={m * inter_u32_per_m}"
            )
        micro_w13_scale = getattr(prepared, "micro_w13_scale", None)
        micro_w2_scale = getattr(prepared, "micro_w2_scale", None)
        micro_w13_global = getattr(prepared, "micro_w13_global_scale", None)
        micro_w2_global = getattr(prepared, "micro_w2_global_scale", None)
        if (
            micro_w13_scale is None
            or micro_w2_scale is None
            or micro_w13_global is None
            or micro_w2_global is None
        ):
            raise RuntimeError(
                "W4A16 small-M direct path requires prepared micro scale metadata"
            )
        if use_x4t_scale_predecode:
            # Native and packed GEMMs consume the same expanded scale grid.
            # The early-return micro path must refresh it before every launch.
            from b12x._lib.quant.x4t_packed_scales import _launch_x4t_packed_scale_pair

            programs = prepared.x4t_packed_pair_programs
            if programs is None or w13_layout != "w31":
                raise ValueError("Native X4T requires prepared gate/up scale programs")
            _launch_x4t_packed_scale_pair(
                x4t_w13_scale,
                x4t_w2_scale,
                topk_ids.view(-1),
                micro_w13_scale,
                micro_w2_scale,
                program=programs[2 if topk_ids.dtype == torch.int64 else 0],
                stream=stream,
            )
        barrier_count = prepared.workspace[-2:-1]
        barrier_epoch = prepared.workspace[-1:]
        if _small_m_direct_host_barrier_reset_enabled():
            prepared.workspace[-2:].zero_()
        direct_launch = None
        if fused_launch is not None:
            direct_launch = next(
                (
                    launch
                    for launch in fused_launch.small_m_direct_launches
                    if launch.topk_ids_dtype == topk_ids.dtype
                ),
                None,
            )
            if direct_launch is None or direct_launch.m != m:
                raise RuntimeError(
                    "native W4A16 direct launch was not prepared for this token count and route dtype"
                )
        launch_args = (
            a_input,
            prepared.w13.view(torch.uint8),
            micro_w13_scale,
            micro_w13_global,
            micro_w2_global,
            inter_u32[: m * inter_u32_per_m],
            prepared.w2.view(torch.uint8),
            micro_w2_scale,
            topk_ids,
            topk_weights,
            output,
            barrier_count,
            barrier_epoch,
            m,
            hidden_size,
            intermediate_size,
            int(prepared.num_experts),
            topk,
            activation,
            bool(fast_math),
            scale_format,
            swiglu_limit is not None,
            float(swiglu_limit or 0.0),
            float(swiglu_alpha),
            float(swiglu_beta),
            w13_layout,
            int(stream),
        )
        if direct_launch is None:
            torch.ops.b12x.w4a16_small_m_direct_launch(*launch_args)
        else:
            _w4a16_small_m_direct_launch_flat(*launch_args, launcher=direct_launch)
        return output

    # TC decode keeps the top-k reduction inside the fused tensor-core kernel.
    # Direct-route emit hooks resolve global expert IDs against compact tiers
    # without materializing remapped IDs or masked router weights.
    # Prepared launches retain this contract in tc_decode_fused_sum.
    preplanned_tc_decode = bool(getattr(fused_launch, "tc_decode_fused_sum", False))
    preplanned_prefill_fused_sum = bool(
        getattr(fused_launch, "prefill_fused_sum_fp32", False)
    )
    prefer_tc_decode = route_mode == "direct" or (
        route_mode == "auto"
        and _w4a16_tc_decode_preferred(
            m=m,
            topk=topk,
            num_experts=int(prepared.num_experts),
            sms=sms,
        )
    )
    use_tc_decode = bool(
        (not collect_activation_amax)
        and route_mode != "packed"
        and (fused_launch is None or preplanned_tc_decode)
        and weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "prq2"}
        and (
            is_gated
            or (weight_layout in _COMPACT_BLOCK_LAYOUTS and activation == "relu2")
        )
        and element_dtype == "bf16"
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_ids.is_cuda
        and prefer_tc_decode
    )
    if use_tc_decode and topk_ids.dtype != torch.int32:
        # The inline direct-topk route path needs int32 route indices.
        topk_ids = _int32_route_ids_on_stream(topk_ids, route_num_experts, stream)

    mapped_direct = expert_map is not None
    direct_m_cap = (
        _W4A16_SMALL_M_DIRECT_MAX_M if mapped_direct else _MAX_DIRECT_TOPK_ROUTE_M
    )
    direct_layout_ok = weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0"} or (
        mapped_direct and full_rotation and weight_layout == "trellis_t256"
    )
    direct_layout_ok = direct_layout_ok or weight_layout == "prq2"
    direct_topk_eligible = (
        (not collect_activation_amax)
        and route_mode != "packed"
        and (m <= direct_m_cap or use_tc_decode)
        and direct_layout_ok
    )
    use_direct_topk_routes = bool(
        direct_topk_eligible
        and topk_ids.dtype == torch.int32
        and topk_ids.is_cuda
        and (
            fused_launch is None
            or bool(getattr(fused_launch, "direct_topk_routes", False))
        )
        and (
            fused_launch is None
            or bool(getattr(fused_launch, "use_expert_map", False)) == mapped_direct
        )
    )
    if (
        bool(getattr(fused_launch, "direct_topk_routes", False))
        and not use_direct_topk_routes
    ):
        raise RuntimeError(
            "preplanned W4A16 direct top-k routing requires a matching small-M "
            "CUDA int32 route/map contract"
        )

    # TC-decode requires the inline direct-topk route path (no route-pack).
    use_tc_decode = bool(use_tc_decode and use_direct_topk_routes)

    if route_mode == "direct" and not use_direct_topk_routes:
        raise RuntimeError(
            "planned W4A16 direct routing is unsupported for this launch shape"
        )

    prefill_fused_sum_requested = (
        preplanned_prefill_fused_sum
        if fused_launch is not None
        else prefill_fused_sum_enabled()
    )
    use_prefill_fused_sum = prefill_fused_sum_eligible(
        dtype=element_dtype,
        m=int(fused_launch.size_m) if fused_launch is not None else m,
        full_rotation=full_rotation,
        weight_layout=weight_layout,
        collect_activation_amax=collect_activation_amax,
        enabled=prefill_fused_sum_requested,
    )
    use_fused_topk_sum = bool(use_tc_decode or use_prefill_fused_sum)

    if use_prefill_fused_sum:
        required_accum_elements = (
            int(fused_launch.size_m) if fused_launch is not None else int(m)
        ) * hidden_size
        if (
            prefill_sum_accum is None
            or prefill_sum_accum.dtype != torch.float32
            or prefill_sum_accum.device != a_input.device
            or not prefill_sum_accum.is_contiguous()
            or prefill_sum_accum.numel() < required_accum_elements
        ):
            raise ValueError(
                "W4A16 prefill fused sum requires a contiguous FP32 accumulator "
                f"with at least {required_accum_elements} elements on "
                f"{a_input.device}"
            )

    # Prepared TC decode owns the per-token reduction and omits the separate
    # top-k sum launch. A mismatched routing contract would corrupt output.
    if preplanned_tc_decode and not use_tc_decode:
        raise RuntimeError(
            "preplanned TC-decode W4A16 launch requires small-M packed bf16 "
            f"decode (m <= {_TC_DECODE_MAX_M}, cuda int32/int64 topk_ids)"
        )
    if preplanned_prefill_fused_sum and not use_prefill_fused_sum:
        raise RuntimeError(
            "preplanned W4A16 prefill fused-sum launch requires the enabled "
            "large-M packed or modelopt BF16 route-reduction contract"
        )

    route_slots_for_scratch = int(m) * int(topk) * int(block_size_m)
    required_m_blocks = int(m) * int(topk) if use_direct_topk_routes else 0
    if fused_launch is not None and not use_direct_topk_routes:
        route_slots_capacity = max_packed_route_slots(
            int(fused_launch.size_m) * int(topk),
            int(block_size_m),
            route_num_experts,
        )
        if route_pack_launches is not None:
            # A retained small-M GEMM can use a route packer prepared for a
            # larger capacity. Its kernels initialize every planned route slot;
            # do not shrink those views to the selected GEMM's live-row bucket.
            route_slots_capacity = max(
                route_slots_capacity, route_pack_launches.max_packed_routes
            )
        route_blocks_capacity = (route_slots_capacity + int(block_size_m) - 1) // int(
            block_size_m
        )
        if packed_route_indices is not None:
            if int(packed_route_indices.numel()) < route_slots_capacity:
                raise ValueError(
                    "packed_route_indices is smaller than the selected W4A16 launch capacity"
                )
            packed_route_indices = packed_route_indices[:route_slots_capacity]
        if block_expert_ids is not None:
            if int(block_expert_ids.numel()) < route_blocks_capacity:
                raise ValueError(
                    "block_expert_ids is smaller than the selected W4A16 launch capacity"
                )
            block_expert_ids = block_expert_ids[:route_blocks_capacity]
    single_token_a4 = bool(
        prq2_a4
        and m == 1
        and not use_direct_topk_routes
        and expert_map is None
        and not full_rotation
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and int(block_size_m) == 8
        and (
            _prq2_a4_single_token_route_cache.get((topk_ids.device, topk)) is not None
            or not _w4a16_stream_is_capturing(stream, current_stream=current_stream)
        )
        and (block_expert_ids is None or int(block_expert_ids.numel()) >= topk)
    )
    if use_direct_topk_routes:
        packed_route_indices = topk_ids.view(-1)
        if block_expert_ids is None:
            block_expert_ids = packed_route_indices
        if packed_route_count is None:
            packed_route_count = packed_route_indices
    elif single_token_a4:
        # PRQ2 A4, one token: each route is its own M8 block (block b = route b,
        # expert topk_ids[b]), which is what the route packer would produce up
        # to block order. Constant route slots replace its two launches.
        ids = topk_ids.view(-1)
        launch_stream = cuda_stream_to_int(stream)
        torch_stream = torch.cuda.current_stream(ids.device)
        if launch_stream != torch_stream.cuda_stream:
            torch_stream = torch.cuda.ExternalStream(launch_stream, device=ids.device)
        packed_route_indices, packed_route_count = _prq2_a4_single_token_routes(
            topk_ids.device, topk, torch_stream
        )
        # The fused loops and the top-k sum skip only negative expert IDs. Drop
        # IDs at or above the expert count, as the route packer does, on the
        # launch stream, and give both consumers the masked IDs (in the caller's
        # preallocated block_expert_ids when it passes one).
        with torch.cuda.stream(torch_stream):
            if block_expert_ids is None:
                block_expert_ids = torch.where(ids < route_num_experts, ids, -1)
            else:
                block_expert_ids = block_expert_ids[:topk]
                block_expert_ids.copy_(ids)
                block_expert_ids.masked_fill_(ids >= route_num_experts, -1)
        topk_ids = block_expert_ids.view(topk_ids.shape)
        route_slots_for_scratch = topk * 8
        required_m_blocks = topk
    else:
        if (
            fused_launch is not None
            and not full_rotation
            and route_pack_launches is None
        ):
            raise RuntimeError(
                "prepared W4A16 packed route execution is missing route-pack programs"
            )
        packed_route_indices, block_expert_ids, packed_route_count = (
            pack_topk_routes_by_expert(
                topk_ids,
                block_size_m,
                route_num_experts,
                expert_map=expert_map,
                packed_route_indices=packed_route_indices,
                block_expert_ids=block_expert_ids,
                packed_route_count=packed_route_count,
                expert_offsets=expert_offsets,
                expert_counts=expert_counts,
                launches=route_pack_launches,
                stream=stream,
            )
        )
        route_slots_for_scratch = int(packed_route_indices.numel())
        required_m_blocks = int(block_expert_ids.numel())

    if use_x4t_scale_predecode:
        # X4T keeps the exact nibble weights resident and expands only the
        # scale planes of experts touched by this routed call. The scratch is
        # caller-owned and may be shared across all layers on this stream.
        from b12x._lib.quant.x4t_scales import (
            decode_x4t_tp12_w4a16_scales,
        )

        assert x4t_w13_scale is not None and x4t_w2_scale is not None
        x4t_expert_ids = (
            packed_route_indices if use_direct_topk_routes else block_expert_ids
        )
        assert x4t_expert_ids is not None
        programs = getattr(prepared, "x4t_packed_pair_programs", None)
        if programs is not None:
            from b12x._lib.quant.x4t_packed_scales import _launch_x4t_packed_scale_pair

            counts = not use_direct_topk_routes
            active = expert_counts if counts else x4t_expert_ids
            sorted_ids = False
            block_bound = min(block_expert_ids.numel(), topk_ids.numel())
            if counts and (
                expert_counts is None or block_bound < int(prepared.num_experts)
            ):
                # A nonempty packed block contains at least one routed row.
                # Its sorted expert list therefore needs no more entries than
                # the routed-row count; the packer fills unused entries with -1.
                # Bounding the grid avoids scheduling all experts for decode.
                active = block_expert_ids[:block_bound]
                counts = False
                sorted_ids = True
            if active is None:
                raise ValueError(
                    "Packed X4T routing requires caller-owned expert counts"
                )
            if sorted_ids:
                program_index = 3
            elif counts:
                program_index = 1
            else:
                program_index = 2 if active.dtype == torch.int64 else 0
            _launch_x4t_packed_scale_pair(
                x4t_w13_scale,
                x4t_w2_scale,
                active,
                prepared.w13_scale,
                prepared.w2_scale,
                program=programs[program_index],
                stream=stream,
            )
        else:
            decode_x4t_tp12_w4a16_scales(
                x4t_w13_scale,
                x4t_w2_scale,
                x4t_expert_ids,
                prepared.w13_scale,
                prepared.w2_scale,
                expert_map=expert_map if use_direct_topk_routes else None,
                w13_row_rotation=int(getattr(prepared, "x4t_w13_row_rotation", 0)),
                expert_ids_unique=bool(use_direct_topk_routes and m == 1),
                stream=stream,
            )

    max_shared_mem = int(
        getattr(props, "shared_memory_per_block_optin", _DEFAULT_MAX_SHARED_MEM)
    )
    buffer_plan = plan_w4a16_buffers(
        prepared,
        m=m,
        topk=topk,
        route_num_experts=route_num_experts,
        sms=sms,
        dtype=(prepared_dtype if full_rotation else a_input.dtype),
        full_rotation=full_rotation,
        block_size_m=block_size_m,
        weight_layout=weight_layout,
        collect_activation_amax=collect_activation_amax,
        prefill_fused_sum=use_prefill_fused_sum,
    )
    intermediate_size = int(prepared.intermediate_size)
    fc1_cols = buffer_plan.fc1_cols

    if intermediate_cache13.numel() < buffer_plan.intermediate_cache13_elements:
        raise ValueError(
            f"intermediate_cache13 has {intermediate_cache13.numel()} elements; "
            f"need at least {buffer_plan.intermediate_cache13_elements}"
        )
    if intermediate_cache2.numel() < buffer_plan.intermediate_cache2_elements:
        raise ValueError(
            f"intermediate_cache2 has {intermediate_cache2.numel()} elements; "
            f"need at least {buffer_plan.intermediate_cache2_elements}"
        )
    cache_dtype = prepared_dtype if full_rotation else a_input.dtype
    if (
        intermediate_cache13.dtype != cache_dtype
        or intermediate_cache2.dtype != cache_dtype
    ):
        raise TypeError(f"intermediate caches must be {cache_dtype}")
    if (
        not intermediate_cache13.is_contiguous()
        or not intermediate_cache2.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError("intermediate caches and output must be contiguous")

    intermediate_cache13_flat = intermediate_cache13.view(-1)
    intermediate_cache2_flat = intermediate_cache2.view(-1)

    if int(prepared.workspace.numel()) < sms * 4 + 2:
        raise ValueError("prepared W4A16 workspace is too small for fused FC1+FC2")
    if fused_launch is None:
        fused = compile_w4a16_fused_moe(
            size_m=m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=int(prepared.num_experts),
            top_k=topk,
            activation=activation,
            apply_router_weight_on_input=bool(apply_router_weight_on_input),
            zero_fc2_output=(
                expert_map is not None
                and not full_rotation
                and not use_direct_topk_routes
            ),
            moe_block_size=block_size_m,
            max_m_blocks=int(required_m_blocks),
            element_dtype=element_dtype,
            fast_math=bool(fast_math),
            sms=sms,
            max_shared_mem=max_shared_mem,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            weight_layout=weight_layout,
            scale_format=scale_format,
            w13_layout=w13_layout,
            trellis_bits=trellis_bits,
            trellis_codebook=trellis_codebook,
            fc1_trellis_pair_kind=fc1_trellis_pair_kind,
            fc2_trellis_pair_kind=fc2_trellis_pair_kind,
            direct_topk_routes=use_direct_topk_routes,
            use_expert_map=mapped_direct and use_direct_topk_routes,
            tc_decode_fused_sum=use_tc_decode,
            prefill_fused_sum_fp32=use_prefill_fused_sum,
            collect_activation_amax=collect_activation_amax,
            intermediate_rotation=intermediate_rotation_scales is not None,
            full_rotation=full_rotation,
            intermediate_hadamard=intermediate_hadamard,
            rotation_input_dtype=rotation_input_dtype,
            broadcast_suh=full_rotation and suh_gate_table.numel() == hidden_size,
            force_tile_config=prepared_tile_config,
            prq2_a4=bool(prq2_a4),
            prq_w2s=prq_w2s,
            prq2_a4_static=prq2_a4_static,
            _require_cached=_w4a16_stream_is_capturing(
                stream,
                current_stream=current_stream,
            ),
        )
    else:
        if int(fused_launch.size_m) < m:
            raise RuntimeError(
                "preplanned W4A16 fused MoE launch capacity is smaller than requested rows: "
                f"requested={m}, planned={int(fused_launch.size_m)}"
            )
        expected_fused = (
            hidden_size,
            intermediate_size,
            int(prepared.num_experts),
            topk,
            activation,
            bool(apply_router_weight_on_input),
            (
                expert_map is not None
                and not full_rotation
                and not use_direct_topk_routes
            ),
            element_dtype,
            bool(fast_math),
            swiglu_limit,
            float(swiglu_alpha),
            float(swiglu_beta),
            weight_layout,
            scale_format,
            w13_layout,
            trellis_bits,
            trellis_codebook,
            fc1_trellis_pair_kind,
            fc2_trellis_pair_kind,
            bool(use_direct_topk_routes),
            mapped_direct and use_direct_topk_routes,
            bool(use_tc_decode),
            bool(use_prefill_fused_sum),
            bool(collect_activation_amax),
            block_size_m,
            bool(intermediate_rotation_scales is not None),
            dual_a_required,
            full_rotation,
            intermediate_hadamard,
            rotation_input_dtype,
            bool(prq2_a4),
            prq_w2s,
            prq2_a4_static,
        )
        actual_fused = (
            int(fused_launch.hidden_size),
            int(fused_launch.intermediate_size),
            int(fused_launch.num_experts),
            int(fused_launch.top_k),
            fused_launch.activation,
            bool(fused_launch.apply_router_weight_on_input),
            bool(fused_launch.zero_fc2_output),
            fused_launch.element_dtype,
            bool(fused_launch.fast_math),
            fused_launch.swiglu_limit,
            float(fused_launch.swiglu_alpha),
            float(fused_launch.swiglu_beta),
            getattr(fused_launch, "weight_layout", "packed"),
            getattr(fused_launch, "scale_format", "e4m3_k16"),
            getattr(
                fused_launch,
                "w13_layout",
                "w13"
                if getattr(fused_launch, "weight_layout", "packed") == "modelopt"
                else "packed",
            ),
            int(getattr(fused_launch, "trellis_bits", 3)),
            str(
                getattr(
                    fused_launch,
                    "trellis_codebook",
                    LUT_E4M3,
                )
            ).lower(),
            getattr(fused_launch, "fc1_trellis_pair_kind", None),
            getattr(fused_launch, "fc2_trellis_pair_kind", None),
            bool(getattr(fused_launch, "direct_topk_routes", False)),
            bool(getattr(fused_launch, "use_expert_map", False)),
            bool(getattr(fused_launch, "tc_decode_fused_sum", False)),
            bool(getattr(fused_launch, "prefill_fused_sum_fp32", False)),
            bool(getattr(fused_launch, "collect_activation_amax", False)),
            int(fused_launch.moe_block_size),
            bool(getattr(fused_launch, "intermediate_rotation", False)),
            bool(getattr(fused_launch, "dual_a", False)),
            bool(getattr(fused_launch, "full_rotation", False)),
            bool(getattr(fused_launch, "intermediate_hadamard", False)),
            getattr(fused_launch, "rotation_input_dtype", fused_launch.element_dtype),
            bool(getattr(fused_launch, "prq2_a4", False)),
            bool(getattr(fused_launch, "prq_w2s", False)),
            bool(getattr(fused_launch, "prq2_a4_static", False)),
        )
        if actual_fused != expected_fused or int(fused_launch.max_m_blocks) < int(
            required_m_blocks
        ):
            raise RuntimeError(
                "preplanned W4A16 fused MoE launch does not match requested contract: "
                f"requested={expected_fused + (int(required_m_blocks),)}, "
                f"planned={actual_fused + (int(fused_launch.max_m_blocks),)}"
            )
        fused = fused_launch
    capacity_m = int(fused.size_m)
    capacity_routed_rows = capacity_m * topk
    required_cache13_elements = (
        capacity_routed_rows * fc1_cols
        if use_prefill_fused_sum
        else capacity_routed_rows * max(fc1_cols, hidden_size)
    )
    if intermediate_cache13_flat.numel() < required_cache13_elements:
        raise ValueError(
            "intermediate_cache13 is smaller than the selected W4A16 launch capacity: "
            f"capacity_rows={capacity_m}, topk={topk}, "
            f"available_elements={intermediate_cache13_flat.numel()}, "
            f"required_elements={required_cache13_elements}, "
            f"fused_topk_sum={use_fused_topk_sum}, "
            f"prefill_fused_sum={use_prefill_fused_sum}, "
            f"collect_activation_amax={collect_activation_amax}, "
            f"full_rotation={full_rotation}, weight_layout={weight_layout}, "
            f"element_dtype={element_dtype}"
        )
    if intermediate_cache2_flat.numel() < capacity_routed_rows * intermediate_size:
        raise ValueError(
            "intermediate_cache2 is smaller than the selected W4A16 launch capacity: "
            f"capacity_rows={capacity_m}, topk={topk}"
        )
    fc1_store_cols = (
        max(fc1_cols, hidden_size)
        if use_tc_decode and weight_layout in _COMPACT_BLOCK_LAYOUTS
        else fc1_cols
    )
    fc1_out = intermediate_cache13_flat[: capacity_routed_rows * fc1_store_cols]
    activated = intermediate_cache2_flat[: capacity_routed_rows * intermediate_size]
    if use_prefill_fused_sum:
        assert prefill_sum_accum is not None
        fc2_out = prefill_sum_accum[: capacity_m * hidden_size]
    elif use_tc_decode:
        # The fused kernel owns per-token reduction and output initialization.
        fc2_out = output.view(-1)
    else:
        fc2_out = intermediate_cache13_flat[: capacity_routed_rows * hidden_size]
    fc1_scratch_elements = packed_gemm_scratch_elements(
        size_n=w4a16_fc1_scratch_cols(
            fc1_cols,
            weight_layout=weight_layout,
            scale_format=scale_format,
            is_gated=is_gated,
        ),
        route_slots=int(route_slots_for_scratch),
        moe_block_size=block_size_m,
        sms=sms,
        weight_layout=weight_layout,
    )
    if prq2_a4:
        # Readiness counters and the NVFP4 input rows (see _moe_body).
        fc1_scratch_elements = max(
            fc1_scratch_elements,
            prq2_a4_fc1_scratch_words(
                max_m_blocks=int(required_m_blocks),
                size_m=int(m),
                hidden_size=hidden_size,
            ),
        )
    fc1_scratch = _get_c_tmp(
        fc1_scratch_elements,
        device=a_input.device,
        scratch=fc1_c_tmp,
    )
    fc2_scratch = _get_c_tmp(
        packed_gemm_scratch_elements(
            size_n=hidden_size,
            route_slots=int(route_slots_for_scratch),
            moe_block_size=block_size_m,
            sms=sms,
            weight_layout=weight_layout,
        ),
        device=a_input.device,
        scratch=fc2_c_tmp,
    )
    if weight_layout == "modelopt":
        w13_arg = prepared.w13.view(torch.uint8).view(-1)
        w2_arg = prepared.w2.view(torch.uint8).view(-1)
    else:
        w13_arg = prepared.w13.view(torch.int32).view(-1)
        w2_arg = prepared.w2.view(torch.int32).view(-1)
    w13_scale_or_pair_modes = (
        fc1_trellis_pair_modes
        if fc1_trellis_pair_kind in {"PDYNAMIC", "P33_P43"}
        else prepared.w13_scale.view(torch.uint8).view(-1).view(torch.int32)
    )
    w2_scale_or_pair_modes = (
        fc2_trellis_pair_modes
        if fc2_trellis_pair_kind in {"PDYNAMIC", "P33_P43"}
        else prepared.w2_scale.view(torch.uint8).view(-1).view(torch.int32)
    )
    assert w13_scale_or_pair_modes is not None
    assert w2_scale_or_pair_modes is not None
    launch_common = (
        a_input,
        w13_arg,
        w2_arg,
        fc1_out,
        activated,
        fc2_out,
        w13_scale_or_pair_modes,
        w2_scale_or_pair_modes,
        prepared.a4_w13_global_scale if prq_a4_globals else prepared.w13_global_scale,
        prepared.a4_w2_global_scale if prq_a4_globals else prepared.w2_global_scale,
        packed_route_indices,
        block_expert_ids,
        packed_route_count,
    )
    launch_tail = (
        topk_weights,
        fc1_scratch,
        fc2_scratch,
        prepared.workspace,
        m,
        capacity_m,
        hidden_size,
        intermediate_size,
        int(prepared.num_experts),
        topk,
        activation,
        bool(apply_router_weight_on_input),
        bool(fused.zero_fc2_output),
        block_size_m,
        int(fused.max_m_blocks),
        element_dtype,
        bool(fast_math),
        sms,
        max_shared_mem,
        swiglu_limit is not None,
        float(swiglu_limit or 0.0),
        float(swiglu_alpha),
        float(swiglu_beta),
        weight_layout,
        scale_format,
        w13_layout,
        int(fused.fc1_tile_k),
        int(fused.fc1_tile_n),
        int(fused.fc2_tile_k),
        int(fused.fc2_tile_n),
    )
    _intermediate_rotation = intermediate_rotation_scales is not None
    if _intermediate_rotation and (
        collect_activation_amax
        or use_tc_decode
        or (use_direct_topk_routes and not full_rotation)
        or weight_layout != "trellis_t256"
    ):
        raise ValueError(
            "intermediate_rotation_scales requires the trellis_t256 fused path "
            "(no calibration / tc-decode; direct routing requires full_rotation)"
        )
    if _intermediate_rotation:
        need = (
            int(prepared.num_experts)
            * (6 if intermediate_hadamard else 3)
            * intermediate_size
            if full_rotation
            else int(m) * topk * 3 * intermediate_size
        )
        rot_arg = intermediate_rotation_scales.reshape(-1)
        if int(rot_arg.numel()) < need or rot_arg.dtype != torch.float16:
            raise ValueError(
                "intermediate_rotation_scales must be fp16 with >= "
                f"{need} elements ({'experts' if full_rotation else 'routes'}"
                f"*{6 if intermediate_hadamard and full_rotation else 3}*intermediate); got "
                f"numel={int(rot_arg.numel())} dtype={rot_arg.dtype}"
            )
        rot_arg = rot_arg[:need]
    else:
        rot_arg = None
    if collect_activation_amax:
        assert activation_amax is not None
        assert layer_idx_int is not None
        torch.ops.b12x.w4a16_fused_moe_calibrated_launch(
            *launch_common,
            activation_amax,
            int(layer_idx_int),
            *launch_tail,
            int(stream),
        )
    elif (
        fused_launch is not None
        or _intermediate_rotation
        or weight_layout in {"trellis_t256", "iq2_xs", "iq2_xxs", "q8_0"}
        or weight_layout == "prq2"
        or (mapped_direct and use_direct_topk_routes)
        or use_prefill_fused_sum
    ):
        # Native t256 bypasses the registered torch op so its shape-derived
        # bitrate reaches compilation without widening the stable public op ABI.
        # Other production layouts keep the registered path byte-identical.
        (
            _rc_a,
            _rc_w13,
            _rc_w2,
            _rc_fc1,
            _rc_act,
            _rc_fc2,
            _rc_w13s,
            _rc_w2s,
            _rc_w13g,
            _rc_w2g,
            _rc_pri,
            _rc_bei,
            _rc_prc,
        ) = launch_common
        (
            _lt_tw,
            _lt_fc1s,
            _lt_fc2s,
            _lt_ws,
            _lt_m,
            _lt_capm,
            _lt_h,
            _lt_i,
            _lt_ne,
            _lt_tk,
            _lt_act,
            _lt_arwi,
            _lt_zfo,
            _lt_bsm,
            _lt_mmb,
            _lt_edt,
            _lt_fm,
            _lt_sms,
            _lt_msm,
            _lt_hsl,
            _lt_slv,
            _lt_sa,
            _lt_sb,
            _lt_wl,
            _lt_sf,
            _lt_w13l,
            _lt_fc1tk,
            _lt_fc1tn,
            _lt_fc2tk,
            _lt_fc2tn,
        ) = launch_tail
        launch_a = rotation_a_gate if full_rotation else _rc_a
        launch_a_up = rotation_a_up if full_rotation else a_input_up
        # Intermediate-Hadamard gate/up matrices consume the same transformed input. Reuse
        # the gate buffer instead of materializing an identical second row.
        if full_rotation and intermediate_hadamard:
            launch_a_up = rotation_a_gate
        assert launch_a is not None
        _w4a16_fused_moe_launch_flat(
            a_input=launch_a,
            w13_arg=_rc_w13,
            w2_arg=_rc_w2,
            fc1_out=_rc_fc1,
            activated=_rc_act,
            fc2_out=_rc_fc2,
            w13_scale_i32=_rc_w13s,
            w2_scale_i32=_rc_w2s,
            w13_global_scale=_rc_w13g,
            w2_global_scale=_rc_w2g,
            packed_route_indices=_rc_pri,
            block_expert_ids=_rc_bei,
            packed_route_count=_rc_prc,
            activation_amax=None,
            layer_idx=0,
            topk_weights=_lt_tw,
            fc1_scratch=_lt_fc1s,
            fc2_scratch=_lt_fc2s,
            workspace=_lt_ws,
            m=_lt_m,
            size_m=_lt_capm,
            hidden_size=_lt_h,
            intermediate_size=_lt_i,
            num_experts=_lt_ne,
            topk=_lt_tk,
            activation=_lt_act,
            apply_router_weight_on_input=_lt_arwi,
            zero_fc2_output=_lt_zfo,
            moe_block_size=_lt_bsm,
            max_m_blocks=_lt_mmb,
            element_dtype=_lt_edt,
            fast_math=_lt_fm,
            sms=_lt_sms,
            max_shared_mem=_lt_msm,
            has_swiglu_limit=_lt_hsl,
            swiglu_limit_value=_lt_slv,
            swiglu_alpha=_lt_sa,
            swiglu_beta=_lt_sb,
            weight_layout=_lt_wl,
            scale_format=_lt_sf,
            w13_layout=_lt_w13l,
            fc1_tile_k=_lt_fc1tk,
            fc1_tile_n=_lt_fc1tn,
            fc2_tile_k=_lt_fc2tk,
            fc2_tile_n=_lt_fc2tn,
            direct_topk_routes=bool(use_direct_topk_routes),
            tc_decode_fused_sum=bool(use_tc_decode),
            prefill_fused_sum_fp32=bool(use_prefill_fused_sum),
            collect_activation_amax=False,
            stream_int=int(stream),
            expert_map=expert_map if use_direct_topk_routes else None,
            rot_scales=rot_arg,
            intermediate_rotation=_intermediate_rotation,
            a_input_up=launch_a_up,
            trellis_bits=trellis_bits,
            trellis_codebook=trellis_codebook,
            fc1_trellis_pair_kind=fc1_trellis_pair_kind,
            fc2_trellis_pair_kind=fc2_trellis_pair_kind,
            full_rotation=full_rotation,
            intermediate_hadamard=intermediate_hadamard,
            rotation_input=_rc_a,
            suh_gate_table=suh_gate_table,
            suh_up_table=suh_up_table,
            launcher=fused,
        )
    else:
        torch.ops.b12x.w4a16_fused_moe_launch(
            *launch_common,
            *launch_tail,
            bool(use_direct_topk_routes),
            bool(use_tc_decode),
            int(stream),
        )

    if use_prefill_fused_sum:
        assert prefill_sum_accum is not None
        output.copy_(prefill_sum_accum[: m * hidden_size].view(m, hidden_size))
        return output
    if use_tc_decode:
        # FC2 already wrote the top-k-summed result into `output`.
        return output

    sum_expert_map = output_expert_map if output_expert_map is not None else expert_map
    sum_uses_map = sum_expert_map is not None and (
        full_rotation or use_direct_topk_routes
    )
    # The map-free top-k sum reads route ids only to skip unrouted routes
    # (negative, at or above route_num_experts, or int64 beyond int32). An
    # unplanned sum reads int64 ids directly; a planned one takes int32 ids.
    sum_route_ids = topk_ids
    if (
        topk_sum_launch is not None
        and topk_ids.dtype != torch.int32
        and not (full_rotation or sum_uses_map)
    ):
        sum_route_ids = _int32_route_ids_on_stream(topk_ids, route_num_experts, stream)
    if topk_sum_launch is not None:
        expected_sum = (
            topk,
            hidden_size,
            full_rotation,
            intermediate_hadamard,
            int(prepared.num_experts) if full_rotation or sum_uses_map else 0,
            0 if not sum_uses_map else int(sum_expert_map.numel()),
            topk_ids.dtype if full_rotation or sum_uses_map else torch.int32,
            sum_uses_map,
        )
        actual_sum = (
            int(topk_sum_launch.topk),
            int(topk_sum_launch.hidden_size),
            bool(getattr(topk_sum_launch, "full_rotation", False)),
            bool(getattr(topk_sum_launch, "intermediate_hadamard", False)),
            int(getattr(topk_sum_launch, "num_experts", 0)),
            int(getattr(topk_sum_launch, "route_num_experts", 0)),
            getattr(topk_sum_launch, "route_ids_dtype", torch.int32),
            bool(getattr(topk_sum_launch, "use_expert_map", False)),
        )
        if actual_sum != expected_sum:
            raise RuntimeError(
                "preplanned W4A16 top-k sum launch does not match requested contract: "
                f"requested={expected_sum}, planned={actual_sum}"
            )
    if topk_sum_launch is not None or full_rotation or sum_uses_map:
        if full_rotation:
            assert svh_table is not None
        _w4a16_topk_sum_launch_flat(
            fc2_out,
            output,
            m,
            topk,
            hidden_size,
            element_dtype,
            int(stream),
            full_rotation=full_rotation,
            intermediate_hadamard=intermediate_hadamard,
            num_experts=int(prepared.num_experts),
            topk_weights=topk_weights if full_rotation else None,
            route_expert_ids=(
                topk_ids if full_rotation or sum_uses_map else sum_route_ids
            ),
            expert_map=sum_expert_map if sum_uses_map else None,
            svh_table=svh_table if full_rotation else None,
            launcher=topk_sum_launch,
            route_bound=route_num_experts,
        )
    else:
        torch.ops.b12x.w4a16_topk_sum_launch(
            fc2_out,
            output,
            m,
            topk,
            hidden_size,
            element_dtype,
            int(stream),
            sum_route_ids,
            route_num_experts,
        )
    return output


def build_w4a16_tier_local_map(
    tier0_global_ids,
    tier1_global_ids,
    *,
    map_slots: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build the int32 [map_slots] global-expert descriptor table.

    Entry g = (tier << 8) | local_expert_id for a mapped global expert id g,
    -1 for unmapped. tierN_global_ids[i] is the global id of that tier's local
    expert i, i.e. the order the tier's weights were packed in.
    """

    map_slots = int(map_slots)
    table = torch.full((map_slots,), -1, dtype=torch.int32)
    seen: set[int] = set()
    for tier, ids in ((0, tier0_global_ids), (1, tier1_global_ids)):
        ids_list = [int(v) for v in ids]
        if len(ids_list) > 256:
            raise ValueError(
                f"tier {tier} has {len(ids_list)} experts; the descriptor "
                "local-id field is 8 bits"
            )
        for local, gid in enumerate(ids_list):
            if gid < 0 or gid >= map_slots:
                raise ValueError(
                    f"tier {tier} local expert {local} has global id {gid} "
                    f"outside [0, {map_slots})"
                )
            if gid in seen:
                raise ValueError(f"global expert id {gid} is mapped twice")
            seen.add(gid)
            table[gid] = (tier << 8) | local
    if device is not None:
        table = table.to(device)
    return table.contiguous()


__all__ = [
    "W4A16ActivationCompileResult",
    "W4A16FusedMoeCompileResult",
    "W4A16GemmCompileResult",
    "W4A16TopKSumCompileResult",
    "W4A16FusedMoeKernel",
    "W4A16ActivationKernel",
    "W4A16GemmKernel",
    "W4A16TopKSumKernel",
    "build_w4a16_tier_local_map",
    "clear_w4a16_kernel_cache",
    "compile_w4a16_activation",
    "compile_w4a16_fused_moe",
    "compile_w4a16_gemm",
    "compile_w4a16_topk_sum",
    "pack_topk_routes_by_expert",
    "run_trellis256_dense",
    "run_w4a16_moe",
]
