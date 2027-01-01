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

"""Register packing and descriptor helpers shared by the PrimTS kernels."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64
from cutlass.base_dsl.arch import Arch
from cutlass.cutlass_dsl import BaseDSL
from ....cute_dsl.availability import is_rubin_cute_dsl_available

# Probed once at import: the NVFP4 converter selection is traced inside task
# bodies, where CuTe DSL 4.9 rejects calls to memoized functions.
RUBIN_CUTE_DSL_AVAILABLE = is_rubin_cute_dsl_available()


@cute.jit
def cvt_e2m1_word_to_e4m3_words(
    packed_word: Int32, sf_byte: Int32
) -> tuple[Int32, Int32]:
    """Scale eight dense-packed E2M1 values and return two E4M3 words."""
    sf_f16 = (
        cutlass.Vector.from_elements((sf_byte,), Int32)
        .bitcast(cutlass.Float8E4M3FN)[0:2]
        .to(Float16)[0]
    )
    vals = cutlass.Vector.from_elements((packed_word,), Int32).bitcast(
        cutlass.Float4E2M1FN
    )
    f16 = cutlass.Vector(cute.arch.cvt_f4e2m1x8_to_f16x8(vals), dtype=Float16)
    out = (f16 * sf_f16).to(cutlass.Float8E4M3FN).bitcast(Int32)
    return out[0], out[1]


@cute.jit
def freeze_smem_descriptor(desc):
    """Copy an SMEM descriptor through a register to prevent rematerialization."""
    return cute.arch.inline_ptx(
        "mov.b64 {$w0}, {$r0};",
        write_only_types=[Int64],
        read_only_args=[desc],
    )


def has_packed_e4m3_e2m1_mul() -> bool:
    """Whether the compile target has the packed E4M3 x E2M1 multiply.

    PTX 9.4 (CUDA 13.4) adds it for SM100 and SM103; ptxas rejects it for
    SM107, which takes the f16x2 path instead.
    """
    if not cutlass.target_version(min_version="13.4"):
        return False
    if not RUBIN_CUTE_DSL_AVAILABLE:
        return True
    arch = BaseDSL._get_dsl().get_arch_enum()
    return not (Arch.sm_107 <= arch <= Arch.sm_107f)


def has_direct_bf16_fp4_fp8_cvt() -> bool:
    """Whether PTX converts E2M1x2 and E4M3x2 directly to BF16x2 (CUDA 13.2+)."""
    return cutlass.target_version(min_version="13.2")


@cute.jit
def byte_permute(a: Int32, b: Int32, selector: cutlass.Constexpr[int]) -> Int32:
    """Pick four bytes of the pair (``a`` = bytes 0-3, ``b`` = bytes 4-7).

    Nibble i of ``selector`` (least significant first) names the source byte
    of result byte i, as in PTX ``prmt.b32``. For example ``0x5140`` packs
    a0, b0, a1, b1: it interleaves the even/odd E4M3 products of two words.
    """
    return Int32(cute.arch.prmt(a, b, Int32(selector)))


@cute.jit
def e4m3x2_to_bf16x2(packed_pair: Int32) -> Int32:
    """Convert the low two E4M3 bytes of a word to BF16x2 exactly."""
    if cutlass.const_expr(has_direct_bf16_fp4_fp8_cvt()):
        return cute.arch.inline_ptx(
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, {$r0}; "
            "cvt.rn.bf16x2.e4m3x2 {$w0}, lo; }",
            write_only_types=[Int32],
            read_only_args=[packed_pair],
        )
    return (
        cutlass.Vector.from_elements((packed_pair,), Int32)
        .bitcast(cutlass.Float8E4M3FN)[0:2]
        .to(BFloat16)
        .bitcast(Int32)[0]
    )


@cute.jit
def mul_e2m1x4_e4m3x4(packed_fp4: Int32, packed_sf: Int32) -> Int32:
    """Apply four E4M3 scale factors to four unpacked E2M1 values.

    Each FP4 value occupies the low nibble of one byte in the 32-bit input;
    byte i scales by byte i of ``packed_sf`` and the products round to E4M3.
    Both paths ignore the high nibble of every input byte: the packed
    ``e2m1p4`` operand defines it as padding (checked exhaustively on SM103
    for all byte and scale values), and the f16x2 fallback masks it off.
    Callers may therefore pass packed payload bytes, or the same word shifted
    right by four, without masking.
    """
    if cutlass.const_expr(has_packed_e4m3_e2m1_mul()):
        return cute.arch.inline_ptx(
            "mul.e4m3x4.e2m1p4x4.e4m3x4.satfinite {$w0}, {$r0}, {$r1};",
            write_only_types=[Int32],
            read_only_args=[packed_fp4, packed_sf],
        )
    else:
        # Keep each byte's low nibble, then OR with a four-bit shift to pack
        # adjacent values into bytes 0 and 2 without scalar extraction.
        p = packed_fp4 & Int32(0x0F0F0F0F)
        p = p | (p >> Int32(4))
        v = cutlass.Vector.from_elements((p,), Int32).bitcast(cutlass.Float4E2M1FN)
        f16 = cutlass.Vector(cute.arch.cvt_f4e2m1x8_to_f16x8(v), dtype=Float16)
        fp4 = cutlass.Vector.from_elements((f16[0], f16[1], f16[4], f16[5]), Float16)
        sf = (
            cutlass.Vector.from_elements((packed_sf,), Int32)
            .bitcast(cutlass.Float8E4M3FN)
            .to(Float16)
        )
        return (fp4 * sf).to(cutlass.Float8E4M3FN).bitcast(Int32)[0]


@cute.jit
def scale_e2m1x8_to_e4m3x8(packed_fp4: Int32, packed_sf: Int32):
    """Scale eight dense-packed E2M1 values; return two E4M3 words in order.

    ``packed_fp4`` holds values 0-7 in nibble order (byte k: value 2k low,
    2k+1 high); every byte of ``packed_sf`` is the block's E4M3 scale. With the
    packed multiply, the dense ``e2m1x4`` operand takes four consecutive
    nibbles per 16-bit half, so each half is one multiply and the products are
    already in order. Otherwise the padded form scales even and odd nibbles
    separately and two byte permutes interleave them back.
    """
    if cutlass.const_expr(has_packed_e4m3_e2m1_mul()):
        return cute.arch.inline_ptx(
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, {$r0}; "
            "mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite {$w0}, lo, {$r1}; "
            "mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite {$w1}, hi, {$r1}; }",
            write_only_types=[Int32, Int32],
            read_only_args=[packed_fp4, packed_sf],
        )
    even = mul_e2m1x4_e4m3x4(packed_fp4, packed_sf)
    odd = mul_e2m1x4_e4m3x4(packed_fp4 >> Int32(4), packed_sf)
    return byte_permute(even, odd, 0x5140), byte_permute(even, odd, 0x7362)


@cute.jit
def pack_float2_to_bf16(v0: Float32, v1: Float32) -> Int32:
    """Pack two FP32 values into one BF16x2 register."""
    return (
        cutlass.Vector.from_elements((v0, v1), Float32).to(BFloat16).bitcast(Int32)[0]
    )


@cute.jit
def pack_float2_to_fp16(v0: Float32, v1: Float32) -> Int32:
    """Pack two FP32 values into one FP16x2 register."""
    return cutlass.Vector.from_elements((v0, v1), Float32).to(Float16).bitcast(Int32)[0]


@cute.jit
def pack_float4_to_fp8_e4m3(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32
) -> Int32:
    """Pack four FP32 values into one FP8 E4M3x4 register.

    Two b16 conversions are joined by mov.b32, which ptxas emits as F2FP pairs
    with no PRMT. Kept as inline PTX so MLIR/LLVM on CUTLASS 4.8 cannot fold
    Float32 -> E4M3 -> Float32 quantization residual computations away.
    """
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 lo;\n"
        "  .reg .b16 hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\n"
        "  mov.b32 {$w0}, {lo, hi};\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[v0, v1, v2, v3],
    )


@cute.jit
def pack_float4_to_int8(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
) -> Int32:
    """Round four FP32 values to the nearest INT8, saturating, packed low to high."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .s32 i0, i1, i2, i3;\n"
        "  .reg .b32 hi;\n"
        "  cvt.rni.s32.f32 i0, {$r0};\n"
        "  cvt.rni.s32.f32 i1, {$r1};\n"
        "  cvt.rni.s32.f32 i2, {$r2};\n"
        "  cvt.rni.s32.f32 i3, {$r3};\n"
        "  mov.b32 hi, 0;\n"
        "  cvt.pack.sat.s8.s32.b32 hi, i3, i2, hi;\n"
        "  cvt.pack.sat.s8.s32.b32 {$w0}, i1, i0, hi;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[v0, v1, v2, v3],
        loc=loc,
        ip=ip,
    )
