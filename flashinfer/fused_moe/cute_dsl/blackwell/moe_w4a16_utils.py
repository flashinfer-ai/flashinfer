# Copyright (c) 2026 FlashInfer contributors.
# SPDX-License-Identifier: Apache-2.0

"""Low-level conversion helpers for the SM100 NVFP4/BF16 MoE kernels."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, vector
from cutlass.cutlass_dsl import BFloat16, Uint32, dsl_user_op


_HAS_DIRECT_FP4_TO_BF16_CVT = cutlass.CUDA_VERSION.major > 13 or (
    cutlass.CUDA_VERSION.major == 13 and cutlass.CUDA_VERSION.minor >= 2
)


@dsl_user_op
def _cvt_e4m3x2_to_bf16x2(
    scale_word: Uint32,
    use_hi_half: bool,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Convert two packed E4M3 scales (low or high 16 bits) to BF16x2."""
    extract_pair = (
        "mov.b32 {_, scale_pair}, $1;"
        if use_hi_half
        else "mov.b32 {scale_pair, _}, $1;"
    )
    asm = f"""
    {{
        .reg .b16 scale_pair;
        {extract_pair}
        cvt.rn.bf16x2.e4m3x2 $0, scale_pair;
    }}
    """
    return Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [Uint32(scale_word).ir_value(loc=loc, ip=ip)],
            asm,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e2m1x16_with_bf16x2_scale(
    packed_lo: Uint32,
    packed_hi: Uint32,
    scale_bf16x2_pair: Uint32,
    use_hi_scale: bool,
    *,
    loc=None,
    ip=None,
) -> tuple[BFloat16, ...]:
    """Decode one 16-value NVFP4 block using one half of a BF16x2 scale pair.

    Unpacking the scale via ``{sh, sh}`` lets ptxas fold the broadcast directly
    into ``HMUL2.BF16_V2 .H0_H0`` / ``.H1_H1`` with zero ``PRMT``/``SHF``.
    """
    broadcast = (
        "mov.b32 {_, sh}, $10; mov.b32 sc, {sh, sh};"
        if use_hi_scale
        else "mov.b32 {sh, _}, $10; mov.b32 sc, {sh, sh};"
    )
    asm = f"""
    {{
        .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;
        .reg .b16 sh;
        .reg .b32 sc;

        {broadcast}
        mov.b32 {{q0, q1, q2, q3}}, $8;
        mov.b32 {{q4, q5, q6, q7}}, $9;
        cvt.rn.bf16x2.e2m1x2 $0, q0;
        cvt.rn.bf16x2.e2m1x2 $1, q1;
        cvt.rn.bf16x2.e2m1x2 $2, q2;
        cvt.rn.bf16x2.e2m1x2 $3, q3;
        cvt.rn.bf16x2.e2m1x2 $4, q4;
        cvt.rn.bf16x2.e2m1x2 $5, q5;
        cvt.rn.bf16x2.e2m1x2 $6, q6;
        cvt.rn.bf16x2.e2m1x2 $7, q7;
        mul.rn.bf16x2 $0, $0, sc;
        mul.rn.bf16x2 $1, $1, sc;
        mul.rn.bf16x2 $2, $2, sc;
        mul.rn.bf16x2 $3, $3, sc;
        mul.rn.bf16x2 $4, $4, sc;
        mul.rn.bf16x2 $5, $5, sc;
        mul.rn.bf16x2 $6, $6, sc;
        mul.rn.bf16x2 $7, $7, sc;
    }}
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 8),
        [
            Uint32(packed_lo).ir_value(loc=loc, ip=ip),
            Uint32(packed_hi).ir_value(loc=loc, ip=ip),
            Uint32(scale_bf16x2_pair).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    packed_type = ir.VectorType.get([8], Uint32.mlir_type, loc=loc)
    packed_values = [
        llvm.extractvalue(Uint32.mlir_type, result, [idx], loc=loc, ip=ip)
        for idx in range(8)
    ]
    packed = vector.from_elements(packed_type, packed_values, loc=loc, ip=ip)
    result_type = ir.VectorType.get([16], BFloat16.mlir_type, loc=loc)
    result_vector = llvm.bitcast(result_type, packed, loc=loc, ip=ip)
    result_values = [
        vector.extract(result_vector, [], [idx], loc=loc, ip=ip) for idx in range(16)
    ]
    return tuple(BFloat16(value) for value in result_values)


@dsl_user_op
def e2m1x16_e4m3_to_bf16x16(
    packed_e2m1_lo: Uint32,
    packed_e2m1_hi: Uint32,
    e4m3_scale: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[BFloat16, ...]:
    """Decode one 16-value NVFP4 block to BF16.

    CUDA 13.2 adds direct E2M1/E4M3 to BF16 conversion forms. Earlier toolkits
    decode and multiply in FP16, then widen the exact NVFP4 product to BF16.
    Both paths convert the shared scale once per block.
    """
    if _HAS_DIRECT_FP4_TO_BF16_CVT:
        asm = """
        {
            .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .b32 scale_bytes;
            .reg .b16 scale_pair;
            .reg .b32 scale_bf16x2;

            mov.b32 {q0, q1, q2, q3}, $8;
            mov.b32 {q4, q5, q6, q7}, $9;
            prmt.b32 scale_bytes, $10, 0, 0x4400;
            mov.b32 {scale_pair, _}, scale_bytes;
            cvt.rn.bf16x2.e4m3x2 scale_bf16x2, scale_pair;

            cvt.rn.bf16x2.e2m1x2 $0, q0;
            cvt.rn.bf16x2.e2m1x2 $1, q1;
            cvt.rn.bf16x2.e2m1x2 $2, q2;
            cvt.rn.bf16x2.e2m1x2 $3, q3;
            cvt.rn.bf16x2.e2m1x2 $4, q4;
            cvt.rn.bf16x2.e2m1x2 $5, q5;
            cvt.rn.bf16x2.e2m1x2 $6, q6;
            cvt.rn.bf16x2.e2m1x2 $7, q7;
            mul.rn.bf16x2 $0, $0, scale_bf16x2;
            mul.rn.bf16x2 $1, $1, scale_bf16x2;
            mul.rn.bf16x2 $2, $2, scale_bf16x2;
            mul.rn.bf16x2 $3, $3, scale_bf16x2;
            mul.rn.bf16x2 $4, $4, scale_bf16x2;
            mul.rn.bf16x2 $5, $5, scale_bf16x2;
            mul.rn.bf16x2 $6, $6, scale_bf16x2;
            mul.rn.bf16x2 $7, $7, scale_bf16x2;
        }
        """
    else:
        asm = """
        {
            .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .b32 scale_bytes;
            .reg .b16 scale_pair, lo, hi;
            .reg .b32 scale_f16x2;
            .reg .f32 lo_f32, hi_f32;

            mov.b32 {q0, q1, q2, q3}, $8;
            mov.b32 {q4, q5, q6, q7}, $9;
            prmt.b32 scale_bytes, $10, 0, 0x4400;
            mov.b32 {scale_pair, _}, scale_bytes;
            cvt.rn.f16x2.e4m3x2 scale_f16x2, scale_pair;

            cvt.rn.f16x2.e2m1x2 $0, q0;
            cvt.rn.f16x2.e2m1x2 $1, q1;
            cvt.rn.f16x2.e2m1x2 $2, q2;
            cvt.rn.f16x2.e2m1x2 $3, q3;
            cvt.rn.f16x2.e2m1x2 $4, q4;
            cvt.rn.f16x2.e2m1x2 $5, q5;
            cvt.rn.f16x2.e2m1x2 $6, q6;
            cvt.rn.f16x2.e2m1x2 $7, q7;
            mul.rn.f16x2 $0, $0, scale_f16x2;
            mul.rn.f16x2 $1, $1, scale_f16x2;
            mul.rn.f16x2 $2, $2, scale_f16x2;
            mul.rn.f16x2 $3, $3, scale_f16x2;
            mul.rn.f16x2 $4, $4, scale_f16x2;
            mul.rn.f16x2 $5, $5, scale_f16x2;
            mul.rn.f16x2 $6, $6, scale_f16x2;
            mul.rn.f16x2 $7, $7, scale_f16x2;

            mov.b32 {lo, hi}, $0;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $0, hi_f32, lo_f32;

            mov.b32 {lo, hi}, $1;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $1, hi_f32, lo_f32;

            mov.b32 {lo, hi}, $2;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $2, hi_f32, lo_f32;

            mov.b32 {lo, hi}, $3;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $3, hi_f32, lo_f32;

            mov.b32 {lo, hi}, $4;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $4, hi_f32, lo_f32;

            mov.b32 {lo, hi}, $5;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $5, hi_f32, lo_f32;

            mov.b32 {lo, hi}, $6;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $6, hi_f32, lo_f32;

            mov.b32 {lo, hi}, $7;
            cvt.f32.f16 lo_f32, lo;
            cvt.f32.f16 hi_f32, hi;
            cvt.rn.bf16x2.f32 $7, hi_f32, lo_f32;
        }
        """

    result = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 8),
        [
            Uint32(packed_e2m1_lo).ir_value(loc=loc, ip=ip),
            Uint32(packed_e2m1_hi).ir_value(loc=loc, ip=ip),
            Uint32(e4m3_scale).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    packed_type = ir.VectorType.get([8], Uint32.mlir_type, loc=loc)
    packed_values = [
        llvm.extractvalue(Uint32.mlir_type, result, [idx], loc=loc, ip=ip)
        for idx in range(8)
    ]
    packed = vector.from_elements(packed_type, packed_values, loc=loc, ip=ip)
    result_type = ir.VectorType.get([16], BFloat16.mlir_type, loc=loc)
    result_vector = llvm.bitcast(result_type, packed, loc=loc, ip=ip)
    result_values = [
        vector.extract(result_vector, [], [idx], loc=loc, ip=ip) for idx in range(16)
    ]
    return tuple(BFloat16(value) for value in result_values)


@dsl_user_op
def decode_nvfp4_fragment_to_bf16(
    packed_fragment: cute.TensorSSA,
    scale_fragment: cute.TensorSSA,
    *,
    loc=None,
    ip=None,
) -> cute.TensorSSA:
    """Decode one NVFP4 transform fragment to BF16."""
    packed_byte_count = cute.size(packed_fragment.shape)
    fragment_size = packed_byte_count * 2
    scale_count = fragment_size // 16
    assert fragment_size in (32, 64, 128)
    assert cute.size(scale_fragment.shape) == scale_count

    packed_words_type = ir.VectorType.get(
        [packed_byte_count // 4], Uint32.mlir_type, loc=loc
    )
    packed_words_vector = llvm.bitcast(
        packed_words_type,
        packed_fragment.ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    packed_words = [
        vector.extract(packed_words_vector, [], [idx], loc=loc, ip=ip)
        for idx in range(packed_byte_count // 4)
    ]
    if scale_count == 2:
        scale_bytes = [
            vector.extract(
                scale_fragment.ir_value(loc=loc, ip=ip),
                [],
                [idx],
                loc=loc,
                ip=ip,
            )
            for idx in range(scale_count)
        ]
    else:
        scale_words_type = ir.VectorType.get(
            [scale_count // 4], Uint32.mlir_type, loc=loc
        )
        scale_words_vector = llvm.bitcast(
            scale_words_type,
            scale_fragment.ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
        scale_words = [
            vector.extract(scale_words_vector, [], [idx], loc=loc, ip=ip)
            for idx in range(scale_count // 4)
        ]
    output_type = ir.VectorType.get([fragment_size], BFloat16.mlir_type, loc=loc)
    output_values: list[ir.Value] = []
    if _HAS_DIRECT_FP4_TO_BF16_CVT and scale_count >= 4:
        for scale_idx in range(0, scale_count, 2):
            scale_pair = _cvt_e4m3x2_to_bf16x2(
                Uint32(scale_words[scale_idx // 4]),
                bool((scale_idx % 4) >= 2),
                loc=loc,
                ip=ip,
            )
            for sub in range(2):
                output_values.extend(
                    value.ir_value(loc=loc, ip=ip)
                    for value in _e2m1x16_with_bf16x2_scale(
                        Uint32(packed_words[2 * (scale_idx + sub)]),
                        Uint32(packed_words[2 * (scale_idx + sub) + 1]),
                        scale_pair,
                        bool(sub == 1),
                        loc=loc,
                        ip=ip,
                    )
                )
    else:
        for scale_idx in range(scale_count):
            if scale_count == 2:
                scale_bits = Uint32(
                    llvm.zext(
                        Uint32.mlir_type,
                        scale_bytes[scale_idx],
                        loc=loc,
                        ip=ip,
                    )
                )
            else:
                scale_bits = Uint32(scale_words[scale_idx // 4])
                if scale_idx % 4:
                    scale_bits = scale_bits >> Uint32((scale_idx % 4) * 8)
            output_values.extend(
                value.ir_value(loc=loc, ip=ip)
                for value in e2m1x16_e4m3_to_bf16x16(
                    Uint32(packed_words[2 * scale_idx]),
                    Uint32(packed_words[2 * scale_idx + 1]),
                    scale_bits,
                    loc=loc,
                    ip=ip,
                )
            )

    output = vector.from_elements(output_type, output_values, loc=loc, ip=ip)
    return cute.TensorSSA(output, (fragment_size,), cutlass.BFloat16)


@dsl_user_op
def prq2_scale_bf16x2(scale, *, loc=None, ip=None) -> Uint32:
    """Signed G128 scale byte -> BF16x2 (magnitude as E4M3, then the sign bit).

    Multiplying by the negative scale equals flipping every E2M1 sign bit: the
    E2M1 x E4M3 product is exact in BF16 and -(+0) = -0 as with the sign flip.
    """
    scale = Uint32(scale)
    magnitude = Uint32(
        llvm.inline_asm(
            Uint32.mlir_type,
            [(scale & Uint32(0x7F)).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 sb; .reg .b16 sp; prmt.b32 sb, $1, 0, 0x4400; "
            "mov.b32 {sp, _}, sb; cvt.rn.bf16x2.e4m3x2 $0, sp; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
    return magnitude | (((scale >> Uint32(7)) & Uint32(1)) * Uint32(0x80008000))


@dsl_user_op
def prq2_pair_to_bf16x16(pair, scale_bf16x2, *, loc=None, ip=None):
    """One int32 seed pair (16 weights) -> 16 BF16 values times the signed scale."""
    asm = """
    {
        .reg .b32 t, lo, hi;
        .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;
        and.b32 t, $8, 65535;
        mad.lo.u32 lo, t, 1664525, 1013904223;
        shr.u32 t, $8, 16;
        mad.lo.u32 hi, t, 1664525, 1013904223;
        mov.b32 {q0, q1, q2, q3}, lo;
        mov.b32 {q4, q5, q6, q7}, hi;
        cvt.rn.bf16x2.e2m1x2 $0, q0;
        cvt.rn.bf16x2.e2m1x2 $1, q1;
        cvt.rn.bf16x2.e2m1x2 $2, q2;
        cvt.rn.bf16x2.e2m1x2 $3, q3;
        cvt.rn.bf16x2.e2m1x2 $4, q4;
        cvt.rn.bf16x2.e2m1x2 $5, q5;
        cvt.rn.bf16x2.e2m1x2 $6, q6;
        cvt.rn.bf16x2.e2m1x2 $7, q7;
        mul.rn.bf16x2 $0, $0, $9;
        mul.rn.bf16x2 $1, $1, $9;
        mul.rn.bf16x2 $2, $2, $9;
        mul.rn.bf16x2 $3, $3, $9;
        mul.rn.bf16x2 $4, $4, $9;
        mul.rn.bf16x2 $5, $5, $9;
        mul.rn.bf16x2 $6, $6, $9;
        mul.rn.bf16x2 $7, $7, $9;
    }
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 8),
        [
            Uint32(pair).ir_value(loc=loc, ip=ip),
            Uint32(scale_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=r,=r,=r,=r,=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    packed_type = ir.VectorType.get([8], Uint32.mlir_type, loc=loc)
    packed = vector.from_elements(
        packed_type,
        [
            llvm.extractvalue(Uint32.mlir_type, result, [i], loc=loc, ip=ip)
            for i in range(8)
        ],
        loc=loc,
        ip=ip,
    )
    values = llvm.bitcast(
        ir.VectorType.get([16], BFloat16.mlir_type, loc=loc), packed, loc=loc, ip=ip
    )
    return [vector.extract(values, [], [i], loc=loc, ip=ip) for i in range(16)]


def _per_piece(scale, count):
    """One scale per piece: a list or tuple as given, else ``count`` copies."""
    return list(scale) if isinstance(scale, (list, tuple)) else [scale] * count


@dsl_user_op
def decode_prq2_fragment_to_bf16_lean(
    seed_pairs, scale_bf16x2, *, loc=None, ip=None
) -> cute.TensorSSA:
    """Lean PRQ2 fragment decode (direct E2M1 -> BF16 conversion, CUDA >= 13.2)
    with a precomputed signed BF16x2 scale (``prq2_scale_bf16x2``), or a list
    of one scale per seed pair (16 weights)."""
    output_values: list[ir.Value] = []
    scales = _per_piece(scale_bf16x2, len(seed_pairs))
    for pair, pair_scale in zip(seed_pairs, scales, strict=True):
        output_values.extend(prq2_pair_to_bf16x16(pair, pair_scale, loc=loc, ip=ip))
    fragment_size = 16 * len(seed_pairs)
    output_type = ir.VectorType.get([fragment_size], BFloat16.mlir_type, loc=loc)
    output = vector.from_elements(output_type, output_values, loc=loc, ip=ip)
    return cute.TensorSSA(output, (fragment_size,), cutlass.BFloat16)


@dsl_user_op
def prq1_word_to_bf16x32(
    word, scale_bf16x2, scale_hi_bf16x2=None, *, dual32=False, loc=None, ip=None
):
    """One int32 of two PRQ1 uint16 seeds (32 weights) -> 32 BF16 times the signed scale.

    ``scale_hi_bf16x2`` (optional) scales the second seed (weights 16..31).

    Each seed s gives the lcg64 word s * 16645251664525 + 10139042231013904223
    (mod 2^64): mad.wide.u32 with the low multiplier half, then mad.lo.u32 adds
    s * 3875 (high half) to the high word. 16 E2M1 nibbles, LSB first; the low
    seed half of the int32 holds the first 16 weights.
    ``dual32=True``: low word 1664525 s + 1013904223, high word
    1103515245 s + 12345 (each mod 2^32), same nibble order.
    """
    if dual32:
        step = """
        mad.lo.u32 lo, t, 1664525, 1013904223;
        mad.lo.u32 hi, t, 1103515245, 12345;"""
    else:
        step = """
        mad.wide.u32 w, t, 0x86500A8D, c;
        mov.b64 {lo, h}, w;
        mad.lo.u32 hi, t, 3875, h;"""
    asm = (
        """
    {
        .reg .b32 t, lo, hi, h;
        .reg .b64 w, c;
        .reg .b8 q<16>;
        mov.b64 c, 0x8CB51D30AE448F5F;
        and.b32 t, $16, 65535;"""
        + step
        + """
        mov.b32 {q0, q1, q2, q3}, lo;
        mov.b32 {q4, q5, q6, q7}, hi;
        shr.u32 t, $16, 16;"""
        + step
        + """
        mov.b32 {q8, q9, q10, q11}, lo;
        mov.b32 {q12, q13, q14, q15}, hi;
"""
    )
    for i in range(16):
        asm += f"        cvt.rn.bf16x2.e2m1x2 ${i}, q{i};\n"
    for i in range(16):
        operand = 18 if scale_hi_bf16x2 is not None and i >= 8 else 17
        asm += f"        mul.rn.bf16x2 ${i}, ${i}, ${operand};\n"
    asm += "    }\n"
    inputs = [
        Uint32(word).ir_value(loc=loc, ip=ip),
        Uint32(scale_bf16x2).ir_value(loc=loc, ip=ip),
    ]
    if scale_hi_bf16x2 is not None:
        inputs.append(Uint32(scale_hi_bf16x2).ir_value(loc=loc, ip=ip))
    result = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 16),
        inputs,
        asm,
        ",".join(["=r"] * 16 + ["r"] * len(inputs)),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    packed = vector.from_elements(
        ir.VectorType.get([16], Uint32.mlir_type, loc=loc),
        [
            llvm.extractvalue(Uint32.mlir_type, result, [i], loc=loc, ip=ip)
            for i in range(16)
        ],
        loc=loc,
        ip=ip,
    )
    values = llvm.bitcast(
        ir.VectorType.get([32], BFloat16.mlir_type, loc=loc), packed, loc=loc, ip=ip
    )
    return [vector.extract(values, [], [i], loc=loc, ip=ip) for i in range(32)]


@dsl_user_op
def decode_prq1_fragment_to_bf16(
    seed_words, scale_bf16x2, *, dual32=False, loc=None, ip=None
) -> cute.TensorSSA:
    """PRQ1 fragment decode: 32 values per int32 (two uint16 seeds), direct
    E2M1 -> BF16 conversion (CUDA >= 13.2), signed BF16x2 scale, or a list of
    one scale per seed (16 weights)."""
    output_values: list[ir.Value] = []
    if isinstance(scale_bf16x2, (list, tuple)):
        scales = list(zip(scale_bf16x2[0::2], scale_bf16x2[1::2], strict=True))
    else:
        scales = [(scale_bf16x2, None)] * len(seed_words)
    for word, (lo, hi) in zip(seed_words, scales, strict=True):
        output_values.extend(
            prq1_word_to_bf16x32(word, lo, hi, dual32=dual32, loc=loc, ip=ip)
        )
    fragment_size = 32 * len(seed_words)
    output_type = ir.VectorType.get([fragment_size], BFloat16.mlir_type, loc=loc)
    output = vector.from_elements(output_type, output_values, loc=loc, ip=ip)
    return cute.TensorSSA(output, (fragment_size,), cutlass.BFloat16)


@dsl_user_op
def decode_prq2_fragment_to_bf16(
    seed_pairs,
    scale,
    *,
    loc=None,
    ip=None,
) -> cute.TensorSSA:
    """Decode one PRQ2 transform fragment (16 values per int32 seed pair) to BF16.

    Each uint16 seed gives one LCG word, eight E2M1 values in K order. The sign
    of the signed G128 scale flips the E2M1 sign bits; its magnitude is the E4M3
    scale of every 16-value block, as in the NVFP4 expansion of PRQ2.
    """
    output_values: list[ir.Value] = []
    for pair, pair_scale in zip(
        seed_pairs, _per_piece(scale, len(seed_pairs)), strict=True
    ):
        pair_scale = Uint32(pair_scale)
        sign = (Uint32(0) - ((pair_scale >> Uint32(7)) & Uint32(1))) & Uint32(
            0x88888888
        )
        magnitude = pair_scale & Uint32(0x7F)
        pair = Uint32(pair)
        lo = ((pair & Uint32(0xFFFF)) * Uint32(1664525) + Uint32(1013904223)) ^ sign
        hi = ((pair >> Uint32(16)) * Uint32(1664525) + Uint32(1013904223)) ^ sign
        output_values.extend(
            value.ir_value(loc=loc, ip=ip)
            for value in e2m1x16_e4m3_to_bf16x16(lo, hi, magnitude, loc=loc, ip=ip)
        )
    fragment_size = 16 * len(seed_pairs)
    output_type = ir.VectorType.get([fragment_size], BFloat16.mlir_type, loc=loc)
    output = vector.from_elements(output_type, output_values, loc=loc, ip=ip)
    return cute.TensorSSA(output, (fragment_size,), cutlass.BFloat16)


@dsl_user_op
def decode_prq3_fragment_to_bf16(
    container_words,
    scale,
    *,
    loc=None,
    ip=None,
) -> cute.TensorSSA:
    """Decode one PRQ3 transform fragment (32 values per three int32 words) to BF16.

    The three words hold four 24-bit containers, low bits first; container
    c = even | odd << 12. Each 12-bit seed gives the low 16 bits of the PRQ2
    LCG word (four E2M1 values), the even seed in the low half. ``scale`` is
    one signed scale byte, or a list of one per 16 values; its sign flips the
    E2M1 sign bits and its magnitude is the E4M3 block scale.
    """
    triplets = len(container_words) // 3
    scales = _per_piece(scale, 2 * triplets)
    output_values: list[ir.Value] = []
    for t in range(triplets):
        w0, w1, w2 = (Uint32(w) for w in container_words[3 * t : 3 * t + 3])
        words = []
        for c in (
            w0,
            (w0 >> Uint32(24)) | (w1 << Uint32(8)),
            (w1 >> Uint32(16)) | (w2 << Uint32(16)),
            w2 >> Uint32(8),
        ):
            even = (c & Uint32(0xFFF)) * Uint32(1664525) + Uint32(1013904223)
            odd = ((c >> Uint32(12)) & Uint32(0xFFF)) * Uint32(1664525) + Uint32(
                1013904223
            )
            words.append((even & Uint32(0xFFFF)) | (odd << Uint32(16)))
        for h in range(2):
            piece_scale = Uint32(scales[2 * t + h])
            sign = (Uint32(0) - ((piece_scale >> Uint32(7)) & Uint32(1))) & Uint32(
                0x88888888
            )
            output_values.extend(
                value.ir_value(loc=loc, ip=ip)
                for value in e2m1x16_e4m3_to_bf16x16(
                    words[2 * h] ^ sign,
                    words[2 * h + 1] ^ sign,
                    piece_scale & Uint32(0x7F),
                    loc=loc,
                    ip=ip,
                )
            )
    fragment_size = 32 * triplets
    output_type = ir.VectorType.get([fragment_size], BFloat16.mlir_type, loc=loc)
    output = vector.from_elements(output_type, output_values, loc=loc, ip=ip)
    return cute.TensorSSA(output, (fragment_size,), cutlass.BFloat16)


__all__ = [
    "decode_prq1_fragment_to_bf16",
    "decode_prq2_fragment_to_bf16",
    "decode_prq3_fragment_to_bf16",
    "decode_nvfp4_fragment_to_bf16",
    "e2m1x16_e4m3_to_bf16x16",
]
