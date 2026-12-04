# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The floating-point primitives of the GDN class's step kernel: :class:`..fp_interface.cute.CuteF32` plus the
instructions the pinned prefill's term contains that the shared interface does not name. Each is one PTX instruction
(or an exact bit movement), opaque to the compiler, except ``exp``: libdevice ``expf``, compiled by the DSL's backend."""

from __future__ import annotations

import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ..fp_interface.cute import CuteF32


def _f32_asm(code: str, a, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            code,
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def lg2_approx(a, *, loc=None, ip=None) -> Float32:
    """PTX ``lg2.approx.f32`` (MUFU.LG2)."""
    return _f32_asm("lg2.approx.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def ex2_approx(a, *, loc=None, ip=None) -> Float32:
    """PTX ``ex2.approx.f32`` (MUFU.EX2), without flush-to-zero."""
    return _f32_asm("ex2.approx.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def rsqrt_approx(a, *, loc=None, ip=None) -> Float32:
    """PTX ``rsqrt.approx.f32`` (MUFU.RSQ)."""
    return _f32_asm("rsqrt.approx.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def neg_f32(a, *, loc=None, ip=None) -> Float32:
    """PTX ``neg.f32``: the sign bit flipped, exact."""
    return _f32_asm("neg.f32 $0, $1;", a, loc, ip)


@dsl_user_op
def cvt_bf16x2(lo, hi, *, loc=None, ip=None) -> Int32:
    """PTX ``cvt.rn.bf16x2.f32``: ``bf16(lo) | bf16(hi) << 16``, round to nearest even."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(hi).ir_value(loc=loc, ip=ip),
                Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def bf16_bits_as_f32(bits, *, loc=None, ip=None) -> Float32:
    """The low 16 bits of ``bits`` as a bf16 value widened to binary32: exact."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(bits).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 _t; shl.b32 _t, $1, 16; mov.b32 $0, _t; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def sub_rn(a, b, *, loc=None, ip=None) -> Float32:
    """PTX ``sub.rn.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


class GdnF32(CuteF32):
    sub = staticmethod(sub_rn)
    neg = staticmethod(neg_f32)
    lg2_approx = staticmethod(lg2_approx)
    ex2_approx = staticmethod(ex2_approx)
    rsqrt_approx = staticmethod(rsqrt_approx)
    bf16x2 = staticmethod(cvt_bf16x2)
    widen_bits = staticmethod(bf16_bits_as_f32)

    @staticmethod
    def exp(a):
        """libdevice ``expf``: the function ``torch.exp`` applies to the prefill's log gates."""
        return cute.math.exp(a)

    @staticmethod
    def bf16(a):
        """One value through ``cvt.rn.bf16x2.f32`` (the pair's other half is +0)."""
        return cvt_bf16x2(a, Float32(0.0)) & Int32(0xFFFF)
