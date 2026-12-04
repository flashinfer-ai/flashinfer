# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Memory, tensor-core and control instructions of the GDN class's step kernel as inline PTX on raw addresses (global
addresses are ``Int64`` byte addresses, shared ones ``Int32``). None of them rounds: the kernel's scalar floating point
is :mod:`.cute_ext`."""

from __future__ import annotations

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T

_TY = {"r": T.i32, "f": T.f32, "l": T.i64}
_WRAP = {"r": Int32, "f": Float32, "l": Int64}


def _asm(code: str, outs: str, ins: str, args, side_effects: bool = True):
    """``outs`` / ``ins`` are constraint letters (r: 32-bit, f: fp32, l: 64-bit); with no output a dummy register is
    written so the call is kept."""
    vals = [_WRAP[c](a).ir_value() for c, a in zip(ins, args, strict=True)]
    dummy = not outs
    if dummy:
        outs = "r"
        for i in reversed(range(len(ins))):
            code = code.replace(f"${i}", f"$@{i + 1}")
        code = "{ " + code.replace("$@", "$") + " mov.u32 $0, 0; }"
    types = [_TY[c]() for c in outs]
    res_ty = types[0] if len(types) == 1 else llvm.StructType.get_literal(types)
    r = llvm.inline_asm(
        res_ty,
        vals,
        code,
        ",".join([f"={c}" for c in outs] + list(ins)),
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    if dummy:
        return None
    if len(outs) == 1:
        return _WRAP[outs](r)
    return tuple(
        _WRAP[c](llvm.extractvalue(_TY[c](), r, [i])) for i, c in enumerate(outs)
    )


# ---- global memory
def ldg_v4(a):
    return _asm("ld.global.v4.u32 {$0,$1,$2,$3}, [$4];", "rrrr", "l", [a])


def ldg_v4f(a):
    return _asm("ld.global.v4.f32 {$0,$1,$2,$3}, [$4];", "ffff", "l", [a])


def ldg_f32(a):
    return _asm("ld.global.f32 $0, [$1];", "f", "l", [a])


def ldg_s32(a):
    return _asm("ld.global.s32 $0, [$1];", "r", "l", [a])


def ldg_s32_volatile(a):
    return _asm("ld.volatile.global.s32 $0, [$1];", "r", "l", [a])


def stg_v4(a, x0, x1, x2, x3):
    _asm("st.global.v4.u32 [$0], {$1,$2,$3,$4};", "", "lrrrr", [a, x0, x1, x2, x3])


def stg_v2(a, x0, x1):
    _asm("st.global.v2.u32 [$0], {$1,$2};", "", "lrr", [a, x0, x1])


def stg_u16(a, x):
    _asm("st.global.u16 [$0], $1;", "", "lr", [a, x])


def stg_s32(a, x):
    _asm("st.global.s32 [$0], $1;", "", "lr", [a, x])


def stg_f32(a, x):
    _asm("st.global.f32 [$0], $1;", "", "lf", [a, x])


# ---- shared memory
def lds_v4(a):
    return _asm("ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];", "rrrr", "r", [a])


def lds_v4f(a):
    return _asm("ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];", "ffff", "r", [a])


def lds_v2f(a):
    return _asm("ld.shared.v2.f32 {$0,$1}, [$2];", "ff", "r", [a])


def lds_f32(a):
    return _asm("ld.shared.f32 $0, [$1];", "f", "r", [a])


def lds_u32(a):
    return _asm("ld.shared.u32 $0, [$1];", "r", "r", [a])


def lds_u16(a):
    return _asm("ld.shared.u16 $0, [$1];", "r", "r", [a])


def sts_v4(a, x0, x1, x2, x3):
    _asm("st.shared.v4.u32 [$0], {$1,$2,$3,$4};", "", "rrrrr", [a, x0, x1, x2, x3])


def sts_v2(a, x0, x1):
    _asm("st.shared.v2.u32 [$0], {$1,$2};", "", "rrr", [a, x0, x1])


def sts_v2f(a, x0, x1):
    _asm("st.shared.v2.f32 [$0], {$1,$2};", "", "rff", [a, x0, x1])


def sts_u32(a, x):
    _asm("st.shared.u32 [$0], $1;", "", "rr", [a, x])


def sts_u16(a, x):
    _asm("st.shared.u16 [$0], $1;", "", "rr", [a, x])


def sts_f32(a, x):
    _asm("st.shared.f32 [$0], $1;", "", "rf", [a, x])


def cp_async16(s, g):
    _asm("cp.async.cg.shared.global [$0], [$1], 16;", "", "rl", [s, g])


def cp_async16_if(flag, s, g):
    """``cp_async16`` when ``flag`` (an ``Int32``) is nonzero, without a branch."""
    _asm(
        "{ .reg .pred _p; setp.ne.s32 _p, $2, 0; @_p cp.async.cg.shared.global [$0], [$1], 16; }",
        "",
        "rlr",
        [s, g, flag],
    )


def cp_async4_if(flag, s, g):
    _asm(
        "{ .reg .pred _p; setp.ne.s32 _p, $2, 0; @_p cp.async.ca.shared.global [$0], [$1], 4; }",
        "",
        "rlr",
        [s, g, flag],
    )


def cp_async_commit():
    _asm("cp.async.commit_group;", "", "", [])


def cp_async_wait_all():
    _asm("cp.async.wait_all;", "", "", [])


def cp_async_wait_all_but_last():
    """Waits for every committed ``cp.async`` group except the most recent one."""
    _asm("cp.async.wait_group 1;", "", "", [])


# ---- tensor core
def ldsm_x4(a):
    return _asm(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3}, [$4];",
        "rrrr",
        "r",
        [a],
    )


def ldsm_x4t(a):
    return _asm(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3}, [$4];",
        "rrrr",
        "r",
        [a],
    )


def ldsm_x2t(a):
    return _asm(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0,$1}, [$2];", "rr", "r", [a]
    )


def mma16(d, a0, a1, a2, a3, b0, b1):
    """``d += A B`` (m16n8k16, bf16 operands, fp32 accumulator); ``d`` is four ``Float32``."""
    return _asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$8,$9,$10,$11}, {$12,$13},"
        " {$4,$5,$6,$7};",
        "ffff",
        "ffffrrrrrr",
        [*d, a0, a1, a2, a3, b0, b1],
    )


def mma8(d, a0, a1, b0):
    """``d += A B`` (m16n8k8)."""
    return _asm(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$8,$9}, {$10}, {$4,$5,$6,$7};",
        "ffff",
        "ffffrrr",
        [*d, a0, a1, b0],
    )


def exit_if(flag):
    """The thread ends when ``flag`` (an ``Int32``) is nonzero."""
    _asm(
        "{ .reg .pred _p; setp.ne.s32 _p, $0, 0; @_p exit; }",
        "",
        "r",
        [flag],
    )
