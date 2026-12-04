# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Memory, tensor-core and control instructions of the GDN class's step kernel as inline PTX on raw addresses (global
addresses are ``Int64`` byte addresses, shared ones ``Int32``), one user op per instruction. None of them rounds: the
kernel's scalar floating point is :mod:`.cute_ext`."""

from __future__ import annotations

from typing import Sequence

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_MLIR = {Int32: T.i32, Int64: T.i64, Float32: T.f32}


def _inline(results, operands, code: str, constraints: str, loc, ip):
    """``operands`` are ``(dsl type, value)`` pairs in ``$`` order after the results; no result gives a void op."""
    vals = [ty(v).ir_value(loc=loc, ip=ip) for ty, v in operands]
    if not results:
        res_ty = None
    elif len(results) == 1:
        res_ty = _MLIR[results[0]]()
    else:
        res_ty = llvm.StructType.get_literal([_MLIR[ty]() for ty in results])
    r = llvm.inline_asm(
        res_ty,
        vals,
        code,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    if not results:
        return None
    if len(results) == 1:
        return results[0](r)
    return tuple(
        ty(llvm.extractvalue(_MLIR[ty](), r, [i])) for i, ty in enumerate(results)
    )


# ---- global memory
@dsl_user_op
def ld_global_v4_u32(addr: Int64, *, loc=None, ip=None) -> tuple[Int32, ...]:
    return _inline(
        (Int32,) * 4,
        [(Int64, addr)],
        "ld.global.v4.u32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )


@dsl_user_op
def ld_global_v4_f32(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    return _inline(
        (Float32,) * 4,
        [(Int64, addr)],
        "ld.global.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
    )


@dsl_user_op
def ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return _inline(
        (Float32,), [(Int64, addr)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip
    )


@dsl_user_op
def ld_global_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return _inline(
        (Int32,), [(Int64, addr)], "ld.global.s32 $0, [$1];", "=r,l", loc, ip
    )


@dsl_user_op
def ld_volatile_global_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return _inline(
        (Int32,), [(Int64, addr)], "ld.volatile.global.s32 $0, [$1];", "=r,l", loc, ip
    )


@dsl_user_op
def st_global_v4_u32(
    addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None
) -> None:
    _inline(
        (),
        [(Int64, addr), (Int32, v0), (Int32, v1), (Int32, v2), (Int32, v3)],
        "st.global.v4.u32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def st_global_v2_u32(addr: Int64, v0: Int32, v1: Int32, *, loc=None, ip=None) -> None:
    _inline(
        (),
        [(Int64, addr), (Int32, v0), (Int32, v1)],
        "st.global.v2.u32 [$0], {$1,$2};",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def st_global_u16(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _inline(
        (), [(Int64, addr), (Int32, v)], "st.global.u16 [$0], $1;", "l,r", loc, ip
    )


@dsl_user_op
def st_global_s32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _inline(
        (), [(Int64, addr), (Int32, v)], "st.global.s32 [$0], $1;", "l,r", loc, ip
    )


@dsl_user_op
def st_global_f32(addr: Int64, v: Float32, *, loc=None, ip=None) -> None:
    _inline(
        (), [(Int64, addr), (Float32, v)], "st.global.f32 [$0], $1;", "l,f", loc, ip
    )


# ---- shared memory
@dsl_user_op
def ld_shared_v4_u32(addr: Int32, *, loc=None, ip=None) -> tuple[Int32, ...]:
    return _inline(
        (Int32,) * 4,
        [(Int32, addr)],
        "ld.shared.v4.u32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None) -> tuple[Float32, ...]:
    return _inline(
        (Float32,) * 4,
        [(Int32, addr)],
        "ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_v2_f32(addr: Int32, *, loc=None, ip=None) -> tuple[Float32, ...]:
    return _inline(
        (Float32,) * 2,
        [(Int32, addr)],
        "ld.shared.v2.f32 {$0,$1}, [$2];",
        "=f,=f,r",
        loc,
        ip,
    )


@dsl_user_op
def ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return _inline(
        (Float32,), [(Int32, addr)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip
    )


@dsl_user_op
def ld_shared_u32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return _inline(
        (Int32,), [(Int32, addr)], "ld.shared.u32 $0, [$1];", "=r,r", loc, ip
    )


@dsl_user_op
def ld_shared_u16(addr: Int32, *, loc=None, ip=None) -> Int32:
    return _inline(
        (Int32,), [(Int32, addr)], "ld.shared.u16 $0, [$1];", "=r,r", loc, ip
    )


@dsl_user_op
def st_shared_v4_u32(
    addr: Int32, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None
) -> None:
    _inline(
        (),
        [(Int32, addr), (Int32, v0), (Int32, v1), (Int32, v2), (Int32, v3)],
        "st.shared.v4.u32 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def st_shared_v2_u32(addr: Int32, v0: Int32, v1: Int32, *, loc=None, ip=None) -> None:
    _inline(
        (),
        [(Int32, addr), (Int32, v0), (Int32, v1)],
        "st.shared.v2.u32 [$0], {$1,$2};",
        "r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def st_shared_v2_f32(
    addr: Int32, v0: Float32, v1: Float32, *, loc=None, ip=None
) -> None:
    _inline(
        (),
        [(Int32, addr), (Float32, v0), (Float32, v1)],
        "st.shared.v2.f32 [$0], {$1,$2};",
        "r,f,f",
        loc,
        ip,
    )


@dsl_user_op
def st_shared_u32(addr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _inline(
        (), [(Int32, addr), (Int32, v)], "st.shared.u32 [$0], $1;", "r,r", loc, ip
    )


@dsl_user_op
def st_shared_u16(addr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _inline(
        (), [(Int32, addr), (Int32, v)], "st.shared.u16 [$0], $1;", "r,r", loc, ip
    )


@dsl_user_op
def st_shared_f32(addr: Int32, v: Float32, *, loc=None, ip=None) -> None:
    _inline(
        (), [(Int32, addr), (Float32, v)], "st.shared.f32 [$0], $1;", "r,f", loc, ip
    )


@dsl_user_op
def cp_async_shared_global_16(
    shared: Int32, global_: Int64, *, loc=None, ip=None
) -> None:
    _inline(
        (),
        [(Int32, shared), (Int64, global_)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        loc,
        ip,
    )


@dsl_user_op
def cp_async_shared_global_16_if(
    flag: Int32, shared: Int32, global_: Int64, *, loc=None, ip=None
) -> None:
    """``cp_async_shared_global_16`` when ``flag`` is nonzero, without a branch."""
    _inline(
        (),
        [(Int32, shared), (Int64, global_), (Int32, flag)],
        "{ .reg .pred _p; setp.ne.s32 _p, $2, 0; @_p cp.async.cg.shared.global [$0], [$1], 16; }",
        "r,l,r",
        loc,
        ip,
    )


@dsl_user_op
def cp_async_shared_global_4_if(
    flag: Int32, shared: Int32, global_: Int64, *, loc=None, ip=None
) -> None:
    _inline(
        (),
        [(Int32, shared), (Int64, global_), (Int32, flag)],
        "{ .reg .pred _p; setp.ne.s32 _p, $2, 0; @_p cp.async.ca.shared.global [$0], [$1], 4; }",
        "r,l,r",
        loc,
        ip,
    )


@dsl_user_op
def cp_async_commit_group(*, loc=None, ip=None) -> None:
    _inline((), [], "cp.async.commit_group;", "", loc, ip)


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None) -> None:
    _inline((), [], "cp.async.wait_all;", "", loc, ip)


@dsl_user_op
def cp_async_wait_group_1(*, loc=None, ip=None) -> None:
    """Waits for every committed ``cp.async`` group except the most recent one."""
    _inline((), [], "cp.async.wait_group 1;", "", loc, ip)


# ---- tensor core
@dsl_user_op
def ldmatrix_x4(addr: Int32, *, loc=None, ip=None) -> tuple[Int32, ...]:
    return _inline(
        (Int32,) * 4,
        [(Int32, addr)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
    )


@dsl_user_op
def ldmatrix_x4_trans(addr: Int32, *, loc=None, ip=None) -> tuple[Int32, ...]:
    return _inline(
        (Int32,) * 4,
        [(Int32, addr)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
    )


@dsl_user_op
def ldmatrix_x2_trans(addr: Int32, *, loc=None, ip=None) -> tuple[Int32, ...]:
    return _inline(
        (Int32,) * 2,
        [(Int32, addr)],
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0,$1}, [$2];",
        "=r,=r,r",
        loc,
        ip,
    )


@dsl_user_op
def mma_m16n8k16_bf16(
    d: Sequence[Float32], a: Sequence[Int32], b0: Int32, b1: Int32, *, loc=None, ip=None
) -> tuple[Float32, ...]:
    """``d += A B`` (bf16 operands, fp32 accumulator); ``d`` is four ``Float32``, ``a`` four registers."""
    return _inline(
        (Float32,) * 4,
        [(Float32, x) for x in d] + [(Int32, x) for x in a] + [(Int32, b0), (Int32, b1)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$8,$9,$10,$11}, {$12,$13},"
        " {$4,$5,$6,$7};",
        "=f,=f,=f,=f,f,f,f,f,r,r,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def mma_m16n8k8_bf16(
    d: Sequence[Float32], a0: Int32, a1: Int32, b0: Int32, *, loc=None, ip=None
) -> tuple[Float32, ...]:
    """``d += A B`` (bf16 operands, fp32 accumulator)."""
    return _inline(
        (Float32,) * 4,
        [(Float32, x) for x in d] + [(Int32, a0), (Int32, a1), (Int32, b0)],
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$8,$9}, {$10}, {$4,$5,$6,$7};",
        "=f,=f,=f,=f,f,f,f,f,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def exit_if(flag: Int32, *, loc=None, ip=None) -> None:
    """The thread ends when ``flag`` is nonzero."""
    _inline(
        (),
        [(Int32, flag)],
        "{ .reg .pred _p; setp.ne.s32 _p, $0, 0; @_p exit; }",
        "r",
        loc,
        ip,
    )
