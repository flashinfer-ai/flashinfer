# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The memory, tensor-core and thread instructions of the KDA step kernels, each pinned as inline PTX.

Every function is one instruction (or one instruction under a predicate) the compiler cannot reorder across a memory
operation or replace. The floating-point primitives are in :mod:`flashinfer.batch_invariant.kda.cute_ext`. Registers
are ``Int32`` words, ``Float32`` values and ``Int64`` global addresses; shared addresses are ``Int32``.
"""

from __future__ import annotations

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_TYPES = {"r": (T.i32, Int32), "f": (T.f32, Float32), "l": (T.i64, Int64)}


def _asm(
    outs: str,
    ins,
    text: str,
    side: bool = False,
    loc=None,
    ip=None,
    early: bool = False,
):
    """``text`` with ``$i`` numbering the outputs (kinds in ``outs``) then the inputs (``(kind, value)``)."""
    vals = [_TYPES[k][1](v).ir_value(loc=loc, ip=ip) for k, v in ins]
    cons = ",".join([f"={'&' if early else ''}{k}" for k in outs] + [k for k, _ in ins])
    if not outs:
        llvm.inline_asm(
            None,
            vals,
            text,
            cons,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return None
    if len(outs) == 1:
        ty, cls = _TYPES[outs]
        return cls(
            llvm.inline_asm(
                ty(),
                vals,
                text,
                cons,
                has_side_effects=side,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([_TYPES[k][0]() for k in outs]),
        vals,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return tuple(
        _TYPES[k][1](llvm.extractvalue(_TYPES[k][0](), res, [i]))
        for i, k in enumerate(outs)
    )


class At:
    """A global address ``base + index * scale + off`` assembled inside the instruction: ``base`` is a kernel
    parameter, ``index`` and ``off`` are unsigned 32-bit words (``index`` one value shared by every pool), so no
    per-pool pointer and no 64-bit offset is a register held across the kernel."""

    def __init__(self, base, index, scale: int, off=0):
        self.base, self.index, self.scale, self.off = base, index, scale, off

    def __add__(self, more):
        return At(self.base, self.index, self.scale, self.off + more)


def _regs(first: int, n: int) -> str:
    return "{" + ", ".join(f"${first + i}" for i in range(n)) + "}"


def _mem(
    outs: str,
    vals,
    op: str,
    addr,
    shared: bool,
    pred,
    zero: str = "",
    loc=None,
    ip=None,
):
    """``op`` (its address written ``[A]``) on ``addr``, under ``pred`` when given; ``vals`` are the stored values."""
    ins = list(vals)
    i = len(outs) + len(ins)
    pre = ""
    if isinstance(addr, At):
        ins += [("l", addr.base), ("r", addr.index)]
        pre = (
            f".reg .u64 a; mul.wide.u32 a, ${i + 1}, {addr.scale}; add.u64 a, a, ${i}; "
        )
        i += 2
        if isinstance(addr.off, int):
            pre += f"add.u64 a, a, {addr.off}; " if addr.off else ""
        else:
            ins.append(("r", addr.off))
            pre += f".reg .u64 o; cvt.u64.u32 o, ${i}; add.u64 a, a, o; "
            i += 1
        where = "a"
    else:
        ins.append(("r" if shared else "l", addr))
        where, i = f"${i}", i + 1
    op = op.replace("[A]", f"[{where}]")
    if pred is not None:
        ins.append(("r", pred))
        pre += f".reg .pred p; setp.ne.s32 p, ${i}, 0; {zero}"
        op = "@p " + op
    return _asm(
        outs,
        ins,
        f"{{ {pre}{op} }}" if pre else op,
        True,
        loc,
        ip,
        pred is not None and bool(zero),
    )


def _load(space: str, n: int, kind: str, ty: str, addr, pred=None, loc=None, ip=None):
    dst = _regs(0, n) if n > 1 else "$0"
    zero = "".join(
        f"mov.{'f32 $%d, 0f00000000' % i if kind == 'f' else 'u32 $%d, 0' % i}; "
        for i in range(n)
    )
    op = f"ld.{space}{f'.v{n}' if n > 1 else ''}.{ty} {dst}, [A];"
    return _mem(kind * n, [], op, addr, space == "shared", pred, zero, loc, ip)


def _store(space: str, kind: str, ty: str, addr, vals, pred=None, loc=None, ip=None):
    n = len(vals)
    src = _regs(0, n) if n > 1 else "$0"
    op = f"st.{space}{f'.v{n}' if n > 1 else ''}.{ty} [A], {src};"
    return _mem(
        "", [(kind, v) for v in vals], op, addr, space == "shared", pred, "", loc, ip
    )


@dsl_user_op
def ldg(addr, n=1, pred=None, *, loc=None, ip=None):
    """``ld.global[.vN].u32``; under a false ``pred`` the result is zero, as for every load here."""
    return _load("global", n, "r", "u32", addr, pred, loc, ip)


@dsl_user_op
def ldg_f(addr, n=1, pred=None, *, loc=None, ip=None):
    """``ld.global[.vN].f32``."""
    return _load("global", n, "f", "f32", addr, pred, loc, ip)


@dsl_user_op
def ldg_u16(addr, pred=None, *, loc=None, ip=None):
    """``ld.global.u16``, zero-extended."""
    return _load("global", 1, "r", "u16", addr, pred, loc, ip)


@dsl_user_op
def lds(addr, n=1, pred=None, *, loc=None, ip=None):
    """``ld.shared[.vN].u32``."""
    return _load("shared", n, "r", "u32", addr, pred, loc, ip)


@dsl_user_op
def lds_f(addr, n=1, pred=None, *, loc=None, ip=None):
    """``ld.shared[.vN].f32``."""
    return _load("shared", n, "f", "f32", addr, pred, loc, ip)


@dsl_user_op
def lds_u16(addr, pred=None, *, loc=None, ip=None):
    """``ld.shared.u16``, zero-extended."""
    return _load("shared", 1, "r", "u16", addr, pred, loc, ip)


@dsl_user_op
def stg(addr, vals, pred=None, *, loc=None, ip=None):
    """``st.global[.vN].u32``."""
    return _store("global", "r", "u32", addr, vals, pred, loc, ip)


@dsl_user_op
def stg_f(addr, vals, pred=None, *, loc=None, ip=None):
    """``st.global[.vN].f32``."""
    return _store("global", "f", "f32", addr, vals, pred, loc, ip)


@dsl_user_op
def stg_u16(addr, val, pred=None, *, loc=None, ip=None):
    """``st.global.u16`` of the low half of a word."""
    return _store("global", "r", "u16", addr, [val], pred, loc, ip)


@dsl_user_op
def sts(addr, vals, pred=None, *, loc=None, ip=None):
    """``st.shared[.vN].u32``."""
    return _store("shared", "r", "u32", addr, vals, pred, loc, ip)


@dsl_user_op
def sts_f(addr, vals, pred=None, *, loc=None, ip=None):
    """``st.shared[.vN].f32``."""
    return _store("shared", "f", "f32", addr, vals, pred, loc, ip)


@dsl_user_op
def sts_u16(addr, val, pred=None, *, loc=None, ip=None):
    """``st.shared.u16`` of the low half of a word."""
    return _store("shared", "r", "u16", addr, [val], pred, loc, ip)


@dsl_user_op
def cp_async16(saddr, gaddr, pred=None, *, loc=None, ip=None):
    """``cp.async.cg.shared.global`` of 16 bytes."""
    op = "cp.async.cg.shared.global [$0], [A], 16;"
    return _mem("", [("r", saddr)], op, gaddr, False, pred, "", loc, ip)


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None):
    """``cp.async.commit_group``."""
    _asm("", [], "cp.async.commit_group;", True, loc, ip)


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None):
    """``cp.async.wait_all``."""
    _asm("", [], "cp.async.wait_all;", True, loc, ip)


@dsl_user_op
def sync_warp(*, loc=None, ip=None):
    """``bar.warp.sync`` over the whole warp."""
    _asm("", [], "bar.warp.sync 0xffffffff;", True, loc, ip)


@dsl_user_op
def ldsm_x4(addr, trans: bool = False, *, loc=None, ip=None):
    """``ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16``."""
    t = ".trans" if trans else ""
    op = f"ldmatrix.sync.aligned.m8n8.x4{t}.shared.b16 {_regs(0, 4)}, [$4];"
    return _asm("rrrr", [("r", addr)], op, True, loc, ip)


@dsl_user_op
def ldsm_x2t(addr, *, loc=None, ip=None):
    """``ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16``."""
    op = "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0, $1}, [$2];"
    return _asm("rr", [("r", addr)], op, True, loc, ip)


@dsl_user_op
def mma(fmt: str, d, a, b, *, loc=None, ip=None):
    """``mma.sync.aligned.m16n8k16.row.col.f32.<fmt>.<fmt>.f32`` accumulating into the four values ``d``."""
    op = (
        f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32 {_regs(0, 4)}, {_regs(4, 4)}, "
        f"{_regs(8, 2)}, {_regs(10, 4)};"
    )
    ins = [("r", x) for x in (*a, *b)] + [("f", x) for x in d]
    return _asm("ffff", ins, op, False, loc, ip)


@dsl_user_op
def movmatrix(a, *, loc=None, ip=None):
    """``movmatrix.sync.aligned.m8n8.trans.b16``: an 8 x 8 fragment transposed across the warp."""
    return _asm(
        "r", [("r", a)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", False, loc, ip
    )


@dsl_user_op
def thread_id(*, loc=None, ip=None):
    """``%tid.x``, read where it is called."""
    return _asm("r", [], "mov.u32 $0, %tid.x;", True, loc, ip)
