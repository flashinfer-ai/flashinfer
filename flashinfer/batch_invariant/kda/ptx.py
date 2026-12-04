# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The instructions of the KDA step kernel that the CuTe DSL has no operator for, each pinned as inline PTX.

Every function is one instruction (or one instruction under a predicate) the compiler cannot fuse, reorder across a
memory operation or replace: the step kernel's term is the sequence of these and of the ``.rn`` operations of
:class:`flashinfer.batch_invariant.fp_interface.cute.CuteF32`. Registers are ``Int32`` words, ``Float32`` values and
``Int64`` global addresses; shared addresses are ``Int32``.
"""

from __future__ import annotations

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import arith, llvm
from cutlass.cutlass_dsl import T

_TYPES = {"r": (T.i32, Int32), "f": (T.f32, Float32), "l": (T.i64, Int64)}


def _asm(outs: str, ins, text: str, side: bool = False):
    """``text`` with ``$i`` numbering the outputs (kinds in ``outs``) then the inputs (``(kind, value)``)."""
    vals = [_TYPES[k][1](v).ir_value() for k, v in ins]
    cons = ",".join([f"={k}" for k in outs] + [k for k, _ in ins])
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


def _mem(outs: str, vals, op: str, addr, shared: bool, pred, zero: str = ""):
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
    return _asm(outs, ins, f"{{ {pre}{op} }}" if pre else op, side=True)


def _load(space: str, n: int, kind: str, ty: str, addr, pred=None):
    dst = _regs(0, n) if n > 1 else "$0"
    zero = "".join(
        f"mov.{'f32 $%d, 0f00000000' % i if kind == 'f' else 'u32 $%d, 0' % i}; "
        for i in range(n)
    )
    op = f"ld.{space}{f'.v{n}' if n > 1 else ''}.{ty} {dst}, [A];"
    return _mem(kind * n, [], op, addr, space == "shared", pred, zero)


def _store(space: str, kind: str, ty: str, addr, vals, pred=None):
    n = len(vals)
    src = _regs(0, n) if n > 1 else "$0"
    op = f"st.{space}{f'.v{n}' if n > 1 else ''}.{ty} [A], {src};"
    return _mem("", [(kind, v) for v in vals], op, addr, space == "shared", pred)


def ldg(addr, n=1, pred=None):
    """``ld.global[.vN].u32``."""
    return _load("global", n, "r", "u32", addr, pred)


def ldg_f(addr, n=1, pred=None):
    """``ld.global[.vN].f32``."""
    return _load("global", n, "f", "f32", addr, pred)


def ldg_u16(addr, pred=None):
    return _load("global", 1, "r", "u16", addr, pred)


def lds(addr, n=1, pred=None):
    return _load("shared", n, "r", "u32", addr, pred)


def lds_f(addr, n=1, pred=None):
    return _load("shared", n, "f", "f32", addr, pred)


def lds_u16(addr, pred=None):
    return _load("shared", 1, "r", "u16", addr, pred)


def stg(addr, vals, pred=None):
    return _store("global", "r", "u32", addr, vals, pred)


def stg_f(addr, vals, pred=None):
    return _store("global", "f", "f32", addr, vals, pred)


def stg_u16(addr, val, pred=None):
    return _store("global", "r", "u16", addr, [val], pred)


def sts(addr, vals, pred=None):
    return _store("shared", "r", "u32", addr, vals, pred)


def sts_f(addr, vals, pred=None):
    return _store("shared", "f", "f32", addr, vals, pred)


def sts_u16(addr, val, pred=None):
    return _store("shared", "r", "u16", addr, [val], pred)


def cp_async16(saddr, gaddr, pred=None):
    """``cp.async.cg.shared.global`` of 16 bytes."""
    return _mem(
        "",
        [("r", saddr)],
        "cp.async.cg.shared.global [$0], [A], 16;",
        gaddr,
        False,
        pred,
    )


def cp_async_commit():
    _asm("", [], "cp.async.commit_group;")


def cp_async_wait_all():
    _asm("", [], "cp.async.wait_all;")


def sync_warp():
    _asm("", [], "bar.warp.sync 0xffffffff;")


def ldsm_x4(addr, trans: bool = False):
    """``ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16``."""
    t = ".trans" if trans else ""
    return _asm(
        "rrrr",
        [("r", addr)],
        f"ldmatrix.sync.aligned.m8n8.x4{t}.shared.b16 {_regs(0, 4)}, [$4];",
        side=True,
    )


def ldsm_x2t(addr):
    return _asm(
        "rr",
        [("r", addr)],
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0, $1}, [$2];",
        side=True,
    )


def mma(fmt: str, d, a, b):
    """``mma.sync.aligned.m16n8k16.row.col.f32.<fmt>.<fmt>.f32`` accumulating into the four values ``d``."""
    return _asm(
        "ffff",
        [("r", x) for x in (*a, *b)] + [("f", x) for x in d],
        f"mma.sync.aligned.m16n8k16.row.col.f32.{fmt}.{fmt}.f32 {_regs(0, 4)}, {_regs(4, 4)}, "
        f"{_regs(8, 2)}, {_regs(10, 4)};",
    )


def movmatrix(a):
    return _asm("r", [("r", a)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;")


def cvt_bf16x2(lo, hi):
    """``cvt.rn.bf16x2.f32``: ``lo`` in the low half."""
    return _asm("r", [("f", hi), ("f", lo)], "cvt.rn.bf16x2.f32 $0, $1, $2;")


def cvt_f16x2(lo, hi):
    return _asm("r", [("f", hi), ("f", lo)], "cvt.rn.f16x2.f32 $0, $1, $2;")


def cvt_f32_f16(x):
    """``cvt.f32.f16`` of the low half of a word."""
    return _asm(
        "f",
        [("r", x)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; cvt.f32.f16 $0, h; }",
    )


def _unary(op: str):
    def fn(x):
        return _asm("f", [("f", x)], f"{op} $0, $1;")

    fn.__doc__ = f"``{op}``."
    return fn


ex2 = _unary("ex2.approx.f32")
rsqrt = _unary("rsqrt.approx.f32")
rcp = _unary("rcp.approx.ftz.f32")
tanh = _unary("tanh.approx.f32")


def sub(a, b):
    """``sub.rn.f32``."""
    return _asm("f", [("f", a), ("f", b)], "sub.rn.f32 $0, $1, $2;")


def sub_bf16x2(a, b):
    return _asm("r", [("r", a), ("r", b)], "sub.bf16x2 $0, $1, $2;")


def mul_bf16x2(a, b):
    return _asm("r", [("r", a), ("r", b)], "mul.bf16x2 $0, $1, $2;")


def bits_f32(w):
    """The word ``w`` as a binary32."""
    return Float32(arith.bitcast(Float32.mlir_type, Int32(w).ir_value()))


def f32_bits(x):
    return Int32(arith.bitcast(Int32.mlir_type, Float32(x).ir_value()))


def bf_lo(w):
    """The low bf16 of a word as binary32 (exact)."""
    return bits_f32(Int32(w) << 16)


def bf_hi(w):
    return bits_f32(Int32(w) & -65536)


def thread_id():
    """``%tid.x`` read afresh: values derived from it are local to where it is read, not held from kernel entry."""
    return _asm("r", [], "mov.u32 $0, %tid.x;", side=True)
