"""SM120-only raw-address PTX helpers."""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op


@dsl_user_op
def clamp_gate_upper_f32(
    value: Float32,
    limit: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Apply DeepSeek-V4's upper-only gate clamp."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [value.ir_value(loc=loc, ip=ip), limit.ir_value(loc=loc, ip=ip)],
            "min.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def clamp_symmetric_f32(
    value: Float32,
    limit: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Clamp to [-limit, limit] for a non-negative FP32 limit."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [value.ir_value(loc=loc, ip=ip), limit.ir_value(loc=loc, ip=ip)],
            "min.xorsign.abs.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldg_b32_cv_raw(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Load a u32 with ``.cv`` so peer/RDMA writes cannot be hidden by L2."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.cv.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldg_acquire_gpu_b32_raw(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Read dispatch-cache payload with explicit device/compiler ordering."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_relaxed_sys_b64_raw(addr: Int64, *, loc=None, ip=None) -> Int64:
    """``ld.relaxed.sys.global.b64``: one coherent 8-byte load (an L2 read,
    never a stale L1 line); polls NIC-written flagged words."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.relaxed.sys.global.b64 $0, [$1];",
            "=l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b32_as_f32(value: Int32, *, loc=None, ip=None) -> Float32:
    """Reinterpret 32 bits as an f32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [value.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atomic_cas_gpu_i32_raw(
    addr: Int64,
    compare: Int32,
    value: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Claim one device-local dispatch cache slot and return its old value."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                addr.ir_value(loc=loc, ip=ip),
                compare.ir_value(loc=loc, ip=ip),
                value.ir_value(loc=loc, ip=ip),
            ],
            "atom.acquire.gpu.global.cas.b32 $0, [$1], $2, $3;",
            "=r,l,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def spin_wait_i32_ge_cv_raw(
    addr: Int64,
    threshold: Int32,
    sleep_cycles: int = 500,
    *,
    loc=None,
    ip=None,
) -> None:
    """Poll a peer/RDMA-updated word using cache-volatile global loads."""
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            threshold.ir_value(loc=loc, ip=ip),
            Int32(sleep_cycles).ir_value(loc=loc, ip=ip),
        ],
        (
            "{\n\t"
            ".reg .b32 %cur; .reg .pred %ready;\n\t"
            "WAIT_CV: \n\t"
            "ld.global.cv.u32 %cur, [$0];\n\t"
            "setp.ge.u32 %ready, %cur, $1;\n\t"
            "@%ready bra READY_CV;\n\t"
            "nanosleep.u32 $2;\n\t"
            "bra WAIT_CV;\n\t"
            "READY_CV: \n\t"
            "}"
        ),
        "l,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_b32_raw(addr, *, loc=None, ip=None) -> Int32:
    """Read current shared storage; declare compiler memory effects."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lds_b32_raw_ordered(addr, *, loc=None, ip=None) -> Int32:
    """Compatibility alias semantics: memory clobber plus side effects."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def red_add_relaxed_sys_v2_bf16x2_raw(
    addr: Int64,
    val0_packed_bf16x2,
    val1_packed_bf16x2,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Issue a system-scope bf16x2 vector reduction via a raw address."""
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            val0_packed_bf16x2.ir_value(loc=loc, ip=ip),
            val1_packed_bf16x2.ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.sys.global.add.noftz.v2.bf16x2 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def utility_load_f32x4(ptr, *, loc=None, ip=None):
    """Ordered, vector shared-memory handoff read after the full mbarrier."""
    value = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4), [ptr.toint().ir_value()],
        'ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];',
        '=f,=f,=f,=f,r,~{memory}', has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), value, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def prefetch_global_l2(addr: Int64, *, loc=None, ip=None) -> None:
    """Read-only L2 prefetch hint (never a substitute for data readiness)."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_volatile_shared_i32(ptr, val: Int32, *, loc=None, ip=None) -> None:
    """Unhoistable CTA-scope shared-memory int32 store for warp-to-warp signaling."""
    llvm.inline_asm(
        None,
        [ptr.toint().ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.volatile.shared.s32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_volatile_shared_i32(ptr, *, loc=None, ip=None) -> Int32:
    """Unhoistable CTA-scope shared-memory int32 load for warp-to-warp signaling."""
    res = llvm.inline_asm(
        T.i32(),
        [ptr.toint().ir_value(loc=loc, ip=ip)],
        "ld.volatile.shared.s32 $0, [$1];",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)
