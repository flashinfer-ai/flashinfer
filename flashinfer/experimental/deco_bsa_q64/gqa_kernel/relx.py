# SPDX-License-Identifier: Apache-2.0
from cutlass.cute.typing import Int32
from cutlass.cutlass_dsl import dsl_user_op
from flashinfer.experimental.deco_bsa_q64.gqa_kernel._shared.common.ptx import (
    asm,
    early,
    i32,
    i64,
)


@dsl_user_op
def release_issue(addr, lane, *, loc=None, ip=None):
    """Count a release of the stage counter at addr: lane 0's atomic add with release semantics (atom.release.cta,
    after the caller's bar.warp.sync, which orders the other lanes' reads of the stage before it); return its old value
    on lane 0 and 0 elsewhere. No lane issues a separate fence: the release is the atomic's own."""
    return asm(
        "{\n.reg .pred p;\nsetp.eq.s32 p, $2, 0;\nmov.u32 $0, 0;\n"
        "@p atom.release.cta.shared::cta.add.u32 $0, [$1], 1;\n}",
        [i32(addr), i32(lane)],
        early(Int32),
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_acq_rel_cta(*, loc=None, ip=None):
    """fence.acq_rel.cta: the acquire side of the release count, before the warp that counted last refills."""
    asm("fence.acq_rel.cta;", [], side_effects=True, loc=loc, ip=ip)


@dsl_user_op
def ld_shared_u16_keep(addr, *, loc=None, ip=None):
    """Return the u16 at the shared address addr, zero-extended. Declared with side effects, so the compiler issues the
    load where the kernel places it (ahead of its use) instead of sinking it to the use."""
    return asm(
        "{\n.reg .b16 h;\nld.shared.u16 h, [$1];\ncvt.u32.u16 $0, h;\n}",
        [i32(addr)],
        Int32,
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_nc_u32_keep(addr, *, loc=None, ip=None):
    """Return the u32 at the global address addr of data no thread writes (ld.global.nc), issued where the kernel
    places it (declared with side effects, so it is not sunk to its use)."""
    return asm(
        "ld.global.nc.u32 $0, [$1];",
        [i64(addr)],
        Int32,
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def prefetch_l2(addr, *, loc=None, ip=None):
    """prefetch.global.L2 of the line holding the global address addr (a hint: no result, no fault)."""
    asm("prefetch.global.L2 [$0];", [i64(addr)], side_effects=True, loc=loc, ip=ip)


@dsl_user_op
def num_sm_ids(*, loc=None, ip=None):
    """%nsmid: the number of SM ids of the device (an upper bound of %smid + 1)."""
    return asm("mov.u32 $0, %nsmid;", [], Int32, side_effects=False, loc=loc, ip=ip)


@dsl_user_op
def last_release_vote(old, *, loc=None, ip=None):
    """1 on every lane when the lane holding the old release count (lane 0; the others hold 0) counted the fourth
    release of the stage use (old & 3 == 3), else 0: a warp vote instead of a shuffle of the count."""
    return asm(
        "{\n.reg .pred p, q;\n.reg .b32 t;\nand.b32 t, $1, 3;\nsetp.eq.u32 p, t, 3;\n"
        "vote.sync.any.pred q, p, 0xffffffff;\nselp.u32 $0, 1, 0, q;\n}",
        [i32(old)],
        Int32,
        side_effects=True,
        loc=loc,
        ip=ip,
    )
