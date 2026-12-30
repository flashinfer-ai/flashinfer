"""``cute.arch.locality_domain_id`` for CuTe DSL builds that lack it.

The die-aware GenPhase schedules (``die_aware`` ``"on"`` / ``"expert_half"``)
read the die of each CTA's SM with ``cute.arch.locality_domain_id``, which
emits PTX ``%locality_domain_id`` (PTX ISA 9.5). Where the DSL does not provide
it, :func:`ensure_locality_domain_id` installs a stand-in that reads ``%smid``
and maps it through the device's SM-to-die table: the table is probed once per
process on the host (:func:`flashinfer.locality_domain.sm_die_map`, which
classifies every SM or gives none) and emitted into the kernel as constants.
The SM107 mega kernels are compiled in the process of the device they run on,
so the constants are that device's.
"""

from __future__ import annotations

from typing import Optional

import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, T, dsl_user_op

_TABLE_ATTR = "_moe_ep_sm_die_mask"


def _asm(mask) -> str:
    """PTX: bit ``smid % 32`` of mask word ``smid / 32`` (1: die 1)."""
    words = [int(w) & 0xFFFFFFFF for w in mask]
    lines = [
        "{",
        ".reg .u32 %dsm, %dwi, %dw, %dsh;",
        ".reg .pred %dp;",
        "mov.u32 %dsm, %smid;",
        "shr.u32 %dwi, %dsm, 5;",
        f"mov.u32 %dw, {words[0]};",
    ]
    for i, w in enumerate(words[1:], 1):
        lines += [f"setp.eq.u32 %dp, %dwi, {i};", f"@%dp mov.u32 %dw, {w};"]
    lines += [
        "and.b32 %dsh, %dsm, 31;",
        "shr.u32 %dw, %dw, %dsh;",
        "and.b32 $0, %dw, 1;",
        "}",
    ]
    return "\n\t".join(lines)


def usable_sm_count(stream: int) -> Optional[int]:
    """The SMs the work of ``stream`` (a ``CUstream`` handle) can run on: those
    of the stream's green context, else its context's execution affinity (e.g.
    an MPS client's share). None where the driver cannot tell."""
    try:
        from cuda.bindings import driver as cu

        err, green = cu.cuStreamGetGreenCtx(stream)
        if int(err) == 0 and int(green) != 0:
            err, res = cu.cuGreenCtxGetDevResource(
                green, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            )
            return int(res.sm.smCount) if int(err) == 0 else None
        err, affinity = cu.cuCtxGetExecAffinity(
            cu.CUexecAffinityType.CU_EXEC_AFFINITY_TYPE_SM_COUNT
        )
        return int(affinity.param.smCount.val) if int(err) == 0 else None
    except Exception:  # noqa: BLE001 - no cuda-bindings or no such query
        return None


def stream_id(stream: int) -> Optional[int]:
    """The driver's ID of ``stream`` (a ``CUstream`` handle): no other stream
    gets it, while a stream created after this one is destroyed can get its
    handle. None where the driver cannot tell."""
    try:
        from cuda.bindings import driver as cu

        err, sid = cu.cuStreamGetId(stream)
        return int(sid) if int(err) == 0 else None
    except Exception:  # noqa: BLE001 - no cuda-bindings or no such query
        return None


def ensure_locality_domain_id(device=None) -> bool:
    """Whether ``cute.arch.locality_domain_id`` is available: the DSL's own, or
    the stand-in installed here for ``device``'s SM-to-die table. False where
    neither exists (one locality domain, or no table)."""
    current = getattr(cute.arch, "locality_domain_id", None)
    if current is not None and getattr(current, _TABLE_ATTR, None) is None:
        return True
    from flashinfer.locality_domain import sm_die_map

    table = sm_die_map(device)
    if table is None:
        return False
    mask = table.mask()
    if current is not None and getattr(current, _TABLE_ATTR) == mask:
        return True
    asm = _asm(mask)

    @dsl_user_op
    def locality_domain_id(
        *, loc: Optional[ir.Location] = None, ip: Optional[ir.InsertionPoint] = None
    ) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [],
                asm,
                "=r",
                has_side_effects=False,
                asm_dialect=0,
                loc=loc,
                ip=ip,
            )
        )

    setattr(locality_domain_id, _TABLE_ATTR, mask)
    cute.arch.locality_domain_id = locality_domain_id
    return True
