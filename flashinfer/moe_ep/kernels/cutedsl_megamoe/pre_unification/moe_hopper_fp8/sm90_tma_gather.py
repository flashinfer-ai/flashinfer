# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM90 Hopper single-row 2D TMA gather load primitive.

Hopper (sm_90a) does not have SM100's ``tile::gather4`` TMA mode, so FC1
activation gathering from the dense ``(slot, src_rank, src_token, hidden)``
plane issues one ordinary 2D tile-mode TMA load per row using a ``(1, 128)``
SW128 descriptor. Because 128 bytes is exactly one SW128 swizzle atom, each
row image is self-contained and lands at ``smem_stage_base + row * 128`` in
the exact K-major SW128 layout expected by Hopper WGMMA.
"""

import cutlass
from cutlass._mlir.dialects import cute as _cute_ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def sm90_tma_load_1row(
    tma_atom,
    smem_dst_addr_i32,
    mbar_ptr,
    col,
    row,
    *,
    mcast_mask=None,
    cache_hint: int = 0,
    loc=None,
    ip=None,
) -> None:
    """Issue one 2D tile-mode TMA load of a ``(1, 128)`` box into SMEM.

    Parameters
    ----------
    tma_atom : cute.CopyAtom
        2D TMA copy atom built for a ``(1, 128)`` SW128 box over the 2D dense
        activation plane ``(total_rows, hidden)`` with stride ``(hidden, 1)``.
    smem_dst_addr_i32 : Int32
        32-bit shared-memory byte address for this row (128-byte aligned).
    mbar_ptr : cute.Pointer
        Shared-memory mbarrier pointer accumulating ``complete_tx::bytes``.
    col : Int32
        Contiguous (K) coordinate in elements (multiple of 128).
    row : Int32
        Row coordinate in the 2D dense plane; negative values trigger TMA
        hardware OOB zero-fill while still crediting ``complete_tx::bytes``.
    mcast_mask : Optional[Int16]
        Cluster multicast mask when ``cluster_shape_mn[0] > 1``; ``None`` for
        non-multicast single-CTA loads.
    """
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(
        tma_atom._trait.value, loc=loc, ip=ip
    )
    desc_ptr_ty = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(),
        AddressSpace.generic,
        64,
    )
    desc_cute_ptr = _cute_nvgpu_ir.get_tma_desc_addr(
        desc_ptr_ty, exec_atom, loc=loc, ip=ip
    )
    desc_i64 = desc_cute_ptr.toint().ir_value(loc=loc, ip=ip)

    smem_i32 = cutlass.Int32(smem_dst_addr_i32).ir_value(loc=loc, ip=ip)
    mbar_i32 = cutlass.Int32(mbar_ptr.toint()).ir_value(loc=loc, ip=ip)
    col_i32 = cutlass.Int32(col).ir_value(loc=loc, ip=ip)
    row_i32 = cutlass.Int32(row).ir_value(loc=loc, ip=ip)
    cache_hint_i64 = cutlass.Int64(cache_hint).ir_value(loc=loc, ip=ip)

    if mcast_mask is not None:
        mcast_i16 = cutlass.Int16(mcast_mask).ir_value(loc=loc, ip=ip)
        asm = (
            "cp.async.bulk.tensor.2d.shared::cluster.global"
            ".mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
            " [$0], [$1, {$3, $4}], [$2], $5, $6;"
        )
        constraints = "r, l, r, r, r, h, l"
        operands = [smem_i32, desc_i64, mbar_i32, col_i32, row_i32, mcast_i16, cache_hint_i64]
    else:
        asm = (
            "cp.async.bulk.tensor.2d.shared::cluster.global"
            ".mbarrier::complete_tx::bytes.L2::cache_hint"
            " [$0], [$1, {$3, $4}], [$2], $5;"
        )
        constraints = "r, l, r, r, r, l"
        operands = [smem_i32, desc_i64, mbar_i32, col_i32, row_i32, cache_hint_i64]

    llvm.inline_asm(
        None,
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def sm90_prefetch_l2_bulk(
    address_i64,
    size_i32,
    *,
    loc=None,
    ip=None,
) -> None:
    """SM90 ``cp.async.bulk.prefetch.L2.global`` (fire-and-forget L2 weight warmup)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address_i64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size_i32).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
