# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM120 native-NVFP4 warp-MMA helpers for swap-AB MegaMoE.

The data operands are both packed E2M1 and every 16 consecutive K elements
share one E4M3 scale.  The target instruction is the public SM120 NVFP4 op::

    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X
      .m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3

Unlike the mixed MXFP4 x MXFP8 instruction, native NVFP4 consumes the packed
FP4 fragment directly: no ``ldsm.b4x16_p64`` unpack or fixed ``<< 2`` shift is
required.
"""

from __future__ import annotations

from typing import Type

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.warp.mma as warp_mma
import cutlass.utils.blackwell_helpers as sm120_utils
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass.cute.nvgpu.warp.mma import _pack_shape


MMA_M = 16
MMA_N = 8
MMA_K = 64
NVFP4_BLOCK = 16
SWAP_AB_INTERLEAVE = 8
CTA_TOKEN_TILE = 64
INTERMEDIATE_ALIGNMENT = 2 * NVFP4_BLOCK


NVFP4_MMA_PTX_E2M1 = (
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X"
    ".m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
)


def _sfa_atom_layout_tv() -> cute.Layout:
    return cute.make_layout(((2, 2, 8), 64), stride=((8, 0, 1), 16))


def _sfb_atom_layout_tv() -> cute.Layout:
    return cute.make_layout(((4, 8), 64), stride=((0, 1), 8))


def make_swapab_m64n8k128_tiled_mma(
    *,
    channel_tile: int = 64,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
    sf_dtype: Type[cutlass.Numeric] = cutlass.Float8E4M3FN,
) -> cute.TiledMma:
    """Create the warp-MMA tiler used by the SM120 Swap A/B mainloop.

    Four compute warps cover the four M16 atoms in one ``M64 x N8`` MMA
    slice.

    The public op constructs the native FP4 fragment and scale layouts.  The
    actual issue is emitted by :func:`_arch_mma_m16n8k64_nvfp4` below so the
    existing hand-written M64 scheduling stays unchanged.
    """

    if a_dtype is not cutlass.Float4E2M1FN or b_dtype is not cutlass.Float4E2M1FN:
        raise ValueError("native NVFP4 requires E2M1 x E2M1 operands")
    if sf_dtype is not cutlass.Float8E4M3FN:
        raise ValueError("native NVFP4 requires E4M3 block scales")
    if channel_tile not in (64, 128):
        raise ValueError("channel_tile must be 64 or 128")
    op = warp_mma.MmaMXF4NVF4Op(a_dtype, acc_dtype, sf_dtype)
    permutation_mnk = sm120_utils.get_permutation_mnk(
        (channel_tile, 64, 128),
        NVFP4_BLOCK,
        False,
    )
    return cute.make_tiled_mma(
        op,
        cute.make_layout((channel_tile // 16, 1, 1)),
        permutation_mnk=permutation_mnk,
    )


def make_sm120_ldmatrix_atom(
    operand_dtype: Type[cutlass.Numeric],
    *,
    transpose: bool,
    mixed_mode: bool = False,
) -> cute.CopyAtom:
    """Build the native SM120 FP4 SMEM-to-register copy atom."""

    if mixed_mode:
        raise ValueError("native NVFP4 must not use the mixed FP4 unpack path")
    if operand_dtype is not cutlass.Float4E2M1FN:
        raise ValueError("native NVFP4 ldmatrix expects packed E2M1")

    return cute.make_copy_atom(
        cute.nvgpu.warp.LdMatrix8x8x16bOp(
            transpose=transpose,
            num_matrices=4,
        ),
        operand_dtype,
    )


@dsl_user_op
def pack_e2m1x2(
    even,
    odd,
    *,
    loc=None,
    ip=None,
):
    """RTNE/satfinite-convert two FP32 values to one packed E2M1 byte."""
    packed = llvm.inline_asm(
        cutlass.Int32.mlir_type,
        [odd.ir_value(loc=loc, ip=ip), even.ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b8 r;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 r, $1, $2;\n"
        "  mov.b32 $0, {r, r, r, r};\n"
        "}",
        "=r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint8(cutlass.Int32(packed) & cutlass.Int32(0xFF))


@dsl_user_op
def _arch_mma_m16n8k64_nvfp4(
    acc: cute.Tensor,
    a_reg: cute.Tensor,
    b_reg: cute.Tensor,
    sfa_reg: cute.Tensor,
    sfb_reg: cute.Tensor,
    *,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    acc_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
    byte_id_a: int = 0,
    byte_id_b: int = 0,
    thread_id_a: int = 0,
    thread_id_b: int = 0,
    loc=None,
    ip=None,
) -> None:
    """Issue one native-NVFP4 QMMA ``m16n8k64`` instruction.

    Per lane:
      A = 4 x b32, B = 2 x b32, C/D = 4 x f32.
    """

    a_i32 = a_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)
    b_i32 = b_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)
    sfa_i32 = sfa_reg.load(loc=loc, ip=ip).bitcast(
        cutlass.Int32, loc=loc, ip=ip
    )
    sfb_i32 = sfb_reg.load(loc=loc, ip=ip).bitcast(
        cutlass.Int32, loc=loc, ip=ip
    )

    shape_attr = _pack_shape((MMA_M, MMA_N, MMA_K), loc=loc, ip=ip).type.attribute
    res = _cute_nvgpu_ir.arch_mma_SM120_block_scaled(
        [acc_dtype.mlir_type] * 4,
        shape_attr,
        NVFP4_BLOCK,
        ir.TypeAttr.get(a_dtype.mlir_type),
        ir.TypeAttr.get(b_dtype.mlir_type),
        ir.TypeAttr.get(sf_dtype.mlir_type),
        [
            a_i32[0].ir_value(loc=loc, ip=ip),
            a_i32[1].ir_value(loc=loc, ip=ip),
            a_i32[2].ir_value(loc=loc, ip=ip),
            a_i32[3].ir_value(loc=loc, ip=ip),
        ],
        [
            b_i32[0].ir_value(loc=loc, ip=ip),
            b_i32[1].ir_value(loc=loc, ip=ip),
        ],
        [
            acc[0].ir_value(loc=loc, ip=ip),
            acc[1].ir_value(loc=loc, ip=ip),
            acc[2].ir_value(loc=loc, ip=ip),
            acc[3].ir_value(loc=loc, ip=ip),
        ],
        sfa_i32[0].ir_value(loc=loc, ip=ip),
        sfb_i32[0].ir_value(loc=loc, ip=ip),
        thread_id_a=thread_id_a,
        thread_id_b=thread_id_b,
        byte_id_a=cutlass.Int16(byte_id_a).ir_value(loc=loc, ip=ip),
        byte_id_b=cutlass.Int16(byte_id_b).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )

    acc[0] = acc_dtype(res[0])
    acc[1] = acc_dtype(res[1])
    acc[2] = acc_dtype(res[2])
    acc[3] = acc_dtype(res[3])


@dsl_user_op
def _arch_mma_m16n8k64_nvfp4_packed_sfb(
    acc: cute.Tensor,
    a_reg: cute.Tensor,
    b_reg: cute.Tensor,
    sfa_reg: cute.Tensor,
    sfb_packed,
    *,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    acc_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
    byte_id_a: int = 0,
    byte_id_b: int = 0,
    thread_id_a: int = 0,
    thread_id_b: int = 0,
    loc=None,
    ip=None,
) -> None:
    """Issue native-NVFP4 QMMA from a preloaded packed SFB word."""

    a_i32 = a_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)
    b_i32 = b_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)
    sfa_i32 = sfa_reg.load(loc=loc, ip=ip).bitcast(
        cutlass.Int32, loc=loc, ip=ip
    )

    shape_attr = _pack_shape((MMA_M, MMA_N, MMA_K), loc=loc, ip=ip).type.attribute
    res = _cute_nvgpu_ir.arch_mma_SM120_block_scaled(
        [acc_dtype.mlir_type] * 4,
        shape_attr,
        NVFP4_BLOCK,
        ir.TypeAttr.get(a_dtype.mlir_type),
        ir.TypeAttr.get(b_dtype.mlir_type),
        ir.TypeAttr.get(sf_dtype.mlir_type),
        [
            a_i32[0].ir_value(loc=loc, ip=ip),
            a_i32[1].ir_value(loc=loc, ip=ip),
            a_i32[2].ir_value(loc=loc, ip=ip),
            a_i32[3].ir_value(loc=loc, ip=ip),
        ],
        [
            b_i32[0].ir_value(loc=loc, ip=ip),
            b_i32[1].ir_value(loc=loc, ip=ip),
        ],
        [
            acc[0].ir_value(loc=loc, ip=ip),
            acc[1].ir_value(loc=loc, ip=ip),
            acc[2].ir_value(loc=loc, ip=ip),
            acc[3].ir_value(loc=loc, ip=ip),
        ],
        sfa_i32[0].ir_value(loc=loc, ip=ip),
        sfb_packed.ir_value(loc=loc, ip=ip),
        thread_id_a=thread_id_a,
        thread_id_b=thread_id_b,
        byte_id_a=cutlass.Int16(byte_id_a).ir_value(loc=loc, ip=ip),
        byte_id_b=cutlass.Int16(byte_id_b).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )

    acc[0] = acc_dtype(res[0])
    acc[1] = acc_dtype(res[1])
    acc[2] = acc_dtype(res[2])
    acc[3] = acc_dtype(res[3])


@dsl_user_op
def _arch_mma_m16n8k64_nvfp4_packed_sf(
    acc: cute.Tensor,
    a_reg: cute.Tensor,
    b_reg: cute.Tensor,
    sfa_packed,
    sfb_packed,
    *,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    acc_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
    byte_id_a: int = 0,
    byte_id_b: int = 0,
    thread_id_a: int = 0,
    thread_id_b: int = 0,
    loc=None,
    ip=None,
) -> None:
    """Issue native-NVFP4 QMMA from preloaded packed SFA and SFB words."""

    a_i32 = a_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)
    b_i32 = b_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)

    shape_attr = _pack_shape((MMA_M, MMA_N, MMA_K), loc=loc, ip=ip).type.attribute
    res = _cute_nvgpu_ir.arch_mma_SM120_block_scaled(
        [acc_dtype.mlir_type] * 4,
        shape_attr,
        NVFP4_BLOCK,
        ir.TypeAttr.get(a_dtype.mlir_type),
        ir.TypeAttr.get(b_dtype.mlir_type),
        ir.TypeAttr.get(sf_dtype.mlir_type),
        [
            a_i32[0].ir_value(loc=loc, ip=ip),
            a_i32[1].ir_value(loc=loc, ip=ip),
            a_i32[2].ir_value(loc=loc, ip=ip),
            a_i32[3].ir_value(loc=loc, ip=ip),
        ],
        [
            b_i32[0].ir_value(loc=loc, ip=ip),
            b_i32[1].ir_value(loc=loc, ip=ip),
        ],
        [
            acc[0].ir_value(loc=loc, ip=ip),
            acc[1].ir_value(loc=loc, ip=ip),
            acc[2].ir_value(loc=loc, ip=ip),
            acc[3].ir_value(loc=loc, ip=ip),
        ],
        sfa_packed.ir_value(loc=loc, ip=ip),
        sfb_packed.ir_value(loc=loc, ip=ip),
        thread_id_a=thread_id_a,
        thread_id_b=thread_id_b,
        byte_id_a=cutlass.Int16(byte_id_a).ir_value(loc=loc, ip=ip),
        byte_id_b=cutlass.Int16(byte_id_b).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )

    acc[0] = acc_dtype(res[0])
    acc[1] = acc_dtype(res[1])
    acc[2] = acc_dtype(res[2])
    acc[3] = acc_dtype(res[3])


@dsl_user_op
def _arch_mma_m16n8k64_nvfp4_packed_sfa(
    acc: cute.Tensor,
    a_reg: cute.Tensor,
    b_reg: cute.Tensor,
    sfa_packed,
    sfb_reg: cute.Tensor,
    *,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    acc_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
    byte_id_a: int = 0,
    byte_id_b: int = 0,
    thread_id_a: int = 0,
    thread_id_b: int = 0,
    loc=None,
    ip=None,
) -> None:
    """Issue native-NVFP4 QMMA from a preloaded packed SFA word."""

    a_i32 = a_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)
    b_i32 = b_reg.load(loc=loc, ip=ip).bitcast(cutlass.Int32, loc=loc, ip=ip)
    sfb_i32 = sfb_reg.load(loc=loc, ip=ip).bitcast(
        cutlass.Int32, loc=loc, ip=ip
    )

    shape_attr = _pack_shape((MMA_M, MMA_N, MMA_K), loc=loc, ip=ip).type.attribute
    res = _cute_nvgpu_ir.arch_mma_SM120_block_scaled(
        [acc_dtype.mlir_type] * 4,
        shape_attr,
        NVFP4_BLOCK,
        ir.TypeAttr.get(a_dtype.mlir_type),
        ir.TypeAttr.get(b_dtype.mlir_type),
        ir.TypeAttr.get(sf_dtype.mlir_type),
        [
            a_i32[0].ir_value(loc=loc, ip=ip),
            a_i32[1].ir_value(loc=loc, ip=ip),
            a_i32[2].ir_value(loc=loc, ip=ip),
            a_i32[3].ir_value(loc=loc, ip=ip),
        ],
        [
            b_i32[0].ir_value(loc=loc, ip=ip),
            b_i32[1].ir_value(loc=loc, ip=ip),
        ],
        [
            acc[0].ir_value(loc=loc, ip=ip),
            acc[1].ir_value(loc=loc, ip=ip),
            acc[2].ir_value(loc=loc, ip=ip),
            acc[3].ir_value(loc=loc, ip=ip),
        ],
        sfa_packed.ir_value(loc=loc, ip=ip),
        sfb_i32[0].ir_value(loc=loc, ip=ip),
        thread_id_a=thread_id_a,
        thread_id_b=thread_id_b,
        byte_id_a=cutlass.Int16(byte_id_a).ir_value(loc=loc, ip=ip),
        byte_id_b=cutlass.Int16(byte_id_b).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )

    acc[0] = acc_dtype(res[0])
    acc[1] = acc_dtype(res[1])
    acc[2] = acc_dtype(res[2])
    acc[3] = acc_dtype(res[3])


def _thrfrg_sfa(scale_layout: cute.Layout, tiled_mma: cute.TiledMma):
    """Build the public SM120 NVFP4 SFA thread-fragment layout."""
    t_tensor = cute.logical_divide(
        scale_layout,
        (tiled_mma.permutation_mnk[0], tiled_mma.permutation_mnk[2]),
    )
    a_tensor = cute.zipped_divide(
        t_tensor,
        (
            cute.make_layout(tiled_mma.shape_mnk[0]),
            cute.make_layout(tiled_mma.shape_mnk[2]),
        ),
    )
    tv_tensor = cute.composition(a_tensor, (_sfa_atom_layout_tv(), None))
    thr_tile = (
        None,
        (
            cute.make_layout(cute.size(tiled_mma.thr_layout_vmnk[1])),
            cute.make_layout(cute.size(tiled_mma.thr_layout_vmnk[3])),
        ),
    )
    return cute.zipped_divide(tv_tensor, thr_tile)


def _thrfrg_sfb(scale_layout: cute.Layout, tiled_mma: cute.TiledMma):
    """Build the public SM120 NVFP4 SFB thread-fragment layout."""
    t_tensor = cute.logical_divide(
        scale_layout,
        (tiled_mma.permutation_mnk[1], tiled_mma.permutation_mnk[2]),
    )
    a_tensor = cute.zipped_divide(
        t_tensor,
        (
            cute.make_layout(tiled_mma.shape_mnk[1]),
            cute.make_layout(tiled_mma.shape_mnk[2]),
        ),
    )
    tv_tensor = cute.composition(a_tensor, (_sfb_atom_layout_tv(), None))
    thr_tile = (
        None,
        (
            cute.make_layout(cute.size(tiled_mma.thr_layout_vmnk[2])),
            cute.make_layout(cute.size(tiled_mma.thr_layout_vmnk[3])),
        ),
    )
    return cute.zipped_divide(tv_tensor, thr_tile)


@cute.jit
def partition_fragment_sfa_for_sm120_mma(
    tiled_mma: cute.TiledMma,
    sfa_stage: cute.Tensor,
    tidx,
) -> cute.Tensor:
    """Allocate the per-thread SFA register fragment for native NVFP4."""
    thr_tensor = cute.make_tensor(
        sfa_stage.iterator, _thrfrg_sfa(sfa_stage.layout, tiled_mma)
    )
    thr_vmnk = tiled_mma.thr_layout_vmnk.get_flat_coord(tidx)
    thr_vmk = (thr_vmnk[0], (thr_vmnk[1], thr_vmnk[3]))
    fragment = thr_tensor[thr_vmk, (None, None)]
    fragment = cute.group_modes(cute.flatten(fragment), 0, 2)
    return cute.make_fragment_like(fragment)


@cute.jit
def partition_fragment_sfb_for_sm120_mma(
    tiled_mma: cute.TiledMma,
    sfb_stage: cute.Tensor,
    tidx,
) -> cute.Tensor:
    """Allocate the per-thread SFB register fragment for native NVFP4."""
    thr_tensor = cute.make_tensor(
        sfb_stage.iterator, _thrfrg_sfb(sfb_stage.layout, tiled_mma)
    )
    thr_vmnk = tiled_mma.thr_layout_vmnk.get_flat_coord(tidx)
    thr_vnk = (thr_vmnk[0], (thr_vmnk[2], thr_vmnk[3]))
    fragment = thr_tensor[thr_vnk, (None, None)]
    fragment = cute.group_modes(cute.flatten(fragment), 0, 2)
    fragment = cute.group_modes(fragment, 1, 3)
    return cute.make_fragment_like(fragment)


def get_layout_sfa_tv(tiled_mma: cute.TiledMma) -> cute.Layout:
    """Return the SM120 NVFP4 SFA copy thread/value layout."""
    perm_m = tiled_mma.permutation_mnk[0]
    perm_k = tiled_mma.permutation_mnk[2]
    ref = cute.make_layout((cute.size(perm_m), cute.size(perm_k)))
    thr_layout = tiled_mma.thr_layout_vmnk
    atile = (
        None,
        (
            cute.make_layout(
                (cute.size(thr_layout[1]), cute.size(thr_layout[2])),
                stride=(1, 0),
            ),
            None,
        ),
    )
    result = cute.composition(_thrfrg_sfa(ref, tiled_mma), (atile, None))
    return cute.composition(result, (cute.right_inverse(thr_layout), None))


def get_layout_sfb_tv(tiled_mma: cute.TiledMma) -> cute.Layout:
    """Return the SM120 NVFP4 SFB copy thread/value layout."""
    perm_n = tiled_mma.permutation_mnk[1]
    perm_k = tiled_mma.permutation_mnk[2]
    ref = cute.make_layout((cute.size(perm_n), cute.size(perm_k)))
    thr_layout = tiled_mma.thr_layout_vmnk
    atile = (
        None,
        (
            cute.make_layout(
                (cute.size(thr_layout[1]), cute.size(thr_layout[2])),
                stride=(0, 1),
            ),
            None,
        ),
    )
    result = cute.composition(_thrfrg_sfb(ref, tiled_mma), (atile, None))
    return cute.composition(result, (cute.right_inverse(thr_layout), None))


@cute.jit
def issue_m64n8k64_nvfp4(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    a_frag,
    b_frag,
    sfa_frag,
    sfb_frag,
    *,
    n_group: int,
    active_n_groups: int,
    sfa_m_group,
    sfb_n_group: int = -1,
    k_inner: int,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
) -> None:
    """Issue one public SM120 NVFP4 ``M64 x N8 x K64`` warp-MMA slice."""

    if cutlass.const_expr(n_group >= active_n_groups):
        return

    a_reg = a_frag[None, 0, k_inner]
    b_reg = b_frag[None, n_group, k_inner]
    sfa_reg = cute.make_tensor(
        sfa_frag[None, sfa_m_group, k_inner].iterator,
        cute.make_layout(4),
    )
    if cutlass.const_expr(sfb_n_group < 0):
        sfb_n_group = n_group
    sfb_reg = cute.make_tensor(
        sfb_frag[
            None,
            (sfb_n_group % 2, (sfb_n_group // 2) % 2),
            sfb_n_group // 4,
            k_inner,
        ].iterator,
        cute.make_layout(4),
    )
    _arch_mma_m16n8k64_nvfp4(
        acc,
        a_reg,
        b_reg,
        sfa_reg,
        sfb_reg,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        acc_dtype=cutlass.Float32,
        sf_dtype=sf_dtype,
    )

@cute.jit
def issue_m64n8k64_nvfp4_packed_sfb(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    a_frag,
    b_frag,
    sfa_frag,
    sfb_packed,
    *,
    n_group: int,
    active_n_groups: int,
    sfa_m_group,
    k_inner: int,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
) -> None:
    """Issue one K64 QMMA from fixed four-byte SFB fragments.

    The caller folds the dynamic N128 slot into the shared-memory address and
    loads two packed words per N8 group for K128. Each K64 issue consumes one
    word, so the register-fragment layout is independent of the routed tile
    index.
    """

    if cutlass.const_expr(n_group >= active_n_groups):
        return
    _arch_mma_m16n8k64_nvfp4_packed_sfb(
        acc,
        a_frag[None, 0, k_inner],
        b_frag[None, n_group, k_inner],
        cute.make_tensor(
            sfa_frag[None, sfa_m_group, k_inner].iterator,
            cute.make_layout(4),
        ),
        sfb_packed[n_group * 2 + k_inner],
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        acc_dtype=cutlass.Float32,
        sf_dtype=sf_dtype,
    )


@cute.jit
def issue_m64n8k64_nvfp4_packed_sf(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    a_frag,
    b_frag,
    sfa_packed_word,
    sfb_packed,
    *,
    n_group: int,
    active_n_groups: int,
    k_inner: int,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
) -> None:
    """Issue one K64 QMMA from preloaded packed SFA and SFB 32-bit words."""

    if cutlass.const_expr(n_group >= active_n_groups):
        return
    _arch_mma_m16n8k64_nvfp4_packed_sf(
        acc,
        a_frag[None, 0, k_inner],
        b_frag[None, n_group, k_inner],
        sfa_packed_word,
        sfb_packed[n_group * 2 + k_inner],
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        acc_dtype=cutlass.Float32,
        sf_dtype=sf_dtype,
    )


@cute.jit
def issue_m64n8k64_nvfp4_packed_sfa(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    a_frag,
    b_frag,
    sfa_packed_word,
    sfb_frag,
    *,
    n_group: int,
    active_n_groups: int,
    sfb_n_group: int = -1,
    k_inner: int,
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
) -> None:
    """Issue one K64 QMMA from a preloaded packed SFA 32-bit word."""

    if cutlass.const_expr(n_group >= active_n_groups):
        return
    if cutlass.const_expr(sfb_n_group < 0):
        sfb_n_group = n_group
    sfb_reg = cute.make_tensor(
        sfb_frag[
            None,
            (sfb_n_group % 2, (sfb_n_group // 2) % 2),
            sfb_n_group // 4,
            k_inner,
        ].iterator,
        cute.make_layout(4),
    )
    _arch_mma_m16n8k64_nvfp4_packed_sfa(
        acc,
        a_frag[None, 0, k_inner],
        b_frag[None, n_group, k_inner],
        sfa_packed_word,
        sfb_reg,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        acc_dtype=cutlass.Float32,
        sf_dtype=sf_dtype,
    )
