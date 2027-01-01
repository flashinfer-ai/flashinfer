# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared constants, layout packers, and device/TMA/epilogue primitives for VC-Attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import (
    BFloat16,
    Float32,
    Float8E4M3FN,
    Int8,
    Int32,
    Int64,
    Uint8,
    Uint16,
)
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

from ...device.packing import pack_float2_to_bf16, pack_float2_to_fp16
from . import VC_HEAD_DIM, VC_K_BLOCK_SIZE, VC_MEAN_GROUP_TILES

COMPILE_OPTIONS = "--enable-tvm-ffi --opt-level 3"
LOG2E = math.log2(math.e)

QT = 128
KT = VC_K_BLOCK_SIZE
HEAD_DIM = VC_HEAD_DIM
WARP_MMA_THREADS = 256
WGMMA_THREADS = 384  # 1 producer WG (128) + 2 compute WGs (256)
V_STAGE_BYTES = KT * HEAD_DIM
MU_OPERAND_BYTES = 4096
EP_ROW_STRIDE_BYTES = 272
WGMMA_O_ACC_BYTES = 256 * 64 * 4  # 64 KiB periodic FP32 promotion buffer for long KV
WGMMA_O_FLUSH_PERIOD = 8


@dataclass(frozen=True)
class VcProblem:
    """Compile-time problem shape and recipe for VC-Attention kernels."""

    qk_kind: str
    out_is_bf16: bool
    demean: bool
    repair_tokens: int
    num_heads: int
    seq_len_q: int
    seq_len_kv: int
    is_persistent: bool
    max_active_clusters: int
    enable_pdl: bool

    @property
    def repair_tiles(self) -> int:
        return (self.repair_tokens + KT - 1) // KT

    @property
    def repair_tail_len(self) -> int:
        return self.repair_tokens % KT

    @property
    def is_bf16_qk(self) -> bool:
        return self.qk_kind == "bf16"

    @property
    def is_int8_qk(self) -> bool:
        return self.qk_kind == "int8"

    @property
    def is_qk8(self) -> bool:
        return self.qk_kind in ("e4m3", "int8")

    @property
    def k_elem_bytes(self) -> int:
        return 2 if self.is_bf16_qk else 1

    @property
    def k_stage_bytes(self) -> int:
        return KT * HEAD_DIM * self.k_elem_bytes

    @property
    def kv_rows(self) -> int:
        if self.repair_tiles > 0:
            return ((self.seq_len_kv + KT - 1) // KT + self.repair_tiles) * KT
        return self.seq_len_kv

    @property
    def num_whole(self) -> int:
        return self.seq_len_kv // KT

    @property
    def tail_len(self) -> int:
        return self.seq_len_kv % KT

    @property
    def has_tail(self) -> bool:
        return self.tail_len > 0

    @property
    def has_repair_tail(self) -> bool:
        return self.repair_tiles > 0 and self.repair_tail_len > 0

    @property
    def repair_tail_tile(self) -> int:
        return self.num_whole + self.repair_tiles - 1

    @property
    def num_total_tiles(self) -> int:
        return self.num_whole + self.repair_tiles + (1 if self.has_tail else 0)

    @property
    def num_q_tiles(self) -> int:
        return (self.seq_len_q + QT - 1) // QT

    @property
    def num_mu_ops(self) -> int:
        return (self.num_total_tiles + 7) // 8 if self.demean else 0

    @property
    def num_mu_groups(self) -> int:
        if not self.demean:
            return 0
        return (self.num_total_tiles + VC_MEAN_GROUP_TILES - 1) // VC_MEAN_GROUP_TILES


@dataclass(frozen=True)
class SmemLayout:
    """Packed dynamic SMEM byte offsets and total allocation size."""

    offsets: dict[str, int]
    total_bytes: int

    def __getitem__(self, key: str) -> int:
        return self.offsets[key]

    @classmethod
    def pack(cls, regions: list[tuple[str, int, int]], *, min_bytes: int) -> SmemLayout:
        offsets: dict[str, int] = {}
        cursor = 0
        for name, size, align in regions:
            if align > 1:
                cursor = (cursor + align - 1) // align * align
            offsets[name] = cursor
            cursor += size
        total = max((cursor + 15) // 16 * 16, min_bytes)
        return cls(offsets=offsets, total_bytes=total)


# ---------------------------------------------------------------------------
# WGMMA and 4-lane quad reduction primitives
# ---------------------------------------------------------------------------
@cute.jit
def wgmma_rs_mu(
    o_regs,
    ma0: Int32,
    ma1: Int32,
    ma2: Int32,
    ma3: Int32,
    sMu_addr: Int32,
) -> None:
    """Issue one RS BF16 m64n128k16 WGMMA accumulating tile-mean contribution into ``o_regs``."""
    tidx, _, _ = cute.arch.thread_idx()
    mma_op = warpgroup.MmaF16BF16Op(
        BFloat16,
        Float32,
        (64, 128, 16),
        warpgroup.OperandSource.RMEM,
        cute.nvgpu.OperandMajorMode.K,
        cute.nvgpu.OperandMajorMode.K,
    )
    tiled_mma = cute.make_tiled_mma(mma_op)
    thr_mma = tiled_mma.get_slice(tidx & Int32(127))
    b_atom = warpgroup.make_smem_layout_atom(
        warpgroup.SmemLayoutAtomKind.K_INTER, BFloat16
    )
    sB_ptr = cute.make_ptr(
        BFloat16, sMu_addr, cutlass.AddressSpace.smem, assumed_align=16
    )
    sB = cute.make_tensor(sB_ptr, cute.tile_to_shape(b_atom, (128, 16), order=(1, 0)))
    tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB))
    a_i32 = cute.make_rmem_tensor((4,), Int32)
    a_i32[0] = ma0
    a_i32[1] = ma1
    a_i32[2] = ma2
    a_i32[3] = ma3
    tCrA = cute.make_tensor(
        cute.recast_tensor(a_i32, BFloat16).iterator,
        cute.make_layout(((2, 2, 2), 1, 1)),
    )
    tCrC = cute.make_tensor(o_regs.iterator, tiled_mma.partition_shape_C((64, 128)))
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.fence()
    cute.gemm(tiled_mma, tCrC, tCrA, tCrB, tCrC)
    warpgroup.commit_group()


@cute.jit
def wgmma_ss_qk(
    s_acc,
    sQ_addr: Int32,
    sK_addr: Int32,
    kind: cutlass.Constexpr[str],
) -> None:
    """Issue all K-steps of an SS m64n128 QK WGMMA (bf16, e4m3, or int8) in one group."""
    tidx, _, _ = cute.arch.thread_idx()
    lane_wg = tidx & Int32(127)
    if cutlass.const_expr(kind == "bf16"):
        ab_ty = BFloat16
        k_steps = 8
        mma_op = warpgroup.MmaF16BF16Op(
            BFloat16,
            Float32,
            (64, 128, 16),
            warpgroup.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
    elif cutlass.const_expr(kind == "e4m3"):
        ab_ty = Float8E4M3FN
        k_steps = 4
        mma_op = warpgroup.MmaF8Op(
            Float8E4M3FN,
            Float8E4M3FN,
            Float32,
            (64, 128, 32),
            warpgroup.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
    else:
        ab_ty = Int8
        k_steps = 4
        mma_op = warpgroup.MmaI8Op(
            Int8,
            Int8,
            Int32,
            (64, 128, 32),
            warpgroup.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
    tiled_mma = cute.make_tiled_mma(mma_op)
    thr_mma = tiled_mma.get_slice(lane_wg)
    sw_atom = warpgroup.make_smem_layout_atom(
        warpgroup.SmemLayoutAtomKind.K_SW128, ab_ty
    )
    if cutlass.const_expr(kind == "bf16"):
        # BF16 Q is two 128x64 SW128 boxes 16384 B apart; slicing the first 64
        # rows from sQ_addr = sQ_base + wg_c * 8192 preserves that 16384 B step.
        sQ_full_l = cute.tile_to_shape(sw_atom, (128, 128), order=(0, 1))
        sQ_full = cute.make_tensor(
            cute.recast_ptr(
                cute.make_ptr(
                    ab_ty, sQ_addr, cutlass.AddressSpace.smem, assumed_align=128
                ),
                sQ_full_l.inner,
                ab_ty,
            ),
            sQ_full_l.outer,
        )
        sA = cute.local_tile(sQ_full, (64, 128), (0, 0))
    else:
        sA_l = cute.tile_to_shape(sw_atom, (64, 128), order=(0, 1))
        sA = cute.make_tensor(
            cute.recast_ptr(
                cute.make_ptr(
                    ab_ty, sQ_addr, cutlass.AddressSpace.smem, assumed_align=128
                ),
                sA_l.inner,
                ab_ty,
            ),
            sA_l.outer,
        )
    sB_l = cute.tile_to_shape(sw_atom, (128, 128), order=(0, 1))
    sB = cute.make_tensor(
        cute.recast_ptr(
            cute.make_ptr(ab_ty, sK_addr, cutlass.AddressSpace.smem, assumed_align=128),
            sB_l.inner,
            ab_ty,
        ),
        sB_l.outer,
    )
    tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA))
    tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB))
    tCrC = cute.make_tensor(s_acc.iterator, tiled_mma.partition_shape_C((64, 128)))
    warpgroup.fence()
    for ks in cutlass.range_constexpr(k_steps):
        tiled_mma.set(warpgroup.Field.ACCUMULATE, ks > 0)
        cute.gemm(tiled_mma, tCrC, tCrA[None, None, ks], tCrB[None, None, ks], tCrC)
    warpgroup.commit_group()


@cute.jit
def wgmma_rs_pv(
    o_regs,
    p_regs,
    sVt_addr: Int32,
    sOnes_addr: Int32,
    init_zero: cutlass.Constexpr[bool],
) -> tuple[Float32, Float32]:
    """Issue 4x RS FP8 PV WGMMA (m64n128k32) + 4x RowSum WGMMA (m64n8k32) in one group."""
    tidx, _, _ = cute.arch.thread_idx()
    lane_wg = tidx & Int32(127)
    pv_mma = cute.make_tiled_mma(
        warpgroup.MmaF8Op(
            Float8E4M3FN,
            Float8E4M3FN,
            Float32,
            (64, 128, 32),
            warpgroup.OperandSource.RMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
    )
    rs_mma = cute.make_tiled_mma(
        warpgroup.MmaF8Op(
            Float8E4M3FN,
            Float8E4M3FN,
            Float32,
            (64, 8, 32),
            warpgroup.OperandSource.RMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
    )
    thr_pv = pv_mma.get_slice(lane_wg)
    thr_rs = rs_mma.get_slice(lane_wg)
    vt_atom = warpgroup.make_smem_layout_atom(
        warpgroup.SmemLayoutAtomKind.K_SW128, Float8E4M3FN
    )
    sVt_l = cute.tile_to_shape(vt_atom, (128, 128), order=(0, 1))
    sVt = cute.make_tensor(
        cute.recast_ptr(
            cute.make_ptr(
                Float8E4M3FN, sVt_addr, cutlass.AddressSpace.smem, assumed_align=128
            ),
            sVt_l.inner,
            Float8E4M3FN,
        ),
        sVt_l.outer,
    )
    ones_atom = warpgroup.make_smem_layout_atom(
        warpgroup.SmemLayoutAtomKind.K_INTER, Float8E4M3FN
    )
    sOnes_l = cute.tile_to_shape(ones_atom, (8, 32), order=(0, 1))
    sOnes = cute.make_tensor(
        cute.recast_ptr(
            cute.make_ptr(
                Float8E4M3FN,
                sOnes_addr,
                cutlass.AddressSpace.smem,
                assumed_align=128,
            ),
            sOnes_l.inner,
            Float8E4M3FN,
        ),
        sOnes_l.outer,
    )
    tCrB_pv = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tCrB_rs = thr_rs.make_fragment_B(thr_rs.partition_B(sOnes))
    tCrA = cute.make_tensor(
        cute.recast_tensor(p_regs, Float8E4M3FN).iterator,
        cute.make_layout(((4, 2, 2), 1, 4)),
    )
    tCrC_pv = cute.make_tensor(o_regs.iterator, pv_mma.partition_shape_C((64, 128)))
    rsum_regs = cute.make_rmem_tensor((4,), Float32)
    tCrC_rs = cute.make_tensor(rsum_regs.iterator, rs_mma.partition_shape_C((64, 8)))
    warpgroup.fence()
    for vf in cutlass.range_constexpr(4):
        pv_mma.set(warpgroup.Field.ACCUMULATE, (not init_zero) or (vf > 0))
        cute.gemm(
            pv_mma, tCrC_pv, tCrA[None, None, vf], tCrB_pv[None, None, vf], tCrC_pv
        )
    for vf in cutlass.range_constexpr(4):
        rs_mma.set(warpgroup.Field.ACCUMULATE, vf > 0)
        cute.gemm(
            rs_mma, tCrC_rs, tCrA[None, None, vf], tCrB_rs[None, None, 0], tCrC_rs
        )
    warpgroup.commit_group()
    return rsum_regs[0], rsum_regs[2]


@cute.jit
def dual_f32_group4_max(lm0: Float32, lm1: Float32) -> tuple[Float32, Float32]:
    """Interleaved 4-lane butterfly max on two fp32 accumulators."""
    t0 = cute.arch.shuffle_sync_bfly(lm0, offset=1)
    t1 = cute.arch.shuffle_sync_bfly(lm1, offset=1)
    a0 = cute.arch.fmax(lm0, t0)
    a1 = cute.arch.fmax(lm1, t1)
    t0 = cute.arch.shuffle_sync_bfly(a0, offset=2)
    t1 = cute.arch.shuffle_sync_bfly(a1, offset=2)
    return cute.arch.fmax(a0, t0), cute.arch.fmax(a1, t1)


@cute.jit
def dual_i32_group4_max(lm0: Int32, lm1: Int32) -> tuple[Int32, Int32]:
    """Interleaved 4-lane butterfly max on two int32 accumulators."""
    t0 = cute.arch.shuffle_sync_bfly(lm0, offset=1)
    t1 = cute.arch.shuffle_sync_bfly(lm1, offset=1)
    a0 = max(lm0, t0)
    a1 = max(lm1, t1)
    t0 = cute.arch.shuffle_sync_bfly(a0, offset=2)
    t1 = cute.arch.shuffle_sync_bfly(a1, offset=2)
    return max(a0, t0), max(a1, t1)


# ---------------------------------------------------------------------------
# Warp-MMA, ldmatrix, V-transpose, and mbarrier primitives
# ---------------------------------------------------------------------------
@cute.jit
def ptx_mma_sync(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0,
    c1,
    c2,
    c3,
    kind: cutlass.Constexpr[str],
):
    """Issue one warp-level m16n8k16 (bf16) or m16n8k32 (e4m3/int8) MMA."""
    if cutlass.const_expr(kind == "bf16"):
        mma = cute.make_tiled_mma(warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)))
        tA = cute.make_rmem_tensor((4,), Int32)
        tA[0], tA[1], tA[2], tA[3] = a0, a1, a2, a3
        tB = cute.make_rmem_tensor((2,), Int32)
        tB[0], tB[1] = b0, b1
        tC = cute.make_rmem_tensor((4,), Float32)
        tC[0], tC[1], tC[2], tC[3] = c0, c1, c2, c3
        rA = cute.make_tensor(
            cute.recast_tensor(tA, BFloat16).iterator,
            cute.make_layout(((2, 2, 2), 1, 1)),
        )
        rB = cute.make_tensor(
            cute.recast_tensor(tB, BFloat16).iterator,
            cute.make_layout(((2, 2), 1, 1)),
        )
        rC = cute.make_tensor(tC.iterator, cute.make_layout(((2, 2), 1, 1)))
        cute.gemm(mma, rC, rA, rB, rC)
        return tC[0], tC[1], tC[2], tC[3]
    elif cutlass.const_expr(kind == "e4m3"):
        mma = cute.make_tiled_mma(warp.MmaFP8Op(Float8E4M3FN, Float32, (16, 8, 32)))
        tA = cute.make_rmem_tensor((4,), Int32)
        tA[0], tA[1], tA[2], tA[3] = a0, a1, a2, a3
        tB = cute.make_rmem_tensor((2,), Int32)
        tB[0], tB[1] = b0, b1
        tC = cute.make_rmem_tensor((4,), Float32)
        tC[0], tC[1], tC[2], tC[3] = c0, c1, c2, c3
        rA = cute.make_tensor(
            cute.recast_tensor(tA, Float8E4M3FN).iterator,
            cute.make_layout(((4, 2, 2), 1, 1)),
        )
        rB = cute.make_tensor(
            cute.recast_tensor(tB, Float8E4M3FN).iterator,
            cute.make_layout(((4, 2), 1, 1)),
        )
        rC = cute.make_tensor(tC.iterator, cute.make_layout(((2, 2), 1, 1)))
        cute.gemm(mma, rC, rA, rB, rC)
        return tC[0], tC[1], tC[2], tC[3]
    else:
        # cutlass.cute.nvgpu.warp does not expose an integer MmaI8Op.
        return cute.arch.inline_ptx(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
            write_only_types=[Int32, Int32, Int32, Int32],
            read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
        )


@cute.jit
def ptx_ldmatrix(
    smem_addr: Int32, trans_b8: cutlass.Constexpr[bool]
) -> tuple[Int32, Int32, Int32, Int32]:
    """Load four 32-bit matrix operand registers from SMEM via ldmatrix."""
    dst_i32 = cute.make_rmem_tensor((4,), Int32)
    if cutlass.const_expr(trans_b8):
        atom = cute.make_copy_atom(
            warp.LdMatrix16x16x8bOp(transpose=True, num_matrices=2), Uint8
        )
        src = cute.make_tensor(
            cute.make_ptr(
                Uint8, smem_addr, cutlass.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((16,)),
        )
        cute.copy(atom, src, cute.recast_tensor(dst_i32, Uint8))
    else:
        atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), Uint16
        )
        src = cute.make_tensor(
            cute.make_ptr(
                Uint16, smem_addr, cutlass.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((8,)),
        )
        cute.copy(atom, src, cute.recast_tensor(dst_i32, Uint16))
    return dst_i32[0], dst_i32[1], dst_i32[2], dst_i32[3]


@cute.jit
def ptx_ldmatrix_x4_trans(smem_addr: Int32) -> tuple[Int32, Int32, Int32, Int32]:
    """Load transposed 4x 8x8 b16 tiles from SMEM."""
    atom = cute.make_copy_atom(
        warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), Uint16
    )
    src = cute.make_tensor(
        cute.make_ptr(Uint16, smem_addr, cutlass.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8,)),
    )
    dst_i32 = cute.make_rmem_tensor((4,), Int32)
    cute.copy(atom, src, cute.recast_tensor(dst_i32, Uint16))
    return dst_i32[0], dst_i32[1], dst_i32[2], dst_i32[3]


@cute.jit
def ptx_stmatrix_x4(
    smem_addr: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32
) -> None:
    """Store 4x 8x8 b16 tiles to SMEM."""
    atom = cute.make_copy_atom(
        warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), Uint16
    )
    src_i32 = cute.make_rmem_tensor((4,), Int32)
    src_i32[0] = r0
    src_i32[1] = r1
    src_i32[2] = r2
    src_i32[3] = r3
    dst = cute.make_tensor(
        cute.make_ptr(Uint16, smem_addr, cutlass.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8,)),
    )
    cute.copy(atom, cute.recast_tensor(src_i32, Uint16), dst)


@cute.jit
def transpose_v_tile_smem_128(
    sV_raw_stage: Int32, sV_t_stage: Int32, tidx: Int32
) -> None:
    """Transpose [128 keys, 128 ch] SW128 V into slot-permuted [128 ch, 128 slots]
    SW128 via 4x-pipelined ldmatrix.x4.trans, prmt, and zero-conflict stmatrix.x4."""
    warp = tidx >> Int32(5)
    lane = tidx & Int32(31)
    sub = lane >> Int32(3)
    r8 = lane & Int32(7)
    sub_lo = sub & Int32(1)
    sub_hi = sub >> Int32(1)
    g_hi = (lane >> Int32(4)) & Int32(1)
    r8_hi = r8 >> Int32(2)
    # Swap even/odd channels for g=4..7 so each 8-row stmatrix phase hits all
    # 8 values of (ch & 7) across 32 SMEM banks with 0 bank conflicts.
    sel_e = Int32(0x7531) if g_hi != Int32(0) else Int32(0x6420)
    sel_o = Int32(0x6420) if g_hi != Int32(0) else Int32(0x7531)
    ch_base = (sub_hi << Int32(4)) + (r8 << Int32(1)) + (sub_lo ^ r8_hi)
    src_col_base = (sub_hi << Int32(4)) ^ (r8 << Int32(4))
    ch_xor = (ch_base & Int32(7)) << Int32(4)

    for k_it in cutlass.range_constexpr(2):
        k0 = ((warp << Int32(1)) + Int32(k_it)) << Int32(4)
        k_row = k0 + (sub_lo << Int32(3)) + r8
        src_row_base = sV_raw_stage + (k_row << Int32(7))
        dst_col = k0 ^ ch_xor
        a0, a1, a2, a3 = ptx_ldmatrix_x4_trans(src_row_base + src_col_base)
        b0, b1, b2, b3 = ptx_ldmatrix_x4_trans(
            src_row_base + (src_col_base ^ Int32(32))
        )
        c0, c1, c2, c3 = ptx_ldmatrix_x4_trans(
            src_row_base + (src_col_base ^ Int32(64))
        )
        d0, d1, d2, d3 = ptx_ldmatrix_x4_trans(
            src_row_base + (src_col_base ^ Int32(96))
        )
        ptx_stmatrix_x4(
            sV_t_stage + (ch_base << Int32(7)) + dst_col,
            Int32(cute.arch.prmt(a0, a1, sel_e)),
            Int32(cute.arch.prmt(a0, a1, sel_o)),
            Int32(cute.arch.prmt(a2, a3, sel_e)),
            Int32(cute.arch.prmt(a2, a3, sel_o)),
        )
        ptx_stmatrix_x4(
            sV_t_stage + ((ch_base + Int32(32)) << Int32(7)) + dst_col,
            Int32(cute.arch.prmt(b0, b1, sel_e)),
            Int32(cute.arch.prmt(b0, b1, sel_o)),
            Int32(cute.arch.prmt(b2, b3, sel_e)),
            Int32(cute.arch.prmt(b2, b3, sel_o)),
        )
        ptx_stmatrix_x4(
            sV_t_stage + ((ch_base + Int32(64)) << Int32(7)) + dst_col,
            Int32(cute.arch.prmt(c0, c1, sel_e)),
            Int32(cute.arch.prmt(c0, c1, sel_o)),
            Int32(cute.arch.prmt(c2, c3, sel_e)),
            Int32(cute.arch.prmt(c2, c3, sel_o)),
        )
        ptx_stmatrix_x4(
            sV_t_stage + ((ch_base + Int32(96)) << Int32(7)) + dst_col,
            Int32(cute.arch.prmt(d0, d1, sel_e)),
            Int32(cute.arch.prmt(d0, d1, sel_o)),
            Int32(cute.arch.prmt(d2, d3, sel_e)),
            Int32(cute.arch.prmt(d2, d3, sel_o)),
        )


@cute.jit
def mbar_wait(bar_addr: Int32, parity: Int32) -> None:
    """Wait on shared-memory mbarrier at byte address ``bar_addr``."""
    cute.arch.mbarrier_wait(
        cute.make_ptr(Int64, bar_addr, cutlass.AddressSpace.smem), parity
    )


@cute.jit
def st_smem_f32x4(
    addr: Int32, v0: Float32, v1: Float32, v2: Float32, v3: Float32
) -> None:
    """Store 4 FP32 values to a 16-byte aligned shared-memory address."""
    cutlass.inttoptr(addr, mem_space=3, dtype=Float32).store(
        cutlass.Vector.from_elements((v0, v1, v2, v3), Float32), alignment=16
    )


@cute.jit
def ld_smem_f32x4(addr: Int32) -> tuple[Float32, Float32, Float32, Float32]:
    """Load 4 FP32 values from a 16-byte aligned shared-memory address."""
    v = cutlass.inttoptr(addr, mem_space=3, dtype=Float32).load(count=4, alignment=16)
    return v[0], v[1], v[2], v[3]


@dsl_user_op
def mma_mean_l1_branch(
    o_vals,
    mu_op_base,
    ma0,
    ma1,
    ma2,
    ma3,
    do_mean,
    *,
    loc=None,
    ip=None,
):
    """Run one 8-tile BF16 mean MMA from L1-cached ``vc_mu`` behind a uniform branch."""
    elem_ty = T.f32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 64) + ")>")
    constraints = ",".join(
        ["=&f"] * 64 + ["l", "r", "r", "r", "r", "r"] + [str(i) for i in range(64)]
    )
    operands = [
        Int64(mu_op_base).ir_value(loc=loc, ip=ip),
        Int32(ma0).ir_value(loc=loc, ip=ip),
        Int32(ma1).ir_value(loc=loc, ip=ip),
        Int32(ma2).ir_value(loc=loc, ip=ip),
        Int32(ma3).ir_value(loc=loc, ip=ip),
        Int32(do_mean).ir_value(loc=loc, ip=ip),
    ] + [Float32(x).ir_value(loc=loc, ip=ip) for x in o_vals]
    lines = [
        "{",
        ".reg .b32 b<32>;",
        "MF_T: .branchtargets MF_SKIP, MF_DO;",
        "brx.idx.uni $69, MF_T;",
        "MF_DO:",
    ]
    for dp in range(8):
        off = dp * 512
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 0}, [$64+{off + 0}];")
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 1}, [$64+{off + 128}];")
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 2}, [$64+{off + 256}];")
        lines.append(f"ld.global.nc.b32 b{dp * 4 + 3}, [$64+{off + 384}];")
    for dp in range(8):
        o0 = dp * 8
        o1 = o0 + 4
        lines.append(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            f"{{${o0},${o0 + 1},${o0 + 2},${o0 + 3}}}, "
            "{$65,$66,$67,$68}, "
            f"{{b{dp * 4 + 0},b{dp * 4 + 1}}}, "
            f"{{${o0},${o0 + 1},${o0 + 2},${o0 + 3}}};"
        )
        lines.append(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            f"{{${o1},${o1 + 1},${o1 + 2},${o1 + 3}}}, "
            "{$65,$66,$67,$68}, "
            f"{{b{dp * 4 + 2},b{dp * 4 + 3}}}, "
            f"{{${o1},${o1 + 1},${o1 + 2},${o1 + 3}}};"
        )
    lines += ["MF_SKIP:", "}"]
    struct_val = llvm.inline_asm(
        ret,
        operands,
        "\n".join(lines),
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Float32(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]


@dsl_user_op
def rescale_o_branch(
    o_vals,
    d0,
    d1,
    do_rescale,
    *,
    loc=None,
    ip=None,
):
    """Rescale 64 O accumulators by ``2^d0`` / ``2^d1`` behind a uniform branch."""
    elem_ty = T.f32()
    ret = ir.Type.parse("!llvm.struct<(" + ",".join([str(elem_ty)] * 66) + ")>")
    constraints = ",".join(["=&f"] * 66 + ["f", "f", "r"] + [str(i) for i in range(64)])
    operands = [
        Float32(d0).ir_value(loc=loc, ip=ip),
        Float32(d1).ir_value(loc=loc, ip=ip),
        Int32(do_rescale).ir_value(loc=loc, ip=ip),
    ] + [Float32(x).ir_value(loc=loc, ip=ip) for x in o_vals]
    lines = [
        "{",
        "mov.f32 $64, 0f3F800000;",
        "mov.f32 $65, 0f3F800000;",
        "RS_T: .branchtargets RS_SKIP, RS_DO;",
        "brx.idx.uni $68, RS_T;",
        "RS_DO:",
        "ex2.approx.ftz.f32 $64, $66;",
        "ex2.approx.ftz.f32 $65, $67;",
    ]
    for df in range(16):
        b = df * 4
        lines.append(f"mul.rn.f32 ${b + 0}, ${b + 0}, $64;")
        lines.append(f"mul.rn.f32 ${b + 1}, ${b + 1}, $64;")
        lines.append(f"mul.rn.f32 ${b + 2}, ${b + 2}, $65;")
        lines.append(f"mul.rn.f32 ${b + 3}, ${b + 3}, $65;")
    lines += ["RS_SKIP:", "}"]
    struct_val = llvm.inline_asm(
        ret,
        operands,
        "\n".join(lines),
        constraints,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    o_out = [
        Float32(llvm.extractvalue(elem_ty, struct_val, [i], loc=loc, ip=ip))
        for i in range(64)
    ]
    s0 = Float32(llvm.extractvalue(elem_ty, struct_val, [64], loc=loc, ip=ip))
    s1 = Float32(llvm.extractvalue(elem_ty, struct_val, [65], loc=loc, ip=ip))
    return o_out, s0, s1


@cute.jit
def mbar_arrive(bar_addr: Int32) -> None:
    """Arrive on shared-memory mbarrier at byte address ``bar_addr``."""
    cute.arch.mbarrier_arrive(cute.make_ptr(Int64, bar_addr, cutlass.AddressSpace.smem))


@cute.jit
def bar_sync_64(bid: Int32) -> None:
    """Synchronize a 64-thread warp pair on named barrier ``bid``."""
    cute.arch.barrier(barrier_id=bid, number_of_threads=64)


@cute.jit
def bar_arrive_64(bid: Int32) -> None:
    """Signal a 64-thread warp pair named barrier ``bid`` without blocking."""
    cute.arch.barrier_arrive(barrier_id=bid, number_of_threads=64)


@cute.jit
def atom_add_smem_lane0(addr: Int32, lane: Int32) -> Int32:
    """Increment shared-memory uint32 at ``addr`` on lane 0 and broadcast old value.

    Kept as branchless predicated PTX so ``if lane == 0`` does not split the
    CFG inside SM120's 255-register main loop and induce spills.
    """
    cute.arch.sync_warp()
    return cute.arch.inline_ptx(
        """
        {
            .reg .pred p;
            .reg .u32 old;
            mov.u32 old, 0;
            setp.eq.u32 p, {$r1}, 0;
            @p atom.shared.add.u32 old, [{$r0}], 1;
            shfl.sync.idx.b32 {$w0}, old, 0, 0x1f, 0xffffffff;
        }""",
        write_only_types=[Int32],
        read_only_args=[addr, lane],
    )


# ---------------------------------------------------------------------------
# TMA layout construction and epilogue primitives
# ---------------------------------------------------------------------------
@cute.jit
def make_kv_tma_atoms(
    k: cute.Tensor,
    v: cute.Tensor,
    *,
    is_bf16_qk: cutlass.Constexpr[bool],
    kv_rows: Int32,
    num_heads: Int32,
    batch_size: Int32,
):
    """Build SW128 TMA copy atoms and tensors for K and V stages."""
    k_byte_ptr = cute.recast_ptr(k.iterator, dtype=Uint8)
    v_byte_ptr = cute.recast_ptr(v.iterator, dtype=Uint8)

    if cutlass.const_expr(is_bf16_qk):
        k_row_stride = Int64(num_heads) * Int64(HEAD_DIM * 2)
        k_batch_stride = Int64(kv_rows) * k_row_stride
        lay_k = cute.make_layout(
            (128, kv_rows, 2, num_heads, batch_size),
            stride=(1, k_row_stride, 128, HEAD_DIM * 2, k_batch_stride),
        )
        smem_k_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((128, KT, 2), stride=(1, 128, 16384)),
        )
        tma_atom_k, tma_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            cute.make_tensor(k_byte_ptr, lay_k),
            smem_k_layout,
            (128, KT, 2),
        )
    else:
        k_row_stride = Int64(num_heads) * Int64(HEAD_DIM)
        k_batch_stride = Int64(kv_rows) * k_row_stride
        lay_k = cute.make_layout(
            (128, kv_rows, num_heads, batch_size),
            stride=(1, k_row_stride, HEAD_DIM, k_batch_stride),
        )
        smem_k_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((128, KT), stride=(1, 128)),
        )
        tma_atom_k, tma_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            cute.make_tensor(k_byte_ptr, lay_k),
            smem_k_layout,
            (128, KT),
        )

    # Read live V strides to support padded token and batch layouts.
    v_batch_stride = Int64(v.stride[0])
    v_row_stride = Int64(v.stride[1])
    v_head_stride = Int64(v.stride[2])
    lay_v = cute.make_layout(
        (128, kv_rows, num_heads, batch_size),
        stride=(1, v_row_stride, v_head_stride, v_batch_stride),
    )
    smem_v_layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3),
        0,
        cute.make_layout((128, KT), stride=(1, 128)),
    )
    tma_atom_v, tma_v = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        cute.make_tensor(v_byte_ptr, lay_v),
        smem_v_layout,
        (128, KT),
    )
    return tma_atom_k, tma_k, tma_atom_v, tma_v


@cute.jit
def store_epilogue_rows(
    o_regs,
    row_sum0: Float32,
    row_sum1: Float32,
    output_scale: cute.Tensor,
    out: cute.Tensor,
    smem_base: Int32,
    warp_c: Int32,
    lane: Int32,
    g: Int32,
    qlane: Int32,
    qt: Int32,
    hh: Int32,
    bb: Int32,
    *,
    num_heads: cutlass.Constexpr[int],
    seq_len_q: cutlass.Constexpr[int],
    out_is_bf16: cutlass.Constexpr[bool],
) -> None:
    """Normalize O, apply per-channel output_scale, stage in SMEM, and store coalesced."""
    inv_l0 = Float32(1.0) / row_sum0
    inv_l1 = Float32(1.0) / row_sum1
    ep_warp_base = smem_base + warp_c * Int32(16 * EP_ROW_STRIDE_BYTES)
    ep_row0 = ep_warp_base + g * Int32(EP_ROW_STRIDE_BYTES)
    ep_row1 = ep_warp_base + (g + Int32(8)) * Int32(EP_ROW_STRIDE_BYTES)

    for df in cutlass.range_constexpr(16):
        ch0 = Int32(df * 8) + (qlane << Int32(1))
        ch1 = ch0 + Int32(1)
        vs0 = Float32(output_scale[(bb, hh, ch0)])
        vs1 = Float32(output_scale[(bb, hh, ch1)])
        v00 = (o_regs[df * 4 + 0] * inv_l0) * vs0
        v01 = (o_regs[df * 4 + 1] * inv_l0) * vs1
        v10 = (o_regs[df * 4 + 2] * inv_l1) * vs0
        v11 = (o_regs[df * 4 + 3] * inv_l1) * vs1
        if cutlass.const_expr(out_is_bf16):
            w0 = pack_float2_to_bf16(v00, v01)
            w1 = pack_float2_to_bf16(v10, v11)
        else:
            w0 = pack_float2_to_fp16(v00, v01)
            w1 = pack_float2_to_fp16(v10, v11)
        col_byte = ch0 << Int32(1)
        cutlass.inttoptr(ep_row0 + col_byte, mem_space=3, dtype=Int32).store(
            w0, alignment=4
        )
        cutlass.inttoptr(ep_row1 + col_byte, mem_space=3, dtype=Int32).store(
            w1, alignment=4
        )

    cute.arch.sync_warp()

    out_base_ptr = Int64(out.iterator.toint())
    out_row_stride_bytes = Int64(num_heads * HEAD_DIM * 2)
    out_batch_stride_bytes = Int64(seq_len_q) * out_row_stride_bytes
    out_head_off_bytes = Int64(hh) * Int64(HEAD_DIM * 2)
    c16 = lane & Int32(15)
    half_lane = lane >> Int32(4)
    for it in cutlass.range_constexpr(8):
        r_in_warp = Int32(2 * it) + half_lane
        oq = qt * Int32(QT) + warp_c * Int32(16) + r_in_warp
        if oq < Int32(seq_len_q):
            vals = cutlass.inttoptr(
                ep_warp_base
                + r_in_warp * Int32(EP_ROW_STRIDE_BYTES)
                + (c16 << Int32(4)),
                mem_space=3,
                dtype=Int32,
            ).load(count=4, alignment=16)
            dst = (
                out_base_ptr
                + Int64(bb) * out_batch_stride_bytes
                + Int64(oq) * out_row_stride_bytes
                + out_head_off_bytes
                + Int64(c16 << Int32(4))
            )
            cutlass.inttoptr(dst, mem_space=1, dtype=Int32).store(vals, alignment=16)


__all__ = [
    "COMPILE_OPTIONS",
    "EP_ROW_STRIDE_BYTES",
    "HEAD_DIM",
    "KT",
    "LOG2E",
    "MU_OPERAND_BYTES",
    "QT",
    "SmemLayout",
    "V_STAGE_BYTES",
    "VcProblem",
    "WARP_MMA_THREADS",
    "WGMMA_O_ACC_BYTES",
    "WGMMA_O_FLUSH_PERIOD",
    "WGMMA_THREADS",
    "atom_add_smem_lane0",
    "bar_arrive_64",
    "bar_sync_64",
    "dual_f32_group4_max",
    "dual_i32_group4_max",
    "ld_smem_f32x4",
    "make_kv_tma_atoms",
    "mbar_arrive",
    "mbar_wait",
    "mma_mean_l1_branch",
    "ptx_ldmatrix",
    "ptx_ldmatrix_x4_trans",
    "ptx_mma_sync",
    "ptx_stmatrix_x4",
    "rescale_o_branch",
    "st_smem_f32x4",
    "store_epilogue_rows",
    "transpose_v_tile_smem_128",
    "wgmma_rs_mu",
    "wgmma_rs_pv",
    "wgmma_ss_qk",
]
