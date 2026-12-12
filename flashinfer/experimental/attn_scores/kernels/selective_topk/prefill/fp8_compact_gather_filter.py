# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Decoupled Two-Pass SMEM-Compact K2 — Pass 2: Dynamic-Balanced Zero-Spill TMA TILE_GATHER4 (v11).

Upgrades over v10:
  1. Dynamic atomic work-stealing across all 148 SMs (d_next_qb + 4-slot sQbRing):
       - Eliminates 100% of straggler SM load imbalance across variable-survival subgroups!
  2. Overlapped Gather-side mS_raw loading (kv_full_mbar count = 65: 1 expect_tx + 64 arrivals):
       - The 64 Gather threads fire 32 hardware TMA TILE_GATHER4 ops FIRST, then load 2
         mS_raw scalars/thread into sMeta_scale while TMA fetches 16 KiB of K in parallel!
       - Eliminates 4x redundant scattered 512-thread mS_raw LSU replays from Math WGs!
  3. Supports num_surv_banks in (4, 8, 12) matching Pass-1 splits in (1, 2, 3), 0 B spill
     (72 regs/thread via broadcast LDS.128 from sW_full), and 8-stage power-of-2 KV ring.
"""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import cute as _cute_ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import dsl_user_op

from .. import memory as indexer_memory
from .. import tensor_utils as indexer_tensor_utils
from ..packed import add_packed_f32x2 as indexer_add_packed_f32x2
from ..packed import fma_packed_f32x2 as indexer_fma_packed_f32x2
from ..pdl import pdl_prologue
from .fp8_safe_filter import publish_bank
from .subset_barrier import subset_barrier

_RND_RN = "rn"
_L2_EVICT_LAST_POLICY = 0x14F0000000000000


@dsl_user_op
def _tma_gather4_cta(
    tma_atom,
    smem_dst_addr: cutlass.Int32,
    mbar_ptr,
    col: cutlass.Int32,
    r0: cutlass.Int32,
    r1: cutlass.Int32,
    r2: cutlass.Int32,
    r3: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Emit SM100 hardware cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4 with L2 evict-last."""
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(tma_atom._trait.value, loc=loc, ip=ip)
    desc_ptr_ty = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(),
        AddressSpace.generic,
        64,
    )
    desc_cute_ptr = _cute_nvgpu_ir.get_tma_desc_addr(desc_ptr_ty, exec_atom, loc=loc, ip=ip)
    desc_i64 = desc_cute_ptr.toint().ir_value(loc=loc, ip=ip)

    smem_dst_i32 = cutlass.Int32(smem_dst_addr).ir_value(loc=loc, ip=ip)
    mbar_i32 = cutlass.Int32(mbar_ptr.toint()).ir_value(loc=loc, ip=ip)
    col_i32 = cutlass.Int32(col).ir_value(loc=loc, ip=ip)
    r0_i32 = cutlass.Int32(r0).ir_value(loc=loc, ip=ip)
    r1_i32 = cutlass.Int32(r1).ir_value(loc=loc, ip=ip)
    r2_i32 = cutlass.Int32(r2).ir_value(loc=loc, ip=ip)
    r3_i32 = cutlass.Int32(r3).ir_value(loc=loc, ip=ip)
    hint_i64 = cutlass.Int64(_L2_EVICT_LAST_POLICY).ir_value(loc=loc, ip=ip)

    llvm.inline_asm(
        None,
        [smem_dst_i32, desc_i64, mbar_i32, col_i32, r0_i32, r1_i32, r2_i32, r3_i32, hint_i64],
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
        ".mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1, {$3, $4, $5, $6, $7}], [$2], $8;",
        "r, l, r, r, r, r, r, r, l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tma_row4_cta(
    tma_atom,
    smem_dst_addr: cutlass.Int32,
    mbar_ptr,
    col: cutlass.Int32,
    r0: cutlass.Int32,
    r1: cutlass.Int32,
    r2: cutlass.Int32,
    r3: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Emit 4 ordinary SM100 1-row TMA loads (FlashInfer Blackwell sm100_tma_gather4_load)."""
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(tma_atom._trait.value, loc=loc, ip=ip)
    desc_ptr_ty = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(),
        AddressSpace.generic,
        64,
    )
    desc_cute_ptr = _cute_nvgpu_ir.get_tma_desc_addr(desc_ptr_ty, exec_atom, loc=loc, ip=ip)
    desc_i64 = desc_cute_ptr.toint().ir_value(loc=loc, ip=ip)

    smem_base = cutlass.Int32(smem_dst_addr)
    mbar_i32 = cutlass.Int32(mbar_ptr.toint()).ir_value(loc=loc, ip=ip)
    col_i32 = cutlass.Int32(col).ir_value(loc=loc, ip=ip)
    hint_i64 = cutlass.Int64(_L2_EVICT_LAST_POLICY).ir_value(loc=loc, ip=ip)

    for idx_r, r_val in enumerate((r0, r1, r2, r3)):
        dst_i32 = (smem_base + cutlass.Int32(idx_r * 128)).ir_value(loc=loc, ip=ip)
        r_i32 = cutlass.Int32(r_val).ir_value(loc=loc, ip=ip)
        llvm.inline_asm(
            None,
            [dst_i32, desc_i64, mbar_i32, col_i32, r_i32, hint_i64],
            "cp.async.bulk.tensor.2d.shared::cta.global"
            ".mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1, {$3, $4}], [$2], $5;",
            "r, l, r, r, r, l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def _cp_async_cg_16b(
    smem_addr: cutlass.Int32,
    gmem_addr: cutlass.Int64,
    src_bytes: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r, l, r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_shared(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


def _subview(tensor, offset, count):
    return cute.make_tensor(tensor.iterator + offset, cute.make_layout(count)).load()


class FP8CompactGatherMQALogitsKernel:
    """Pass-2 Dynamic-Balanced Zero-Spill Hardware TMA TILE_GATHER4 Exact FP32 Scorer."""

    def __init__(
        self,
        num_heads: int = 64,
        head_dim: int = 128,
        num_sms: int = 148,
        num_surv_banks: int = 12,
        gather_mode: str = "gather4",
        use_relu_trick: bool = True,
        weights_prepared: bool = False,
        ratchet_max_smem_tiles: int = 1024,
        ratchet_init_cursor: int = 512,
        ratchet_strict_gt: bool = True,
        ratchet_tile_mult: int = 8,
        ratchet_resume_cursor: bool = False,
        capacity: int = 18440,
        pdl: bool = True,
        output_splits: int = 1,
        paired_queries: bool = False,
    ):
        assert num_heads in (32, 64)
        assert output_splits in (1, 2)
        self.paired_queries = paired_queries and num_heads == 32
        self.rows_per_wg = 2 if self.paired_queries else 1
        self.output_splits = output_splits
        assert head_dim == 128
        assert num_surv_banks in (4, 8, 12)
        assert gather_mode in ("gather4", "row_tma", "cp_async")
        assert ratchet_tile_mult in (1, 8)
        assert ratchet_max_smem_tiles > 0

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_kv = 128
        self.block_q = 8 if self.paired_queries else 4
        self.N = self.block_q * num_heads
        self.num_sms = num_sms
        self.num_surv_banks = int(num_surv_banks)
        self.gather_mode = str(gather_mode)
        self.warp_gather_ids = self.gather_mode == "cp_async"
        self.use_relu_trick = bool(use_relu_trick)
        self.weights_prepared = bool(weights_prepared)
        self.pdl = bool(pdl)
        self.capacity = int(capacity)

        self.ratchet_max_smem_tiles = int(ratchet_max_smem_tiles)
        self.ratchet_init_cursor = int(ratchet_init_cursor)
        self.ratchet_strict_gt = bool(ratchet_strict_gt)
        self.ratchet_tile_mult = int(ratchet_tile_mult)
        self.ratchet_kv_per_tile = 2 * self.ratchet_tile_mult
        self.ratchet_kv_shift = 4 if self.ratchet_tile_mult == 8 else 1
        self.ratchet_kv_mask = self.ratchet_kv_per_tile - 1
        self.ratchet_resume_cursor = bool(ratchet_resume_cursor)

        # 8 KV stages (128 KiB) + 2 Q (64 KiB) + sW (2 KiB) + sMeta_id/scale (8 KiB) + sTiles (<= 4 KiB) = ~207 KiB < 228 KiB!
        self.num_kv_stages = 4 if self.ratchet_max_smem_tiles > 2048 else 8
        self.num_kv_mask = self.num_kv_stages - 1
        self.num_kv_shift = 3 if self.num_kv_stages == 8 else 2
        self.num_q_stages = 2
        self.num_umma_stages = 2
        self.num_qb_ring = 4

        self.num_math_threads = 512
        self.num_gather_threads = 64
        self.threads_per_cta = self.num_math_threads + 128
        self.num_math_warps = self.num_math_threads // 32
        self.num_epi_subtiles = num_heads // 32

        self.acc_dtype = cutlass.Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler_mn = (self.block_kv, self.N)

    def _setup_mma(self, a_dtype, b_dtype, a_major, b_major):
        self.a_dtype = a_dtype
        self.b_dtype = b_dtype
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = self.head_dim // mma_inst_shape_k
        full_k = mma_inst_shape_k * mma_inst_tile_k
        self.mma_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], full_k)
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.cta_tile_shape_mnk[:2]

        self.a_smem_layout_kv = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, a_dtype, self.num_kv_stages
        )
        self.b_smem_layout_qf = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, self.num_q_stages
        )
        self.num_tmem_alloc_cols_total = self.num_umma_stages * self.N
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,            # [N, 128] uint8/FP8
        kv_scales: cute.Tensor,     # [N] float32
        q_full: cute.Tensor,        # [M * 64, 128] uint8/FP8
        w_full: cute.Tensor,        # [M * 64] float32
        starts: cute.Tensor,        # [M] int32
        ends: cute.Tensor,          # [M] int32
        thresholds: cute.Tensor,    # [>= M] float32
        counts: cute.Tensor,        # [M] int32
        candidates: cute.Tensor,    # [M, cols_filt] int64
        wave_tiles: cute.Tensor,    # [1, num_wave_tiles] int32
        surv_ids: cute.Tensor,      # [num_q_blocks, num_surv_banks * bank_cap] int32
        surv_bank_cnt: cute.Tensor, # [num_q_blocks, 12] int32
        d_next_qb: cute.Tensor,     # [1] int32 (zeroed before launch!)
        d_gate_mode: cute.Tensor,   # [1] int32
        num_q_tokens: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kv_fp8 = cute.recast_tensor(kv, cutlass.Float8E4M3FN)
        qf_fp8 = cute.recast_tensor(q_full, cutlass.Float8E4M3FN)

        a_dtype = kv_fp8.element_type
        b_dtype = qf_fp8.element_type
        a_major = indexer_tensor_utils.LayoutEnum.from_tensor(kv_fp8).mma_major_mode()
        b_major = indexer_tensor_utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup_mma(a_dtype, b_dtype, a_major, b_major)

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()

        gather_k_base = cute.make_layout((1, self.head_dim), stride=(self.head_dim, 1))
        gather_k_smem_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, gather_k_base
        )
        tma_atom_k_gather, _ = cpasync.make_tiled_tma_atom(
            tma_load_op, kv_fp8, gather_k_smem_layout, (1, self.head_dim)
        )

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_qf, (None, None, None, 0))
        tma_atom_qf, tma_tensor_qf = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, qf_fp8, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )

        self.w_smem_layout_qf = cute.make_layout(
            (self.N, self.num_q_stages), stride=(1, self.N)
        )
        w_smem_per_stage = cute.select(self.w_smem_layout_qf, mode=[0])
        tma_atom_wf, tma_tensor_wf = cpasync.make_tiled_tma_atom(
            tma_load_op, w_full, w_smem_per_stage, self.w_smem_layout_qf.shape[:1]
        )

        self.kv_tx_bytes = self.block_kv * self.head_dim
        self.qw_tx_bytes = cute.size_in_bytes(b_dtype, b_smem_layout) + self.N * 4

        num_q_blocks = (num_q_tokens + self.block_q - 1) // self.block_q
        num_ctas = min(num_q_blocks * self.output_splits, self.num_sms)

        @cute.struct
        class SharedStorage:
            kv_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            q_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            q_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            umma_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            umma_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            qb_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_qb_ring]
            qb_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_qb_ring]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_atom_k_gather,
            tma_atom_qf,
            tma_tensor_qf,
            tma_atom_wf,
            tma_tensor_wf,
            kv,
            kv_scales,
            starts,
            ends,
            thresholds,
            counts,
            candidates,
            wave_tiles,
            surv_ids,
            surv_bank_cnt,
            d_next_qb,
            d_gate_mode,
            num_q_tokens,
            num_q_blocks,
            num_kv_tokens,
            self.cluster_layout_vmnk,
            self.a_smem_layout_kv,
            self.b_smem_layout_qf,
            self.w_smem_layout_qf,
            self.epi_tile,
            SharedStorage,
        ).launch(
            grid=(1, 1, num_ctas),
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=0,
            preferred_smem_carveout=100,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_k_gather: cute.CopyAtom,
        tma_atom_qf: cute.CopyAtom,
        mB_qf: cute.Tensor,
        tma_atom_wf: cute.CopyAtom,
        mW_qf: cute.Tensor,
        mKV_raw: cute.Tensor,
        mS_raw: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_bank_cnt: cute.Tensor,
        d_next_qb: cute.Tensor,
        d_gate_mode: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_q_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        b_smem_layout_qf: cute.ComposedLayout,
        w_smem_layout_qf: cute.Layout,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        pdl_prologue(self.pdl)
        if d_gate_mode[0] != 0:
            self._gather_body(
                tiled_mma,
                tma_atom_k_gather,
                tma_atom_qf,
                mB_qf,
                tma_atom_wf,
                mW_qf,
                mKV_raw,
                mS_raw,
                mStarts,
                mEnds,
                thresholds,
                counts,
                candidates,
                wave_tiles,
                surv_ids,
                surv_bank_cnt,
                d_next_qb,
                num_q_tokens,
                num_q_blocks,
                num_kv_tokens,
                cluster_layout_vmnk,
                a_smem_layout_kv,
                b_smem_layout_qf,
                w_smem_layout_qf,
                epi_tile,
                SharedStorage,
            )

    @cute.jit
    def _load_qb_bank_summary(self, surv_bank_cnt, qb, bank_cap, wave_num_kv):
        """Read up to 12 bank counts -> (raw_cnt, overflow, n_tiles_qb, p1..p11)."""
        c0 = surv_bank_cnt[qb, 0]
        c1 = surv_bank_cnt[qb, 1]
        c2 = surv_bank_cnt[qb, 2]
        c3 = surv_bank_cnt[qb, 3]
        c4 = surv_bank_cnt[qb, 4]
        c5 = surv_bank_cnt[qb, 5]
        c6 = surv_bank_cnt[qb, 6]
        c7 = surv_bank_cnt[qb, 7]
        c8 = surv_bank_cnt[qb, 8]
        c9 = surv_bank_cnt[qb, 9]
        c10 = surv_bank_cnt[qb, 10]
        c11 = surv_bank_cnt[qb, 11]
        ps1 = c0
        ps2 = ps1 + c1
        ps3 = ps2 + c2
        ps4 = ps3 + c3
        ps5 = ps4 + c4
        ps6 = ps5 + c5
        ps7 = ps6 + c6
        ps8 = ps7 + c7
        ps9 = ps8 + c8
        ps10 = ps9 + c9
        ps11 = ps10 + c10
        raw_cnt = ps11 + c11
        overflow = (
            (c0 > bank_cap)
            | (c1 > bank_cap)
            | (c2 > bank_cap)
            | (c3 > bank_cap)
            | (c4 > bank_cap)
            | (c5 > bank_cap)
            | (c6 > bank_cap)
            | (c7 > bank_cap)
            | (c8 > bank_cap)
            | (c9 > bank_cap)
            | (c10 > bank_cap)
            | (c11 > bank_cap)
        )
        n_tiles_qb = (raw_cnt + cutlass.Int32(127)) >> 7
        if overflow:
            n_tiles_qb = wave_num_kv
        return raw_cnt, overflow, n_tiles_qb, ps1, ps2, ps3, ps4, ps5, ps6, ps7, ps8, ps9, ps10, ps11

    @cute.jit
    def _lookup_banked_id(
        self, surv_ids, qb, idx, bank_cap, ps1, ps2, ps3, ps4, ps5, ps6, ps7, ps8, ps9, ps10, ps11
    ):
        b = cutlass.Int32(0)
        p_base = cutlass.Int32(0)
        if idx >= ps1:
            b = cutlass.Int32(1)
            p_base = ps1
        if idx >= ps2:
            b = cutlass.Int32(2)
            p_base = ps2
        if idx >= ps3:
            b = cutlass.Int32(3)
            p_base = ps3
        if cutlass.const_expr(self.num_surv_banks >= 8):
            if idx >= ps4:
                b = cutlass.Int32(4)
                p_base = ps4
            if idx >= ps5:
                b = cutlass.Int32(5)
                p_base = ps5
            if idx >= ps6:
                b = cutlass.Int32(6)
                p_base = ps6
            if idx >= ps7:
                b = cutlass.Int32(7)
                p_base = ps7
        if cutlass.const_expr(self.num_surv_banks == 12):
            if idx >= ps8:
                b = cutlass.Int32(8)
                p_base = ps8
            if idx >= ps9:
                b = cutlass.Int32(9)
                p_base = ps9
            if idx >= ps10:
                b = cutlass.Int32(10)
                p_base = ps10
            if idx >= ps11:
                b = cutlass.Int32(11)
                p_base = ps11
        return surv_ids[qb, b * bank_cap + (idx - p_base)]

    @cute.jit
    def _gather_body(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_k_gather: cute.CopyAtom,
        tma_atom_qf: cute.CopyAtom,
        mB_qf: cute.Tensor,
        tma_atom_wf: cute.CopyAtom,
        mW_qf: cute.Tensor,
        mKV_raw: cute.Tensor,
        mS_raw: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_bank_cnt: cute.Tensor,
        d_next_qb: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_q_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        b_smem_layout_qf: cute.ComposedLayout,
        w_smem_layout_qf: cute.Layout,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        smem = indexer_memory.SmemAllocator()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        is_math_warp = warp_idx < self.num_math_warps
        is_tma_q_warp = warp_idx == self.num_math_warps
        is_umma_warp = warp_idx == self.num_math_warps + 1
        is_gather_warp = warp_idx >= self.num_math_warps + 2

        storage = smem.allocate(SharedStorage)

        sKV_raw = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=cute.make_layout(self.num_kv_stages * 16384),
            byte_alignment=1024,
        )
        sKV_base_addr = sKV_raw.iterator.toint()
        sKV_swz_base = (sKV_base_addr >> 7) & 7
        kv_gmem_base = cutlass.Int64(mKV_raw.iterator.toint())
        sKV = cute.make_tensor(
            cute.recast_ptr(sKV_raw.iterator, a_smem_layout_kv.inner, dtype=self.a_dtype),
            a_smem_layout_kv.outer,
        )

        sQ_full = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_qf.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_qf.inner,
        )
        sW_full = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=w_smem_layout_qf,
            byte_alignment=128,
        )
        sW_full_1d = cute.make_tensor(
            sW_full.iterator, cute.make_layout((self.N * self.num_q_stages,))
        )
        sMeta_id = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_kv_stages, 128), stride=(128, 1)),
            byte_alignment=128,
        )
        sMeta_id_1d = cute.make_tensor(
            sMeta_id.iterator, cute.make_layout((self.num_kv_stages * 128,))
        )
        sMeta_scale = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((self.num_kv_stages, 128), stride=(128, 1)),
            byte_alignment=128,
        )
        sQbRing = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(self.num_qb_ring),
            byte_alignment=16,
        )
        sTiles = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout(self.ratchet_max_smem_tiles),
            byte_alignment=128,
        )

        n_wave_entries = wave_tiles.shape[1]
        for _ti in cutlass.range(tidx, n_wave_entries, self.threads_per_cta):
            sTiles[_ti] = cutlass.Uint16(cutlass.Uint32(wave_tiles[0, _ti]))

        if is_tma_q_warp:
            with cute.arch.elect_one():
                kv_full_cnt = (
                    (2 * self.num_gather_threads)
                    if cutlass.const_expr(self.gather_mode == "cp_async")
                    else (1 + self.num_gather_threads)
                )
                for i in cutlass.range_constexpr(self.num_kv_stages):
                    cute.arch.mbarrier_init(
                        storage.kv_full_mbar.data_ptr() + i, kv_full_cnt
                    )
                    cute.arch.mbarrier_init(
                        storage.kv_empty_mbar.data_ptr() + i, self.num_math_threads
                    )
                for i in cutlass.range_constexpr(self.num_q_stages):
                    cute.arch.mbarrier_init(storage.q_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.q_empty_mbar.data_ptr() + i,
                        self.num_math_threads + 1,
                    )
                for i in cutlass.range_constexpr(self.num_umma_stages):
                    cute.arch.mbarrier_init(storage.umma_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.umma_empty_mbar.data_ptr() + i, self.num_math_threads
                    )
                for i in cutlass.range_constexpr(self.num_qb_ring):
                    cute.arch.mbarrier_init(storage.qb_full_mbar.data_ptr() + i, 1)
                    # Consumers: 512 Math + 32 UMMA + 64 Gather = 608 threads!
                    cute.arch.mbarrier_init(
                        storage.qb_empty_mbar.data_ptr() + i,
                        self.num_math_threads + 32 + self.num_gather_threads,
                    )
            cpasync.prefetch_descriptor(tma_atom_qf)
            cpasync.prefetch_descriptor(tma_atom_wf)
        elif warp_idx == self.num_math_warps + 2:
            cpasync.prefetch_descriptor(tma_atom_k_gather)

        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=14, number_of_threads=self.threads_per_cta)

        b_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, (0, 0, 0, 0), mcast_mode=1
        )
        thr_mma = tiled_mma.get_slice(0)
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        gB_qf = cute.local_tile(
            mB_qf, cute.slice_(self.mma_tiler, (0, None, None)), (None, None)
        )
        tCgB_qf = thr_mma.partition_B(gB_qf)
        tBsB_qf, tBgB_qf = cpasync.tma_partition(
            tma_atom_qf,
            0,
            b_cta_layout,
            cute.group_modes(sQ_full, 0, 3),
            cute.group_modes(tCgB_qf, 0, 3),
        )
        tBgB_qf = tBgB_qf[(None, None, 0)]

        gW_qf = cute.local_tile(mW_qf, (self.N,), coord=(None,))
        tWsW_qf, tWgW_qf = cpasync.tma_partition(
            tma_atom_wf,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sW_full, 0, 1),
            cute.group_modes(gW_qf, 0, 1),
        )

        tCrA_kv = tiled_mma.make_fragment_A(sKV)
        tCrB_qf = tiled_mma.make_fragment_B(sQ_full)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_shape_staged = cute.append(acc_shape, self.num_umma_stages)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)

        epi_sub_mn = (epi_tile[0], 32)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            indexer_tensor_utils.LayoutEnum.ROW_MAJOR,
            self.acc_dtype,
            self.acc_dtype,
            epi_sub_mn,
            False,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.num_math_threads + 32
        )
        tmem = indexer_memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=False,
        )

        wave_num_kv = n_wave_entries * cutlass.Int32(self.ratchet_kv_per_tile)
        bank_cap = surv_ids.shape[1] // self.num_surv_banks

        # =====================================================================
        # WARP 16: DYNAMIC WORK-STEALING SCHEDULER + TMA_Q PRODUCER
        # =====================================================================
        if is_tma_q_warp:
            lane_q = cute.arch.lane_idx()
            qb_seq = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)
            while running:
                qb_slot = qb_seq & 3
                if qb_seq >= 4:
                    qb_emp_ph = ((qb_seq - 4) >> 2) & 1
                    cute.arch.mbarrier_wait(
                        storage.qb_empty_mbar.data_ptr() + qb_slot, qb_emp_ph
                    )
                claimed = cutlass.Int32(0)
                if lane_q == 0:
                    claimed = cute.arch.atomic_add(
                        d_next_qb.iterator.llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                claimed = cute.arch.shuffle_sync(claimed, 0)
                task = num_q_blocks * self.output_splits - 1 - claimed
                with cute.arch.elect_one():
                    sQbRing[qb_slot] = task
                    cute.arch.mbarrier_arrive(storage.qb_full_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    raw_cnt, _, _, _, _, _, _, _, _, _, _, _, _, _ = (
                        self._load_qb_bank_summary(surv_bank_cnt, qb, bank_cap, wave_num_kv)
                    )
                    if raw_cnt > 0:
                        q_st = q_ring & 1
                        if q_ring >= self.num_q_stages:
                            q_empty_ph = ((q_ring - self.num_q_stages) >> 1) & 1
                            cute.arch.mbarrier_wait(
                                storage.q_empty_mbar.data_ptr() + q_st, q_empty_ph
                            )
                        bar_ptr = storage.q_full_mbar.data_ptr() + q_st
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_ptr, self.qw_tx_bytes
                            )
                        cute.copy(
                            tma_atom_qf,
                            tBgB_qf[(None, qb)],
                            tBsB_qf[(None, q_st)],
                            tma_bar_ptr=bar_ptr,
                            mcast_mask=b_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_wf,
                            tWgW_qf[(None, qb)],
                            tWsW_qf[(None, q_st)],
                            tma_bar_ptr=bar_ptr,
                        )
                        q_ring = q_ring + 1

        # =====================================================================
        # WARP 17: UMMA
        # =====================================================================
        elif is_umma_warp:
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            num_k_blocks = cute.size(tCrA_kv.shape[2])

            qb_seq = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)

            while running:
                qb_slot = qb_seq & 3
                qb_ph = (qb_seq >> 2) & 1
                cute.arch.mbarrier_wait(storage.qb_full_mbar.data_ptr() + qb_slot, qb_ph)
                task = sQbRing[qb_slot]
                cute.arch.mbarrier_arrive(storage.qb_empty_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    raw_cnt, _, n_tiles_qb, _, _, _, _, _, _, _, _, _, _, _ = (
                        self._load_qb_bank_summary(surv_bank_cnt, qb, bank_cap, wave_num_kv)
                    )
                    if raw_cnt > 0:
                        q_st = q_ring & 1
                        q_ph = (q_ring >> 1) & 1
                        cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr() + q_st, q_ph)

                        t = task % self.output_splits
                        tile_end = n_tiles_qb
                        while t < tile_end:
                            kv_st = kv_ring & self.num_kv_mask
                            kv_ph = (kv_ring >> self.num_kv_shift) & 1
                            u_st = umma_ring & 1

                            cute.arch.mbarrier_wait(
                                storage.kv_full_mbar.data_ptr() + kv_st, kv_ph
                            )
                            if cutlass.const_expr(self.gather_mode == "cp_async"):
                                _fence_proxy_async_shared()
                            if umma_ring >= 2:
                                u_empty_ph = ((umma_ring - 2) >> 1) & 1
                                cute.arch.mbarrier_wait(
                                    storage.umma_empty_mbar.data_ptr() + u_st, u_empty_ph
                                )

                            acc_s2 = tCtAcc_base[(None, None, None, u_st)]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for kb in cutlass.range_constexpr(num_k_blocks):
                                cute.gemm(
                                    tiled_mma,
                                    acc_s2,
                                    tCrA_kv[None, None, kb, kv_st],
                                    tCrB_qf[None, None, kb, q_st],
                                    acc_s2,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(
                                    storage.umma_full_mbar.data_ptr() + u_st,
                                    None,
                                    self.cta_group,
                                )

                            kv_ring = kv_ring + 1
                            umma_ring = umma_ring + 1
                            t = t + self.output_splits

                        with cute.arch.elect_one():
                            tcgen05.commit(
                                storage.q_empty_mbar.data_ptr() + q_st,
                                None,
                                self.cta_group,
                            )
                        q_ring = q_ring + 1

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)

        # =====================================================================
        # WARPS 18..19 (64 threads): TMA TILE_GATHER4 + OVERLAPPED mS_raw LOAD!
        # =====================================================================
        elif is_gather_warp:
            g_tid = tidx - self.num_math_threads - 64
            g_warp = warp_idx - self.num_math_warps - 2
            lane_g = cute.arch.lane_idx()
            meta_a = g_tid
            meta_stride = 64
            if cutlass.const_expr(self.warp_gather_ids):
                meta_a = g_warp * 64 + lane_g
                meta_stride = 32
            col0 = cutlass.Int32(0)

            qb_seq = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)

            while running:
                qb_slot = qb_seq & 3
                qb_ph = (qb_seq >> 2) & 1
                cute.arch.mbarrier_wait(storage.qb_full_mbar.data_ptr() + qb_slot, qb_ph)
                task = sQbRing[qb_slot]
                cute.arch.mbarrier_arrive(storage.qb_empty_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    raw_cnt, overflow, n_tiles_qb, ps1, ps2, ps3, ps4, ps5, ps6, ps7, ps8, ps9, ps10, ps11 = (
                        self._load_qb_bank_summary(surv_bank_cnt, qb, bank_cap, wave_num_kv)
                    )
                    if raw_cnt > 0:
                        t = task % self.output_splits
                        tile_end = n_tiles_qb
                        while t < tile_end:
                            kv_st = kv_ring & self.num_kv_mask
                            if kv_ring >= self.num_kv_stages:
                                kv_empty_ph = (
                                    (kv_ring - self.num_kv_stages) >> self.num_kv_shift
                                ) & 1
                                cute.arch.mbarrier_wait(
                                    storage.kv_empty_mbar.data_ptr() + kv_st, kv_empty_ph
                                )

                            id_a = cutlass.Int32(-1)
                            id_b = cutlass.Int32(-1)
                            if overflow:
                                phys_base = (
                                    cutlass.Int32(
                                        cutlass.Uint32(sTiles[t >> self.ratchet_kv_shift])
                                    )
                                    * self.ratchet_kv_per_tile
                                    + (t & self.ratchet_kv_mask)
                                ) * 128
                                r_a = phys_base + meta_a
                                r_b = phys_base + meta_a + meta_stride
                                if r_a < num_kv_tokens:
                                    id_a = r_a
                                if r_b < num_kv_tokens:
                                    id_b = r_b
                            else:
                                tile_base = t * 128
                                idx_a = tile_base + meta_a
                                idx_b = tile_base + meta_a + meta_stride
                                if idx_a < raw_cnt:
                                    id_a = self._lookup_banked_id(
                                        surv_ids, qb, idx_a, bank_cap,
                                        ps1, ps2, ps3, ps4, ps5, ps6, ps7, ps8, ps9, ps10, ps11,
                                    )
                                if idx_b < raw_cnt:
                                    id_b = self._lookup_banked_id(
                                        surv_ids, qb, idx_b, bank_cap,
                                        ps1, ps2, ps3, ps4, ps5, ps6, ps7, ps8, ps9, ps10, ps11,
                                    )

                            sMeta_id[kv_st, meta_a] = id_a
                            sMeta_id[kv_st, meta_a + meta_stride] = id_b

                            bar_ptr = storage.kv_full_mbar.data_ptr() + kv_st
                            stage_smem_base = sKV_base_addr + kv_st * 16384

                            if cutlass.const_expr(self.gather_mode == "cp_async"):
                                # Pipelined 64-thread coalesced cp.async.cg (ZERO wait_group(0), 8 stages in flight!)
                                if cutlass.const_expr(not self.warp_gather_ids):
                                    sc_a = cutlass.Float32(0.0)
                                    if (id_a >= 0) & (id_a < num_kv_tokens):
                                        sc_a = mS_raw[id_a]
                                    sc_b = cutlass.Float32(0.0)
                                    if (id_b >= 0) & (id_b < num_kv_tokens):
                                        sc_b = mS_raw[id_b]
                                    sMeta_scale[kv_st, meta_a] = sc_a
                                    sMeta_scale[kv_st, meta_a + meta_stride] = sc_b
                                    subset_barrier(barrier_id=3, number_of_threads=64)
                                    # Generic arrival releases sMeta_id + sMeta_scale
                                    cute.arch.mbarrier_arrive(bar_ptr)

                                grp_c = g_tid >> 3
                                ch_c = g_tid & 7
                                ch_bytes_c = cutlass.Int64(ch_c << 4)
                                for it_c in cutlass.range_constexpr(16):
                                    row_c = it_c * 8 + grp_c
                                    if cutlass.const_expr(self.warp_gather_ids):
                                        source_lane = (it_c & 7) * 4 + (lane_g >> 3)
                                        row_c = g_warp * 64 + it_c * 4 + (lane_g >> 3)
                                        if cutlass.const_expr(it_c < 8):
                                            kid_c = cute.arch.shuffle_sync(id_a, source_lane)
                                        else:
                                            kid_c = cute.arch.shuffle_sync(id_b, source_lane)
                                    else:
                                        kid_c = sMeta_id[kv_st, row_c]
                                    k_val_c = (kid_c >= 0) & (kid_c < num_kv_tokens)
                                    k_cl_c = max(
                                        cutlass.Int32(0), min(kid_c, num_kv_tokens - 1)
                                    )
                                    swz_c = (ch_c ^ ((sKV_swz_base + row_c) & 7)) << 4
                                    dst_c = stage_smem_base + row_c * 128 + swz_c
                                    src_c = (
                                        kv_gmem_base
                                        + cutlass.Int64(k_cl_c) * 128
                                        + ch_bytes_c
                                    )
                                    _cp_async_cg_16b(
                                        dst_c, src_c, cutlass.Int32(k_val_c) << 4
                                    )
                                cute.arch.cp_async_mbarrier_arrive_noinc(bar_ptr)
                                if cutlass.const_expr(self.warp_gather_ids):
                                    sc_a = cutlass.Float32(0.0)
                                    if (id_a >= 0) & (id_a < num_kv_tokens):
                                        sc_a = mS_raw[id_a]
                                    sc_b = cutlass.Float32(0.0)
                                    if (id_b >= 0) & (id_b < num_kv_tokens):
                                        sc_b = mS_raw[id_b]
                                    sMeta_scale[kv_st, meta_a] = sc_a
                                    sMeta_scale[kv_st, meta_a + meta_stride] = sc_b
                                    cute.arch.mbarrier_arrive(bar_ptr)
                            else:
                                if g_tid == 0:
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        bar_ptr, self.kv_tx_bytes
                                    )
                                subset_barrier(barrier_id=3, number_of_threads=64)

                                # 1. Immediately fire hardware TMA gather (gather4 or 4x 1-row tile!)
                                row_off = g_warp * 64
                                meta_base = kv_st * 128 + row_off
                                with cute.arch.elect_one():
                                    for grp in cutlass.range_constexpr(16):
                                        ids4 = _subview(sMeta_id_1d, meta_base + grp * 4, 4)
                                        r0 = max(cutlass.Int32(0), ids4[0])
                                        r1 = max(cutlass.Int32(0), ids4[1])
                                        r2 = max(cutlass.Int32(0), ids4[2])
                                        r3 = max(cutlass.Int32(0), ids4[3])
                                        if cutlass.const_expr(self.gather_mode == "row_tma"):
                                            _tma_row4_cta(
                                                tma_atom_k_gather,
                                                stage_smem_base + (row_off + grp * 4) * 128,
                                                bar_ptr,
                                                col0,
                                                r0,
                                                r1,
                                                r2,
                                                r3,
                                            )
                                        else:
                                            _tma_gather4_cta(
                                                tma_atom_k_gather,
                                                stage_smem_base + (row_off + grp * 4) * 128,
                                                bar_ptr,
                                                col0,
                                                r0,
                                                r1,
                                                r2,
                                                r3,
                                            )

                                # 2. OVERLAPPED while TMA fetches 16 KiB of K: load 2 mS_raw scalars/thread!
                                sc_a = cutlass.Float32(0.0)
                                if (id_a >= 0) & (id_a < num_kv_tokens):
                                    sc_a = mS_raw[id_a]
                                sc_b = cutlass.Float32(0.0)
                                if (id_b >= 0) & (id_b < num_kv_tokens):
                                    sc_b = mS_raw[id_b]
                                sMeta_scale[kv_st, meta_a] = sc_a
                                sMeta_scale[kv_st, meta_a + meta_stride] = sc_b

                                # 3. Signal Gather's 64 arrivals
                                cute.arch.mbarrier_arrive(bar_ptr)

                            kv_ring = kv_ring + 1
                            t = t + self.output_splits

        # =====================================================================
        # WARPS 0..15: 4 MATH WARP-GROUPS (ZERO SPILL, ZERO GMEM mS_raw LOADS!)
        # =====================================================================
        elif is_math_warp:
            tmem.allocate(self.num_tmem_alloc_cols_total)
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)

            wg = warp_idx // 4
            local_tidx = tidx % 128
            local_warp = local_tidx // 32
            lane = cute.arch.lane_idx()

            cC = cute.make_identity_tensor(epi_sub_mn)
            tAcc_0 = tCtAcc_base[(None, None, None, 0)][((None, None), 0, 0)]
            tAcc_1 = tCtAcc_base[(None, None, None, 1)][((None, None), 0, 0)]
            tAcc_0_epi = cute.flat_divide(tAcc_0, epi_sub_mn)
            tAcc_1_epi = cute.flat_divide(tAcc_1, epi_sub_mn)
            tiled_copy_ref = tcgen05.make_tmem_copy(
                copy_atom_t2r, tAcc_0_epi[(None, None, 0, 0)]
            )
            thr_copy_ref = tiled_copy_ref.get_slice(local_tidx)
            tTR_cC = thr_copy_ref.partition_D(cC)
            m_coord = tTR_cC[0][0]
            tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)

            tTR_slot0 = thr_copy_ref.partition_S(tAcc_0_epi)
            tTR_slot1 = thr_copy_ref.partition_S(tAcc_1_epi)

            zero4 = cute.full((4,), 0.0, dtype=cutlass.Float32)
            half4 = cute.full((4,), 0.5, dtype=cutlass.Float32)

            bank_span = (candidates.shape[1] - 8) // (4 * self.output_splits)
            qb_seq = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)
            running = cutlass.Boolean(True)

            while running:
                qb_slot = qb_seq & 3
                qb_ph = (qb_seq >> 2) & 1
                cute.arch.mbarrier_wait(storage.qb_full_mbar.data_ptr() + qb_slot, qb_ph)
                task = sQbRing[qb_slot]
                cute.arch.mbarrier_arrive(storage.qb_empty_mbar.data_ptr() + qb_slot)
                qb_seq = qb_seq + 1

                if task < 0:
                    running = cutlass.Boolean(False)
                else:
                    qb = task // self.output_splits
                    bank_id = (task % self.output_splits) * 4 + local_warp
                    cursors = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Int32)
                    initial = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Int32)
                    for qr in cutlass.range_constexpr(self.rows_per_wg):
                        tok = min(qb * self.block_q + wg * self.rows_per_wg + qr, num_q_tokens - 1)
                        initial[qr] = (cutlass.Int32(candidates[tok, bank_id])
                                       if cutlass.const_expr(self.ratchet_resume_cursor)
                                       else cutlass.Int32(self.ratchet_init_cursor))
                        cursors[qr] = initial[qr]

                    raw_cnt, _, n_tiles_qb, _, _, _, _, _, _, _, _, _, _, _ = (
                        self._load_qb_bank_summary(surv_bank_cnt, qb, bank_cap, wave_num_kv)
                    )
                    if raw_cnt > 0:
                        q_st = q_ring & 1
                        q_ph = (q_ring >> 1) & 1
                        cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr() + q_st, q_ph)

                        tau_reg = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Float32)
                        kstart = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Int32)
                        kend = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Int32)
                        for qr in cutlass.range_constexpr(self.rows_per_wg):
                            tok = min(qb * self.block_q + wg * self.rows_per_wg + qr, num_q_tokens - 1)
                            tau = thresholds[tok]
                            if tau != tau:
                                tau = cutlass.Float32(float("-inf"))
                            tau_reg[qr] = tau
                            kstart[qr] = mStarts[tok]
                            kend[qr] = mEnds[tok]

                        t = task % self.output_splits
                        tile_end = n_tiles_qb
                        while t < tile_end:
                            kv_st = kv_ring & self.num_kv_mask
                            u_st = umma_ring & 1
                            u_ph = (umma_ring >> 1) & 1

                            cute.arch.mbarrier_wait(
                                storage.umma_full_mbar.data_ptr() + u_st, u_ph
                            )
                            # 1-cycle SMEM reads (ZERO scattered GMEM mS_raw loads in Math WGs!)
                            kv_pos = sMeta_id[kv_st, m_coord]
                            scale_val = sMeta_scale[kv_st, m_coord]
                            cute.arch.mbarrier_arrive(
                                storage.kv_empty_mbar.data_ptr() + kv_st
                            )

                            for qr in cutlass.range_constexpr(self.rows_per_wg):
                                s_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                                for sub in cutlass.range_constexpr(self.num_epi_subtiles):
                                    frag = (wg * self.rows_per_wg + qr) * self.num_epi_subtiles + sub
                                    if u_st == 0:
                                        cute.copy(tiled_copy_ref, tTR_slot0[(None, None, None, 0, frag)], tTR_rAcc)
                                    else:
                                        cute.copy(tiled_copy_ref, tTR_slot1[(None, None, None, 0, frag)], tTR_rAcc)
                                    cute.arch.fence_view_async_tmem_load()
                                    if cutlass.const_expr(qr == self.rows_per_wg - 1 and sub == self.num_epi_subtiles - 1):
                                        cute.arch.mbarrier_arrive(storage.umma_empty_mbar.data_ptr() + u_st)
                                    for h_off in cutlass.range_constexpr(0, 32, 4):
                                        x4 = _subview(tTR_rAcc, h_off, 4)
                                        if cutlass.const_expr(self.use_relu_trick):
                                            a4 = indexer_add_packed_f32x2(x4, abs(x4), rnd=_RND_RN)
                                        else:
                                            a4 = cute.max(x4, zero4, propagate_nan=True)
                                        w4 = _subview(sW_full_1d, q_st * self.N + (wg * self.rows_per_wg + qr) * self.num_heads + sub * 32 + h_off, 4)
                                        if cutlass.const_expr(self.use_relu_trick and not self.weights_prepared):
                                            w4 = w4 * half4
                                        s_acc = indexer_fma_packed_f32x2(a4, w4, s_acc, rnd=_RND_RN)

                                score = (s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3]) * scale_val
                                outrow = qb * self.block_q + wg * self.rows_per_wg + qr
                                if outrow < num_q_tokens:
                                    bank_rows = cute.make_tensor(
                                        candidates.iterator + cutlass.Int64(outrow) * candidates.stride[0]
                                        + 8 + bank_id * bank_span,
                                        cute.make_layout((1, bank_span), stride=(bank_span, 1)),
                                    )
                                    valid = (
                                        (kv_pos >= 0)
                                        & (kv_pos >= kstart[qr])
                                        & (kv_pos < kend[qr])
                                    )
                                    cursors[qr] = publish_bank(
                                        score,
                                        valid,
                                        tau_reg[qr],
                                        0,
                                        kv_pos,
                                        cursors[qr],
                                        bank_rows,
                                        cutlass.Float32,
                                        strict_gt=self.ratchet_strict_gt,
                                    )

                            kv_ring = kv_ring + 1
                            umma_ring = umma_ring + 1
                            t = t + self.output_splits

                        cute.arch.mbarrier_arrive(storage.q_empty_mbar.data_ptr() + q_st)
                        q_ring = q_ring + 1

                    for qr in cutlass.range_constexpr(self.rows_per_wg):
                        outrow = qb * self.block_q + wg * self.rows_per_wg + qr
                        if (lane == 0) & (outrow < num_q_tokens):
                            candidates[outrow, bank_id] = candidates.element_type(cursors[qr])
                            if cutlass.const_expr(self.output_splits == 1):
                                candidates[outrow, local_warp + 4] = candidates.element_type(0)
                            cute.arch.atomic_add(
                                (counts.iterator + outrow).llvm_ptr,
                                (cursors[qr] - initial[qr]) - cutlass.Int32(cursors[qr] > bank_span) * 16777216,
                                sem="relaxed",
                                scope="gpu",
                            )

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@functools.lru_cache(maxsize=64)
def compile_fp8_compact_gather_k2(
    *,
    init_cursor: int,
    strict_gt: bool,
    max_smem_tiles: int,
    cand_cols: int,
    sms: int,
    num_surv_banks: int = 12,
    gather_mode: str = "gather4",
    use_relu_trick: bool = True,
    weights_prepared: bool = False,
    pdl: bool = True,
    tile_mult: int = 8,
    resume_cursor: bool = False,
    maxrregcount: int = 96,
    num_heads: int = 64,
    output_splits: int = 1,
    paired_queries: bool = False,
):
    """Compile and cache Pass-2 Dynamic-Balanced Zero-Spill Gather Exact FP32 Scorer."""
    kernel_obj = FP8CompactGatherMQALogitsKernel(
        num_heads=num_heads,
        output_splits=output_splits,
        paired_queries=paired_queries,
        head_dim=128,
        num_sms=sms,
        num_surv_banks=num_surv_banks,
        gather_mode=gather_mode,
        use_relu_trick=use_relu_trick,
        weights_prepared=weights_prepared,
        ratchet_max_smem_tiles=max_smem_tiles,
        ratchet_init_cursor=init_cursor,
        ratchet_strict_gt=strict_gt,
        ratchet_tile_mult=tile_mult,
        ratchet_resume_cursor=resume_cursor,
        capacity=cand_cols,
        pdl=pdl,
    )

    kv_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 128), stride_order=(1, 0), assumed_align=16
    )
    ks_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    qf_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 128), stride_order=(1, 0), assumed_align=16
    )
    wf_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    starts_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    ends_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    thresh_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    counts_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    cands_t = cute.runtime.make_fake_tensor(
        cutlass.Int64,
        (cute.sym_int(), cand_cols),
        stride=(cand_cols, 1),
        assumed_align=16,
    )
    tiles_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1, cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_ids_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_bank_cnt_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), 12), stride_order=(1, 0), assumed_align=16
    )
    next_qb_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1,), stride_order=(0,), assumed_align=16
    )
    gate_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1,), stride_order=(0,), assumed_align=16
    )

    compile_opts = "--enable-tvm-ffi"
    if maxrregcount > 0:
        compile_opts += f" --ptxas-options=--maxrregcount={maxrregcount}"
    if os.environ.get("FLASHINFER_RATCHET_PTXAS_V", "0") == "1":
        compile_opts += " --ptxas-options=-v"
    return cute.compile(
        kernel_obj,
        kv_t,
        ks_t,
        qf_t,
        wf_t,
        starts_t,
        ends_t,
        thresh_t,
        counts_t,
        cands_t,
        tiles_t,
        surv_ids_t,
        surv_bank_cnt_t,
        next_qb_t,
        gate_t,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=compile_opts,
    )
