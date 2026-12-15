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
"""Decoupled Two-Pass SMEM-Compact K2 — Pass 1: Zero-Atomic, Zero-Spill Probe Filter (v11).

Upgrades over v10 (eliminating the final 8 B spill + 8.3% Wave-10 SM tail on S=20):
  1. ZERO spills (0 B stack, 0 B spill stores/loads):
       - Moves per-query metadata (tau, c_guard, eta, k_start, k_len) into a 2-stage
         768B SMEM table (sQMeta_f32 / sQMeta_i32), freeing 20 vector regs per thread!
  2. Supports splits in (1, 2, 3):
       - For S=20 at M=8192 (683 macro-blocks), splits=3 yields 2,049 tasks across 148 SMs
         (13.84 -> 14 waves = 98.9% SM utilization vs 92.3% at splits=2!).
  3. Zero global atomics (12 private warp banks), 8-stage power-of-2 KV ring, 8-tile
     unrolled UMMA, 3-fence batched TMEM loads (2+2+1), and single 64-bit vectorized mKSN load.
"""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.nvgpu import cpasync, tcgen05

from .. import memory as indexer_memory
from .. import tensor_utils as indexer_tensor_utils
from ..packed import add_packed_f32x2 as indexer_add_packed_f32x2
from ..packed import fma_packed_f32x2 as indexer_fma_packed_f32x2
from ..pdl import pdl_prologue
from .fp8_safe_filter import _within_length
from .integer_relu_fast import integer_relu4
from .subset_barrier import subset_barrier

_RND_RN = "rn"


@dsl_user_op
def _weighted_hilo(hi, w_hi, lo, w_lo, *, loc=None, ip=None):
    # Match the rounded high product and fused low term without cross-pair register moves.
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [v.ir_value(loc=loc, ip=ip) for v in (hi, w_hi, lo, w_lo)],
            "{ .reg .f32 p; mul.rn.f32 p, $1, $2; fma.rn.f32 $0, $3, $4, p; }",
            "=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _subview(tensor, offset, count):
    return cute.make_tensor(tensor.iterator + offset, cute.make_layout(count)).load()


class FP8ProbeFilterKernel:
    """Pass-1 Zero-Atomic, Zero-Spill SM100 Streaming Probe Filter (FP8 H64, S=16 or S=20)."""

    def __init__(
        self,
        probe_slots: int = 20,
        num_neg_dirs: int = 0,
        head_dim: int = 128,
        num_sms: int = 148,
        splits: int = 3,
        use_relu_trick: bool = True,
        ratchet_max_smem_tiles: int = 1024,
        ratchet_tile_mult: int = 8,
        pdl: bool = True,
        num_heads: int = 64,
        union_eight: bool = False,
        slot_major: bool = False,
    ):
        assert probe_slots in (8, 12, 16, 20, 24, 28, 32), f"Unsupported probe width {probe_slots}"
        assert num_neg_dirs in (0, 1, 2), f"num_neg_dirs must be 0 (auto), 1, or 2; got {num_neg_dirs}"
        assert head_dim == 128
        assert ratchet_tile_mult in (1, 8)
        assert splits in (1, 2, 3)
        assert ratchet_max_smem_tiles > 0

        self.slot_major = slot_major
        assert not slot_major or (num_heads == 32 and probe_slots == 16 and num_neg_dirs in (1, 2))
        self.union_eight = union_eight
        assert not union_eight or (num_heads==32 and probe_slots==8)
        self.stream_from_zero = num_heads == 32 or probe_slots < 16
        self.probe_slots = int(probe_slots)
        self.num_neg_dirs = int(num_neg_dirs)
        self.head_dim = head_dim
        self.block_kv = 128
        self.groups_per_wg = 2 if probe_slots == 8 else 1
        self.rows_per_wg = self.groups_per_wg * 4
        if probe_slots in (8, 12):
            self.block_q_macro = 32 if probe_slots == 8 else 20
            self.N = self.block_q_macro * probe_slots
            self.num_subgroups = self.block_q_macro // 4
            self.num_math_warps = self.num_subgroups * 4 // self.groups_per_wg
            self.epi_sub_cols = 8 if num_neg_dirs == 2 and (probe_slots == 12 or union_eight) else 16
            self.math_registers = 104 if probe_slots == 8 else 88
            self.pos_cache_per_q = 4
        elif self.probe_slots == 16:
            self.N = 256
            self.num_subgroups = 4
            self.block_q_macro = 16
            self.num_math_warps = 16
            # Slot-major S16 consumes two x32 TMEM loads per warp group.
            self.epi_sub_cols = 32 if slot_major else 16
            self.math_registers = 104  # 512*104 + 128*48 fits the 96*640 launch allocation.
            self.pos_cache_per_q = 4 if slot_major else 8
        elif self.probe_slots == 20:
            self.N = 240
            self.num_subgroups = 3
            self.block_q_macro = 12
            self.num_math_warps = 12
            self.epi_sub_cols = 16  # 5 x tcgen05.ld.x16 (single 16-reg tTR_rAcc!)
            self.math_registers = 152  # 384*152 + 128*48 fits the 128*512 launch allocation.
            self.pos_cache_per_q = 16
        else:
            # Phase 4A wider H64 probe widths: S in (24, 28, 32) -> N in (192, 224, 256)!
            # S=32 hits N=256 (100% full SM100 UMMA efficiency) with 2 warp-groups (8 math warps).
            self.block_q_macro = 8
            self.N = self.block_q_macro * self.probe_slots
            self.num_subgroups = 2
            self.num_math_warps = 8
            self.epi_sub_cols = 32 if self.probe_slots == 32 else 16
            self.math_registers = 192  # 256*192 + 128*48 = 55,296 <= 65,536 -> 0 B spill!
            self.pos_cache_per_q = 4

        # The S16 supertile path otherwise spills its persistent task cursor.
        # Each (query macro, split) owns its survivor banks and can run in its own CTA.
        self.one_task_per_cta = self.stream_from_zero or (probe_slots == 16 and ratchet_tile_mult == 8)
        self.num_sms = num_sms
        self.splits = int(splits)
        self.num_surv_banks = 4 * self.splits
        self.use_relu_trick = bool(use_relu_trick)
        self.pdl = bool(pdl)

        self.ratchet_max_smem_tiles = int(ratchet_max_smem_tiles)
        self.ratchet_tile_mult = int(ratchet_tile_mult)
        self.ratchet_kv_per_tile = 2 * self.ratchet_tile_mult
        self.ratchet_kv_shift = 4 if self.ratchet_tile_mult == 8 else 1
        self.ratchet_kv_mask = self.ratchet_kv_per_tile - 1

        self.w_stage_stride = ((self.N * 4 + 127) // 128 * 128) // 4

        self.num_kv_stages = 8 if self.ratchet_max_smem_tiles <= 4096 else 4
        self.num_kv_mask = self.num_kv_stages - 1
        self.num_kv_shift = 3 if self.num_kv_stages == 8 else 2
        self.num_q_stages = 2
        self.num_umma_stages = 2

        self.num_math_threads = self.num_math_warps * 32
        self.threads_per_cta = self.num_math_threads + 128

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
        self.b_smem_layout_qp = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, self.num_q_stages
        )
        self.num_tmem_alloc_cols_total = 512
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,
        kv_sn: cute.Tensor,
        q_probe: cute.Tensor,
        w_probe: cute.Tensor,
        guard: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,        # [num_sg, num_surv_banks * bank_cap] int32
        surv_bank_cnt: cute.Tensor,   # [num_sg, 12] int32 (zeroed before launch!)
        d_gate_mode: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kv_fp8 = cute.recast_tensor(kv, cutlass.Float8E4M3FN)
        qp_fp8 = cute.recast_tensor(q_probe, cutlass.Float8E4M3FN)

        a_dtype = kv_fp8.element_type
        b_dtype = qp_fp8.element_type
        a_major = indexer_tensor_utils.LayoutEnum.from_tensor(kv_fp8).mma_major_mode()
        b_major = indexer_tensor_utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup_mma(a_dtype, b_dtype, a_major, b_major)

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()

        self.a_tma_smem_layout = sm100_utils.make_smem_layout(
            cute.nvgpu.OperandMajorMode.K,
            (self.block_kv, self.head_dim),
            a_dtype,
            self.num_kv_stages,
        )
        a_smem_per_stage = cute.slice_(self.a_tma_smem_layout, (None, None, 0))
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            tma_load_op, kv_fp8, a_smem_per_stage, (self.block_kv, self.head_dim)
        )

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_qp, (None, None, None, 0))
        tma_atom_qp, tma_tensor_qp = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, qp_fp8, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )

        self.w_smem_layout_qp = cute.make_layout(
            (self.N, self.num_q_stages), stride=(1, self.w_stage_stride)
        )
        w_smem_per_stage = cute.select(self.w_smem_layout_qp, mode=[0])
        tma_atom_wp, tma_tensor_wp = cpasync.make_tiled_tma_atom(
            tma_load_op, w_probe, w_smem_per_stage, self.w_smem_layout_qp.shape[:1]
        )

        self.kv_tx_bytes = self.block_kv * self.head_dim
        self.qw_tx_bytes = cute.size_in_bytes(b_dtype, b_smem_layout) + self.N * 4

        num_macro_blocks = (num_q_tokens + self.block_q_macro - 1) // self.block_q_macro
        total_tasks = num_macro_blocks * self.splits
        grid = (1, 1, min(total_tasks, self.num_sms))
        if cutlass.const_expr(self.one_task_per_cta):
            grid = (total_tasks, 1, 1)

        # Immutable split limits are launch parameters, so each warp can
        # reload them from parameter space when it starts a persistent task.
        entries = wave_tiles.shape[1]
        num_kv_total = entries * self.ratchet_kv_per_tile
        kv_c1 = (entries // self.splits) * self.ratchet_kv_per_tile
        kv_c2 = ((2 * entries) // 3) * self.ratchet_kv_per_tile if self.splits == 3 else num_kv_total

        @cute.struct
        class SharedStorage:
            kv_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            q_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            q_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages]
            umma_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            umma_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_qp,
            tma_tensor_qp,
            tma_atom_wp,
            tma_tensor_wp,
            kv_sn,
            guard,
            starts,
            ends,
            thresholds,
            wave_tiles,
            surv_ids,
            surv_bank_cnt,
            d_gate_mode,
            num_q_tokens,
            total_tasks,
            kv_c1,
            kv_c2,
            num_kv_total,
            num_kv_tokens,
            self.cluster_layout_vmnk,
            self.a_smem_layout_kv,
            self.a_tma_smem_layout,
            self.b_smem_layout_qp,
            self.w_smem_layout_qp,
            self.epi_tile,
            SharedStorage,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        mKSN: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_bank_cnt: cute.Tensor,
        d_gate_mode: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        total_tasks: cutlass.Int32,
        kv_c1: cutlass.Int32,
        kv_c2: cutlass.Int32,
        num_kv_total: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        pdl_prologue(self.pdl)
        if d_gate_mode[0] != 0:
            self._probe_body(
                tiled_mma,
                tma_atom_a,
                mA_mkl,
                tma_atom_qp,
                mB_qp,
                tma_atom_wp,
                mW_qp,
                mKSN,
                mGuard,
                mStarts,
                mEnds,
                thresholds,
                wave_tiles,
                surv_ids,
                surv_bank_cnt,
                num_q_tokens,
                total_tasks,
                kv_c1,
                kv_c2,
                num_kv_total,
                num_kv_tokens,
                cluster_layout_vmnk,
                a_smem_layout_kv,
                a_tma_smem_layout,
                b_smem_layout_qp,
                w_smem_layout_qp,
                epi_tile,
                SharedStorage,
            )

    @cute.jit
    def _split_range(self, part, kv_c1, kv_c2, num_kv_total):
        """Return contiguous (t_lo, t_hi) for split index `part` in 0..splits-1 (all even!)."""
        t_lo = cutlass.Int32(0)
        t_hi = num_kv_total
        if cutlass.const_expr(self.splits == 2):
            if part == 0:
                t_hi = kv_c1
            else:
                t_lo = kv_c1
        elif cutlass.const_expr(self.splits == 3):
            if part == 0:
                t_hi = kv_c1
            elif part == 1:
                t_lo = kv_c1
                t_hi = kv_c2
            else:
                t_lo = kv_c2
        return t_lo, t_hi

    @cute.jit
    def _pos_block4_reg(
        self,
        tTR_rAcc,
        frag_off: cutlass.Constexpr,
        w_cache,
        w_off: cutlass.Constexpr,
        p_acc,
        zero4,
        use_int_relu: cutlass.Constexpr,
    ):
        x4 = _subview(tTR_rAcc, frag_off, 4)
        if cutlass.const_expr(self.use_relu_trick):
            if cutlass.const_expr(use_int_relu):
                a4 = integer_relu4(x4)
            else:
                a4 = indexer_add_packed_f32x2(x4, abs(x4), rnd=_RND_RN)
        else:
            a4 = cute.max(x4, zero4, propagate_nan=True)
        w4 = _subview(w_cache, w_off, 4)
        return indexer_fma_packed_f32x2(a4, w4, p_acc, rnd=_RND_RN)

    @cute.jit
    def _pos_block4_smem(
        self,
        tTR_rAcc,
        frag_off: cutlass.Constexpr,
        sW_1d,
        w_off,
        p_acc,
        zero4,
    ):
        x4 = _subview(tTR_rAcc, frag_off, 4)
        if cutlass.const_expr(self.use_relu_trick):
            a4 = indexer_add_packed_f32x2(x4, abs(x4), rnd=_RND_RN)
        else:
            a4 = cute.max(x4, zero4, propagate_nan=True)
        w4 = _subview(sW_1d, w_off, 4)
        return indexer_fma_packed_f32x2(a4, w4, p_acc, rnd=_RND_RN)

    @cute.jit
    def _finish_query_ub_smem(
        self,
        p_acc,
        tTR_rAcc,
        neg_frag_off: cutlass.Constexpr,
        sW_1d,
        neg_w_off,
        tau,
        cguard,
        eta,
        ks_q,
        kl_q,
        kv_pos,
        scale_val,
        knorm_val,
    ):
        neg4 = _subview(tTR_rAcc, neg_frag_off, 4)
        wn4 = _subview(sW_1d, neg_w_off, 4)
        neg_ded = cutlass.Float32(0.0)
        if cutlass.const_expr(self.num_neg_dirs == 1):
            # Pack slots (S-4, S-3) into p_acc[0..1] via FADD2 + FFMA2 (5 ops total!)
            if cutlass.const_expr(self.use_relu_trick):
                a01 = cute.arch.add_packed_f32x2(
                    (neg4[0], neg4[1]), (abs(neg4[0]), abs(neg4[1])), rnd=_RND_RN
                )
            else:
                a01 = (
                    max(neg4[0], cutlass.Float32(0.0)),
                    max(neg4[1], cutlass.Float32(0.0)),
                )
            p0, p1 = cute.arch.fma_packed_f32x2(
                a01, (wn4[0], wn4[1]), (p_acc[0], p_acc[1]), rnd=_RND_RN
            )
            s0, s1 = cute.arch.add_packed_f32x2(
                (p0, p1), (p_acc[2], p_acc[3]), rnd=_RND_RN
            )
            pos_sum = s0 + s1
            neg0 = neg4[2] * wn4[2] + neg4[3] * wn4[3]
            neg_ded = max(cutlass.Float32(0.0), neg0)
        elif cutlass.const_expr(self.num_neg_dirs == 2):
            s0, s1 = cute.arch.add_packed_f32x2(
                (p_acc[0], p_acc[1]), (p_acc[2], p_acc[3]), rnd=_RND_RN
            )
            pos_sum = s0 + s1
            if cutlass.const_expr(self.probe_slots != 16):
                neg0 = _weighted_hilo(neg4[0], wn4[0], neg4[1], wn4[1])
                neg1 = _weighted_hilo(neg4[2], wn4[2], neg4[3], wn4[3])
            else:
                n_prod = cute.arch.mul_packed_f32x2(
                    (neg4[0], neg4[2]), (wn4[0], wn4[2]), rnd=_RND_RN
                )
                neg0, neg1 = cute.arch.fma_packed_f32x2(
                    (neg4[1], neg4[3]), (wn4[1], wn4[3]), n_prod, rnd=_RND_RN
                )
            neg_ded = max(cutlass.Float32(0.0), max(neg0, neg1))
        else:
            # Fully branchless per-row adaptive L in {1, 2}
            s0, s1 = cute.arch.add_packed_f32x2(
                (p_acc[0], p_acc[1]), (p_acc[2], p_acc[3]), rnd=_RND_RN
            )
            pos_sum = s0 + s1
            w0_p = max(wn4[0], cutlass.Float32(0.0))
            w1_p = max(wn4[1], cutlass.Float32(0.0))
            if cutlass.const_expr(self.use_relu_trick):
                pa_add = (neg4[0] + abs(neg4[0])) * w0_p + (
                    neg4[1] + abs(neg4[1])
                ) * w1_p
            else:
                pa_add = (
                    max(neg4[0], cutlass.Float32(0.0)) * w0_p
                    + max(neg4[1], cutlass.Float32(0.0)) * w1_p
                )
            pos_sum = pos_sum + pa_add
            neg0 = -(
                neg4[0] * min(wn4[0], cutlass.Float32(0.0))
                + neg4[1] * min(wn4[1], cutlass.Float32(0.0))
            )
            neg1 = neg4[2] * wn4[2] + neg4[3] * wn4[3]
            neg_ded = max(cutlass.Float32(0.0), max(neg0, neg1))
        ub = (
            pos_sum - neg_ded + cguard * knorm_val + eta
        ) * scale_val
        keep = ~(ub < tau)
        if cutlass.const_expr(not self.union_eight):
            keep = keep & _within_length(kv_pos, ks_q, kl_q)
        return keep

    @cute.jit
    def _probe_body(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        mKSN: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_bank_cnt: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        total_tasks: cutlass.Int32,
        kv_c1: cutlass.Int32,
        kv_c2: cutlass.Int32,
        num_kv_total: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        smem = indexer_memory.SmemAllocator()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, bidz = cute.arch.block_idx()
        block_id = bidx if cutlass.const_expr(self.one_task_per_cta) else bidz

        is_math_warp = warp_idx < self.num_math_warps
        is_tma_kv_warp = warp_idx == self.num_math_warps
        is_tma_q_warp = warp_idx == self.num_math_warps + 1
        is_umma_warp = warp_idx == self.num_math_warps + 2

        storage = smem.allocate(SharedStorage)

        sKV = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_kv.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_kv.inner,
        )
        sQ_probe = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_qp.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_qp.inner,
        )
        sW_probe = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=w_smem_layout_qp,
            byte_alignment=128,
        )
        sW_probe_1d = cute.make_tensor(
            sW_probe.iterator,
            cute.make_layout((self.w_stage_stride * self.num_q_stages,)),
        )
        # 2-stage per-query metadata in SMEM (saves 20 regs/thread -> 0 B spill!)
        sQMeta_f32 = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((self.num_q_stages * self.block_q_macro, 4), stride=(4, 1)),
            byte_alignment=16,
        )
        sQMeta_i32 = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_q_stages * self.block_q_macro, 2), stride=(2, 1)),
            byte_alignment=16,
        )
        sTiles = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout(self.ratchet_max_smem_tiles),
            byte_alignment=128,
        )
        # Coalesced 64-int per-warp survivor staging ring (3-4 KiB SMEM -> 15x fewer GMEM stores!)
        sSurvBuf = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_math_warps, 64), stride=(64, 1)),
            byte_alignment=128,
        )

        n_wave_entries = wave_tiles.shape[1]
        for _ti in cutlass.range(tidx, n_wave_entries, self.threads_per_cta):
            sTiles[_ti] = cutlass.Uint16(cutlass.Uint32(wave_tiles[0, _ti]))

        if is_tma_kv_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_kv_stages):
                    cute.arch.mbarrier_init(storage.kv_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.kv_empty_mbar.data_ptr() + i, 1)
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

        if is_tma_kv_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
        elif is_tma_q_warp:
            cpasync.prefetch_descriptor(tma_atom_qp)
            cpasync.prefetch_descriptor(tma_atom_wp)

        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=14, number_of_threads=self.threads_per_cta)

        a_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, (0, 0, 0, 0), mcast_mode=2
        )
        b_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, (0, 0, 0, 0), mcast_mode=1
        )
        thr_mma = tiled_mma.get_slice(0)
        gA = cute.local_tile(mA_mkl, (self.block_kv, self.head_dim), coord=(None, None))
        sKV_tma = cute.make_tensor(
            sKV.iterator, cute.group_modes(a_tma_smem_layout.outer, 0, 2)
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), sKV_tma, cute.group_modes(gA, 0, 2)
        )

        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        gB_qp = cute.local_tile(
            mB_qp, cute.slice_(self.mma_tiler, (0, None, None)), (None, None)
        )
        tCgB_qp = thr_mma.partition_B(gB_qp)
        tBsB_qp, tBgB_qp = cpasync.tma_partition(
            tma_atom_qp,
            0,
            b_cta_layout,
            cute.group_modes(sQ_probe, 0, 3),
            cute.group_modes(tCgB_qp, 0, 3),
        )
        tBgB_qp = tBgB_qp[(None, None, 0)]

        gW_qp = cute.local_tile(mW_qp, (self.N,), coord=(None,))
        tWsW_qp, tWgW_qp = cpasync.tma_partition(
            tma_atom_wp,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sW_probe, 0, 1),
            cute.group_modes(gW_qp, 0, 1),
        )

        tCrA_kv = tiled_mma.make_fragment_A(sKV)
        tCrB_qp = tiled_mma.make_fragment_B(sQ_probe)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_shape_staged = cute.append(acc_shape, self.num_umma_stages)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)

        epi_sub_mn = (epi_tile[0], self.epi_sub_cols)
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

        start_task = total_tasks - 1 - block_id
        bank_cap = surv_ids.shape[1] // self.num_surv_banks

        # The register shares must fit the CTA allocation for this launch shape.
        if not is_math_warp:
            cute.arch.warpgroup_reg_dealloc(32 if cutlass.const_expr(self.probe_slots == 12) else 48)

        # =====================================================================
        # TMA_KV WARP (8-tile unrolled fast loop + tail)
        # =====================================================================
        if is_tma_kv_warp:
            kv_ring = cutlass.Int32(0)
            task_id = start_task
            while task_id >= 0:
                part = task_id % self.splits
                t_lo, t_hi = self._split_range(part, kv_c1, kv_c2, num_kv_total)
                t = t_lo
                while (
                    (t + self.num_kv_stages <= t_hi)
                    & ((kv_ring & self.num_kv_mask) == 0)
                    & ((kv_ring >= self.num_kv_stages) | self.stream_from_zero)
                ):
                    kv_empty_ph = ((kv_ring - self.num_kv_stages) >> self.num_kv_shift) & 1
                    for gj in cutlass.range_constexpr(self.num_kv_stages):
                        if cutlass.const_expr(self.stream_from_zero):
                            if kv_ring >= self.num_kv_stages:
                                cute.arch.mbarrier_wait(storage.kv_empty_mbar.data_ptr() + gj, kv_empty_ph)
                        else:
                            cute.arch.mbarrier_wait(storage.kv_empty_mbar.data_ptr() + gj, kv_empty_ph)
                        t_g = t + gj
                        phys_blk = (
                            cutlass.Int32(cutlass.Uint32(sTiles[t_g >> self.ratchet_kv_shift]))
                            * self.ratchet_kv_per_tile
                            + (t_g & self.ratchet_kv_mask)
                        )
                        bar_ptr = storage.kv_full_mbar.data_ptr() + gj
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_ptr, self.kv_tx_bytes
                            )
                        cute.copy(
                            tma_atom_a,
                            tAgA[(None, phys_blk, 0)],
                            tAsA[(None, gj)],
                            tma_bar_ptr=bar_ptr,
                            mcast_mask=a_mcast_mask,
                        )
                    kv_ring = kv_ring + self.num_kv_stages
                    t = t + self.num_kv_stages
                while t < t_hi:
                    kv_st = kv_ring & self.num_kv_mask
                    if kv_ring >= self.num_kv_stages:
                        kv_empty_ph = (
                            (kv_ring - self.num_kv_stages) >> self.num_kv_shift
                        ) & 1
                        cute.arch.mbarrier_wait(
                            storage.kv_empty_mbar.data_ptr() + kv_st, kv_empty_ph
                        )
                    phys_blk = (
                        cutlass.Int32(cutlass.Uint32(sTiles[t >> self.ratchet_kv_shift]))
                        * self.ratchet_kv_per_tile
                        + (t & self.ratchet_kv_mask)
                    )
                    bar_ptr = storage.kv_full_mbar.data_ptr() + kv_st
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar_ptr, self.kv_tx_bytes
                        )
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, phys_blk, 0)],
                        tAsA[(None, kv_st)],
                        tma_bar_ptr=bar_ptr,
                        mcast_mask=a_mcast_mask,
                    )
                    kv_ring = kv_ring + 1
                    t = t + 1
                task_id = cutlass.Int32(-1) if cutlass.const_expr(self.one_task_per_cta) else task_id - self.num_sms

        # =====================================================================
        # TMA_Q WARP (Also populates sQMeta_f32 / sQMeta_i32 for zero-spill Math!)
        # =====================================================================
        elif is_tma_q_warp:
            lane_q = cute.arch.lane_idx()
            q_ring = cutlass.Int32(0)
            task_id = start_task
            while task_id >= 0:
                macro_idx = task_id // self.splits
                q_st = q_ring & 1
                if q_ring >= self.num_q_stages:
                    q_empty_ph = ((q_ring - self.num_q_stages) >> 1) & 1
                    cute.arch.mbarrier_wait(
                        storage.q_empty_mbar.data_ptr() + q_st, q_empty_ph
                    )

                # Load per-query metadata into sQMeta[q_st*16 + lane_q] BEFORE signaling q_full_mbar!
                if lane_q < self.block_q_macro:
                    q_abs = macro_idx * self.block_q_macro + lane_q
                    q_row = min(q_abs, num_q_tokens - 1)
                    tau_q = thresholds[q_row]
                    if tau_q != tau_q:
                        tau_q = cutlass.Float32(float("-inf"))
                    ks_q = mStarts[q_row]
                    ke_q = mEnds[q_row]
                    kl_q = max(cutlass.Int32(0), ke_q - ks_q)
                    if q_abs >= num_q_tokens:
                        kl_q = cutlass.Int32(0)
                    mr = q_st * self.block_q_macro + lane_q
                    sQMeta_f32[mr, 0] = tau_q
                    sQMeta_f32[mr, 1] = mGuard[q_row, 0]
                    sQMeta_f32[mr, 2] = mGuard[q_row, 1]
                    sQMeta_i32[mr, 0] = ks_q
                    sQMeta_i32[mr, 1] = kl_q
                cute.arch.sync_warp()

                bar_ptr = storage.q_full_mbar.data_ptr() + q_st
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_ptr, self.qw_tx_bytes
                    )
                cute.copy(
                    tma_atom_qp,
                    tBgB_qp[(None, macro_idx)],
                    tBsB_qp[(None, q_st)],
                    tma_bar_ptr=bar_ptr,
                    mcast_mask=b_mcast_mask,
                )
                cute.copy(
                    tma_atom_wp,
                    tWgW_qp[(None, macro_idx)],
                    tWsW_qp[(None, q_st)],
                    tma_bar_ptr=bar_ptr,
                )
                q_ring = q_ring + 1
                task_id = cutlass.Int32(-1) if cutlass.const_expr(self.one_task_per_cta) else task_id - self.num_sms

        # =====================================================================
        # UMMA WARP (8-tile unrolled fast group + tail)
        # =====================================================================
        elif is_umma_warp:
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            num_k_blocks = cute.size(tCrA_kv.shape[2])

            kv_ring = cutlass.Int32(0)
            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)

            task_id = start_task
            while task_id >= 0:
                part = task_id % self.splits
                q_st = q_ring & 1
                q_ph = (q_ring >> 1) & 1
                cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr() + q_st, q_ph)

                t_lo, t_hi = self._split_range(part, kv_c1, kv_c2, num_kv_total)
                t = t_lo
                while (
                    (t + self.num_kv_stages <= t_hi)
                    & ((kv_ring & self.num_kv_mask) == 0)
                    & ((umma_ring >= 2) | self.stream_from_zero)
                ):
                    kv_ph = (kv_ring >> self.num_kv_shift) & 1
                    u_base_ph = (umma_ring - 2) >> 1
                    for gj in cutlass.range_constexpr(self.num_kv_stages):
                        u_st_c = gj & 1
                        u_empty_ph_c = (u_base_ph + (gj >> 1)) & 1
                        cute.arch.mbarrier_wait(
                            storage.kv_full_mbar.data_ptr() + gj, kv_ph
                        )
                        if cutlass.const_expr(self.stream_from_zero and gj < 2):
                            if umma_ring >= 2:
                                cute.arch.mbarrier_wait(storage.umma_empty_mbar.data_ptr() + u_st_c, u_empty_ph_c)
                        else:
                            cute.arch.mbarrier_wait(storage.umma_empty_mbar.data_ptr() + u_st_c, u_empty_ph_c)
                        acc_c = tCtAcc_base[(None, None, None, u_st_c)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(num_k_blocks):
                            cute.gemm(
                                tiled_mma,
                                acc_c,
                                tCrA_kv[None, None, kb, gj],
                                tCrB_qp[None, None, kb, q_st],
                                acc_c,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(
                                storage.kv_empty_mbar.data_ptr() + gj,
                                None,
                                self.cta_group,
                            )
                            tcgen05.commit(
                                storage.umma_full_mbar.data_ptr() + u_st_c,
                                None,
                                self.cta_group,
                            )
                    kv_ring = kv_ring + self.num_kv_stages
                    umma_ring = umma_ring + self.num_kv_stages
                    t = t + self.num_kv_stages

                while t < t_hi:
                    kv_st = kv_ring & self.num_kv_mask
                    kv_ph = (kv_ring >> self.num_kv_shift) & 1
                    u_st = umma_ring & 1

                    cute.arch.mbarrier_wait(
                        storage.kv_full_mbar.data_ptr() + kv_st, kv_ph
                    )
                    if umma_ring >= 2:
                        u_empty_ph = ((umma_ring - 2) >> 1) & 1
                        cute.arch.mbarrier_wait(
                            storage.umma_empty_mbar.data_ptr() + u_st, u_empty_ph
                        )

                    acc_s1 = tCtAcc_base[(None, None, None, u_st)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(num_k_blocks):
                        cute.gemm(
                            tiled_mma,
                            acc_s1,
                            tCrA_kv[None, None, kb, kv_st],
                            tCrB_qp[None, None, kb, q_st],
                            acc_s1,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            storage.kv_empty_mbar.data_ptr() + kv_st,
                            None,
                            self.cta_group,
                        )
                        tcgen05.commit(
                            storage.umma_full_mbar.data_ptr() + u_st,
                            None,
                            self.cta_group,
                        )

                    kv_ring = kv_ring + 1
                    umma_ring = umma_ring + 1
                    t = t + 1

                with cute.arch.elect_one():
                    tcgen05.commit(
                        storage.q_empty_mbar.data_ptr() + q_st, None, self.cta_group
                    )
                q_ring = q_ring + 1
                task_id = cutlass.Int32(-1) if cutlass.const_expr(self.one_task_per_cta) else task_id - self.num_sms

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)

        # =====================================================================
        # MATH WARP-GROUPS (ZERO ATOMICS + REGISTER w_cache + ALU/FMA DUAL-ISSUE
        # + COALESCED 128B SURVIVOR STAGING RING!)
        # =====================================================================
        elif is_math_warp:
            cute.arch.warpgroup_reg_alloc(self.math_registers)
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

            # Register-cached positive weights (32 floats for S=16, 64 floats for S=20 -> 0 B spill!)
            w_cache = cute.make_rmem_tensor((self.rows_per_wg * self.pos_cache_per_q,), cutlass.Float32)
            tau_reg = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Float32)
            cguard_reg = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Float32)
            eta_reg = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Float32)
            zero4 = cute.full((4,), 0.0, dtype=cutlass.Float32)

            mKSN_1d = cute.make_tensor(
                mKSN.iterator, cute.make_layout((mKSN.shape[0] * 2,))
            )
            wg_cols = self.probe_slots * self.rows_per_wg

            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)

            task_id = start_task
            while task_id >= 0:
                macro_idx = task_id // self.splits
                part = task_id % self.splits
                q_st = q_ring & 1
                q_ph = (q_ring >> 1) & 1
                cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr() + q_st, q_ph)

                sg_id = macro_idx * self.num_subgroups + wg * self.groups_per_wg
                if cutlass.const_expr(self.union_eight):
                    sg_id = macro_idx * 4 + wg
                w_base_wg = q_st * self.w_stage_stride + wg * wg_cols
                qm_base = q_st * self.block_q_macro + wg * self.rows_per_wg
                if cutlass.const_expr(self.union_eight or self.slot_major):
                    # The exact scorer retains row-specific visibility. The union interval
                    # lets Probe test one enclosing range for this query group.
                    first = cutlass.Int32(2147483647)
                    last = cutlass.Int32(0)
                    for qr in cutlass.range_constexpr(self.rows_per_wg):
                        st = sQMeta_i32[qm_base + qr,0]
                        ln = sQMeta_i32[qm_base + qr,1]
                        if ln > 0:
                            first = min(first,st)
                            last = max(last,st+ln)
                    extent = max(cutlass.Int32(0),last-first)
                if cutlass.const_expr(self.probe_slots >= 16):
                    for q_off in cutlass.range_constexpr(self.rows_per_wg):
                        tau_reg[q_off] = sQMeta_f32[qm_base + q_off, 0]
                        cguard_reg[q_off] = sQMeta_f32[qm_base + q_off, 1]
                        eta_reg[q_off] = sQMeta_f32[qm_base + q_off, 2]
                        if cutlass.const_expr(self.slot_major):
                            for slot in cutlass.range_constexpr(self.pos_cache_per_q):
                                w_cache[4 * slot + q_off] = sW_probe_1d[w_base_wg + 4 * slot + q_off]
                        elif cutlass.const_expr(self.probe_slots <= 20):
                            for h in cutlass.range_constexpr(self.pos_cache_per_q):
                                w_val = sW_probe_1d[w_base_wg + q_off * self.probe_slots + h]
                                if cutlass.const_expr(self.use_relu_trick and h < 4 and (self.probe_slots != 16 or q_off == 0 or q_off == 2)):
                                    w_val = w_val * cutlass.Float32(2.0)
                                w_cache[q_off * self.pos_cache_per_q + h] = w_val

                bank_id = part * 4 + local_warp
                bank_base = bank_id * bank_cap
                if cutlass.const_expr(self.probe_slots < 16):
                    subgroup_cursors = cute.make_rmem_tensor((self.groups_per_wg,), cutlass.Int32)
                    subgroup_cursors.fill(0)
                buf_head = cutlass.Int32(0)
                buf_tail = cutlass.Int32(0)

                t_lo, t_hi = self._split_range(part, kv_c1, kv_c2, num_kv_total)

                t = t_lo
                while t < t_hi:
                    for u_st in cutlass.range_constexpr(2):
                        t_cur = t + u_st
                        u_ph = (umma_ring >> 1) & 1

                        kv_pos = (
                            cutlass.Int32(
                                cutlass.Uint32(sTiles[t_cur >> self.ratchet_kv_shift])
                            )
                            * self.ratchet_kv_per_tile
                            + (t_cur & self.ratchet_kv_mask)
                        ) * 128 + m_coord
                        kv_clamped = min(kv_pos, num_kv_tokens - 1)
                        ksn2 = _subview(mKSN_1d, kv_clamped * 2, 2)
                        scale_val = ksn2[0]
                        knorm_val = ksn2[1]

                        cute.arch.mbarrier_wait(
                            storage.umma_full_mbar.data_ptr() + u_st, u_ph
                        )
                        tTR_cur = tTR_slot0 if cutlass.const_expr(u_st == 0) else tTR_slot1

                        surv_g = cutlass.Boolean(False)
                        if cutlass.const_expr(self.probe_slots < 16):
                            for group in cutlass.range_constexpr(self.groups_per_wg):
                                keep = cutlass.Boolean(False)
                                p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                                for sub in cutlass.range_constexpr((4 * self.probe_slots // self.epi_sub_cols)):
                                    frag = (wg * self.groups_per_wg + group) * ((4 * self.probe_slots // self.epi_sub_cols)) + sub
                                    cute.copy(tiled_copy_ref, tTR_cur[(None, None, None, 0, frag)], tTR_rAcc)
                                    cute.arch.fence_view_async_tmem_load()
                                    if cutlass.const_expr(group == self.groups_per_wg - 1 and sub == (4 * self.probe_slots // self.epi_sub_cols) - 1):
                                        cute.arch.mbarrier_arrive(storage.umma_empty_mbar.data_ptr() + u_st)
                                    for off in cutlass.range_constexpr(0, self.epi_sub_cols, 4):
                                        row = group * 4 + (sub * self.epi_sub_cols + off) // self.probe_slots
                                        slot = (sub * self.epi_sub_cols + off) % self.probe_slots
                                        if cutlass.const_expr((sub * self.epi_sub_cols + off) % self.probe_slots == 0):
                                            p_acc = self._pos_block4_smem(
                                                tTR_rAcc, off, sW_probe_1d, w_base_wg + row * self.probe_slots,
                                                cute.full((4,), 0.0, dtype=cutlass.Float32), zero4)
                                        elif cutlass.const_expr((sub * self.epi_sub_cols + off) % self.probe_slots < self.probe_slots - 4):
                                            p_acc = self._pos_block4_smem(
                                                tTR_rAcc, off, sW_probe_1d, w_base_wg + row * self.probe_slots + slot,
                                                p_acc, zero4)
                                        else:
                                            keep = keep | self._finish_query_ub_smem(
                                                p_acc, tTR_rAcc, off, sW_probe_1d,
                                                w_base_wg + row * self.probe_slots + slot,
                                                sQMeta_f32[qm_base + row, 0], sQMeta_f32[qm_base + row, 1],
                                                sQMeta_f32[qm_base + row, 2],
                                                sQMeta_i32[qm_base + row, 0], sQMeta_i32[qm_base + row, 1],
                                                kv_pos, scale_val, knorm_val)
                                if cutlass.const_expr(self.union_eight):
                                    surv_g = surv_g | keep
                                else:
                                    mask = cute.arch.vote_ballot_sync(keep)
                                    start = subgroup_cursors[group]
                                    offset = cutlass.Int32(cute.arch.popc(mask & ((cutlass.Uint32(1) << lane) - 1)))
                                    if keep & (start + offset < bank_cap):
                                        surv_ids[sg_id + group, bank_base + start + offset] = kv_pos
                                    subgroup_cursors[group] = start + cutlass.Int32(cute.arch.popc(mask))
                            if cutlass.const_expr(self.union_eight):
                                surv_g = surv_g & _within_length(kv_pos,first,extent)
                                mask = cute.arch.vote_ballot_sync(surv_g)
                                start = subgroup_cursors[0]
                                offset = cutlass.Int32(cute.arch.popc(mask & ((cutlass.Uint32(1) << lane) - 1)))
                                if surv_g & (start + offset < bank_cap):
                                    surv_ids[sg_id, bank_base + start + offset] = kv_pos
                                subgroup_cursors[0] = start + cutlass.Int32(cute.arch.popc(mask))
                        elif cutlass.const_expr(self.slot_major):
                            # Each accumulator lane represents one query in the four-row group.
                            acc_even = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            acc_odd = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            negative = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            for block in cutlass.range_constexpr(2):
                                cute.copy(tiled_copy_ref, tTR_cur[(None,None,None,0,wg*2+block)], tTR_rAcc)
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(block == 1):
                                    cute.arch.mbarrier_arrive(storage.umma_empty_mbar.data_ptr() + u_st)
                                for off in cutlass.range_constexpr(8):
                                    if cutlass.const_expr(8*block+off < 16-2*self.num_neg_dirs):
                                        x = _subview(tTR_rAcc, 4*off, 4)
                                        if cutlass.const_expr(self.use_relu_trick):
                                            relu = indexer_add_packed_f32x2(x, abs(x), rnd=_RND_RN)
                                        else:
                                            relu = cute.max(x,zero4,propagate_nan=True)
                                        if cutlass.const_expr(8*block+off < self.pos_cache_per_q):
                                            weight = _subview(w_cache,4*off,4)
                                        else:
                                            weight = _subview(sW_probe_1d,w_base_wg+32*block+4*off,4)
                                        if cutlass.const_expr(off % 2 == 0):
                                            acc_even = indexer_fma_packed_f32x2(relu,weight,acc_even,rnd=_RND_RN)
                                        else:
                                            acc_odd = indexer_fma_packed_f32x2(relu,weight,acc_odd,rnd=_RND_RN)
                                if cutlass.const_expr(block == 1):
                                    for direction in cutlass.range_constexpr(self.num_neg_dirs):
                                        ix = 4*(8-2*self.num_neg_dirs+direction*2)
                                        hi = _subview(tTR_rAcc,ix,4)
                                        lo = _subview(tTR_rAcc,ix+4,4)
                                        whi = _subview(sW_probe_1d,w_base_wg+32+ix,4)
                                        wlo = _subview(sW_probe_1d,w_base_wg+36+ix,4)
                                        v = indexer_fma_packed_f32x2(lo,wlo,hi*whi,rnd=_RND_RN)
                                        negative = cute.max(negative,v,propagate_nan=True)
                            pos = indexer_add_packed_f32x2(acc_even,acc_odd,rnd=_RND_RN)
                            delta = indexer_add_packed_f32x2(pos,-negative,rnd=_RND_RN)
                            norm4 = cute.full((4,),knorm_val,dtype=cutlass.Float32)
                            score = indexer_fma_packed_f32x2(cguard_reg.load(),norm4,delta,rnd=_RND_RN)
                            upper = indexer_add_packed_f32x2(score,eta_reg.load(),rnd=_RND_RN) * scale_val
                            for row in cutlass.range_constexpr(4):
                                surv_g = surv_g | (~(upper[row] < tau_reg[row]))
                            surv_g = surv_g & _within_length(kv_pos, first, extent)
                        elif cutlass.const_expr(self.probe_slots == 16):
                            for q_off in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_ref,
                                    tTR_cur[(None, None, None, 0, wg * 4 + q_off)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(q_off == 3):
                                    cute.arch.mbarrier_arrive(
                                        storage.umma_empty_mbar.data_ptr() + u_st
                                    )
                                wc_base = q_off * 8
                                p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                                p_acc = self._pos_block4_reg(tTR_rAcc, 0, w_cache, wc_base + 0, p_acc, zero4, (q_off == 0 or q_off == 2))
                                p_acc = self._pos_block4_reg(tTR_rAcc, 4, w_cache, wc_base + 4, p_acc, zero4, False)
                                p_acc = self._pos_block4_smem(tTR_rAcc, 8, sW_probe_1d, w_base_wg + q_off * 16 + 8, p_acc, zero4)
                                surv_g = surv_g | self._finish_query_ub_smem(
                                    p_acc, tTR_rAcc, 12, sW_probe_1d, w_base_wg + q_off * 16 + 12,
                                    tau_reg[q_off], cguard_reg[q_off], eta_reg[q_off],
                                    sQMeta_i32[qm_base + q_off, 0],
                                    sQMeta_i32[qm_base + q_off, 1],
                                    kv_pos, scale_val, knorm_val,
                                )
                        elif cutlass.const_expr(self.probe_slots == 20):
                            # Sub 0: Q0[0..15]
                            cute.copy(tiled_copy_ref, tTR_cur[(None, None, None, 0, wg * 5 + 0)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 0, w_cache, 0, p_acc, zero4, True)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 4, w_cache, 4, p_acc, zero4, False)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 8, w_cache, 8, p_acc, zero4, False)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 12, w_cache, 12, p_acc, zero4, False)

                            # Sub 1: Q0[16..19] + Q1[0..11]
                            cute.copy(tiled_copy_ref, tTR_cur[(None, None, None, 0, wg * 5 + 1)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            surv_g = surv_g | self._finish_query_ub_smem(
                                p_acc, tTR_rAcc, 0, sW_probe_1d, w_base_wg + 16,
                                tau_reg[0], cguard_reg[0], eta_reg[0],
                                sQMeta_i32[qm_base + 0, 0], sQMeta_i32[qm_base + 0, 1],
                                kv_pos, scale_val, knorm_val,
                            )
                            p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 4, w_cache, 16, p_acc, zero4, True)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 8, w_cache, 20, p_acc, zero4, False)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 12, w_cache, 24, p_acc, zero4, False)

                            # Sub 2: Q1[12..19] + Q2[0..7]
                            cute.copy(tiled_copy_ref, tTR_cur[(None, None, None, 0, wg * 5 + 2)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            p_acc = self._pos_block4_reg(tTR_rAcc, 0, w_cache, 28, p_acc, zero4, False)
                            surv_g = surv_g | self._finish_query_ub_smem(
                                p_acc, tTR_rAcc, 4, sW_probe_1d, w_base_wg + 36,
                                tau_reg[1], cguard_reg[1], eta_reg[1],
                                sQMeta_i32[qm_base + 1, 0], sQMeta_i32[qm_base + 1, 1],
                                kv_pos, scale_val, knorm_val,
                            )
                            p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 8, w_cache, 32, p_acc, zero4, True)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 12, w_cache, 36, p_acc, zero4, False)

                            # Sub 3: Q2[8..19] + Q3[0..3]
                            cute.copy(tiled_copy_ref, tTR_cur[(None, None, None, 0, wg * 5 + 3)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            p_acc = self._pos_block4_reg(tTR_rAcc, 0, w_cache, 40, p_acc, zero4, False)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 4, w_cache, 44, p_acc, zero4, False)
                            surv_g = surv_g | self._finish_query_ub_smem(
                                p_acc, tTR_rAcc, 8, sW_probe_1d, w_base_wg + 56,
                                tau_reg[2], cguard_reg[2], eta_reg[2],
                                sQMeta_i32[qm_base + 2, 0], sQMeta_i32[qm_base + 2, 1],
                                kv_pos, scale_val, knorm_val,
                            )
                            p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 12, w_cache, 48, p_acc, zero4, True)

                            # Sub 4: Q3[4..19] + immediate umma_empty_mbar release!
                            cute.copy(tiled_copy_ref, tTR_cur[(None, None, None, 0, wg * 5 + 4)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            cute.arch.mbarrier_arrive(
                                storage.umma_empty_mbar.data_ptr() + u_st
                            )
                            p_acc = self._pos_block4_reg(tTR_rAcc, 0, w_cache, 52, p_acc, zero4, False)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 4, w_cache, 56, p_acc, zero4, False)
                            p_acc = self._pos_block4_reg(tTR_rAcc, 8, w_cache, 60, p_acc, zero4, False)
                            surv_g = surv_g | self._finish_query_ub_smem(
                                p_acc, tTR_rAcc, 12, sW_probe_1d, w_base_wg + 76,
                                tau_reg[3], cguard_reg[3], eta_reg[3],
                                sQMeta_i32[qm_base + 3, 0], sQMeta_i32[qm_base + 3, 1],
                                kv_pos, scale_val, knorm_val,
                            )
                        elif cutlass.const_expr(self.probe_slots == 32):
                            # Fast S=32 path: 1 x tcgen05.ld.x32 per query row (4 TMEM loads total, 2x fewer fences!)
                            for q_off in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_ref,
                                    tTR_cur[(None, None, None, 0, wg * 4 + q_off)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(q_off == 3):
                                    cute.arch.mbarrier_arrive(
                                        storage.umma_empty_mbar.data_ptr() + u_st
                                    )
                                qb = w_base_wg + q_off * 32
                                p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                                for off in cutlass.range_constexpr(0, 28, 4):
                                    p_acc = self._pos_block4_smem(
                                        tTR_rAcc, off, sW_probe_1d, qb + off, p_acc, zero4
                                    )
                                surv_g = surv_g | self._finish_query_ub_smem(
                                    p_acc, tTR_rAcc, 28, sW_probe_1d, qb + 28,
                                    tau_reg[q_off], cguard_reg[q_off], eta_reg[q_off],
                                    sQMeta_i32[qm_base + q_off, 0],
                                    sQMeta_i32[qm_base + q_off, 1],
                                    kv_pos, scale_val, knorm_val,
                                )
                        else:
                            # Phase 4A wider H64 widths: S in (24, 28), 4*S % 16 == 0, S % 4 == 0
                            n_subs = (4 * self.probe_slots) // self.epi_sub_cols
                            p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            for sub in cutlass.range_constexpr(n_subs):
                                cute.copy(
                                    tiled_copy_ref,
                                    tTR_cur[(None, None, None, 0, wg * n_subs + sub)],
                                    tTR_rAcc,
                                )
                                cute.arch.fence_view_async_tmem_load()
                                if cutlass.const_expr(sub == n_subs - 1):
                                    cute.arch.mbarrier_arrive(
                                        storage.umma_empty_mbar.data_ptr() + u_st
                                    )
                                for off in cutlass.range_constexpr(0, self.epi_sub_cols, 4):
                                    col_abs = sub * self.epi_sub_cols + off
                                    q_off = col_abs // self.probe_slots
                                    slot = col_abs % self.probe_slots
                                    if cutlass.const_expr(slot == 0):
                                        p_acc = self._pos_block4_smem(
                                            tTR_rAcc, off, sW_probe_1d,
                                            w_base_wg + q_off * self.probe_slots,
                                            cute.full((4,), 0.0, dtype=cutlass.Float32), zero4,
                                        )
                                    elif cutlass.const_expr(slot < self.probe_slots - 4):
                                        p_acc = self._pos_block4_smem(
                                            tTR_rAcc, off, sW_probe_1d,
                                            w_base_wg + q_off * self.probe_slots + slot,
                                            p_acc, zero4,
                                        )
                                    else:
                                        surv_g = surv_g | self._finish_query_ub_smem(
                                            p_acc, tTR_rAcc, off, sW_probe_1d,
                                            w_base_wg + q_off * self.probe_slots + slot,
                                            tau_reg[q_off], cguard_reg[q_off], eta_reg[q_off],
                                            sQMeta_i32[qm_base + q_off, 0],
                                            sQMeta_i32[qm_base + q_off, 1],
                                            kv_pos, scale_val, knorm_val,
                                        )

                        if cutlass.const_expr(self.probe_slots >= 16):
                            w_mask = cute.arch.vote_ballot_sync(surv_g)
                            if w_mask != 0:
                                w_cnt = cutlass.Int32(cute.arch.popc(w_mask))
                                lane_off = cutlass.Int32(
                                    cute.arch.popc(w_mask & ((cutlass.Uint32(1) << lane) - 1))
                                )
                                if surv_g:
                                    sSurvBuf[warp_idx, (buf_tail + lane_off) & 63] = kv_pos
                                buf_tail = buf_tail + w_cnt
                                if buf_tail - buf_head >= 32:
                                    cute.arch.sync_warp()
                                    g_slot = buf_head + lane
                                    if g_slot < bank_cap:
                                        surv_ids[sg_id, bank_base + g_slot] = sSurvBuf[
                                            warp_idx, g_slot & 63
                                        ]
                                    buf_head = buf_head + 32

                        umma_ring = umma_ring + 1
                    t = t + 2

                if cutlass.const_expr(self.probe_slots < 16):
                    if lane == 0:
                        for group in cutlass.range_constexpr(1 if cutlass.const_expr(self.union_eight) else self.groups_per_wg):
                            surv_bank_cnt[sg_id + group, bank_id] = subgroup_cursors[group]
                else:
                    # Flush final < 32 staged survivors once per wave
                    rem = buf_tail - buf_head
                    if rem > 0:
                        cute.arch.sync_warp()
                        if lane < rem:
                            g_slot = buf_head + lane
                            if g_slot < bank_cap:
                                surv_ids[sg_id, bank_base + g_slot] = sSurvBuf[
                                    warp_idx, g_slot & 63
                                ]

                    if lane == 0:
                        surv_bank_cnt[sg_id, bank_id] = buf_tail

                cute.arch.mbarrier_arrive(storage.q_empty_mbar.data_ptr() + q_st)
                q_ring = q_ring + 1
                task_id = cutlass.Int32(-1) if cutlass.const_expr(self.one_task_per_cta) else task_id - self.num_sms

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@functools.lru_cache(maxsize=64)
def compile_fp8_probe_filter(
    *,
    probe_slots: int,
    max_smem_tiles: int,
    sms: int,
    num_neg_dirs: int = 2,
    splits: int = 3,
    use_relu_trick: bool = True,
    pdl: bool = True,
    tile_mult: int = 8,
    maxrregcount: int = 0,
    num_heads: int = 64,
    union_eight: bool = False,
    slot_major: bool = False,
):
    """Compile and cache Pass-1 Zero-Atomic, Zero-Spill Streaming Probe Filter via TVM-FFI."""
    kernel_obj = FP8ProbeFilterKernel(
        num_heads=num_heads, union_eight=union_eight, slot_major=slot_major,
        probe_slots=probe_slots,
        num_neg_dirs=num_neg_dirs,
        head_dim=128,
        num_sms=sms,
        splits=splits,
        use_relu_trick=use_relu_trick,
        ratchet_max_smem_tiles=max_smem_tiles,
        ratchet_tile_mult=tile_mult,
        pdl=pdl,
    )

    kv_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 128), stride_order=(1, 0), assumed_align=16
    )
    ksn_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), 2), stride_order=(1, 0), assumed_align=16
    )
    qp_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 128), stride_order=(1, 0), assumed_align=16
    )
    wp_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    guard_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), 2), stride_order=(1, 0), assumed_align=16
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
    tiles_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1, cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_ids_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=16
    )
    surv_bank_cnt_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), 12), stride_order=(1, 0), assumed_align=16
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
        ksn_t,
        qp_t,
        wp_t,
        guard_t,
        starts_t,
        ends_t,
        thresh_t,
        tiles_t,
        surv_ids_t,
        surv_bank_cnt_t,
        gate_t,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=compile_opts,
    )
