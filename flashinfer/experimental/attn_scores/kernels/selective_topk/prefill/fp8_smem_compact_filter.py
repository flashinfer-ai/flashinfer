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
"""Milestone M2a-v2: High-Throughput Zero-Spill SM100 SMEM-Compact K2 Kernel (FP8 H64, S=16).

Key SM100 microarchitectural optimizations over v1:
  1. Zero register spills (< 80 live regs << 112 warpgroup_reg_alloc):
       - Eliminates w_probe_reg[64] -> vectorized 128-bit warp-broadcast LDS from sW_probe.
       - Eliminates tau/cguard/eta/kstart/kend[4] regs -> 384B sQMeta SMEM (also removes
         all GMEM threshold/bound loads from Stage-2 epilogue!).
       - Uses epi_sub_mn=(128, 16) (tcgen05.ld.x16 -> 16 regs vs 32 regs, natural 1-query
         width for Stage 1 and 4 subtiles for Stage 2).
       - Deduplicates Stage-2 drain & tail epilogue into a single helper.
  2. Unrolled-by-2 Stage-1 loop (compile-time st in {0, 1} + hoisted TMEM partitions).
  3. Fast-path decoupling (~80-90% of tiles):
       - Early s1_empty_mbar release BEFORE SMEM compaction copy so UMMA runs tile t+2
         in parallel with surviving-key compaction.
       - Zero fence.proxy.async.shared::cta on non-flushing tiles (issued only on flush/tail).
  4. Pipelined 2-stage sQ_full / sW_full SMEM cache with background TMA_Q prefetch:
       - Background prefetch of Q_full[macro*4 + 0] immediately after Q_probe loads.
       - Overlaps next flushing subgroup's Q_full TMA prefetch with current Stage-2 UMMA +
         Math WG epilogue, cutting Stage-2 flush latency by > 2.5x.
"""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from .. import memory as indexer_memory
from .. import tensor_utils as indexer_tensor_utils
from ..packed import add_packed_f32x2 as indexer_add_packed_f32x2
from ..packed import fma_packed_f32x2 as indexer_fma_packed_f32x2
from ..pdl import pdl_prologue
from .fp8_safe_filter import publish_bank
from .subset_barrier import subset_barrier

_RND_RN = "rn"


# ---------------------------------------------------------------------------
# Low-Level SM100 PTX Helpers
# ---------------------------------------------------------------------------


@dsl_user_op
def _ptx_inst(code, constraints, operands=(), dtype=None, *, loc=None, ip=None):
    res = llvm.inline_asm(
        None if dtype is None else dtype.mlir_type,
        [x.ir_value(loc=loc, ip=ip) for x in operands],
        code,
        constraints,
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    if dtype is not None:
        return dtype(res)


@cute.jit
def _copy_smem_16b(dst_addr: cutlass.Int32, src_addr: cutlass.Int32) -> None:
    """Copy one 16-byte SW128 swizzle atom inside shared memory (128-bit shared load and store)."""
    _ptx_inst(
        "{ .reg .b32 r0, r1, r2, r3; "
        "ld.shared.v4.b32 {r0, r1, r2, r3}, [$1]; "
        "st.shared.v4.b32 [$0], {r0, r1, r2, r3}; }",
        "r,r,~{memory}",
        (dst_addr, src_addr),
    )


@cute.jit
def _fence_proxy_async_shared() -> None:
    """Order generic st.shared writes to sK_packed before tcgen05.mma async SMEM reads."""
    _ptx_inst("fence.proxy.async.shared::cta;", "~{memory}")


def _subview(tensor, offset, count):
    return cute.make_tensor(tensor.iterator + offset, cute.make_layout(count)).load()


class FP8SmemCompactMQALogitsKernel:
    """Single-Pass Blackwell SM100 SMEM-Compact K2 Persistent Kernel (FP8 H64, S=16, G=4x4q)."""

    def __init__(
        self,
        num_heads: int = 64,
        probe_slots: int = 16,
        head_dim: int = 128,
        num_sms: int = 148,
        use_relu_trick: bool = True,
        weights_prepared: bool = False,
        ratchet_max_smem_tiles: int = 1024,
        ratchet_init_cursor: int = 512,
        ratchet_strict_gt: bool = True,
        ratchet_tile_mult: int = 8,
        ratchet_resume_cursor: bool = False,
        capacity: int = 18440,
        pdl: bool = True,
    ):
        assert num_heads == 64, "M2a targets FP8 H64 first"
        assert probe_slots == 16, "M2a targets S=16 (umma_n=256, G=4x4q)"
        assert head_dim == 128
        assert ratchet_tile_mult in (1, 8)
        assert ratchet_max_smem_tiles > 0

        self.num_heads = num_heads
        self.probe_slots = probe_slots
        self.m_raw = probe_slots - 5  # 11 raw positive + 1 merged u + 4 neg (2x hi+lo)
        self.head_dim = head_dim
        self.block_kv = 128
        self.N = 256  # Both Stage 1 (16q x 16s) and Stage 2 (4q x 64h) use N = 256!
        self.block_q_macro = 16  # 4 subgroups x 4 queries
        self.num_subgroups = 4
        self.num_sms = num_sms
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

        # SMEM budget (< 228 KiB B200 SM100 limit):
        #   With 3 KV stages (48 KiB) + 4 packed subgroups (64 KiB) + sQ_probe (32 KiB)
        #   + 2 sQ_full stages (64 KiB) + metadata/tiles (<= 11 KiB) = ~219 KiB < 228 KiB!
        #   (Fall back to 1 sQ_full stage only if sTiles > 4 KiB.)
        self.num_kv_stages = 3
        self.num_qf_stages = 2 if self.ratchet_max_smem_tiles <= 2048 else 1
        self.num_umma_stages = 2  # 2 x 256 = 512 TMEM columns (100% of SM100 TMEM)

        self.num_math_threads = 512  # 4 Math WGs (16 warps)
        self.threads_per_cta = 640   # + 1 Producer WG (TMA_KV, TMA_Q, UMMA, idle)
        self.num_math_warps = 16
        self.num_epi_subtiles = 4    # 64 TMEM cols per WG = 4 x tcgen05.ld.x16 (16 regs!)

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
        self.a_smem_layout_pack = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, a_dtype, self.num_subgroups
        )
        self.b_smem_layout_qp = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, 1
        )
        self.b_smem_layout_qf = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, self.num_qf_stages
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        self.num_tmem_alloc_cols = indexer_memory.get_num_tmem_alloc_cols(tCtAcc_fake)
        self.num_tmem_alloc_cols_total = self.num_tmem_alloc_cols * self.num_umma_stages
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,          # [N, 128] uint8/FP8
        kv_scales: cute.Tensor,   # [N] float32
        kv_norms: cute.Tensor,    # [N] float32 (outward-rounded ||k_x||_2)
        q_full: cute.Tensor,      # [M * 64, 128] uint8/FP8
        w_full: cute.Tensor,      # [M * 64] float32 (0.5*w if weights_prepared else raw w)
        q_probe: cute.Tensor,     # [M * 16, 128] uint8/FP8
        w_probe: cute.Tensor,     # [M * 16] float32 (0.5*w on pos slots if use_relu_trick)
        guard: cute.Tensor,       # [M, 2] float32 ([c_guard, eta_guard])
        starts: cute.Tensor,      # [M] int32
        ends: cute.Tensor,        # [M] int32
        thresholds: cute.Tensor,  # [>= M] float32
        counts: cute.Tensor,      # [M] int32
        candidates: cute.Tensor,  # [M, cols_filt] int64
        wave_tiles: cute.Tensor,  # [1, num_wave_tiles] int32
        d_gate_mode: cute.Tensor, # [1] int32 (0 => early exit; !=0 => run SMEM-Compact)
        num_q_tokens: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kv_fp8 = cute.recast_tensor(kv, cutlass.Float8E4M3FN)
        qf_fp8 = cute.recast_tensor(q_full, cutlass.Float8E4M3FN)
        qp_fp8 = cute.recast_tensor(q_probe, cutlass.Float8E4M3FN)

        a_dtype = kv_fp8.element_type
        b_dtype = qf_fp8.element_type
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
        tma_atom_qf, tma_tensor_qf = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, qf_fp8, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )

        self.w_smem_layout_qp = cute.make_layout((self.N, 1), stride=(1, self.N))
        self.w_smem_layout_qf = cute.make_layout(
            (self.N, self.num_qf_stages), stride=(1, self.N)
        )
        w_smem_per_stage = cute.select(self.w_smem_layout_qp, mode=[0])
        tma_atom_wp, tma_tensor_wp = cpasync.make_tiled_tma_atom(
            tma_load_op, w_probe, w_smem_per_stage, self.w_smem_layout_qp.shape[:1]
        )
        tma_atom_wf, tma_tensor_wf = cpasync.make_tiled_tma_atom(
            tma_load_op, w_full, w_smem_per_stage, self.w_smem_layout_qf.shape[:1]
        )

        self.kv_tx_bytes = self.block_kv * self.head_dim  # 16,384 B
        self.qw_tx_bytes = cute.size_in_bytes(b_dtype, b_smem_layout) + self.N * 4  # 33,792 B

        num_macro_blocks = (num_q_tokens + self.block_q_macro - 1) // self.block_q_macro
        num_ctas = min(num_macro_blocks, self.num_sms)

        @cute.struct
        class SharedStorage:
            kv_full_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_empty_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            s1_full_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            s1_empty_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            s2_full_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            s2_empty_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmaq_req_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmaq_done_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            qp_ready_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tail_req_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_qp,
            tma_tensor_qp,
            tma_atom_qf,
            tma_tensor_qf,
            tma_atom_wp,
            tma_tensor_wp,
            tma_atom_wf,
            tma_tensor_wf,
            kv_scales,
            kv_norms,
            guard,
            starts,
            ends,
            thresholds,
            counts,
            candidates,
            wave_tiles,
            d_gate_mode,
            num_q_tokens,
            num_macro_blocks,
            num_kv_tokens,
            self.cluster_layout_vmnk,
            self.a_smem_layout_kv,
            self.a_smem_layout_pack,
            self.a_tma_smem_layout,
            self.b_smem_layout_qp,
            self.b_smem_layout_qf,
            self.w_smem_layout_qp,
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
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_qf: cute.CopyAtom,
        mB_qf: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        tma_atom_wf: cute.CopyAtom,
        mW_qf: cute.Tensor,
        mS_raw: cute.Tensor,
        mKNorm: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        wave_tiles: cute.Tensor,
        d_gate_mode: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_macro_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_smem_layout_pack: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        b_smem_layout_qf: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        w_smem_layout_qf: cute.Layout,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        pdl_prologue(self.pdl)

        # Device-side runtime auto-bypass (0 host sync, CUDA Graph compatible, no early return!)
        if d_gate_mode[0] != 0:
            self._compact_body(
                tiled_mma,
                tma_atom_a,
                mA_mkl,
                tma_atom_qp,
                mB_qp,
                tma_atom_qf,
                mB_qf,
                tma_atom_wp,
                mW_qp,
                tma_atom_wf,
                mW_qf,
                mS_raw,
                mKNorm,
                mGuard,
                mStarts,
                mEnds,
                thresholds,
                counts,
                candidates,
                wave_tiles,
                num_q_tokens,
                num_macro_blocks,
                num_kv_tokens,
                cluster_layout_vmnk,
                a_smem_layout_kv,
                a_smem_layout_pack,
                a_tma_smem_layout,
                b_smem_layout_qp,
                b_smem_layout_qf,
                w_smem_layout_qp,
                w_smem_layout_qf,
                epi_tile,
                SharedStorage,
            )

    @cute.jit
    def _stage2_epilogue_subgroup(
        self,
        tTR_s2,
        tiled_copy_ref,
        tTR_rAcc,
        sW_full_1d,
        sQMeta_f32,
        sQMeta_i32,
        sMeta_id,
        sMeta_scale,
        sBankCursors,
        s2_empty_mbar_ptr,
        candidates,
        num_q_tokens,
        macro_q_base,
        g: cutlass.Constexpr,
        wg,
        local_warp,
        lane,
        m_coord,
        q_slot,
        bank_span,
        zero4,
        half4,
    ):
        """Exact 4-chain FP32 H64 Stage-2 epilogue shared by drain & tail flush."""
        q_local = g * 4 + wg
        outrow_s2 = macro_q_base + q_local
        tau_s2 = sQMeta_f32[q_local, 0]
        ks_s2 = sQMeta_i32[q_local, 0]
        ke_s2 = sQMeta_i32[q_local, 1]
        kv_pos_s2 = sMeta_id[g, m_coord]
        sc_s2 = sMeta_scale[g, m_coord]

        s_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
        w_slot_base = q_slot * self.N + wg * 64
        for sub_i in cutlass.range_constexpr(4):
            cute.copy(
                tiled_copy_ref,
                tTR_s2[(None, None, None, 0, wg * 4 + sub_i)],
                tTR_rAcc,
            )
            cute.arch.fence_view_async_tmem_load()
            for h_off in cutlass.range_constexpr(0, 16, 4):
                x4 = _subview(tTR_rAcc, h_off, 4)
                if cutlass.const_expr(self.use_relu_trick):
                    a4 = indexer_add_packed_f32x2(x4, abs(x4), rnd=_RND_RN)
                else:
                    a4 = cute.max(x4, zero4, propagate_nan=True)
                w4 = _subview(sW_full_1d, w_slot_base + sub_i * 16 + h_off, 4)
                if cutlass.const_expr(self.use_relu_trick and not self.weights_prepared):
                    w4 = w4 * half4
                s_acc = indexer_fma_packed_f32x2(a4, w4, s_acc, rnd=_RND_RN)
        score_s2 = (s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3]) * sc_s2

        # Release TMEM[st] and sW_full[q_slot] BEFORE bank publishing so UMMA resumes immediately!
        cute.arch.mbarrier_arrive(s2_empty_mbar_ptr)

        if outrow_s2 < num_q_tokens:
            valid_s2 = (kv_pos_s2 >= 0) & (kv_pos_s2 >= ks_s2) & (kv_pos_s2 < ke_s2)
            cur_slot = q_local * 4 + local_warp
            cur_s2 = sBankCursors[cur_slot]
            bank_rows_s2 = cute.make_tensor(
                candidates.iterator
                + cutlass.Int64(outrow_s2) * candidates.stride[0]
                + 8
                + local_warp * bank_span,
                cute.make_layout((1, bank_span), stride=(bank_span, 1)),
            )
            cur_s2 = publish_bank(
                score_s2,
                valid_s2,
                tau_s2,
                0,
                kv_pos_s2,
                cur_s2,
                bank_rows_s2,
                cutlass.Float32,
                strict_gt=self.ratchet_strict_gt,
            )
            if lane == 0:
                sBankCursors[cur_slot] = cur_s2

    @cute.jit
    def _compact_body(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_qf: cute.CopyAtom,
        mB_qf: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        tma_atom_wf: cute.CopyAtom,
        mW_qf: cute.Tensor,
        mS_raw: cute.Tensor,
        mKNorm: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        counts: cute.Tensor,
        candidates: cute.Tensor,
        wave_tiles: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_macro_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_smem_layout_pack: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        b_smem_layout_qf: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        w_smem_layout_qf: cute.Layout,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        smem = indexer_memory.SmemAllocator()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()

        is_math_warp = warp_idx < self.num_math_warps
        is_tma_kv_warp = warp_idx == 16
        is_tma_q_warp = warp_idx == 17
        is_umma_warp = warp_idx == 18

        storage = smem.allocate(SharedStorage)

        # 1024B-aligned SW128 operand buffers guarantee (base >> 7) & 7 == 0!
        sKV_raw = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=cute.make_layout(self.num_kv_stages * 16384),
            byte_alignment=1024,
        )
        sKV_base_addr = sKV_raw.iterator.toint()
        sKV_swz_base = (sKV_base_addr >> 7) & 7
        sKV = cute.make_tensor(
            cute.recast_ptr(sKV_raw.iterator, a_smem_layout_kv.inner, dtype=self.a_dtype),
            a_smem_layout_kv.outer,
        )

        sKP_raw = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=cute.make_layout(self.num_subgroups * 16384),
            byte_alignment=1024,
        )
        sKP_base_addr = sKP_raw.iterator.toint()
        sKP_swz_base = (sKP_base_addr >> 7) & 7
        sK_packed = cute.make_tensor(
            cute.recast_ptr(sKP_raw.iterator, a_smem_layout_pack.inner, dtype=self.a_dtype),
            a_smem_layout_pack.outer,
        )

        sQ_probe = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_qp.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_qp.inner,
        )
        sQ_full = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_qf.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_qf.inner,
        )
        sW_probe = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=w_smem_layout_qp,
            byte_alignment=128,
        )
        sW_full = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=w_smem_layout_qf,
            byte_alignment=128,
        )
        sW_probe_1d = cute.make_tensor(sW_probe.iterator, cute.make_layout((self.N,)))
        sW_full_1d = cute.make_tensor(
            sW_full.iterator, cute.make_layout((self.N * self.num_qf_stages,))
        )

        sMeta_scale = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((4, 128), stride=(128, 1)),
            byte_alignment=128,
        )
        sMeta_id = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((4, 128), stride=(128, 1)),
            byte_alignment=128,
        )
        # 16-query macro-block metadata in SMEM (saves 20 regs/thread + eliminates Stage-2 GMEM loads!)
        sQMeta_f32 = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((16, 4), stride=(4, 1)),
            byte_alignment=16,
        )
        sQMeta_i32 = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((16, 2), stride=(2, 1)),
            byte_alignment=16,
        )
        sTiles = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout(self.ratchet_max_smem_tiles),
            byte_alignment=128,
        )

        sTmaQCmd = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), byte_alignment=16)
        sS2QSlot = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1), byte_alignment=16)
        sFlushFlag = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), byte_alignment=16)
        sTailFlag = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), byte_alignment=16)
        sWarpCnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(16), byte_alignment=16)
        sBankCursors = smem.allocate_tensor(cutlass.Int32, cute.make_layout(64), byte_alignment=16)

        n_wave_entries = wave_tiles.shape[1]
        for _ti in cutlass.range(tidx, n_wave_entries, self.threads_per_cta):
            sTiles[_ti] = cutlass.Uint16(cutlass.Uint32(wave_tiles[0, _ti]))

        if is_tma_kv_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_kv_stages):
                    cute.arch.mbarrier_init(storage.kv_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.kv_empty_mbar.data_ptr() + i, self.num_math_threads
                    )
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(storage.s1_full_mbar.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(
                        storage.s1_empty_mbar.data_ptr() + i, self.num_math_threads
                    )
                cute.arch.mbarrier_init(storage.s2_full_mbar.data_ptr(), 1)
                cute.arch.mbarrier_init(
                    storage.s2_empty_mbar.data_ptr(), self.num_math_threads
                )
                cute.arch.mbarrier_init(storage.tmaq_req_mbar.data_ptr(), 1)
                cute.arch.mbarrier_init(storage.tmaq_done_mbar.data_ptr(), 1)
                cute.arch.mbarrier_init(storage.qp_ready_mbar.data_ptr(), 1)
                cute.arch.mbarrier_init(
                    storage.tail_req_mbar.data_ptr(), self.num_math_threads
                )

        if is_tma_kv_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
        elif is_tma_q_warp:
            cpasync.prefetch_descriptor(tma_atom_qp)
            cpasync.prefetch_descriptor(tma_atom_qf)
            cpasync.prefetch_descriptor(tma_atom_wp)
            cpasync.prefetch_descriptor(tma_atom_wf)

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

        gW_qp = cute.local_tile(mW_qp, (self.N,), coord=(None,))
        tWsW_qp, tWgW_qp = cpasync.tma_partition(
            tma_atom_wp,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sW_probe, 0, 1),
            cute.group_modes(gW_qp, 0, 1),
        )
        gW_qf = cute.local_tile(mW_qf, (self.N,), coord=(None,))
        tWsW_qf, tWgW_qf = cpasync.tma_partition(
            tma_atom_wf,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sW_full, 0, 1),
            cute.group_modes(gW_qf, 0, 1),
        )

        tCrA_kv = tiled_mma.make_fragment_A(sKV)
        tCrA_pack = tiled_mma.make_fragment_A(sK_packed)
        tCrB_qp = tiled_mma.make_fragment_B(sQ_probe)
        tCrB_qf = tiled_mma.make_fragment_B(sQ_full)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_shape_staged = cute.append(acc_shape, self.num_umma_stages)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)

        epi_sub_mn = (epi_tile[0], self.num_heads // self.num_epi_subtiles)  # (128, 16)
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

        num_kv = n_wave_entries * cutlass.Int32(self.ratchet_kv_per_tile)
        num_ctas_grid = cute.arch.grid_dim()[2]
        start_macro = num_macro_blocks - 1 - bidz

        if not is_math_warp:
            cute.arch.warpgroup_reg_dealloc(32)

        # =====================================================================
        # WARP 16: TMA_KV (Streams Stage-1 K tiles into 3-stage sKV ring)
        # =====================================================================
        if is_tma_kv_warp:
            kv_ring = cutlass.Int32(0)
            macro_idx = start_macro
            while macro_idx >= 0:
                t = cutlass.Int32(0)
                while t < num_kv:
                    kv_st = kv_ring % self.num_kv_stages
                    if kv_ring >= self.num_kv_stages:
                        kv_empty_ph = (
                            (kv_ring - self.num_kv_stages) // self.num_kv_stages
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
                macro_idx = macro_idx - num_ctas_grid

        # =====================================================================
        # WARP 17: TMA_Q (Loads Q_probe + 2-slot pipelined Q_full/W_full)
        # =====================================================================
        elif is_tma_q_warp:
            req_ph = cutlass.Int32(0)
            running = cutlass.Boolean(True)
            while running:
                cute.arch.mbarrier_wait(storage.tmaq_req_mbar.data_ptr(), req_ph)
                req_ph = req_ph ^ 1
                cmd = sTmaQCmd[0]
                idx = sTmaQCmd[1]
                q_slot = sTmaQCmd[2]
                if cmd == 0:
                    running = cutlass.Boolean(False)
                elif cmd == 1:
                    done_ptr = storage.tmaq_done_mbar.data_ptr()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            done_ptr, self.qw_tx_bytes
                        )
                    cute.copy(
                        tma_atom_qp,
                        tBgB_qp[(None, idx)],
                        tBsB_qp[(None, 0)],
                        tma_bar_ptr=done_ptr,
                        mcast_mask=b_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_wp,
                        tWgW_qp[(None, idx)],
                        tWsW_qp[(None, 0)],
                        tma_bar_ptr=done_ptr,
                    )
                else:
                    done_ptr = storage.tmaq_done_mbar.data_ptr()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            done_ptr, self.qw_tx_bytes
                        )
                    cute.copy(
                        tma_atom_qf,
                        tBgB_qf[(None, idx)],
                        tBsB_qf[(None, q_slot)],
                        tma_bar_ptr=done_ptr,
                        mcast_mask=b_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_wf,
                        tWgW_qf[(None, idx)],
                        tWsW_qf[(None, q_slot)],
                        tma_bar_ptr=done_ptr,
                    )

        # =====================================================================
        # WARP 18: UMMA (Stage-1 Probe + Cached/Prefetched Stage-2 Exact MMA)
        # =====================================================================
        elif is_umma_warp:
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            num_k_blocks = cute.size(tCrA_kv.shape[2])

            kv_ring = cutlass.Int32(0)
            s1_empty_ph0 = cutlass.Int32(0)
            s1_empty_ph1 = cutlass.Int32(0)
            s2_empty_ph = cutlass.Int32(0)
            tmaq_done_ph = cutlass.Int32(0)
            tail_ph = cutlass.Int32(0)

            # 2-slot SMEM cache tags for Q_full/W_full + async prefetch tracking
            qf_tag0 = cutlass.Int32(-1)
            qf_tag1 = cutlass.Int32(-1)
            qf_lru = cutlass.Int32(0)
            tmaq_pending = cutlass.Boolean(False)

            macro_idx = start_macro
            while macro_idx >= 0:
                if tmaq_pending:
                    cute.arch.mbarrier_wait(
                        storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph
                    )
                    tmaq_done_ph = tmaq_done_ph ^ 1
                    tmaq_pending = cutlass.Boolean(False)

                # 1. Load Q_probe[macro_idx] + W_probe[macro_idx]
                with cute.arch.elect_one():
                    sTmaQCmd[0] = cutlass.Int32(1)
                    sTmaQCmd[1] = macro_idx
                    sTmaQCmd[2] = cutlass.Int32(0)
                    cute.arch.mbarrier_arrive(storage.tmaq_req_mbar.data_ptr())
                cute.arch.mbarrier_wait(storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph)
                tmaq_done_ph = tmaq_done_ph ^ 1
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(storage.qp_ready_mbar.data_ptr())

                # Proactively background-prefetch Q_full[macro_idx*4 + 0] into sQ_full[0]
                # while Stage-1 streaming runs (100% hidden latency!).
                with cute.arch.elect_one():
                    sTmaQCmd[0] = cutlass.Int32(2)
                    sTmaQCmd[1] = macro_idx * 4
                    sTmaQCmd[2] = cutlass.Int32(0)
                    cute.arch.mbarrier_arrive(storage.tmaq_req_mbar.data_ptr())
                qf_tag0 = macro_idx * 4
                qf_tag1 = cutlass.Int32(-1)
                qf_lru = cutlass.Int32(1) if cutlass.const_expr(self.num_qf_stages == 2) else cutlass.Int32(0)
                tmaq_pending = cutlass.Boolean(True)

                # 2. Stream Stage-1 tiles, servicing Stage-2 drains with Q_full overlap
                t = cutlass.Int32(0)
                while t < num_kv:
                    st = t & 1
                    if t >= 2:
                        if st == 0:
                            cute.arch.mbarrier_wait(
                                storage.s1_empty_mbar.data_ptr() + 0, s1_empty_ph0
                            )
                            s1_empty_ph0 = s1_empty_ph0 ^ 1
                        else:
                            cute.arch.mbarrier_wait(
                                storage.s1_empty_mbar.data_ptr() + 1, s1_empty_ph1
                            )
                            s1_empty_ph1 = s1_empty_ph1 ^ 1

                        for g in cutlass.range_constexpr(4):
                            if sFlushFlag[st * 4 + g] != 0:
                                if tmaq_pending:
                                    cute.arch.mbarrier_wait(
                                        storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph
                                    )
                                    tmaq_done_ph = tmaq_done_ph ^ 1
                                    tmaq_pending = cutlass.Boolean(False)

                                target_qf = macro_idx * 4 + g
                                use_slot = cutlass.Int32(0)
                                hit0 = target_qf == qf_tag0
                                hit1 = cutlass.Boolean(False)
                                if cutlass.const_expr(self.num_qf_stages == 2):
                                    hit1 = target_qf == qf_tag1
                                if hit0:
                                    use_slot = cutlass.Int32(0)
                                    if cutlass.const_expr(self.num_qf_stages == 2):
                                        qf_lru = cutlass.Int32(1)
                                elif hit1:
                                    use_slot = cutlass.Int32(1)
                                    qf_lru = cutlass.Int32(0)
                                else:
                                    use_slot = qf_lru
                                    with cute.arch.elect_one():
                                        sTmaQCmd[0] = cutlass.Int32(2)
                                        sTmaQCmd[1] = target_qf
                                        sTmaQCmd[2] = use_slot
                                        cute.arch.mbarrier_arrive(
                                            storage.tmaq_req_mbar.data_ptr()
                                        )
                                    cute.arch.mbarrier_wait(
                                        storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph
                                    )
                                    tmaq_done_ph = tmaq_done_ph ^ 1
                                    if use_slot == 0:
                                        qf_tag0 = target_qf
                                    else:
                                        qf_tag1 = target_qf
                                    if cutlass.const_expr(self.num_qf_stages == 2):
                                        qf_lru = use_slot ^ 1

                                # Publish which sW_full slot Math WGs should read
                                with cute.arch.elect_one():
                                    sS2QSlot[0] = use_slot

                                acc_s2 = tCtAcc_base[(None, None, None, st)]
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for kb in cutlass.range_constexpr(num_k_blocks):
                                    cute.gemm(
                                        tiled_mma,
                                        acc_s2,
                                        tCrA_pack[None, None, kb, g],
                                        tCrB_qf[None, None, kb, use_slot],
                                        acc_s2,
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                with cute.arch.elect_one():
                                    tcgen05.commit(
                                        storage.s2_full_mbar.data_ptr(),
                                        None,
                                        self.cta_group,
                                    )

                                # Overlap prefetch of NEXT flushing subgroup into other_slot!
                                if cutlass.const_expr(self.num_qf_stages == 2 and g < 3):
                                    next_qf = cutlass.Int32(-1)
                                    for ng in cutlass.range_constexpr(g + 1, 4):
                                        if (next_qf < 0) & (sFlushFlag[st * 4 + ng] != 0):
                                            next_qf = macro_idx * 4 + ng
                                    if (next_qf >= 0) & (next_qf != qf_tag0) & (next_qf != qf_tag1):
                                        pf_slot = use_slot ^ 1
                                        with cute.arch.elect_one():
                                            sTmaQCmd[0] = cutlass.Int32(2)
                                            sTmaQCmd[1] = next_qf
                                            sTmaQCmd[2] = pf_slot
                                            cute.arch.mbarrier_arrive(
                                                storage.tmaq_req_mbar.data_ptr()
                                            )
                                        if pf_slot == 0:
                                            qf_tag0 = next_qf
                                        else:
                                            qf_tag1 = next_qf
                                        qf_lru = use_slot
                                        tmaq_pending = cutlass.Boolean(True)

                                cute.arch.mbarrier_wait(
                                    storage.s2_empty_mbar.data_ptr(), s2_empty_ph
                                )
                                s2_empty_ph = s2_empty_ph ^ 1

                    # Issue Stage-1 Probe MMA for tile t into TMEM[st]
                    kv_st = kv_ring % self.num_kv_stages
                    kv_ph = (kv_ring // self.num_kv_stages) & 1
                    cute.arch.mbarrier_wait(
                        storage.kv_full_mbar.data_ptr() + kv_st, kv_ph
                    )
                    acc_s1 = tCtAcc_base[(None, None, None, st)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(num_k_blocks):
                        cute.gemm(
                            tiled_mma,
                            acc_s1,
                            tCrA_kv[None, None, kb, kv_st],
                            tCrB_qp[None, None, kb, 0],
                            acc_s1,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            storage.s1_full_mbar.data_ptr() + st, None, self.cta_group
                        )
                    kv_ring = kv_ring + 1
                    t = t + 1

                # 3. Drain remaining min(num_kv, 2) Stage-1 TMEM releases
                rem_t = max(cutlass.Int32(0), num_kv - 2)
                while rem_t < num_kv:
                    st = rem_t & 1
                    if st == 0:
                        cute.arch.mbarrier_wait(
                            storage.s1_empty_mbar.data_ptr() + 0, s1_empty_ph0
                        )
                        s1_empty_ph0 = s1_empty_ph0 ^ 1
                    else:
                        cute.arch.mbarrier_wait(
                            storage.s1_empty_mbar.data_ptr() + 1, s1_empty_ph1
                        )
                        s1_empty_ph1 = s1_empty_ph1 ^ 1
                    for g in cutlass.range_constexpr(4):
                        if sFlushFlag[st * 4 + g] != 0:
                            if tmaq_pending:
                                cute.arch.mbarrier_wait(
                                    storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph
                                )
                                tmaq_done_ph = tmaq_done_ph ^ 1
                                tmaq_pending = cutlass.Boolean(False)
                            target_qf = macro_idx * 4 + g
                            use_slot = cutlass.Int32(0)
                            hit0 = target_qf == qf_tag0
                            hit1 = cutlass.Boolean(False)
                            if cutlass.const_expr(self.num_qf_stages == 2):
                                hit1 = target_qf == qf_tag1
                            if hit0:
                                use_slot = cutlass.Int32(0)
                                if cutlass.const_expr(self.num_qf_stages == 2):
                                    qf_lru = cutlass.Int32(1)
                            elif hit1:
                                use_slot = cutlass.Int32(1)
                                qf_lru = cutlass.Int32(0)
                            else:
                                use_slot = qf_lru
                                with cute.arch.elect_one():
                                    sTmaQCmd[0] = cutlass.Int32(2)
                                    sTmaQCmd[1] = target_qf
                                    sTmaQCmd[2] = use_slot
                                    cute.arch.mbarrier_arrive(
                                        storage.tmaq_req_mbar.data_ptr()
                                    )
                                cute.arch.mbarrier_wait(
                                    storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph
                                )
                                tmaq_done_ph = tmaq_done_ph ^ 1
                                if use_slot == 0:
                                    qf_tag0 = target_qf
                                else:
                                    qf_tag1 = target_qf
                                if cutlass.const_expr(self.num_qf_stages == 2):
                                    qf_lru = use_slot ^ 1
                            with cute.arch.elect_one():
                                sS2QSlot[0] = use_slot
                            acc_s2 = tCtAcc_base[(None, None, None, st)]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for kb in cutlass.range_constexpr(num_k_blocks):
                                cute.gemm(
                                    tiled_mma,
                                    acc_s2,
                                    tCrA_pack[None, None, kb, g],
                                    tCrB_qf[None, None, kb, use_slot],
                                    acc_s2,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(
                                    storage.s2_full_mbar.data_ptr(),
                                    None,
                                    self.cta_group,
                                )
                            cute.arch.mbarrier_wait(
                                storage.s2_empty_mbar.data_ptr(), s2_empty_ph
                            )
                            s2_empty_ph = s2_empty_ph ^ 1
                    rem_t = rem_t + 1

                # 4. End-of-wave tail flush for partial sK_packed[g]
                cute.arch.mbarrier_wait(storage.tail_req_mbar.data_ptr(), tail_ph)
                tail_ph = tail_ph ^ 1
                for g in cutlass.range_constexpr(4):
                    if sTailFlag[g] != 0:
                        if tmaq_pending:
                            cute.arch.mbarrier_wait(
                                storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph
                            )
                            tmaq_done_ph = tmaq_done_ph ^ 1
                            tmaq_pending = cutlass.Boolean(False)
                        target_qf = macro_idx * 4 + g
                        use_slot = cutlass.Int32(0)
                        hit0 = target_qf == qf_tag0
                        hit1 = cutlass.Boolean(False)
                        if cutlass.const_expr(self.num_qf_stages == 2):
                            hit1 = target_qf == qf_tag1
                        if hit0:
                            use_slot = cutlass.Int32(0)
                            if cutlass.const_expr(self.num_qf_stages == 2):
                                qf_lru = cutlass.Int32(1)
                        elif hit1:
                            use_slot = cutlass.Int32(1)
                            qf_lru = cutlass.Int32(0)
                        else:
                            use_slot = qf_lru
                            with cute.arch.elect_one():
                                sTmaQCmd[0] = cutlass.Int32(2)
                                sTmaQCmd[1] = target_qf
                                sTmaQCmd[2] = use_slot
                                cute.arch.mbarrier_arrive(storage.tmaq_req_mbar.data_ptr())
                            cute.arch.mbarrier_wait(
                                storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph
                            )
                            tmaq_done_ph = tmaq_done_ph ^ 1
                            if use_slot == 0:
                                qf_tag0 = target_qf
                            else:
                                qf_tag1 = target_qf
                            if cutlass.const_expr(self.num_qf_stages == 2):
                                qf_lru = use_slot ^ 1
                        with cute.arch.elect_one():
                            sS2QSlot[0] = use_slot
                        acc_s2 = tCtAcc_base[(None, None, None, 0)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(num_k_blocks):
                            cute.gemm(
                                tiled_mma,
                                acc_s2,
                                tCrA_pack[None, None, kb, g],
                                tCrB_qf[None, None, kb, use_slot],
                                acc_s2,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(
                                storage.s2_full_mbar.data_ptr(), None, self.cta_group
                            )
                        cute.arch.mbarrier_wait(
                            storage.s2_empty_mbar.data_ptr(), s2_empty_ph
                        )
                        s2_empty_ph = s2_empty_ph ^ 1

                macro_idx = macro_idx - num_ctas_grid

            if tmaq_pending:
                cute.arch.mbarrier_wait(storage.tmaq_done_mbar.data_ptr(), tmaq_done_ph)
                tmaq_done_ph = tmaq_done_ph ^ 1
            with cute.arch.elect_one():
                sTmaQCmd[0] = cutlass.Int32(0)
                sTmaQCmd[1] = cutlass.Int32(0)
                sTmaQCmd[2] = cutlass.Int32(0)
                cute.arch.mbarrier_arrive(storage.tmaq_req_mbar.data_ptr())
            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)

        # =====================================================================
        # WARPS 0..15: 4 MATH WARP-GROUPS (Zero-Spill Stage 1 + Compact + Stage 2)
        # =====================================================================
        elif is_math_warp:
            cute.arch.warpgroup_reg_alloc(112)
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
            tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)  # 16 FP32 regs!

            # Hoist BOTH compile-time TMEM slot partitions completely outside hot loop!
            tTR_slot0 = thr_copy_ref.partition_S(tAcc_0_epi)
            tTR_slot1 = thr_copy_ref.partition_S(tAcc_1_epi)

            zero4 = cute.full((4,), 0.0, dtype=cutlass.Float32)
            half4 = cute.full((4,), 0.5, dtype=cutlass.Float32)

            bank_span = (candidates.shape[1] - 8) // 4
            kv_ring = cutlass.Int32(0)
            qp_ph = cutlass.Int32(0)
            s1_full_ph0 = cutlass.Int32(0)
            s1_full_ph1 = cutlass.Int32(0)
            s2_full_ph = cutlass.Int32(0)

            macro_idx = start_macro
            while macro_idx >= 0:
                cute.arch.mbarrier_wait(storage.qp_ready_mbar.data_ptr(), qp_ph)
                qp_ph = qp_ph ^ 1

                # Cooperatively populate 16-query sQMeta in SMEM (16 threads) + sBankCursors
                macro_q_base = macro_idx * self.block_q_macro
                if tidx < 16:
                    q_row = min(macro_q_base + tidx, num_q_tokens - 1)
                    tau_q = thresholds[q_row]
                    if tau_q != tau_q:
                        tau_q = cutlass.Float32(float("-inf"))
                    sQMeta_f32[tidx, 0] = tau_q
                    sQMeta_f32[tidx, 1] = mGuard[q_row, 0]
                    sQMeta_f32[tidx, 2] = mGuard[q_row, 1]
                    sQMeta_i32[tidx, 0] = mStarts[q_row]
                    sQMeta_i32[tidx, 1] = mEnds[q_row]
                if lane == 0:
                    for q_off in cutlass.range_constexpr(4):
                        q_row = min(macro_q_base + wg * 4 + q_off, num_q_tokens - 1)
                        init_cur = (
                            cutlass.Int32(candidates[q_row, local_warp])
                            if cutlass.const_expr(self.ratchet_resume_cursor)
                            else cutlass.Int32(self.ratchet_init_cursor)
                        )
                        sBankCursors[(wg * 4 + q_off) * 4 + local_warp] = init_cur
                subset_barrier(barrier_id=2, number_of_threads=512)

                ptr_g = cutlass.Int32(0)
                t = cutlass.Int32(0)
                # Unrolled-by-2 loop (num_kv = n_wave_entries * 2 * tile_mult is always even!)
                while t < num_kv:
                    for st in cutlass.range_constexpr(2):
                        t_cur = t + st
                        kv_st = kv_ring % self.num_kv_stages

                        kv_pos = (
                            cutlass.Int32(
                                cutlass.Uint32(sTiles[t_cur >> self.ratchet_kv_shift])
                            )
                            * self.ratchet_kv_per_tile
                            + (t_cur & self.ratchet_kv_mask)
                        ) * 128 + m_coord
                        kv_clamped = min(kv_pos, num_kv_tokens - 1)
                        scale_val = mS_raw[kv_clamped]
                        knorm_val = mKNorm[kv_clamped]
                        bad_k = (
                            (scale_val != scale_val)
                            | (knorm_val != knorm_val)
                            | (scale_val < cutlass.Float32(0.0))
                            | (scale_val > cutlass.Float32(1.0e38))
                            | (knorm_val > cutlass.Float32(1.0e38))
                        )

                        if cutlass.const_expr(st == 0):
                            cute.arch.mbarrier_wait(
                                storage.s1_full_mbar.data_ptr() + 0, s1_full_ph0
                            )
                            s1_full_ph0 = s1_full_ph0 ^ 1
                            tTR_s1 = tTR_slot0
                        else:
                            cute.arch.mbarrier_wait(
                                storage.s1_full_mbar.data_ptr() + 1, s1_full_ph1
                            )
                            s1_full_ph1 = s1_full_ph1 ^ 1
                            tTR_s1 = tTR_slot1

                        # Evaluate 4 queries x 16 probe slots (1 tcgen05.ld.x16 per query -> 16 regs!)
                        surv_g = cutlass.Boolean(False)
                        for q_off in cutlass.range_constexpr(4):
                            cute.copy(
                                tiled_copy_ref,
                                tTR_s1[(None, None, None, 0, wg * 4 + q_off)],
                                tTR_rAcc,
                            )
                            cute.arch.fence_view_async_tmem_load()
                            q_loc = wg * 4 + q_off
                            w_base = q_loc * 16

                            p_acc = cute.full((4,), 0.0, dtype=cutlass.Float32)
                            for p_blk in cutlass.range_constexpr(0, 12, 4):
                                x4 = _subview(tTR_rAcc, p_blk, 4)
                                if cutlass.const_expr(self.use_relu_trick):
                                    a4 = indexer_add_packed_f32x2(
                                        x4, abs(x4), rnd=_RND_RN
                                    )
                                else:
                                    a4 = cute.max(x4, zero4, propagate_nan=True)
                                w4 = _subview(sW_probe_1d, w_base + p_blk, 4)
                                p_acc = indexer_fma_packed_f32x2(
                                    a4, w4, p_acc, rnd=_RND_RN
                                )
                            pos_sum = p_acc[0] + p_acc[1] + p_acc[2] + p_acc[3]

                            neg4 = _subview(tTR_rAcc, 12, 4)
                            wn4 = _subview(sW_probe_1d, w_base + 12, 4)
                            neg0 = neg4[0] * wn4[0] + neg4[1] * wn4[1]
                            neg1 = neg4[2] * wn4[2] + neg4[3] * wn4[3]
                            neg_ded = max(cutlass.Float32(0.0), max(neg0, neg1))

                            ub = (
                                pos_sum
                                - neg_ded
                                + sQMeta_f32[q_loc, 1] * knorm_val
                                + sQMeta_f32[q_loc, 2]
                            ) * scale_val
                            vis_q = (
                                (macro_q_base + q_loc < num_q_tokens)
                                & (kv_pos >= sQMeta_i32[q_loc, 0])
                                & (kv_pos < sQMeta_i32[q_loc, 1])
                            )
                            keep_q = vis_q & ((~(ub < sQMeta_f32[q_loc, 0])) | bad_k)
                            surv_g = surv_g | keep_q

                        # WG-local prefix sum of surv_g across 128 threads
                        w_mask = cute.arch.vote_ballot_sync(surv_g)
                        w_cnt = cutlass.Int32(cute.arch.popc(w_mask))
                        lane_off = cutlass.Int32(
                            cute.arch.popc(w_mask & ((cutlass.Uint32(1) << lane) - 1))
                        )
                        if lane == 0:
                            sWarpCnt[wg * 4 + local_warp] = w_cnt
                        if wg == 0:
                            subset_barrier(barrier_id=3, number_of_threads=128)
                        elif wg == 1:
                            subset_barrier(barrier_id=4, number_of_threads=128)
                        elif wg == 2:
                            subset_barrier(barrier_id=5, number_of_threads=128)
                        else:
                            subset_barrier(barrier_id=6, number_of_threads=128)
                        c0 = sWarpCnt[wg * 4 + 0]
                        c1 = sWarpCnt[wg * 4 + 1]
                        c2 = sWarpCnt[wg * 4 + 2]
                        c3 = sWarpCnt[wg * 4 + 3]
                        n_surv = c0 + c1 + c2 + c3
                        w_base_off = cutlass.Int32(0)
                        if local_warp == 1:
                            w_base_off = c0
                        elif local_warp == 2:
                            w_base_off = c0 + c1
                        elif local_warp == 3:
                            w_base_off = c0 + c1 + c2
                        local_rank = w_base_off + lane_off

                        space_left = cutlass.Int32(128) - ptr_g
                        take = min(n_surv, space_left)
                        need_flush = (ptr_g + n_surv) >= cutlass.Int32(128)

                        # Publish flush flags FIRST so Fast Path releases TMEM[st] BEFORE compaction copy!
                        if local_tidx == 0:
                            sFlushFlag[st * 4 + wg] = cutlass.Int32(need_flush)
                        subset_barrier(barrier_id=2, number_of_threads=512)

                        f0 = sFlushFlag[st * 4 + 0]
                        f1 = sFlushFlag[st * 4 + 1]
                        f2 = sFlushFlag[st * 4 + 2]
                        f3 = sFlushFlag[st * 4 + 3]

                        if (f0 | f1 | f2 | f3) == 0:
                            # FAST PATH (~80-90% of tiles):
                            #   1) Release TMEM[st] immediately so UMMA launches tile t+2 in parallel!
                            #   2) NO fence.proxy.async.shared needed (no flush!).
                            cute.arch.mbarrier_arrive(
                                storage.s1_empty_mbar.data_ptr() + st
                            )
                            if surv_g:
                                dst = ptr_g + local_rank
                                src_row_base = (
                                    sKV_base_addr + kv_st * 16384 + m_coord * 128
                                )
                                dst_row_base = (
                                    sKP_base_addr + wg * 16384 + dst * 128
                                )
                                src_swz = (sKV_swz_base + m_coord) & 7
                                dst_swz = (sKP_swz_base + dst) & 7
                                for ch in cutlass.range_constexpr(8):
                                    _copy_smem_16b(
                                        dst_row_base + ((ch ^ dst_swz) << 4),
                                        src_row_base + ((ch ^ src_swz) << 4),
                                    )
                                sMeta_scale[wg, dst] = scale_val
                                sMeta_id[wg, dst] = kv_pos
                            ptr_g = ptr_g + n_surv
                            cute.arch.mbarrier_arrive(
                                storage.kv_empty_mbar.data_ptr() + kv_st
                            )
                        else:
                            # DRAIN PATH: finish pre-128 compaction + proxy fence, then wake UMMA!
                            if surv_g & (local_rank < take):
                                dst = ptr_g + local_rank
                                src_row_base = (
                                    sKV_base_addr + kv_st * 16384 + m_coord * 128
                                )
                                dst_row_base = (
                                    sKP_base_addr + wg * 16384 + dst * 128
                                )
                                src_swz = (sKV_swz_base + m_coord) & 7
                                dst_swz = (sKP_swz_base + dst) & 7
                                for ch in cutlass.range_constexpr(8):
                                    _copy_smem_16b(
                                        dst_row_base + ((ch ^ dst_swz) << 4),
                                        src_row_base + ((ch ^ src_swz) << 4),
                                    )
                                sMeta_scale[wg, dst] = scale_val
                                sMeta_id[wg, dst] = kv_pos
                            if need_flush:
                                _fence_proxy_async_shared()
                            subset_barrier(barrier_id=2, number_of_threads=512)
                            cute.arch.mbarrier_arrive(
                                storage.s1_empty_mbar.data_ptr() + st
                            )

                            for g in cutlass.range_constexpr(4):
                                if sFlushFlag[st * 4 + g] != 0:
                                    cute.arch.mbarrier_wait(
                                        storage.s2_full_mbar.data_ptr(), s2_full_ph
                                    )
                                    s2_full_ph = s2_full_ph ^ 1
                                    q_slot_s2 = sS2QSlot[0]
                                    self._stage2_epilogue_subgroup(
                                        tTR_s1,
                                        tiled_copy_ref,
                                        tTR_rAcc,
                                        sW_full_1d,
                                        sQMeta_f32,
                                        sQMeta_i32,
                                        sMeta_id,
                                        sMeta_scale,
                                        sBankCursors,
                                        storage.s2_empty_mbar.data_ptr(),
                                        candidates,
                                        num_q_tokens,
                                        macro_q_base,
                                        g,
                                        wg,
                                        local_warp,
                                        lane,
                                        m_coord,
                                        q_slot_s2,
                                        bank_span,
                                        zero4,
                                        half4,
                                    )

                            # Sync before any flushing WG overwrites sMeta/sK_packed with dst2!
                            subset_barrier(barrier_id=2, number_of_threads=512)
                            if need_flush:
                                rem = n_surv - take
                                if surv_g & (local_rank >= take):
                                    dst2 = local_rank - take
                                    src_row_base = (
                                        sKV_base_addr + kv_st * 16384 + m_coord * 128
                                    )
                                    dst_row_base = (
                                        sKP_base_addr + wg * 16384 + dst2 * 128
                                    )
                                    src_swz = (sKV_swz_base + m_coord) & 7
                                    dst_swz = (sKP_swz_base + dst2) & 7
                                    for ch in cutlass.range_constexpr(8):
                                        _copy_smem_16b(
                                            dst_row_base + ((ch ^ dst_swz) << 4),
                                            src_row_base + ((ch ^ src_swz) << 4),
                                        )
                                    sMeta_scale[wg, dst2] = scale_val
                                    sMeta_id[wg, dst2] = kv_pos
                                ptr_g = rem
                            else:
                                ptr_g = ptr_g + n_surv

                            cute.arch.mbarrier_arrive(
                                storage.kv_empty_mbar.data_ptr() + kv_st
                            )

                        kv_ring = kv_ring + 1
                    t = t + 2

                # =============================================================
                # End-of-wave tail flush for any partial sK_packed[g] (ptr_g > 0)
                # =============================================================
                if ptr_g > 0:
                    if m_coord >= ptr_g:
                        sMeta_id[wg, m_coord] = cutlass.Int32(-1)
                        sMeta_scale[wg, m_coord] = cutlass.Float32(0.0)
                    _fence_proxy_async_shared()
                if local_tidx == 0:
                    sTailFlag[wg] = cutlass.Int32(ptr_g > 0)
                subset_barrier(barrier_id=2, number_of_threads=512)
                cute.arch.mbarrier_arrive(storage.tail_req_mbar.data_ptr())

                for g in cutlass.range_constexpr(4):
                    if sTailFlag[g] != 0:
                        cute.arch.mbarrier_wait(
                            storage.s2_full_mbar.data_ptr(), s2_full_ph
                        )
                        s2_full_ph = s2_full_ph ^ 1
                        q_slot_s2 = sS2QSlot[0]
                        self._stage2_epilogue_subgroup(
                            tTR_slot0,
                            tiled_copy_ref,
                            tTR_rAcc,
                            sW_full_1d,
                            sQMeta_f32,
                            sQMeta_i32,
                            sMeta_id,
                            sMeta_scale,
                            sBankCursors,
                            storage.s2_empty_mbar.data_ptr(),
                            candidates,
                            num_q_tokens,
                            macro_q_base,
                            g,
                            wg,
                            local_warp,
                            lane,
                            m_coord,
                            q_slot_s2,
                            bank_span,
                            zero4,
                            half4,
                        )

                subset_barrier(barrier_id=2, number_of_threads=512)
                if lane == 0:
                    for q_off in cutlass.range_constexpr(4):
                        outrow = macro_q_base + wg * 4 + q_off
                        if outrow < num_q_tokens:
                            final_cur = sBankCursors[
                                (wg * 4 + q_off) * 4 + local_warp
                            ]
                            prev_cur = (
                                cutlass.Int32(candidates[outrow, local_warp])
                                if cutlass.const_expr(self.ratchet_resume_cursor)
                                else cutlass.Int32(self.ratchet_init_cursor)
                            )
                            candidates[outrow, local_warp] = candidates.element_type(
                                final_cur
                            )
                            candidates[outrow, local_warp + 4] = (
                                candidates.element_type(0)
                            )
                            cute.arch.atomic_add(
                                (counts.iterator + outrow).llvm_ptr,
                                (final_cur - prev_cur)
                                - cutlass.Int32(final_cur > bank_span) * 16777216,
                                sem="relaxed",
                                scope="gpu",
                            )

                macro_idx = macro_idx - num_ctas_grid

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 32)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@functools.lru_cache(maxsize=64)
def compile_fp8_smem_compact_k2(
    *,
    probe_slots: int,
    init_cursor: int,
    strict_gt: bool,
    max_smem_tiles: int,
    cand_cols: int,
    sms: int,
    use_relu_trick: bool = True,
    weights_prepared: bool = False,
    pdl: bool = True,
    tile_mult: int = 8,
    resume_cursor: bool = False,
    maxrregcount: int = 0,
):
    """Compile and cache FP8 H64 SMEM-Compact K2 CuTeDSL kernel via TVM-FFI."""
    kernel_obj = FP8SmemCompactMQALogitsKernel(
        num_heads=64,
        probe_slots=probe_slots,
        head_dim=128,
        num_sms=sms,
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
    kn_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    qf_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 128), stride_order=(1, 0), assumed_align=16
    )
    wf_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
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
        kn_t,
        qf_t,
        wf_t,
        qp_t,
        wp_t,
        guard_t,
        starts_t,
        ends_t,
        thresh_t,
        counts_t,
        cands_t,
        tiles_t,
        gate_t,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=compile_opts,
    )
