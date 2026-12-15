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
"""Dual-Group (640-thread, 16-math-warp, 112-reg, 0-spill) SM100 tcgen05 kind::mxf4 Probe Filter.

Matches Dense `fp4_safe_filter.py`'s full SM100 dual-group concurrency (2 TMA_KV warps + 2 UMMA warps
+ 4 math warp-groups = 16 math warps/SM = 640 threads/CTA, 1 CTA/SM, 112 regs/math thread -> 0 spills!)
while adding:
  - 2x KV reuse (`block_q_macro = 8` vs Dense `block_q = 4`)
  - 0.0-ULP certified FP16x2 `HFMA2` positive reduction (2x FMA throughput, 100% weights + meta in regs)
  - Zero global-load 8-stage TMA `sKNorm_0/1` rings
  - Zero-atomic 8-bank survivor output (`Group 0` -> banks 0..3, `Group 1` -> banks 4..7)
"""

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float4E2M1FN, Float8E8M0FNU
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import get_max_tmem_alloc_cols
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import BaseDSL, dsl_user_op

from .. import memory as indexer_memory
from .. import tensor_utils as indexer_tensor_utils
from ..pdl import pdl_prologue
from .fp4_probe_filter import (
    _fmax_nan,
    _subview,
    mxfp4_probe_macro_geometry,
)
from .fp4_safe_filter import utccp_required_smem_warp_transpose
from .fp8_safe_filter import _within_length
from .native_lowp_math import (
    native_add,
    native_fma,
    native_pack,
    native_pack_relu,
)
from .subset_barrier import subset_barrier, tmem_thread_fence


@dsl_user_op
def _f16x2_hsum_f32(a, *, loc=None, ip=None):
    """Sum two non-negative FP16 lanes in FP16 then widen once to FP32 (+inf on overflow -> sound)."""
    r = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Uint32(a).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi, s; mov.b32 {lo, hi}, $1; add.rn.f16 s, lo, hi; cvt.f32.f16 $0, s; }",
        "=f,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(r)


@dsl_user_op
def _fma_f32(a, b, c, *, loc=None, ip=None):
    """Explicit FP32 FMA (`cguard * knorm + (-tau_eff)`)."""
    r = llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c)],
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(r)


class FP4DualGroupProbeFilterKernel:
    """640-thread Dual-Group SM100 tcgen05 kind::mxf4 Streaming Probe Filter (H=32, S in {16, 20, 24})."""

    def __init__(
        self,
        probe_slots: int = 24,
        num_neg_dirs: int = 1,
        head_dim: int = 128,
        num_sms: int = 148,
        use_relu_trick: bool = True,
        remove_online_sf_transpose: bool = True,
        ratchet_max_smem_tiles: int = 1024,
        pdl: bool = True,
        num_heads: int = 32,
    ):
        assert num_heads == 32
        assert probe_slots in (16, 20, 24)
        assert num_neg_dirs in (1, 2)
        assert head_dim == 128
        assert ratchet_max_smem_tiles > 0

        self.num_heads = int(num_heads)
        self.probe_slots = int(probe_slots)
        self.num_neg_dirs = int(num_neg_dirs)
        self.head_dim = int(head_dim)
        self.block_kv = 128

        (
            self.block_q_macro,
            self.num_subgroups,
            self.N,
            self.N_padded,
            _,
        ) = mxfp4_probe_macro_geometry(self.probe_slots)
        self.rows_per_wg = 4
        # V5D: S=16 uses x32 (2 loads), S=20 (5x16) and S=24 (6x16) use x16 so ALL weights (<=44 regs)
        # + ALL Q-meta (10 regs) live 100% in registers -> 0 spills, 7.3x fewer LSU insts, 78.1% SM issue!
        self.epi_sub_cols = 32 if self.probe_slots == 16 else 16

        # 640-thread 1-CTA/SM budget: 512 math * 112 + 128 helper * 32 = 61,440 <= 65,536 regs!
        self.math_registers = 112
        self.store_registers = 32

        self.num_sms = int(num_sms)
        self.num_groups = 2
        self.num_surv_banks = 8  # Group 0 -> banks 0..3, Group 1 -> banks 4..7
        self.use_relu_trick = bool(use_relu_trick)
        self.remove_online_sf_transpose = bool(remove_online_sf_transpose)
        self.pdl = bool(pdl)

        self.ratchet_max_smem_tiles = int(ratchet_max_smem_tiles)
        self.w_stage_stride = ((self.N * 4 + 127) // 128 * 128) // 4

        self.num_kv_stages = 4
        self.num_kv_mask = self.num_kv_stages - 1
        self.num_kv_shift = 2
        self.num_knorm_stages = 8
        self.num_knorm_mask = self.num_knorm_stages - 1
        self.num_q_stages = 1
        self.num_umma_stages = 1

        # 2 groups * 2 subgroups * 4 warps = 16 math warps (512 threads) + 4 helper warps (128 threads) = 640 threads
        self.num_math_warps = 16
        self.num_math_threads = 512
        self.threads_per_cta = 640

        self.input_dtype = Float4E2M1FN
        self.acc_dtype = cutlass.Float32
        self.sf_dtype = Float8E8M0FNU
        self.sf_vec_size = 32
        self.umma_inst_k = 64
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler_mn = (self.block_kv, self.N)

    def _setup_mma(self, a_dtype, b_dtype, a_major, b_major):
        self.a_dtype = a_dtype
        self.b_dtype = b_dtype
        self.a_major = a_major
        self.b_major = b_major
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])  # 64
        mma_inst_tile_k = self.head_dim // mma_inst_shape_k  # 2
        full_k = mma_inst_shape_k * mma_inst_tile_k  # 128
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

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        self.num_tmem_alloc_cols = indexer_memory.get_num_tmem_alloc_cols(
            tCtAcc_fake, rounding=False
        )

        sfa_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        sfb_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        _tmem_sfa_rank3 = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfa_chunk_smem_for_inference, (None, None, None, 0)),
        )
        _tmem_sfb_rank3 = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfb_chunk_smem_for_inference, (None, None, None, 0)),
        )
        self.tmem_sfa_layout = cute.append(
            _tmem_sfa_rank3, cute.make_layout(1, stride=0)
        )
        self.tmem_sfb_layout = cute.append(
            _tmem_sfb_rank3, cute.make_layout(1, stride=0)
        )
        _sf_kmode_size = cute.size(_tmem_sfa_rank3, mode=[2])
        _mma_inst_tile_k_for_sf = self.head_dim // self.umma_inst_k
        assert _sf_kmode_size % _mma_inst_tile_k_for_sf == 0
        self.sf_k_step = _sf_kmode_size // _mma_inst_tile_k_for_sf

        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_atom_mn
        ) * mma_inst_tile_k  # 8
        self.num_sfb_tmem_cols = (
            self.N_padded // sf_atom_mn
        ) * mma_inst_tile_k  # 8 (S=16) or 16 (S=20/24)

        # Dual-group TMEM: 2 * N + 2 * 8 + SFB <= 416 <= 512 cols!
        raw_total = (
            self.num_tmem_alloc_cols * self.num_groups
            + self.num_sfa_tmem_cols * self.num_groups
            + self.num_sfb_tmem_cols
        )
        arch = BaseDSL._get_dsl().get_arch_enum()
        self.arch_str = f"sm_{arch.major}{arch.minor}"
        max_tmem_cols = get_max_tmem_alloc_cols(self.arch_str)
        assert raw_total <= 512, f"Dual-group FP4 Probe TMEM raw={raw_total} > 512"
        self.num_tmem_alloc_cols_total = max(
            1 << math.ceil(math.log2(raw_total)), 32
        )
        assert self.num_tmem_alloc_cols_total <= max_tmem_cols

        self.sfa_chunk_smem_layout = sfa_chunk_smem_for_inference
        self.sfb_chunk_smem_layout = sfb_chunk_smem_for_inference
        self.copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
            self.sf_dtype,
        )
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,
        prepared_sfk: cute.Tensor,
        k_norm: cute.Tensor,
        q_probe: cute.Tensor,
        sf_q_probe: cute.Tensor,
        w_probe: cute.Tensor,
        guard: cute.Tensor,
        starts: cute.Tensor,
        ends: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_cnt: cute.Tensor,
        d_gate_mode: cute.Tensor,
        m_val: cutlass.Int32,
        n_val: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        kv_fp4 = cute.recast_tensor(kv, self.input_dtype)
        qp_fp4 = cute.recast_tensor(q_probe, self.input_dtype)

        num_kv_blocks = n_val // self.block_kv
        kv_layout = cute.make_layout(
            (self.block_kv, self.head_dim, num_kv_blocks),
            stride=(self.head_dim, 1, self.block_kv * self.head_dim),
        )
        a = cute.make_tensor(kv_fp4.iterator, kv_layout)

        sf_kv_layout = cute.make_layout(
            (self.block_kv, num_kv_blocks),
            stride=(1, self.block_kv),
        )
        sf_kv = cute.make_tensor(prepared_sfk.iterator, sf_kv_layout)

        knorm_gmem_layout = cute.make_layout(
            (self.block_kv, num_kv_blocks),
            stride=(1, self.block_kv),
        )
        knorm_2d = cute.make_tensor(k_norm.iterator, knorm_gmem_layout)

        a_dtype = a.element_type
        b_dtype = qp_fp4.element_type
        a_major = indexer_tensor_utils.LayoutEnum.from_tensor(a).mma_major_mode()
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
            tma_load_op, a, a_smem_per_stage, (self.block_kv, self.head_dim)
        )

        self.sf_kv_smem_layout_staged = cute.make_layout(
            (self.block_kv, self.num_kv_stages), stride=(1, self.block_kv)
        )
        sf_kv_smem_per_block = cute.make_layout((self.block_kv,))
        tma_atom_sf_kv, tma_tensor_sf_kv = cpasync.make_tiled_tma_atom(
            tma_load_op, sf_kv, sf_kv_smem_per_block, (self.block_kv,)
        )

        self.knorm_smem_layout_staged = cute.make_layout(
            (self.block_kv, self.num_knorm_stages), stride=(1, self.block_kv)
        )
        knorm_smem_per_block = cute.make_layout((self.block_kv,))
        tma_atom_knorm, tma_tensor_knorm = cpasync.make_tiled_tma_atom(
            tma_load_op, knorm_2d, knorm_smem_per_block, (self.block_kv,)
        )

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_qp, (None, None, None, 0))
        tma_atom_qp, tma_tensor_qp = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, qp_fp4, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )

        sf_q_stage_bytes = self.N_padded * 4
        sf_q_stage_stride_int32 = ((sf_q_stage_bytes + 127) // 128 * 128) // 4
        self.sf_q_smem_layout_staged = cute.make_layout(
            (self.N_padded, self.num_q_stages),
            stride=(1, sf_q_stage_stride_int32),
        )
        sf_q_smem_per_stage = cute.select(self.sf_q_smem_layout_staged, mode=[0])
        tma_atom_sf_q, tma_tensor_sf_q = cpasync.make_tiled_tma_atom(
            tma_load_op, sf_q_probe, sf_q_smem_per_stage, (self.N_padded,)
        )

        self.w_smem_layout_qp = cute.make_layout(
            (self.N, self.num_q_stages), stride=(1, self.w_stage_stride)
        )
        w_smem_per_stage = cute.select(self.w_smem_layout_qp, mode=[0])
        tma_atom_wp, tma_tensor_wp = cpasync.make_tiled_tma_atom(
            tma_load_op, w_probe, w_smem_per_stage, self.w_smem_layout_qp.shape[:1]
        )

        half_head_dim = self.head_dim // 2
        self.kv_tx_bytes = self.block_kv * half_head_dim + self.block_kv * 4 + self.block_kv * 4
        self.qw_tx_bytes = (
            cute.size_in_bytes(b_dtype, b_smem_layout)
            + self.N_padded * 4
            + self.N * 4
        )

        num_macro_blocks = (m_val + self.block_q_macro - 1) // self.block_q_macro
        grid = (1, 1, min(num_macro_blocks, self.num_sms))
        entries = wave_tiles.shape[1]

        @cute.struct
        class SharedStorage:
            kv_full_mbar_0: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_empty_mbar_0: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_full_mbar_1: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            kv_empty_mbar_1: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages]
            q_full_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            q_empty_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            umma_full_mbar_0: cute.struct.MemRange[cutlass.Int64, 1]
            umma_empty_mbar_0: cute.struct.MemRange[cutlass.Int64, 1]
            umma_full_mbar_1: cute.struct.MemRange[cutlass.Int64, 1]
            umma_empty_mbar_1: cute.struct.MemRange[cutlass.Int64, 1]
            sfb_war_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_sf_kv,
            tma_tensor_sf_kv,
            tma_atom_knorm,
            tma_tensor_knorm,
            tma_atom_qp,
            tma_tensor_qp,
            tma_atom_sf_q,
            tma_tensor_sf_q,
            tma_atom_wp,
            tma_tensor_wp,
            guard,
            starts,
            ends,
            thresholds,
            wave_tiles,
            surv_ids,
            surv_cnt,
            d_gate_mode,
            m_val,
            num_macro_blocks,
            entries,
            n_val,
            self.cluster_layout_vmnk,
            self.a_smem_layout_kv,
            self.a_tma_smem_layout,
            self.b_smem_layout_qp,
            self.w_smem_layout_qp,
            self.sf_kv_smem_layout_staged,
            self.knorm_smem_layout_staged,
            self.sf_q_smem_layout_staged,
            self.tmem_sfa_layout,
            self.tmem_sfb_layout,
            self.sfa_chunk_smem_layout,
            self.sfb_chunk_smem_layout,
            self.copy_atom_s2t,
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
        tma_atom_sf_kv: cute.CopyAtom,
        mSF_KV_tma: cute.Tensor,
        tma_atom_knorm: cute.CopyAtom,
        mKNorm_tma: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_cnt: cute.Tensor,
        d_gate_mode: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_macro_blocks: cutlass.Int32,
        entries: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
        knorm_smem_layout_staged: cute.Layout,
        sf_q_smem_layout_staged: cute.Layout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_chunk_smem_layout: cute.Layout,
        sfb_chunk_smem_layout: cute.Layout,
        copy_atom_s2t: cute.CopyAtom,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        pdl_prologue(self.pdl)
        if d_gate_mode[0] != 0:
            self._probe_body(
                tiled_mma,
                tma_atom_a,
                mA_mkl,
                tma_atom_sf_kv,
                mSF_KV_tma,
                tma_atom_knorm,
                mKNorm_tma,
                tma_atom_qp,
                mB_qp,
                tma_atom_sf_q,
                mSF_Q_tma,
                tma_atom_wp,
                mW_qp,
                mGuard,
                mStarts,
                mEnds,
                thresholds,
                wave_tiles,
                surv_ids,
                surv_cnt,
                num_q_tokens,
                num_macro_blocks,
                entries,
                num_kv_tokens,
                cluster_layout_vmnk,
                a_smem_layout_kv,
                a_tma_smem_layout,
                b_smem_layout_qp,
                w_smem_layout_qp,
                sf_kv_smem_layout_staged,
                knorm_smem_layout_staged,
                sf_q_smem_layout_staged,
                tmem_sfa_layout,
                tmem_sfb_layout,
                sfa_chunk_smem_layout,
                sfb_chunk_smem_layout,
                copy_atom_s2t,
                epi_tile,
                SharedStorage,
            )

    @cute.jit
    def _issue_mxf4_tile(
        self,
        sSF_KV,
        sfa_chunk_smem_layout,
        copy_atom_s2t,
        tCtSFA_cur,
        tCtSFB,
        acc_cur,
        tCrA_kv,
        tCrB_qp,
        kv_st,
        num_k_blocks: cutlass.Constexpr,
    ):
        if cutlass.const_expr(not self.remove_online_sf_transpose):
            stage_offset = kv_st * sSF_KV.layout.stride[1]
            utccp_required_smem_warp_transpose(sSF_KV.iterator + stage_offset)
            cute.arch.fence_view_async_shared()

        sSF_KV_ue8m0 = cute.recast_tensor(sSF_KV, Float8E8M0FNU)
        stage_off_kv_ue8m0 = kv_st * sSF_KV_ue8m0.layout.stride[1]
        sSF_KV_chunk = cute.make_tensor(
            sSF_KV_ue8m0.iterator + stage_off_kv_ue8m0,
            sfa_chunk_smem_layout,
        )
        tCsSFA_compact = cute.filter_zeros(sSF_KV_chunk)
        tCtSFA_compact = cute.filter_zeros(tCtSFA_cur)
        tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_compact)
        thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)
        tCsSFA_s2t_ = thr_copy_s2t_sfa.partition_S(tCsSFA_compact)
        tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t_sfa, tCsSFA_s2t_)
        tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA_compact)
        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t)

        local_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major,
            self.b_major,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_tiler_mn,
        )
        local_mma.set(tcgen05.Field.ACCUMULATE, False)
        for kb in cutlass.range_constexpr(num_k_blocks):
            tCtSFA_k = cute.slice_(tCtSFA_cur, (None, None, kb * self.sf_k_step, None))
            tCtSFB_k = cute.slice_(tCtSFB, (None, None, kb * self.sf_k_step, None))
            local_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
            local_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
            cute.gemm(
                local_mma,
                acc_cur,
                tCrA_kv[None, None, kb, kv_st],
                tCrB_qp[None, None, kb, 0],
                acc_cur,
            )
            local_mma.set(tcgen05.Field.ACCUMULATE, True)

    @cute.jit
    def _pos_block4_f16_reg(
        self,
        tTR_rAcc,
        frag_off: cutlass.Constexpr,
        w_f16,
        wp_off: cutlass.Constexpr,
        p01,
        p23,
    ):
        x4 = _subview(tTR_rAcc, frag_off, 4)
        a01 = native_pack_relu(cutlass.Float16, x4[0], x4[1])
        a23 = native_pack_relu(cutlass.Float16, x4[2], x4[3])
        p01 = native_fma(cutlass.Float16, a01, w_f16[wp_off + 0], p01)
        p23 = native_fma(cutlass.Float16, a23, w_f16[wp_off + 1], p23)
        return p01, p23

    @cute.jit
    def _finish_query_margin_f16_fast(
        self,
        p01,
        p23,
        tTR_rAcc,
        neg_frag_off: cutlass.Constexpr,
        w_f16_tail_q,
        neg_tau_eff,
        cguard,
        knorm_val,
    ):
        """Return signed margin `ub - tau_eff` (>= 0 or NaN -> survive); bounds fused 1x/4q!"""
        neg4 = _subview(tTR_rAcc, neg_frag_off, 4)
        neg_ded = cutlass.Float32(0.0)
        if cutlass.const_expr(self.num_neg_dirs == 1):
            a_ex = native_pack_relu(cutlass.Float16, neg4[0], neg4[1])
            p01 = native_fma(cutlass.Float16, a_ex, w_f16_tail_q, p01)
            neg_ded = _fmax_nan(cutlass.Float32(0.0), neg4[2] + neg4[3])
        else:
            neg0 = neg4[0] + neg4[1]
            neg1 = neg4[2] + neg4[3]
            neg_ded = _fmax_nan(cutlass.Float32(0.0), _fmax_nan(neg0, neg1))

        p_sum = native_add(cutlass.Float16, p01, p23)
        pos_sum = _f16x2_hsum_f32(p_sum)
        return (pos_sum - neg_ded) + _fma_f32(cguard, knorm_val, neg_tau_eff)

    @cute.jit
    def _probe_body(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sf_kv: cute.CopyAtom,
        mSF_KV_tma: cute.Tensor,
        tma_atom_knorm: cute.CopyAtom,
        mKNorm_tma: cute.Tensor,
        tma_atom_qp: cute.CopyAtom,
        mB_qp: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        tma_atom_wp: cute.CopyAtom,
        mW_qp: cute.Tensor,
        mGuard: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        thresholds: cute.Tensor,
        wave_tiles: cute.Tensor,
        surv_ids: cute.Tensor,
        surv_cnt: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_macro_blocks: cutlass.Int32,
        entries: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_kv: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_qp: cute.ComposedLayout,
        w_smem_layout_qp: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
        knorm_smem_layout_staged: cute.Layout,
        sf_q_smem_layout_staged: cute.Layout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_chunk_smem_layout: cute.Layout,
        sfb_chunk_smem_layout: cute.Layout,
        copy_atom_s2t: cute.CopyAtom,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        smem = indexer_memory.SmemAllocator()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()

        is_math_warp = warp_idx < 16
        is_tma_0 = warp_idx == 16
        is_tma_1 = warp_idx == 17
        is_umma_0 = warp_idx == 18
        is_umma_1 = warp_idx == 19

        storage = smem.allocate(SharedStorage)

        sKV_0 = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_kv.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_kv.inner,
        )
        sKV_1 = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_kv.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_kv.inner,
        )
        sSF_KV_0 = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_kv_smem_layout_staged,
            byte_alignment=512,
        )
        sSF_KV_1 = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_kv_smem_layout_staged,
            byte_alignment=512,
        )
        sKNorm_0 = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=knorm_smem_layout_staged,
            byte_alignment=512,
        )
        sKNorm_1 = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=knorm_smem_layout_staged,
            byte_alignment=512,
        )
        sQ_probe = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_qp.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_qp.inner,
        )
        sSF_Q = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_q_smem_layout_staged,
            byte_alignment=512,
        )
        sW_probe = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=w_smem_layout_qp,
            byte_alignment=128,
        )
        sW_probe_1d = cute.make_tensor(
            sW_probe.iterator, cute.make_layout((self.w_stage_stride,))
        )
        sQMeta_f32 = smem.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout((self.block_q_macro, 2), stride=(2, 1)),
            byte_alignment=16,
        )
        # Per-subgroup conservative union bounds [min_ks, max_ke - min_ks] for 1x/4q check!
        sSgBounds = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_subgroups, 2), stride=(2, 1)),
            byte_alignment=16,
        )
        sTiles = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout(self.ratchet_max_smem_tiles),
            byte_alignment=128,
        )
        sSurvBuf = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((16, 64), stride=(64, 1)),
            byte_alignment=128,
        )

        for _ti in cutlass.range(tidx, entries, self.threads_per_cta):
            sTiles[_ti] = cutlass.Uint16(cutlass.Uint32(wave_tiles[0, _ti]))

        if is_tma_0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_kv_stages):
                    cute.arch.mbarrier_init(storage.kv_full_mbar_0.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.kv_empty_mbar_0.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.kv_full_mbar_1.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(storage.kv_empty_mbar_1.data_ptr() + i, 1)
                cute.arch.mbarrier_init(storage.q_full_mbar.data_ptr(), 1)
                cute.arch.mbarrier_init(storage.q_empty_mbar.data_ptr(), 512 + 2)
                cute.arch.mbarrier_init(storage.umma_full_mbar_0.data_ptr(), 1)
                cute.arch.mbarrier_init(storage.umma_empty_mbar_0.data_ptr(), 256)
                cute.arch.mbarrier_init(storage.umma_full_mbar_1.data_ptr(), 1)
                cute.arch.mbarrier_init(storage.umma_empty_mbar_1.data_ptr(), 256)
                cute.arch.mbarrier_init(storage.sfb_war_mbar.data_ptr(), 2)

            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sf_kv)
            cpasync.prefetch_descriptor(tma_atom_knorm)
            cpasync.prefetch_descriptor(tma_atom_qp)
            cpasync.prefetch_descriptor(tma_atom_sf_q)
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

        gA = cute.local_tile(
            mA_mkl, (self.block_kv, self.head_dim), coord=(None, None, None)
        )
        sKV_0_tma = cute.make_tensor(
            sKV_0.iterator, cute.group_modes(a_tma_smem_layout.outer, 0, 2)
        )
        sKV_1_tma = cute.make_tensor(
            sKV_1.iterator, cute.group_modes(a_tma_smem_layout.outer, 0, 2)
        )
        tAsA_0, tAgA_0 = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), sKV_0_tma, cute.group_modes(gA, 0, 2)
        )
        tAsA_1, tAgA_1 = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), sKV_1_tma, cute.group_modes(gA, 0, 2)
        )

        gSF_KV = cute.local_tile(mSF_KV_tma, (self.block_kv,), coord=(None, None))
        tSsSF_KV_0, tSgSF_KV_0 = cpasync.tma_partition(
            tma_atom_sf_kv, 0, cute.make_layout(1),
            cute.make_tensor(sSF_KV_0.iterator, sf_kv_smem_layout_staged), gSF_KV
        )
        tSsSF_KV_1, tSgSF_KV_1 = cpasync.tma_partition(
            tma_atom_sf_kv, 0, cute.make_layout(1),
            cute.make_tensor(sSF_KV_1.iterator, sf_kv_smem_layout_staged), gSF_KV
        )

        gKNorm = cute.local_tile(mKNorm_tma, (self.block_kv,), coord=(None, None))
        tSsKNorm_0, tSgKNorm_0 = cpasync.tma_partition(
            tma_atom_knorm, 0, cute.make_layout(1),
            cute.make_tensor(sKNorm_0.iterator, knorm_smem_layout_staged), gKNorm
        )
        tSsKNorm_1, tSgKNorm_1 = cpasync.tma_partition(
            tma_atom_knorm, 0, cute.make_layout(1),
            cute.make_tensor(sKNorm_1.iterator, knorm_smem_layout_staged), gKNorm
        )

        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        gB_qp = cute.local_tile(
            mB_qp, cute.slice_(self.mma_tiler, (0, None, None)), (None, None)
        )
        tCgB_qp = thr_mma.partition_B(gB_qp)
        tBsB_qp, tBgB_qp = cpasync.tma_partition(
            tma_atom_qp, 0, b_cta_layout,
            cute.group_modes(sQ_probe, 0, 3), cute.group_modes(tCgB_qp, 0, 3)
        )
        tBgB_qp = tBgB_qp[(None, None, 0)]

        tSF_Q_sSF_Q, tSF_Q_gSF_Q = cpasync.tma_partition(
            tma_atom_sf_q, 0, cute.make_layout((1,)),
            cute.group_modes(sSF_Q, 0, 1), cute.group_modes(mSF_Q_tma, 0, 1)
        )

        gW_qp = cute.local_tile(mW_qp, (self.N,), coord=(None,))
        tWsW_qp, tWgW_qp = cpasync.tma_partition(
            tma_atom_wp, 0, cute.make_layout((1,)),
            cute.group_modes(sW_probe, 0, 1), cute.group_modes(gW_qp, 0, 1)
        )

        tCrA_0 = tiled_mma.make_fragment_A(sKV_0)
        tCrA_1 = tiled_mma.make_fragment_A(sKV_1)
        tCrB_qp = tiled_mma.make_fragment_B(sQ_probe)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_shape_staged = cute.append(acc_shape, 1)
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
            barrier_id=1, num_threads=self.num_math_threads + 64
        )
        tmem = indexer_memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=False,
            arch=self.arch_str,
        )

        grid_z = cute.arch.grid_dim()[2]
        start_macro = num_macro_blocks - 1 - bidz
        bank_cap = surv_ids.shape[1] // self.num_surv_banks

        if not is_math_warp:
            cute.arch.warpgroup_reg_dealloc(self.store_registers)

        # =====================================================================
        # WARP 16: TMA_0 (Q + SF_Q + W + sQMeta + Even KV_0 + SF_KV_0 + KNorm_0)
        # =====================================================================
        if is_tma_0:
            lane_q = cute.arch.lane_idx()
            q_ring = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            macro_idx = start_macro
            while macro_idx >= 0:
                if q_ring >= 1:
                    cute.arch.mbarrier_wait(storage.q_empty_mbar.data_ptr(), (q_ring - 1) & 1)

                if lane_q < self.block_q_macro:
                    q_abs = macro_idx * self.block_q_macro + lane_q
                    q_row = min(q_abs, num_q_tokens - 1)
                    t_raw = thresholds[q_row]
                    if t_raw != t_raw:
                        t_raw = cutlass.Float32(float("-inf"))
                    e_raw = mGuard[q_row, 1]
                    # Pre-fold eta + 0.002 FP16 subnormal bound + downward FP32 rounding slack once in TMA_0!
                    tau_eff = (
                        t_raw - e_raw - cutlass.Float32(0.002)
                        - cutlass.Float32(1.0e-5) * abs(t_raw)
                        - cutlass.Float32(1.0e-30)
                    )
                    ks_q = mStarts[q_row]
                    ke_q = mEnds[q_row]
                    inactive_q = (q_abs >= num_q_tokens) | (ke_q <= ks_q)
                    sQMeta_f32[lane_q, 0] = (
                        cutlass.Float32(float("-inf")) if inactive_q else (-tau_eff)
                    )
                    sQMeta_f32[lane_q, 1] = (
                        cutlass.Float32(0.0) if inactive_q else mGuard[q_row, 0]
                    )
                if lane_q < self.num_subgroups:
                    min_ks = cutlass.Int32(2147483647)
                    max_ke = cutlass.Int32(0)
                    for q_o in cutlass.range_constexpr(4):
                        qa = macro_idx * self.block_q_macro + lane_q * 4 + q_o
                        if qa < num_q_tokens:
                            ks_i = mStarts[qa]
                            ke_i = mEnds[qa]
                            if ke_i > ks_i:
                                min_ks = min(min_ks, ks_i)
                                max_ke = max(max_ke, ke_i)
                    if max_ke <= min_ks:
                        min_ks = cutlass.Int32(0)
                        max_ke = cutlass.Int32(0)
                    sSgBounds[lane_q, 0] = min_ks
                    sSgBounds[lane_q, 1] = max_ke - min_ks
                cute.arch.sync_warp()

                q_bar = storage.q_full_mbar.data_ptr()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_bar, self.qw_tx_bytes)
                cute.copy(
                    tma_atom_qp, tBgB_qp[(None, macro_idx)], tBsB_qp[(None, 0)],
                    tma_bar_ptr=q_bar, mcast_mask=b_mcast_mask,
                )
                cute.copy(
                    tma_atom_sf_q, tSF_Q_gSF_Q[(None, macro_idx)], tSF_Q_sSF_Q[(None, 0)],
                    tma_bar_ptr=q_bar,
                )
                cute.copy(
                    tma_atom_wp, tWgW_qp[(None, macro_idx)], tWsW_qp[(None, 0)],
                    tma_bar_ptr=q_bar,
                )
                q_ring = q_ring + 1

                p = cutlass.Int32(0)
                while p < entries:
                    kv_st = kv_ring & self.num_kv_mask
                    kn_st = kv_ring & self.num_knorm_mask
                    if kv_ring >= self.num_kv_stages:
                        kv_empty_ph = ((kv_ring - self.num_kv_stages) >> self.num_kv_shift) & 1
                        cute.arch.mbarrier_wait(storage.kv_empty_mbar_0.data_ptr() + kv_st, kv_empty_ph)
                    phys_blk = cutlass.Int32(cutlass.Uint32(sTiles[p])) * 2
                    bar_ptr = storage.kv_full_mbar_0.data_ptr() + kv_st
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_ptr, self.kv_tx_bytes)
                    cute.copy(
                        tma_atom_a, tAgA_0[(None, 0, 0, phys_blk)], tAsA_0[(None, kv_st)],
                        tma_bar_ptr=bar_ptr, mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sf_kv, tSgSF_KV_0[(None, 0, phys_blk)], tSsSF_KV_0[(None, kv_st)],
                        tma_bar_ptr=bar_ptr,
                    )
                    cute.copy(
                        tma_atom_knorm, tSgKNorm_0[(None, 0, phys_blk)], tSsKNorm_0[(None, kn_st)],
                        tma_bar_ptr=bar_ptr,
                    )
                    kv_ring = kv_ring + 1
                    p = p + 1

                macro_idx = macro_idx - grid_z

        # =====================================================================
        # WARP 17: TMA_1 (Odd KV_1 + SF_KV_1 + KNorm_1)
        # =====================================================================
        elif is_tma_1:
            kv_ring = cutlass.Int32(0)
            macro_idx = start_macro
            while macro_idx >= 0:
                p = cutlass.Int32(0)
                while p < entries:
                    kv_st = kv_ring & self.num_kv_mask
                    kn_st = kv_ring & self.num_knorm_mask
                    if kv_ring >= self.num_kv_stages:
                        kv_empty_ph = ((kv_ring - self.num_kv_stages) >> self.num_kv_shift) & 1
                        cute.arch.mbarrier_wait(storage.kv_empty_mbar_1.data_ptr() + kv_st, kv_empty_ph)
                    phys_blk = cutlass.Int32(cutlass.Uint32(sTiles[p])) * 2 + 1
                    bar_ptr = storage.kv_full_mbar_1.data_ptr() + kv_st
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_ptr, self.kv_tx_bytes)
                    cute.copy(
                        tma_atom_a, tAgA_1[(None, 0, 0, phys_blk)], tAsA_1[(None, kv_st)],
                        tma_bar_ptr=bar_ptr, mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_sf_kv, tSgSF_KV_1[(None, 0, phys_blk)], tSsSF_KV_1[(None, kv_st)],
                        tma_bar_ptr=bar_ptr,
                    )
                    cute.copy(
                        tma_atom_knorm, tSgKNorm_1[(None, 0, phys_blk)], tSsKNorm_1[(None, kn_st)],
                        tma_bar_ptr=bar_ptr,
                    )
                    kv_ring = kv_ring + 1
                    p = p + 1

                macro_idx = macro_idx - grid_z

        # =====================================================================
        # WARP 18: UMMA_0 (Owns SFB publish + Group 0 kind::mxf4 UMMA)
        # =====================================================================
        elif is_umma_0:
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 64)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            acc_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)[(None, None, None, 0)]

            sf_base = self.num_tmem_alloc_cols * 2
            tCtSFA_0 = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + sf_base, dtype=self.sf_dtype), tmem_sfa_layout
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + sf_base + self.num_sfa_tmem_cols * 2, dtype=self.sf_dtype),
                tmem_sfb_layout,
            )
            num_k_blocks = cute.size(tCrA_0.shape[2])

            q_ring = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)
            macro_idx = start_macro
            while macro_idx >= 0:
                cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr(), q_ring & 1)
                for atom_idx in cutlass.range_constexpr(self.N_padded // 128):
                    utccp_required_smem_warp_transpose(sSF_Q.iterator + atom_idx * 128)
                cute.arch.fence_view_async_shared()

                if q_ring > 0:
                    cute.arch.mbarrier_wait(storage.sfb_war_mbar.data_ptr(), (q_ring - 1) & 1)

                sSF_Q_ue8m0 = cute.recast_tensor(sSF_Q, Float8E8M0FNU)
                sSF_Q_chunk = cute.make_tensor(sSF_Q_ue8m0.iterator, sfb_chunk_smem_layout)
                tCsSFB_compact = cute.filter_zeros(sSF_Q_chunk)
                tCtSFB_compact = cute.filter_zeros(tCtSFB)
                tiled_copy_s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_compact)
                thr_copy_s2t_sfb = tiled_copy_s2t_sfb.get_slice(0)
                tCsSFB_s2t_ = thr_copy_s2t_sfb.partition_S(tCsSFB_compact)
                tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t_sfb, tCsSFB_s2t_)
                tCtSFB_s2t = thr_copy_s2t_sfb.partition_D(tCtSFB_compact)
                cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t)
                tmem_thread_fence(before=True)
                subset_barrier(barrier_id=2, number_of_threads=64)
                tmem_thread_fence(before=False)

                p = cutlass.Int32(0)
                while p < entries:
                    kv_st = kv_ring & self.num_kv_mask
                    kv_ph = (kv_ring >> self.num_kv_shift) & 1
                    cute.arch.mbarrier_wait(storage.kv_full_mbar_0.data_ptr() + kv_st, kv_ph)
                    if umma_ring >= 1:
                        cute.arch.mbarrier_wait(storage.umma_empty_mbar_0.data_ptr(), (umma_ring - 1) & 1)
                    self._issue_mxf4_tile(
                        sSF_KV_0, sfa_chunk_smem_layout, copy_atom_s2t,
                        tCtSFA_0, tCtSFB, acc_0, tCrA_0, tCrB_qp, kv_st, num_k_blocks,
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(storage.kv_empty_mbar_0.data_ptr() + kv_st, None, self.cta_group)
                        tcgen05.commit(storage.umma_full_mbar_0.data_ptr(), None, self.cta_group)
                    kv_ring = kv_ring + 1
                    umma_ring = umma_ring + 1
                    p = p + 1

                with cute.arch.elect_one():
                    tcgen05.commit(storage.q_empty_mbar.data_ptr(), None, self.cta_group)
                    tcgen05.commit(storage.sfb_war_mbar.data_ptr(), None, self.cta_group)
                q_ring = q_ring + 1
                macro_idx = macro_idx - grid_z

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 64)

        # =====================================================================
        # WARP 19: UMMA_1 (Group 1 kind::mxf4 UMMA — runs concurrently with UMMA_0!)
        # =====================================================================
        elif is_umma_1:
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 64)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            acc_1 = cute.make_tensor(
                tmem_ptr + self.num_tmem_alloc_cols, tCtAcc_fake_staged.layout
            )[(None, None, None, 0)]

            sf_base = self.num_tmem_alloc_cols * 2
            tCtSFA_1 = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + sf_base + self.num_sfa_tmem_cols, dtype=self.sf_dtype),
                tmem_sfa_layout,
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + sf_base + self.num_sfa_tmem_cols * 2, dtype=self.sf_dtype),
                tmem_sfb_layout,
            )
            num_k_blocks = cute.size(tCrA_1.shape[2])

            q_ring = cutlass.Int32(0)
            kv_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)
            macro_idx = start_macro
            while macro_idx >= 0:
                cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr(), q_ring & 1)
                subset_barrier(barrier_id=2, number_of_threads=64)
                tmem_thread_fence(before=False)

                p = cutlass.Int32(0)
                while p < entries:
                    kv_st = kv_ring & self.num_kv_mask
                    kv_ph = (kv_ring >> self.num_kv_shift) & 1
                    cute.arch.mbarrier_wait(storage.kv_full_mbar_1.data_ptr() + kv_st, kv_ph)
                    if umma_ring >= 1:
                        cute.arch.mbarrier_wait(storage.umma_empty_mbar_1.data_ptr(), (umma_ring - 1) & 1)
                    self._issue_mxf4_tile(
                        sSF_KV_1, sfa_chunk_smem_layout, copy_atom_s2t,
                        tCtSFA_1, tCtSFB, acc_1, tCrA_1, tCrB_qp, kv_st, num_k_blocks,
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(storage.kv_empty_mbar_1.data_ptr() + kv_st, None, self.cta_group)
                        tcgen05.commit(storage.umma_full_mbar_1.data_ptr(), None, self.cta_group)
                    kv_ring = kv_ring + 1
                    umma_ring = umma_ring + 1
                    p = p + 1

                with cute.arch.elect_one():
                    tcgen05.commit(storage.q_empty_mbar.data_ptr(), None, self.cta_group)
                    tcgen05.commit(storage.sfb_war_mbar.data_ptr(), None, self.cta_group)
                q_ring = q_ring + 1
                macro_idx = macro_idx - grid_z

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 64)

        # =====================================================================
        # WARPS 0..15: 4 MATH WARP-GROUPS (112 regs -> 0 spills, 100% reg weights+meta!)
        # =====================================================================
        elif is_math_warp:
            cute.arch.warpgroup_reg_alloc(self.math_registers)
            tmem.allocate(self.num_tmem_alloc_cols_total)
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 64)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

            wg = warp_idx // 4          # 0, 1, 2, 3
            math_group = wg // 2        # 0 (even KV) or 1 (odd KV)
            sub_wg = wg & 1             # 0 (subgroup 0: q0..q3) or 1 (subgroup 1: q4..q7)
            local_tidx = tidx % 128
            local_warp = local_tidx // 32
            lane = cute.arch.lane_idx()

            grp_tmem_ptr = tmem_ptr + math_group * self.num_tmem_alloc_cols
            tAcc_grp = cute.make_tensor(grp_tmem_ptr, tCtAcc_fake_staged.layout)[(None, None, None, 0)][((None, None), 0, 0)]
            tAcc_epi = cute.flat_divide(tAcc_grp, epi_sub_mn)
            tiled_copy_ref = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])
            thr_copy_ref = tiled_copy_ref.get_slice(local_tidx)
            cC = cute.make_identity_tensor(epi_sub_mn)
            tTR_cC = thr_copy_ref.partition_D(cC)
            m_coord = tTR_cC[0][0]
            tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)
            tTR_slot = thr_copy_ref.partition_S(tAcc_epi)

            # V5D: 100% ALL weights + ALL Q-meta in registers (0 sW/sQMeta LDS, 0 spills, 78.1% SM issue!):
            #   S=16: 6/7 pairs/q (24/28 regs, x32)
            #   S=20: 8/9 pairs/q (32/36 regs, x16)
            #   S=24: 10/11 pairs/q (40/44 regs, x16)
            reg_pairs_per_q = (self.probe_slots - (2 if self.num_neg_dirs == 1 else 4)) // 2
            w_f16 = cute.make_rmem_tensor((self.rows_per_wg * reg_pairs_per_q,), cutlass.Uint32)
            ntau_reg = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Float32)
            cg_reg = cute.make_rmem_tensor((self.rows_per_wg,), cutlass.Float32)
            z_u32 = cutlass.Uint32(0)
            w_up_scale = cutlass.Float32(2.016) if cutlass.const_expr(self.use_relu_trick) else cutlass.Float32(1.008)

            wg_cols = self.probe_slots * self.rows_per_wg
            w_base_wg = sub_wg * wg_cols
            qm_base = sub_wg * self.rows_per_wg
            max_sg_rows = surv_cnt.shape[0]
            bank_id = math_group * 4 + local_warp
            bank_base = bank_id * bank_cap

            u_full_bar = storage.umma_full_mbar_0.data_ptr()
            u_empty_bar = storage.umma_empty_mbar_0.data_ptr()
            knorm_ptr = sKNorm_0.iterator
            if math_group == 1:
                u_full_bar = storage.umma_full_mbar_1.data_ptr()
                u_empty_bar = storage.umma_empty_mbar_1.data_ptr()
                knorm_ptr = sKNorm_1.iterator
            sKNorm_grp = cute.make_tensor(knorm_ptr, knorm_smem_layout_staged)

            q_ring = cutlass.Int32(0)
            umma_ring = cutlass.Int32(0)
            macro_idx = start_macro
            while macro_idx >= 0:
                cute.arch.mbarrier_wait(storage.q_full_mbar.data_ptr(), q_ring & 1)
                sg_id = macro_idx * self.num_subgroups + sub_wg
                sg_ks = sSgBounds[sub_wg, 0]
                sg_kl = sSgBounds[sub_wg, 1]

                for q_off in cutlass.range_constexpr(self.rows_per_wg):
                    ntau_reg[q_off] = sQMeta_f32[qm_base + q_off, 0]
                    cg_reg[q_off] = sQMeta_f32[qm_base + q_off, 1]
                    wq_base = w_base_wg + q_off * self.probe_slots
                    for pp in cutlass.range_constexpr(reg_pairs_per_q):
                        w_f16[q_off * reg_pairs_per_q + pp] = native_pack(
                            cutlass.Float16,
                            sW_probe_1d[wq_base + pp * 2 + 0] * w_up_scale,
                            sW_probe_1d[wq_base + pp * 2 + 1] * w_up_scale,
                        )

                buf_head = cutlass.Int32(0)
                buf_tail = cutlass.Int32(0)

                p = cutlass.Int32(0)
                while p < entries:
                    kv_pos = (cutlass.Int32(cutlass.Uint32(sTiles[p])) * 2 + math_group) * 128 + m_coord
                    cute.arch.mbarrier_wait(u_full_bar, umma_ring & 1)
                    knorm_val = sKNorm_grp[m_coord, umma_ring & self.num_knorm_mask]

                    m_max = cutlass.Float32(float("-inf"))
                    if cutlass.const_expr(self.probe_slots == 16):
                        for sub in cutlass.range_constexpr(2):
                            cute.copy(tiled_copy_ref, tTR_slot[(None, None, None, 0, sub_wg * 2 + sub)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            if cutlass.const_expr(sub == 1):
                                cute.arch.mbarrier_arrive(u_empty_bar)
                            for q_in_sub in cutlass.range_constexpr(2):
                                q_off = sub * 2 + q_in_sub
                                f_base = q_in_sub * 16
                                wp_q = q_off * reg_pairs_per_q
                                p01, p23 = self._pos_block4_f16_reg(tTR_rAcc, f_base + 0, w_f16, wp_q + 0, z_u32, z_u32)
                                p01, p23 = self._pos_block4_f16_reg(tTR_rAcc, f_base + 4, w_f16, wp_q + 2, p01, p23)
                                p01, p23 = self._pos_block4_f16_reg(tTR_rAcc, f_base + 8, w_f16, wp_q + 4, p01, p23)
                                wt = w_f16[wp_q + 6] if cutlass.const_expr(self.num_neg_dirs == 1) else z_u32
                                mq = self._finish_query_margin_f16_fast(
                                    p01, p23, tTR_rAcc, f_base + 12, wt,
                                    ntau_reg[q_off], cg_reg[q_off], knorm_val,
                                )
                                m_max = mq if cutlass.const_expr(q_off == 0) else _fmax_nan(m_max, mq)
                    else:
                        # S=20 (5x16 = 80 cols) and S=24 (6x16 = 96 cols): 100% reg weights + meta -> 0 spills, 78.1% issue!
                        n_subs = wg_cols // 16
                        tail_slot = self.probe_slots - 4
                        tail_pair = tail_slot // 2
                        p01 = z_u32
                        p23 = z_u32
                        for sub in cutlass.range_constexpr(n_subs):
                            cute.copy(tiled_copy_ref, tTR_slot[(None, None, None, 0, sub_wg * n_subs + sub)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            if cutlass.const_expr(sub == n_subs - 1):
                                cute.arch.mbarrier_arrive(u_empty_bar)
                            for off in cutlass.range_constexpr(0, 16, 4):
                                col_abs = sub * 16 + off
                                q_off = col_abs // self.probe_slots
                                slot = col_abs % self.probe_slots
                                wp_q = q_off * reg_pairs_per_q
                                if cutlass.const_expr(slot == 0):
                                    p01, p23 = self._pos_block4_f16_reg(tTR_rAcc, off, w_f16, wp_q, z_u32, z_u32)
                                elif cutlass.const_expr(slot < tail_slot):
                                    p01, p23 = self._pos_block4_f16_reg(tTR_rAcc, off, w_f16, wp_q + (slot // 2), p01, p23)
                                else:
                                    wt = w_f16[wp_q + tail_pair] if cutlass.const_expr(self.num_neg_dirs == 1) else z_u32
                                    mq = self._finish_query_margin_f16_fast(
                                        p01, p23, tTR_rAcc, off, wt,
                                        ntau_reg[q_off], cg_reg[q_off], knorm_val,
                                    )
                                    m_max = mq if cutlass.const_expr(q_off == 0) else _fmax_nan(m_max, mq)

                    surv_g = (~(m_max < cutlass.Float32(0.0))) & _within_length(kv_pos, sg_ks, sg_kl)

                    w_mask = cute.arch.vote_ballot_sync(surv_g)
                    if w_mask != 0:
                        w_cnt = cutlass.Int32(cute.arch.popc(w_mask))
                        lane_off = cutlass.Int32(cute.arch.popc(w_mask & ((cutlass.Uint32(1) << lane) - 1)))
                        if surv_g:
                            sSurvBuf[warp_idx, (buf_tail + lane_off) & 63] = kv_pos
                        buf_tail = buf_tail + w_cnt
                        if buf_tail - buf_head >= 32:
                            cute.arch.sync_warp()
                            g_slot = buf_head + lane
                            if (sg_id < max_sg_rows) & (g_slot < bank_cap):
                                surv_ids[sg_id, bank_base + g_slot] = sSurvBuf[warp_idx, g_slot & 63]
                            buf_head = buf_head + 32

                    umma_ring = umma_ring + 1
                    p = p + 1

                rem = buf_tail - buf_head
                if rem > 0:
                    cute.arch.sync_warp()
                    if lane < rem:
                        g_slot = buf_head + lane
                        if (sg_id < max_sg_rows) & (g_slot < bank_cap):
                            surv_ids[sg_id, bank_base + g_slot] = sSurvBuf[warp_idx, g_slot & 63]

                if (lane == 0) & (sg_id < max_sg_rows):
                    surv_cnt[sg_id, bank_id] = buf_tail

                cute.arch.mbarrier_arrive(storage.q_empty_mbar.data_ptr())
                q_ring = q_ring + 1
                macro_idx = macro_idx - grid_z

            subset_barrier(barrier_id=15, number_of_threads=self.num_math_threads + 64)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


@functools.lru_cache(maxsize=64)
def compile_fp4_dual_group_probe_filter(
    *,
    probe_slots: int,
    max_smem_tiles: int,
    sms: int,
    num_neg_dirs: int = 1,
    use_relu_trick: bool = True,
    remove_online_sf_transpose: bool = True,
    pdl: bool = True,
    maxrregcount: int = 0,
    num_heads: int = 32,
):
    """Compile and cache 640-thread Dual-Group MXFP4 Streaming Probe Filter via TVM-FFI."""
    kernel_obj = FP4DualGroupProbeFilterKernel(
        probe_slots=probe_slots,
        num_neg_dirs=num_neg_dirs,
        head_dim=128,
        num_sms=sms,
        use_relu_trick=use_relu_trick,
        remove_online_sf_transpose=remove_online_sf_transpose,
        ratchet_max_smem_tiles=max_smem_tiles,
        pdl=pdl,
        num_heads=num_heads,
    )

    kv_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 64), stride_order=(1, 0), assumed_align=16
    )
    sfk_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    knorm_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    qp_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(), 64), stride_order=(1, 0), assumed_align=16
    )
    sfq_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (kernel_obj.N_padded, cute.sym_int()),
        stride_order=(0, 1),
        assumed_align=16,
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
    surv_cnt_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), 12), stride_order=(1, 0), assumed_align=16
    )
    gate_t = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (1,), stride_order=(0,), assumed_align=16
    )

    compile_opts = "--enable-tvm-ffi"
    if maxrregcount > 0:
        compile_opts += f" --ptxas-options=--maxrregcount={maxrregcount}"
    return cute.compile(
        kernel_obj,
        kv_t,
        sfk_t,
        knorm_t,
        qp_t,
        sfq_t,
        wp_t,
        guard_t,
        starts_t,
        ends_t,
        thresh_t,
        tiles_t,
        surv_ids_t,
        surv_cnt_t,
        gate_t,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=compile_opts,
    )
