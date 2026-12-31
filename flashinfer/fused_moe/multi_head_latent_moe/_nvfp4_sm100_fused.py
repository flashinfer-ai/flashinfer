# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100 CuTeDSL native 2-CTA Fused NVFP4 MLP kernel for MHL-MoE (D=256, I%256==0)."""

import functools
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from . import _nvfp4_sm100

__all__ = [
    "BLOCK_M",
    "D_DIM",
    "I_DIM",
    "CuteDslSm100Nvfp4FusedConfig",
    "CuteDslSm100Nvfp4Fused",
    "run_experts_fused_nvfp4_sm100",
]

BLOCK_M = _nvfp4_sm100.BLOCK_M
D_DIM = 256
I_DIM = 1280
SF_VEC_SIZE = _nvfp4_sm100.SF_VEC_SIZE
_RESERVED_SMEM = _nvfp4_sm100._RESERVED_SMEM

_CAP_ACC = _nvfp4_sm100._CAP_ACC
_UP_BIAS = _nvfp4_sm100._UP_BIAS
_HALF_ALPHA_INV32K = _nvfp4_sm100._HALF_ALPHA_INV32K
_HIDDEN_GAIN = _nvfp4_sm100._HIDDEN_GAIN
_HIDDEN_GAIN_DIV6 = _nvfp4_sm100._HIDDEN_GAIN_DIV6
_FC2_SCALE = _nvfp4_sm100._FC2_SCALE


def _fake_5d(c1: int, c2: int, c3: int, c4: int):
    return cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN,
        (cute.sym_int(), c1, c2, c3, c4),
        stride_order=(4, 3, 2, 1, 0),
        assumed_align=16,
    )


class CuteDslSm100Nvfp4FusedConfig:
    """KernelConfig for 2-CTA 3-WG BN1=64/BN2=128 SM100 Fused NVFP4 MHL-MoE (epi_n=64, cross-tile prefill)."""

    def __init__(
        self,
        dim: int = D_DIM,
        inter: int = I_DIM,
        *,
        w1_pair_stages: int = 4,
        w2_stages: int = 4,
        epi_regs: int = 144,
        prod_regs: int = 64,
        work_stages: int = 4,
        pdl: bool = True,
    ) -> None:
        if dim != D_DIM or inter < 512 or inter % 256 != 0:
            raise ValueError(
                f"fused NVFP4 requires D=256 and I >= 512 (I % 256 == 0), got D={dim} I={inter}"
            )
        if work_stages < 1:
            raise ValueError(f"work_stages must be >= 1, got {work_stages}")

        self.dim = dim
        self.inter = inter
        self.bm = 128
        self.num_k2_steps = inter // 256
        self.num_acc_stage = 3
        self.a_bufs = 2
        self.h_bufs = 2
        self.epi_n = 64
        self.t2r_rep = 16
        self.total_c_stages = 4
        self.work_stages = work_stages
        self.pdl = bool(pdl)

        self.mma_warp = 12
        self.tma_warp = 13
        self.gather_warp = 14
        self.sched_warp = 15
        self.threads = 32 * 16

        init_regs = (65536 // self.threads) // 8 * 8
        ctapool_regs = self.threads * init_regs
        if (
            epi_regs < init_regs
            or epi_regs > 256
            or epi_regs % 8 != 0
            or prod_regs < 24
            or prod_regs > init_regs
            or prod_regs % 8 != 0
        ):
            raise ValueError(
                f"invalid setmaxnreg (initial {init_regs}/thr): epi={epi_regs} prod={prod_regs}"
            )
        if 384 * epi_regs + 128 * prod_regs > ctapool_regs:
            raise ValueError(
                f"CTAPOOL RF budget exceeded: 384*{epi_regs} + 128*{prod_regs} > {ctapool_regs}"
            )
        self.epi_regs = epi_regs
        self.prod_regs = prod_regs

        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
        self.acc_dtype = cutlass.Float32
        self.c_dtype = cutlass.BFloat16
        self.cluster_shape_mn = (2, 1)
        self.mma_tiler_fc1 = (256, 64, 256)
        self.mma_tiler_fc2 = (256, 128, 256)
        self.mma_tiler_sfb = (128, 128, 256)

        a_bytes = self.a_bufs * (128 * 128 + 128 * 16)
        h_bytes = self.h_bufs * (128 * 128 + 128 * 16)
        c_bytes = self.total_c_stages * (128 * self.epi_n * 2)
        w2_bytes = w2_stages * (64 * 128 + 128 * 16)
        work_bytes = work_stages * 32
        w1_pair_bytes = 2 * 32 * 128 + 128 * 16
        smem_cap = utils.get_smem_capacity_in_bytes("sm_100")
        max_w1p = (
            smem_cap
            - a_bytes
            - h_bytes
            - c_bytes
            - w2_bytes
            - work_bytes
            - _RESERVED_SMEM
        ) // w1_pair_bytes
        if w1_pair_stages < 2 or w1_pair_stages > max_w1p or w2_stages < 2:
            raise ValueError(
                f"w1_pair_stages={w1_pair_stages} out of [2, {max_w1p}] or w2_stages={w2_stages} < 2"
            )
        self.w1_pair_stages = w1_pair_stages
        self.w2_stages = w2_stages
        self.num_tmem_alloc_cols = 512

    @property
    def key(self) -> Tuple[int, ...]:
        return (
            self.dim,
            self.inter,
            self.w1_pair_stages,
            self.w2_stages,
            self.epi_regs,
            self.prod_regs,
            self.work_stages,
            int(self.pdl),
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CuteDslSm100Nvfp4FusedConfig) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def make_tiled_mma(self):
        tiled_mma_fc1 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC_SIZE,
            tcgen05.CtaGroup.TWO,
            (256, 64),
        )
        tiled_mma_fc2 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC_SIZE,
            tcgen05.CtaGroup.TWO,
            (256, 128),
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC_SIZE,
            tcgen05.CtaGroup.ONE,
            (128, 128),
        )
        cl_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (tiled_mma_fc1.thr_id.shape,)
        )
        cl_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        return tiled_mma_fc1, tiled_mma_fc2, tiled_mma_sfb, cl_vmnk, cl_sfb_vmnk

    def make_smem_layouts(self, tiled_mma_fc1, tiled_mma_fc2):
        a_lay = sm100_utils.make_smem_layout_a(
            tiled_mma_fc1, self.mma_tiler_fc1, self.a_dtype, self.a_bufs
        )
        sfa_lay = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma_fc1, self.mma_tiler_fc1, SF_VEC_SIZE, self.a_bufs
        )
        h_lay = sm100_utils.make_smem_layout_a(
            tiled_mma_fc2, self.mma_tiler_fc2, self.a_dtype, self.h_bufs
        )
        hs_lay = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma_fc2, self.mma_tiler_fc2, SF_VEC_SIZE, self.h_bufs
        )
        w1_lay = sm100_utils.make_smem_layout_b(
            tiled_mma_fc1, self.mma_tiler_fc1, self.b_dtype, 2 * self.w1_pair_stages
        )
        sf1_lay = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma_fc1, self.mma_tiler_fc1, SF_VEC_SIZE, self.w1_pair_stages
        )
        w2_lay = sm100_utils.make_smem_layout_b(
            tiled_mma_fc2, self.mma_tiler_fc2, self.b_dtype, self.w2_stages
        )
        sf2_lay = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma_fc2, self.mma_tiler_fc2, SF_VEC_SIZE, self.w2_stages
        )
        c_lay = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            utils.LayoutEnum.ROW_MAJOR,
            (self.bm, self.epi_n),
            self.total_c_stages,
        )
        return a_lay, sfa_lay, h_lay, hs_lay, w1_lay, sf1_lay, w2_lay, sf2_lay, c_lay

    def make_tma_atoms(
        self,
        tiled_mma_fc1,
        tiled_mma_fc2,
        tiled_mma_sfb,
        cl_vmnk,
        cl_sfb_vmnk,
        w1_lay,
        sf1_lay,
        w2_lay,
        sf2_lay,
        c_lay,
        mW1_u8,
        mSF1_raw,
        mW2_u8,
        mSF2_raw,
        mC_2d,
        total_tiles,
    ):
        num_groups = mW1_u8.shape[0] // (2 * self.inter)
        mW1 = cute.make_tensor(
            cute.recast_ptr(mW1_u8.iterator, dtype=self.b_dtype),
            cute.make_layout(
                (2 * self.inter, self.dim, num_groups),
                stride=(self.dim, 1, 2 * self.inter * self.dim),
            ),
        )
        mSF1 = cute.make_tensor(
            cute.recast_ptr(mSF1_raw.iterator, dtype=self.sf_dtype),
            blockscaled_utils.tile_atom_to_shape_SF(
                (2 * self.inter, self.dim, num_groups), SF_VEC_SIZE
            ),
        )
        mW2 = cute.make_tensor(
            cute.recast_ptr(mW2_u8.iterator, dtype=self.b_dtype),
            cute.make_layout(
                (self.dim, self.inter, num_groups),
                stride=(self.inter, 1, self.dim * self.inter),
            ),
        )
        mSF2 = cute.make_tensor(
            cute.recast_ptr(mSF2_raw.iterator, dtype=self.sf_dtype),
            blockscaled_utils.tile_atom_to_shape_SF(
                (self.dim, self.inter, num_groups), SF_VEC_SIZE
            ),
        )
        mC_3d = cute.make_tensor(
            mC_2d.iterator,
            cute.make_layout(
                (self.bm, self.dim, total_tiles),
                stride=(self.dim, 1, self.bm * self.dim),
            ),
        )
        w1_1 = cute.slice_(w1_lay, (None, None, None, 0))
        sf1_1 = cute.slice_(sf1_lay, (None, None, None, 0))
        w2_1 = cute.slice_(w2_lay, (None, None, None, 0))
        sf2_1 = cute.slice_(sf2_lay, (None, None, None, 0))

        b_op1 = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma_fc1.thr_id)
        sfb_op1 = sm100_utils.cluster_shape_to_tma_atom_SFB(
            (2, 1), tiled_mma_fc1.thr_id
        )
        b_op2 = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), tiled_mma_fc2.thr_id)
        sfb_op2 = sm100_utils.cluster_shape_to_tma_atom_SFB(
            (2, 1), tiled_mma_fc2.thr_id
        )

        tma_w1, t_w1 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op1, mW1, w1_1, self.mma_tiler_fc1, tiled_mma_fc1, cl_vmnk.shape
        )
        tma_sf1, t_sf1 = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op1,
            mSF1,
            sf1_1,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            cl_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_w2, t_w2 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op2, mW2, w2_1, self.mma_tiler_fc2, tiled_mma_fc2, cl_vmnk.shape
        )
        tma_sf2, t_sf2 = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op2,
            mSF2,
            sf2_1,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            cl_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_c, t_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mC_3d,
            cute.slice_(c_lay, (None, None, 0)),
            (self.bm, self.epi_n),
        )
        w1_tx = (
            2 * cute.size_in_bytes(self.b_dtype, w1_1)
            + cute.size_in_bytes(self.sf_dtype, sf1_1)
        ) * 2
        w2_tx = (
            cute.size_in_bytes(self.b_dtype, w2_1)
            + cute.size_in_bytes(self.sf_dtype, sf2_1)
        ) * 2
        return (
            tma_w1,
            t_w1,
            tma_sf1,
            t_sf1,
            tma_w2,
            t_w2,
            tma_sf2,
            t_sf2,
            tma_c,
            t_c,
            w1_tx,
            w2_tx,
        )

    def make_shared_storage(
        self, a_lay, sfa_lay, h_lay, hs_lay, w1_lay, sf1_lay, w2_lay, sf2_lay, c_lay
    ):
        cfg = self

        @cute.struct
        class SharedStorage:
            a_mbar: cute.struct.MemRange[cutlass.Int64, cfg.a_bufs * 2]
            h_mbar: cute.struct.MemRange[cutlass.Int64, cfg.h_bufs * 2]
            w1_mbar: cute.struct.MemRange[cutlass.Int64, cfg.w1_pair_stages * 2]
            w2_mbar: cute.struct.MemRange[cutlass.Int64, cfg.w2_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, cfg.num_acc_stage * 2]
            c0_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            c1_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            work_mbar: cute.struct.MemRange[cutlass.Int64, cfg.work_stages * 2]
            clc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            sWork: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, cfg.work_stages * 4], 16
            ]
            tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[cfg.a_dtype, cute.cosize(a_lay.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(sfa_lay)], 1024
            ]
            sH: cute.struct.Align[
                cute.struct.MemRange[cfg.a_dtype, cute.cosize(h_lay.outer)], 1024
            ]
            sHS: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(hs_lay)], 1024
            ]
            sW1: cute.struct.Align[
                cute.struct.MemRange[cfg.b_dtype, cute.cosize(w1_lay.outer)], 1024
            ]
            sSF1: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(sf1_lay)], 1024
            ]
            sW2: cute.struct.Align[
                cute.struct.MemRange[cfg.b_dtype, cute.cosize(w2_lay.outer)], 1024
            ]
            sSF2: cute.struct.Align[
                cute.struct.MemRange[cfg.sf_dtype, cute.cosize(sf2_lay)], 1024
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[cfg.c_dtype, cute.cosize(c_lay.outer)], 1024
            ]

        return SharedStorage


class CuteDslSm100Nvfp4Fused:
    """Native 2-CTA 3-WG (16-warp) BN1=64/BN2=128 SM100 Fused NVFP4 MHL-MoE (0/0 spill, bit-exact)."""

    def __init__(self, cfg: CuteDslSm100Nvfp4FusedConfig):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mAQ_u8: cute.Tensor,
        mAS_u8: cute.Tensor,
        mSrc: cute.Tensor,
        mW1_u8: cute.Tensor,
        mSF1_raw: cute.Tensor,
        mW2_u8: cute.Tensor,
        mSF2_raw: cute.Tensor,
        mC_2d: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        total_tiles: cutlass.Int32,
        grid_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        cfg = self.cfg
        tiled_mma_fc1, tiled_mma_fc2, tiled_mma_sfb, cl_vmnk, cl_sfb_vmnk = (
            cfg.make_tiled_mma()
        )
        a_lay, sfa_lay, h_lay, hs_lay, w1_lay, sf1_lay, w2_lay, sf2_lay, c_lay = (
            cfg.make_smem_layouts(tiled_mma_fc1, tiled_mma_fc2)
        )
        (
            tma_w1,
            t_w1,
            tma_sf1,
            t_sf1,
            tma_w2,
            t_w2,
            tma_sf2,
            t_sf2,
            tma_c,
            t_c,
            w1_tx,
            w2_tx,
        ) = cfg.make_tma_atoms(
            tiled_mma_fc1,
            tiled_mma_fc2,
            tiled_mma_sfb,
            cl_vmnk,
            cl_sfb_vmnk,
            w1_lay,
            sf1_lay,
            w2_lay,
            sf2_lay,
            c_lay,
            mW1_u8,
            mSF1_raw,
            mW2_u8,
            mSF2_raw,
            mC_2d,
            total_tiles,
        )
        self.shared_storage = cfg.make_shared_storage(
            a_lay, sfa_lay, h_lay, hs_lay, w1_lay, sf1_lay, w2_lay, sf2_lay, c_lay
        )
        self.kernel(
            tiled_mma_fc1,
            tiled_mma_fc2,
            tiled_mma_sfb,
            tma_w1,
            t_w1,
            tma_sf1,
            t_sf1,
            tma_w2,
            t_w2,
            tma_sf2,
            t_sf2,
            tma_c,
            t_c,
            mAQ_u8,
            mAS_u8,
            mSrc,
            mBlkExpert,
            mNumBlocks,
            mUnits,
            mNumUnits,
            mGain,
            cl_vmnk,
            cl_sfb_vmnk,
            a_lay,
            sfa_lay,
            h_lay,
            hs_lay,
            w1_lay,
            sf1_lay,
            w2_lay,
            sf2_lay,
            c_lay,
            w1_tx,
            w2_tx,
        ).launch(
            grid=(2 * grid_clusters, 1, 1),
            block=(cfg.threads, 1, 1),
            cluster=(2, 1, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=cfg.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma_fc1: cute.TiledMma,
        tiled_mma_fc2: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_w1: cute.CopyAtom,
        mW1: cute.Tensor,
        tma_sf1: cute.CopyAtom,
        mSF1: cute.Tensor,
        tma_w2: cute.CopyAtom,
        mW2: cute.Tensor,
        tma_sf2: cute.CopyAtom,
        mSF2: cute.Tensor,
        tma_c: cute.CopyAtom,
        mC: cute.Tensor,
        mAQ_u8: cute.Tensor,
        mAS_u8: cute.Tensor,
        mSrc: cute.Tensor,
        mBlkExpert: cute.Tensor,
        mNumBlocks: cute.Tensor,
        mUnits: cute.Tensor,
        mNumUnits: cute.Tensor,
        mGain: cute.Tensor,
        cl_vmnk: cute.Layout,
        cl_sfb_vmnk: cute.Layout,
        a_lay: cute.ComposedLayout,
        sfa_lay: cute.Layout,
        h_lay: cute.ComposedLayout,
        hs_lay: cute.Layout,
        w1_lay: cute.ComposedLayout,
        sf1_lay: cute.Layout,
        w2_lay: cute.ComposedLayout,
        sf2_lay: cute.Layout,
        c_lay: cute.ComposedLayout,
        w1_tx: cutlass.Constexpr,
        w2_tx: cutlass.Constexpr,
    ):
        cfg = self.cfg
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_leader = cta_rank == 0
        cluster_id = bidx >> 1
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = utils.SmemAllocator()
        st = smem.allocate(self.shared_storage)
        tmem = utils.TmemAllocator(
            st.tmem_holding,
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=1, num_threads=32 * 13
            ),
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=st.tmem_dealloc_mbar.data_ptr(),
        )

        a_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=st.a_mbar.data_ptr(),
            num_stages=cfg.a_bufs,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        h_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=st.h_mbar.data_ptr(),
            num_stages=cfg.h_bufs,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 24),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        w1_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=st.w1_mbar.data_ptr(),
            num_stages=cfg.w1_pair_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=w1_tx,
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        w2_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=st.w2_mbar.data_ptr(),
            num_stages=cfg.w2_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=w2_tx,
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=st.acc_mbar.data_ptr(),
            num_stages=cfg.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        c0_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=st.c0_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        c1_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=st.c1_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        work_prod, work_cons = pipeline.PipelineAsync.create(
            barrier_storage=st.work_mbar.data_ptr(),
            num_stages=cfg.work_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 15),
            defer_sync=True,
        ).make_participants()
        clc_pipe = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=st.clc_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 64),
            tx_count=16,
            cta_layout_vmnk=cl_vmnk,
            defer_sync=True,
        )
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_w1)
            cpasync.prefetch_descriptor(tma_sf1)
            cpasync.prefetch_descriptor(tma_w2)
            cpasync.prefetch_descriptor(tma_sf2)
            cpasync.prefetch_descriptor(tma_c)
        pipeline_init_arrive(cluster_shape_mn=cfg.cluster_shape_mn, is_relaxed=True)

        sWork = st.sWork.get_tensor(
            cute.make_layout((cfg.work_stages, 4), stride=(4, 1))
        )
        pipeline_init_wait(cluster_shape_mn=cfg.cluster_shape_mn)
        if cutlass.const_expr(cfg.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # ---- WARP 15: 2-CTA Multicast CLC Scheduler ----
        if warp_idx == cfg.sched_warp:
            cute.arch.setmaxregister_decrease(cfg.prod_regs)
            num_blocks = mNumBlocks[0]
            num_units = mNumUnits[0]
            clc_resp_ptr = st.clc_resp.data_ptr()
            clc_p_ph = cutlass.Int32(1)
            clc_c_ph = cutlass.Int32(0)
            u_idx = cluster_id
            is_canc = cutlass.Int32(1)
            while is_canc != 0:
                st_cp = pipeline.PipelineState(
                    1, cutlass.Int32(0), cutlass.Int32(0), clc_p_ph
                )
                if is_leader:
                    clc_pipe.producer_acquire(st_cp)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(
                            clc_pipe.producer_get_barrier(st_cp),
                            clc_resp_ptr,
                            multicast=True,
                        )
                clc_p_ph = clc_p_ph ^ cutlass.Int32(1)
                if u_idx < num_units:
                    wp = work_prod.acquire_and_advance()
                    b0 = mUnits[u_idx]
                    e_id = mBlkExpert[b0]
                    m_blk = b0
                    store_out = cutlass.select_(
                        is_leader, cutlass.Int32(1), cutlass.Int32(0)
                    )
                    if b0 + 1 < num_blocks:
                        if mBlkExpert[b0 + 1] == e_id:
                            m_blk = b0 + cta_rank
                            store_out = cutlass.Int32(1)
                    with cute.arch.elect_one():
                        sWork[(wp.index, 0)] = m_blk
                        sWork[(wp.index, 1)] = e_id
                        sWork[(wp.index, 2)] = store_out
                        sWork[(wp.index, 3)] = cutlass.Int32(1)
                        wp.commit()
                st_cc = pipeline.PipelineState(
                    1, cutlass.Int32(0), cutlass.Int32(0), clc_c_ph
                )
                clc_pipe.consumer_wait(st_cc)
                next_cta, _ny, _nz, next_valid = cute.arch.clc_response(clc_resp_ptr)
                cute.arch.fence_proxy("async.shared", space="cta")
                clc_pipe.consumer_release(st_cc)
                clc_c_ph = clc_c_ph ^ cutlass.Int32(1)
                u_idx = next_cta >> 1
                is_canc = next_valid
            if is_leader:
                clc_pipe.producer_tail(
                    pipeline.PipelineState(
                        1, cutlass.Int32(0), cutlass.Int32(0), clc_p_ph
                    )
                )
            wp = work_prod.acquire_and_advance()
            with cute.arch.elect_one():
                sWork[(wp.index, 0)] = cutlass.Int32(0)
                sWork[(wp.index, 1)] = cutlass.Int32(0)
                sWork[(wp.index, 2)] = cutlass.Int32(0)
                sWork[(wp.index, 3)] = cutlass.Int32(0)
                wp.commit()
            work_prod.tail()

        # ---- WARP 14: Dedicated 32-Thread Async LSU A+SFA Gather ----
        elif warp_idx == cfg.gather_warp:
            cute.arch.setmaxregister_decrease(cfg.prod_regs)
            lane = tidx & 31
            aq_base = mAQ_u8.iterator.toint()
            as_base = mAS_u8.iterator.toint()
            sA_u32 = _nvfp4_sm100._smem_addr_u32(st.sA.data_ptr())
            sSFA_u32 = _nvfp4_sm100._smem_addr_u32(st.sSFA.data_ptr())
            a_step = cutlass.Int32(0)

            wc = work_cons.clone()
            wp = wc.wait_and_advance()
            m_blk = sWork[(wp.index, 0)]
            valid = sWork[(wp.index, 3)]
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                wp.release()
            while valid != 0:
                a_idx = a_step & cutlass.Int32(1)
                a_ph = ((a_step >> 1) & 1) ^ cutlass.Int32(1)
                a_st = pipeline.PipelineState(cfg.a_bufs, a_step, a_idx, a_ph)
                if lane == 0:
                    a_pipe.producer_acquire(a_st)
                cute.arch.sync_warp()
                sa_off = sA_u32 + a_idx * 16384
                sfa_off_base = sSFA_u32 + a_idx * 2048
                m_base = m_blk * 128 + lane
                src0 = cutlass.max(mSrc[m_base], cutlass.Int32(0))
                src1 = cutlass.max(mSrc[m_base + 32], cutlass.Int32(0))
                src2 = cutlass.max(mSrc[m_base + 64], cutlass.Int32(0))
                src3 = cutlass.max(mSrc[m_base + 96], cutlass.Int32(0))
                srcs = (src0, src1, src2, src3)
                for rp in cutlass.range_constexpr(4):
                    r = lane + rp * 32
                    src_r = srcs[rp]
                    aq_r = aq_base + cutlass.Int64(src_r) * 128
                    as_r = as_base + cutlass.Int64(src_r) * 16
                    row_sw = r & 7
                    for seg in cutlass.range_constexpr(8):
                        v0, v1, v2, v3 = _nvfp4_sm100._gmem_to_rmem_v4(aq_r + seg * 16)
                        _nvfp4_sm100._rmem_to_smem_v4(
                            sa_off + r * 128 + ((seg ^ row_sw) * 16), v0, v1, v2, v3
                        )
                    sc0, sc1, sc2, sc3 = _nvfp4_sm100._gmem_to_rmem_v4(as_r)
                    sfa_r = (r & 31) * 16 + ((r >> 5) & 3) * 4
                    _nvfp4_sm100._rmem_to_smem_u32(sfa_off_base + sfa_r, sc0)
                    _nvfp4_sm100._rmem_to_smem_u32(sfa_off_base + 512 + sfa_r, sc1)
                    _nvfp4_sm100._rmem_to_smem_u32(sfa_off_base + 1024 + sfa_r, sc2)
                    _nvfp4_sm100._rmem_to_smem_u32(sfa_off_base + 1536 + sfa_r, sc3)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if lane == 0:
                    a_pipe.producer_commit(a_st)
                a_step = a_step + cutlass.Int32(1)

                wp = wc.wait_and_advance()
                m_blk = sWork[(wp.index, 0)]
                valid = sWork[(wp.index, 3)]
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    wp.release()
            if lane == 0:
                a_pipe.producer_tail(
                    pipeline.PipelineState(
                        cfg.a_bufs,
                        a_step,
                        a_step & cutlass.Int32(1),
                        ((a_step >> 1) & 1) ^ cutlass.Int32(1),
                    )
                )

        # ---- WARP 13: Paired W1 + Cross-Tile Prefill W2 TMA Producer ----
        elif warp_idx == cfg.tma_warp:
            cute.arch.setmaxregister_decrease(cfg.prod_regs)
            sW1 = st.sW1.get_tensor(w1_lay.outer, swizzle=w1_lay.inner)
            sSF1 = st.sSF1.get_tensor(sf1_lay)
            sW2 = st.sW2.get_tensor(w2_lay.outer, swizzle=w2_lay.inner)
            sSF2 = st.sSF2.get_tensor(sf2_lay)

            c_vmnk = cl_vmnk.get_flat_coord(cta_rank)
            c_sfb = cl_sfb_vmnk.get_flat_coord(cta_rank)
            sfb_mask = cpasync.create_tma_multicast_mask(
                cl_sfb_vmnk, c_sfb, mcast_mode=1
            )

            gW1 = cute.local_tile(
                mW1, cute.slice_(cfg.mma_tiler_fc1, (0, None, None)), (None, None, None)
            )
            gSF1 = cute.local_tile(
                mSF1,
                cute.slice_(cfg.mma_tiler_sfb, (0, None, None)),
                (None, None, None),
            )
            gW2 = cute.local_tile(
                mW2, cute.slice_(cfg.mma_tiler_fc2, (0, None, None)), (None, None, None)
            )
            gSF2 = cute.local_tile(
                mSF2,
                cute.slice_(cfg.mma_tiler_sfb, (0, None, None)),
                (None, None, None),
            )

            b_cl_lay = cute.make_layout(cute.slice_(cl_vmnk, (0, None, 0, 0)).shape)
            sfb_cl_lay = cute.make_layout(
                cute.slice_(cl_sfb_vmnk, (0, None, 0, 0)).shape
            )
            thr_b1 = tiled_mma_fc1.get_slice(cta_rank)
            thr_b2 = tiled_mma_fc2.get_slice(cta_rank)
            thr_sfb = tiled_mma_sfb.get_slice(0)
            tBsW1, tBgW1 = cpasync.tma_partition(
                tma_w1,
                c_vmnk[1],
                b_cl_lay,
                cute.group_modes(sW1, 0, 3),
                cute.group_modes(thr_b1.partition_B(gW1), 0, 3),
            )
            tBsSF1, tBgSF1 = cpasync.tma_partition(
                tma_sf1,
                c_sfb[1],
                sfb_cl_lay,
                cute.group_modes(sSF1, 0, 3),
                cute.group_modes(thr_sfb.partition_B(gSF1), 0, 3),
            )
            tBsW2, tBgW2 = cpasync.tma_partition(
                tma_w2,
                c_vmnk[1],
                b_cl_lay,
                cute.group_modes(sW2, 0, 3),
                cute.group_modes(thr_b2.partition_B(gW2), 0, 3),
            )
            tBsSF2, tBgSF2 = cpasync.tma_partition(
                tma_sf2,
                c_sfb[1],
                sfb_cl_lay,
                cute.group_modes(sSF2, 0, 3),
                cute.group_modes(thr_sfb.partition_B(gSF2), 0, 3),
            )
            tBsSF1, tBgSF1 = cute.filter_zeros(tBsSF1), cute.filter_zeros(tBgSF1)
            tBsSF2, tBgSF2 = cute.filter_zeros(tBsSF2), cute.filter_zeros(tBgSF2)

            w1_idx = cutlass.Int32(0)
            w1_ph = cutlass.Int32(1)
            w2_idx = cutlass.Int32(0)
            w2_ph = cutlass.Int32(1)
            wc = work_cons.clone()
            wp = wc.wait_and_advance()
            e_id = sWork[(wp.index, 1)]
            valid = sWork[(wp.index, 3)]
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                wp.release()
                if not is_leader:
                    wp.release()

            if valid != 0:
                st1 = pipeline.PipelineState(
                    cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                )
                w1_pipe.producer_acquire(st1)
                bar1 = w1_pipe.producer_get_barrier(st1)
                cute.copy(
                    tma_w1,
                    tBgW1[(None, 0, 0, e_id)],
                    tBsW1[(None, w1_idx * 2)],
                    tma_bar_ptr=bar1,
                )
                cute.copy(
                    tma_w1,
                    tBgW1[(None, 1, 0, e_id)],
                    tBsW1[(None, w1_idx * 2 + 1)],
                    tma_bar_ptr=bar1,
                )
                cute.copy(
                    tma_sf1,
                    tBgSF1[(None, 0, 0, e_id)],
                    tBsSF1[(None, w1_idx)],
                    tma_bar_ptr=bar1,
                    mcast_mask=sfb_mask,
                )
                w1_idx = w1_idx + cutlass.Int32(1)
                if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                    w1_idx = cutlass.Int32(0)
                    w1_ph = w1_ph ^ cutlass.Int32(1)

            while valid != 0:
                for p in cutlass.range(1, 4, unroll=1):
                    st1 = pipeline.PipelineState(
                        cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                    )
                    w1_pipe.producer_acquire(st1)
                    bar1 = w1_pipe.producer_get_barrier(st1)
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, p * 2, 0, e_id)],
                        tBsW1[(None, w1_idx * 2)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, p * 2 + 1, 0, e_id)],
                        tBsW1[(None, w1_idx * 2 + 1)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_sf1,
                        tBgSF1[(None, p, 0, e_id)],
                        tBsSF1[(None, w1_idx)],
                        tma_bar_ptr=bar1,
                        mcast_mask=sfb_mask,
                    )
                    w1_idx = w1_idx + cutlass.Int32(1)
                    if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                        w1_idx = cutlass.Int32(0)
                        w1_ph = w1_ph ^ cutlass.Int32(1)

                for k2 in cutlass.range(1, cfg.num_k2_steps, unroll=1):
                    base_p = k2 * 4
                    for dp in cutlass.range(2, unroll=1):
                        pd = base_p + dp
                        st1 = pipeline.PipelineState(
                            cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                        )
                        w1_pipe.producer_acquire(st1)
                        bar1 = w1_pipe.producer_get_barrier(st1)
                        cute.copy(
                            tma_w1,
                            tBgW1[(None, pd * 2, 0, e_id)],
                            tBsW1[(None, w1_idx * 2)],
                            tma_bar_ptr=bar1,
                        )
                        cute.copy(
                            tma_w1,
                            tBgW1[(None, pd * 2 + 1, 0, e_id)],
                            tBsW1[(None, w1_idx * 2 + 1)],
                            tma_bar_ptr=bar1,
                        )
                        cute.copy(
                            tma_sf1,
                            tBgSF1[(None, pd, 0, e_id)],
                            tBsSF1[(None, w1_idx)],
                            tma_bar_ptr=bar1,
                            mcast_mask=sfb_mask,
                        )
                        w1_idx = w1_idx + cutlass.Int32(1)
                        if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                            w1_idx = cutlass.Int32(0)
                            w1_ph = w1_ph ^ cutlass.Int32(1)
                    st2 = pipeline.PipelineState(
                        cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph
                    )
                    w2_pipe.producer_acquire(st2)
                    bar2 = w2_pipe.producer_get_barrier(st2)
                    cute.copy(
                        tma_w2,
                        tBgW2[(None, 0, k2 - 1, e_id)],
                        tBsW2[(None, w2_idx)],
                        tma_bar_ptr=bar2,
                    )
                    cute.copy(
                        tma_sf2,
                        tBgSF2[(None, 0, k2 - 1, e_id)],
                        tBsSF2[(None, w2_idx)],
                        tma_bar_ptr=bar2,
                        mcast_mask=sfb_mask,
                    )
                    w2_idx = w2_idx + cutlass.Int32(1)
                    if w2_idx == cutlass.Int32(cfg.w2_stages):
                        w2_idx = cutlass.Int32(0)
                        w2_ph = w2_ph ^ cutlass.Int32(1)
                    p2 = base_p + 2
                    st1 = pipeline.PipelineState(
                        cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                    )
                    w1_pipe.producer_acquire(st1)
                    bar1 = w1_pipe.producer_get_barrier(st1)
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, p2 * 2, 0, e_id)],
                        tBsW1[(None, w1_idx * 2)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, p2 * 2 + 1, 0, e_id)],
                        tBsW1[(None, w1_idx * 2 + 1)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_sf1,
                        tBgSF1[(None, p2, 0, e_id)],
                        tBsSF1[(None, w1_idx)],
                        tma_bar_ptr=bar1,
                        mcast_mask=sfb_mask,
                    )
                    w1_idx = w1_idx + cutlass.Int32(1)
                    if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                        w1_idx = cutlass.Int32(0)
                        w1_ph = w1_ph ^ cutlass.Int32(1)
                    st2 = pipeline.PipelineState(
                        cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph
                    )
                    w2_pipe.producer_acquire(st2)
                    bar2 = w2_pipe.producer_get_barrier(st2)
                    cute.copy(
                        tma_w2,
                        tBgW2[(None, 1, k2 - 1, e_id)],
                        tBsW2[(None, w2_idx)],
                        tma_bar_ptr=bar2,
                    )
                    cute.copy(
                        tma_sf2,
                        tBgSF2[(None, 1, k2 - 1, e_id)],
                        tBsSF2[(None, w2_idx)],
                        tma_bar_ptr=bar2,
                        mcast_mask=sfb_mask,
                    )
                    w2_idx = w2_idx + cutlass.Int32(1)
                    if w2_idx == cutlass.Int32(cfg.w2_stages):
                        w2_idx = cutlass.Int32(0)
                        w2_ph = w2_ph ^ cutlass.Int32(1)
                    p3 = base_p + 3
                    st1 = pipeline.PipelineState(
                        cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                    )
                    w1_pipe.producer_acquire(st1)
                    bar1 = w1_pipe.producer_get_barrier(st1)
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, p3 * 2, 0, e_id)],
                        tBsW1[(None, w1_idx * 2)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, p3 * 2 + 1, 0, e_id)],
                        tBsW1[(None, w1_idx * 2 + 1)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_sf1,
                        tBgSF1[(None, p3, 0, e_id)],
                        tBsSF1[(None, w1_idx)],
                        tma_bar_ptr=bar1,
                        mcast_mask=sfb_mask,
                    )
                    w1_idx = w1_idx + cutlass.Int32(1)
                    if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                        w1_idx = cutlass.Int32(0)
                        w1_ph = w1_ph ^ cutlass.Int32(1)

                wp = wc.wait_and_advance()
                next_e = sWork[(wp.index, 1)]
                next_v = sWork[(wp.index, 3)]
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    wp.release()
                    if not is_leader:
                        wp.release()
                if next_v != 0:
                    st1 = pipeline.PipelineState(
                        cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                    )
                    w1_pipe.producer_acquire(st1)
                    bar1 = w1_pipe.producer_get_barrier(st1)
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, 0, 0, next_e)],
                        tBsW1[(None, w1_idx * 2)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_w1,
                        tBgW1[(None, 1, 0, next_e)],
                        tBsW1[(None, w1_idx * 2 + 1)],
                        tma_bar_ptr=bar1,
                    )
                    cute.copy(
                        tma_sf1,
                        tBgSF1[(None, 0, 0, next_e)],
                        tBsSF1[(None, w1_idx)],
                        tma_bar_ptr=bar1,
                        mcast_mask=sfb_mask,
                    )
                    w1_idx = w1_idx + cutlass.Int32(1)
                    if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                        w1_idx = cutlass.Int32(0)
                        w1_ph = w1_ph ^ cutlass.Int32(1)

                for sub_n in cutlass.range(2, unroll=1):
                    st2 = pipeline.PipelineState(
                        cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph
                    )
                    w2_pipe.producer_acquire(st2)
                    bar2 = w2_pipe.producer_get_barrier(st2)
                    cute.copy(
                        tma_w2,
                        tBgW2[(None, sub_n, cfg.num_k2_steps - 1, e_id)],
                        tBsW2[(None, w2_idx)],
                        tma_bar_ptr=bar2,
                    )
                    cute.copy(
                        tma_sf2,
                        tBgSF2[(None, sub_n, cfg.num_k2_steps - 1, e_id)],
                        tBsSF2[(None, w2_idx)],
                        tma_bar_ptr=bar2,
                        mcast_mask=sfb_mask,
                    )
                    w2_idx = w2_idx + cutlass.Int32(1)
                    if w2_idx == cutlass.Int32(cfg.w2_stages):
                        w2_idx = cutlass.Int32(0)
                        w2_ph = w2_ph ^ cutlass.Int32(1)
                e_id = next_e
                valid = next_v

            w1_pipe.producer_tail(
                pipeline.PipelineState(
                    cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                )
            )
            w2_pipe.producer_tail(
                pipeline.PipelineState(cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph)
            )

        # ---- WARP 12: Zero-Overlap 3-Stage FC1(BN1=64) + Cross-Tile Prefill + 2:1 FC2 + Split C0/C1 ----
        elif warp_idx == cfg.mma_warp:
            cute.arch.setmaxregister_decrease(cfg.prod_regs)
            tmem.wait_for_alloc()
            acc_ptr = tmem.retrieve_ptr(cfg.acc_dtype)
            if is_leader:
                sA = st.sA.get_tensor(a_lay.outer, swizzle=a_lay.inner)
                sSFA = st.sSFA.get_tensor(sfa_lay)
                sH = st.sH.get_tensor(h_lay.outer, swizzle=h_lay.inner)
                sHS = st.sHS.get_tensor(hs_lay)
                sW1 = st.sW1.get_tensor(w1_lay.outer, swizzle=w1_lay.inner)
                sSF1 = st.sSF1.get_tensor(sf1_lay)
                sW2 = st.sW2.get_tensor(w2_lay.outer, swizzle=w2_lay.inner)
                sSF2 = st.sSF2.get_tensor(sf2_lay)

                c_lay_fc2 = tiled_mma_fc2.make_fragment_C(
                    tiled_mma_fc2.partition_shape_C(cfg.mma_tiler_fc2[:2])
                ).layout
                tCtC0 = cute.make_tensor(acc_ptr, c_lay_fc2)
                tCtC1 = cute.make_tensor(acc_ptr + 128, c_lay_fc2)

                fc1_acc_shape = cute.append(
                    tiled_mma_fc1.partition_shape_C(cfg.mma_tiler_fc1[:2]),
                    cfg.num_acc_stage,
                )
                tCtFC1_base = cute.make_tensor(
                    acc_ptr + 256, tiled_mma_fc1.make_fragment_C(fc1_acc_shape).layout
                )

                sfa1_t_lay = blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma_fc1,
                    cfg.mma_tiler_fc1,
                    SF_VEC_SIZE,
                    cute.slice_(sfa_lay, (None, None, None, 0)),
                )
                sfa2_t_lay = blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma_fc2,
                    cfg.mma_tiler_fc2,
                    SF_VEC_SIZE,
                    cute.slice_(hs_lay, (None, None, None, 0)),
                )
                sfb1_t_lay = blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma_fc1,
                    cfg.mma_tiler_fc1,
                    SF_VEC_SIZE,
                    cute.slice_(sf1_lay, (None, None, None, 0)),
                )
                sfb2_t_lay = blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma_fc2,
                    cfg.mma_tiler_fc2,
                    SF_VEC_SIZE,
                    cute.slice_(sf2_lay, (None, None, None, 0)),
                )
                tCtSFA1 = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + 448, dtype=cfg.sf_dtype), sfa1_t_lay
                )
                tCtSFA2 = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + 464, dtype=cfg.sf_dtype), sfa2_t_lay
                )
                tCtSFB1_even = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + 480, dtype=cfg.sf_dtype), sfb1_t_lay
                )
                tCtSFB1_odd = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + 482, dtype=cfg.sf_dtype), sfb1_t_lay
                )
                tCtSFB2 = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + 480, dtype=cfg.sf_dtype), sfb2_t_lay
                )

                s2t_a1, tCsSFA1, tCtSFA1_d = _nvfp4_sm100._smem_to_tmem_sf_partition(
                    sSFA, tCtSFA1, 2
                )
                s2t_a2, tCsSFA2, tCtSFA2_d = _nvfp4_sm100._smem_to_tmem_sf_partition(
                    sHS, tCtSFA2, 2
                )
                s2t_b1, tCsSF1, tCtSFB1_d = _nvfp4_sm100._smem_to_tmem_sf_partition(
                    sSF1, tCtSFB1_even, 2
                )
                s2t_b2, tCsSF2, tCtSFB2_d = _nvfp4_sm100._smem_to_tmem_sf_partition(
                    sSF2, tCtSFB2, 2
                )

                tCrA = tiled_mma_fc1.make_fragment_A(sA)
                tCrW1 = tiled_mma_fc1.make_fragment_B(sW1)
                tCrH = tiled_mma_fc2.make_fragment_A(sH)
                tCrW2 = tiled_mma_fc2.make_fragment_B(sW2)
                kphases = cute.size(tCrA, mode=[2])

                a_idx = cutlass.Int32(0)
                a_ph = cutlass.Int32(0)
                w1_idx = cutlass.Int32(0)
                w1_ph = cutlass.Int32(0)
                acc_idx = cutlass.Int32(0)
                acc_ph = cutlass.Int32(1)
                h_step = cutlass.Int32(0)
                w2_idx = cutlass.Int32(0)
                w2_ph = cutlass.Int32(0)
                c0_ph = cutlass.Int32(1)
                c1_ph = cutlass.Int32(1)

                wc = work_cons.clone()
                wp = wc.wait_and_advance()
                valid = sWork[(wp.index, 3)]
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    wp.release()

                if valid != 0:
                    a_pipe.consumer_wait(
                        pipeline.PipelineState(
                            cfg.a_bufs, cutlass.Int32(0), a_idx, a_ph
                        )
                    )
                    cute.copy(
                        s2t_a1, tCsSFA1[(None, None, None, None, a_idx)], tCtSFA1_d
                    )
                    st_w1 = pipeline.PipelineState(
                        cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                    )
                    w1_pipe.consumer_wait(st_w1)
                    cute.copy(
                        s2t_b1, tCsSF1[(None, None, None, None, w1_idx)], tCtSFB1_d
                    )
                    st_ac = pipeline.PipelineState(
                        cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                    )
                    acc_pipe.producer_acquire(st_ac)
                    tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                    tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                    for kp in cutlass.range_constexpr(kphases):
                        tiled_mma_fc1.set(
                            tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                        )
                        tiled_mma_fc1.set(
                            tcgen05.Field.SFB, tCtSFB1_even[(None, None, kp)].iterator
                        )
                        cute.gemm(
                            tiled_mma_fc1,
                            tCtFC1,
                            tCrA[(None, None, kp, a_idx)],
                            tCrW1[(None, None, kp, w1_idx * 2)],
                            tCtFC1,
                        )
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                    acc_pipe.producer_commit(st_ac)
                    acc_idx = acc_idx + cutlass.Int32(1)
                    if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                        acc_idx = cutlass.Int32(0)
                        acc_ph = acc_ph ^ cutlass.Int32(1)
                    st_ac = pipeline.PipelineState(
                        cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                    )
                    acc_pipe.producer_acquire(st_ac)
                    tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                    tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                    for kp in cutlass.range_constexpr(kphases):
                        tiled_mma_fc1.set(
                            tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                        )
                        tiled_mma_fc1.set(
                            tcgen05.Field.SFB, tCtSFB1_odd[(None, None, kp)].iterator
                        )
                        cute.gemm(
                            tiled_mma_fc1,
                            tCtFC1,
                            tCrA[(None, None, kp, a_idx)],
                            tCrW1[(None, None, kp, w1_idx * 2 + 1)],
                            tCtFC1,
                        )
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                    acc_pipe.producer_commit(st_ac)
                    acc_idx = acc_idx + cutlass.Int32(1)
                    if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                        acc_idx = cutlass.Int32(0)
                        acc_ph = acc_ph ^ cutlass.Int32(1)
                    w1_pipe.consumer_release(st_w1)
                    w1_idx = w1_idx + cutlass.Int32(1)
                    if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                        w1_idx = cutlass.Int32(0)
                        w1_ph = w1_ph ^ cutlass.Int32(1)

                while valid != 0:
                    for _p in cutlass.range(3, unroll=1):
                        st_w1 = pipeline.PipelineState(
                            cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                        )
                        w1_pipe.consumer_wait(st_w1)
                        cute.copy(
                            s2t_b1, tCsSF1[(None, None, None, None, w1_idx)], tCtSFB1_d
                        )
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_even[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_odd[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2 + 1)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        w1_pipe.consumer_release(st_w1)
                        w1_idx = w1_idx + cutlass.Int32(1)
                        if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                            w1_idx = cutlass.Int32(0)
                            w1_ph = w1_ph ^ cutlass.Int32(1)

                    for k2 in cutlass.range(1, cfg.num_k2_steps, unroll=1):
                        for _p in cutlass.range(2, unroll=1):
                            st_w1 = pipeline.PipelineState(
                                cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                            )
                            w1_pipe.consumer_wait(st_w1)
                            cute.copy(
                                s2t_b1,
                                tCsSF1[(None, None, None, None, w1_idx)],
                                tCtSFB1_d,
                            )
                            st_ac = pipeline.PipelineState(
                                cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                            )
                            acc_pipe.producer_acquire(st_ac)
                            tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                            for kp in cutlass.range_constexpr(kphases):
                                tiled_mma_fc1.set(
                                    tcgen05.Field.SFA,
                                    tCtSFA1[(None, None, kp)].iterator,
                                )
                                tiled_mma_fc1.set(
                                    tcgen05.Field.SFB,
                                    tCtSFB1_even[(None, None, kp)].iterator,
                                )
                                cute.gemm(
                                    tiled_mma_fc1,
                                    tCtFC1,
                                    tCrA[(None, None, kp, a_idx)],
                                    tCrW1[(None, None, kp, w1_idx * 2)],
                                    tCtFC1,
                                )
                                tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                            acc_pipe.producer_commit(st_ac)
                            acc_idx = acc_idx + cutlass.Int32(1)
                            if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                                acc_idx = cutlass.Int32(0)
                                acc_ph = acc_ph ^ cutlass.Int32(1)
                            st_ac = pipeline.PipelineState(
                                cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                            )
                            acc_pipe.producer_acquire(st_ac)
                            tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                            for kp in cutlass.range_constexpr(kphases):
                                tiled_mma_fc1.set(
                                    tcgen05.Field.SFA,
                                    tCtSFA1[(None, None, kp)].iterator,
                                )
                                tiled_mma_fc1.set(
                                    tcgen05.Field.SFB,
                                    tCtSFB1_odd[(None, None, kp)].iterator,
                                )
                                cute.gemm(
                                    tiled_mma_fc1,
                                    tCtFC1,
                                    tCrA[(None, None, kp, a_idx)],
                                    tCrW1[(None, None, kp, w1_idx * 2 + 1)],
                                    tCtFC1,
                                )
                                tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                            acc_pipe.producer_commit(st_ac)
                            acc_idx = acc_idx + cutlass.Int32(1)
                            if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                                acc_idx = cutlass.Int32(0)
                                acc_ph = acc_ph ^ cutlass.Int32(1)
                            w1_pipe.consumer_release(st_w1)
                            w1_idx = w1_idx + cutlass.Int32(1)
                            if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                                w1_idx = cutlass.Int32(0)
                                w1_ph = w1_ph ^ cutlass.Int32(1)

                        if k2 == 1:
                            c0_pipe.producer_acquire(
                                pipeline.PipelineState(
                                    1, cutlass.Int32(0), cutlass.Int32(0), c0_ph
                                )
                            )
                        h_idx = h_step & cutlass.Int32(1)
                        h_st = pipeline.PipelineState(
                            cfg.h_bufs, h_step, h_idx, (h_step >> 1) & 1
                        )
                        h_pipe.consumer_wait(h_st)
                        cute.copy(
                            s2t_a2, tCsSFA2[(None, None, None, None, h_idx)], tCtSFA2_d
                        )
                        do_acc = k2 != 1
                        tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, do_acc)
                        st_w2 = pipeline.PipelineState(
                            cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph
                        )
                        w2_pipe.consumer_wait(st_w2)
                        cute.copy(
                            s2t_b2, tCsSF2[(None, None, None, None, w2_idx)], tCtSFB2_d
                        )
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc2.set(
                                tcgen05.Field.SFA, tCtSFA2[(None, None, kp)].iterator
                            )
                            tiled_mma_fc2.set(
                                tcgen05.Field.SFB, tCtSFB2[(None, None, kp)].iterator
                            )
                            cute.gemm(
                                tiled_mma_fc2,
                                tCtC0,
                                tCrH[(None, None, kp, h_idx)],
                                tCrW2[(None, None, kp, w2_idx)],
                                tCtC0,
                            )
                            tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, True)
                        w2_pipe.consumer_release(st_w2)
                        w2_idx = w2_idx + cutlass.Int32(1)
                        if w2_idx == cutlass.Int32(cfg.w2_stages):
                            w2_idx = cutlass.Int32(0)
                            w2_ph = w2_ph ^ cutlass.Int32(1)

                        st_w1 = pipeline.PipelineState(
                            cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                        )
                        w1_pipe.consumer_wait(st_w1)
                        cute.copy(
                            s2t_b1, tCsSF1[(None, None, None, None, w1_idx)], tCtSFB1_d
                        )
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_even[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_odd[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2 + 1)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        w1_pipe.consumer_release(st_w1)
                        w1_idx = w1_idx + cutlass.Int32(1)
                        if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                            w1_idx = cutlass.Int32(0)
                            w1_ph = w1_ph ^ cutlass.Int32(1)

                        if k2 == 1:
                            c1_pipe.producer_acquire(
                                pipeline.PipelineState(
                                    1, cutlass.Int32(0), cutlass.Int32(0), c1_ph
                                )
                            )
                        tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, do_acc)
                        st_w2 = pipeline.PipelineState(
                            cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph
                        )
                        w2_pipe.consumer_wait(st_w2)
                        cute.copy(
                            s2t_b2, tCsSF2[(None, None, None, None, w2_idx)], tCtSFB2_d
                        )
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc2.set(
                                tcgen05.Field.SFA, tCtSFA2[(None, None, kp)].iterator
                            )
                            tiled_mma_fc2.set(
                                tcgen05.Field.SFB, tCtSFB2[(None, None, kp)].iterator
                            )
                            cute.gemm(
                                tiled_mma_fc2,
                                tCtC1,
                                tCrH[(None, None, kp, h_idx)],
                                tCrW2[(None, None, kp, w2_idx)],
                                tCtC1,
                            )
                            tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, True)
                        w2_pipe.consumer_release(st_w2)
                        w2_idx = w2_idx + cutlass.Int32(1)
                        if w2_idx == cutlass.Int32(cfg.w2_stages):
                            w2_idx = cutlass.Int32(0)
                            w2_ph = w2_ph ^ cutlass.Int32(1)
                        h_pipe.consumer_release(h_st)
                        h_step = h_step + cutlass.Int32(1)

                        st_w1 = pipeline.PipelineState(
                            cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                        )
                        w1_pipe.consumer_wait(st_w1)
                        cute.copy(
                            s2t_b1, tCsSF1[(None, None, None, None, w1_idx)], tCtSFB1_d
                        )
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_even[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_odd[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2 + 1)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        w1_pipe.consumer_release(st_w1)
                        w1_idx = w1_idx + cutlass.Int32(1)
                        if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                            w1_idx = cutlass.Int32(0)
                            w1_ph = w1_ph ^ cutlass.Int32(1)

                    a_pipe.consumer_release(
                        pipeline.PipelineState(
                            cfg.a_bufs, cutlass.Int32(0), a_idx, a_ph
                        )
                    )
                    a_idx = a_idx + cutlass.Int32(1)
                    if a_idx == cutlass.Int32(cfg.a_bufs):
                        a_idx = cutlass.Int32(0)
                        a_ph = a_ph ^ cutlass.Int32(1)

                    wp = wc.wait_and_advance()
                    valid = sWork[(wp.index, 3)]
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        wp.release()

                    if valid != 0:
                        a_pipe.consumer_wait(
                            pipeline.PipelineState(
                                cfg.a_bufs, cutlass.Int32(0), a_idx, a_ph
                            )
                        )
                        cute.copy(
                            s2t_a1, tCsSFA1[(None, None, None, None, a_idx)], tCtSFA1_d
                        )
                        st_w1 = pipeline.PipelineState(
                            cfg.w1_pair_stages, cutlass.Int32(0), w1_idx, w1_ph
                        )
                        w1_pipe.consumer_wait(st_w1)
                        cute.copy(
                            s2t_b1, tCsSF1[(None, None, None, None, w1_idx)], tCtSFB1_d
                        )
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_even[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        st_ac = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                        )
                        acc_pipe.producer_acquire(st_ac)
                        tCtFC1 = tCtFC1_base[(None, None, None, acc_idx)]
                        tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, False)
                        for kp in cutlass.range_constexpr(kphases):
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFA, tCtSFA1[(None, None, kp)].iterator
                            )
                            tiled_mma_fc1.set(
                                tcgen05.Field.SFB,
                                tCtSFB1_odd[(None, None, kp)].iterator,
                            )
                            cute.gemm(
                                tiled_mma_fc1,
                                tCtFC1,
                                tCrA[(None, None, kp, a_idx)],
                                tCrW1[(None, None, kp, w1_idx * 2 + 1)],
                                tCtFC1,
                            )
                            tiled_mma_fc1.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(st_ac)
                        acc_idx = acc_idx + cutlass.Int32(1)
                        if acc_idx == cutlass.Int32(cfg.num_acc_stage):
                            acc_idx = cutlass.Int32(0)
                            acc_ph = acc_ph ^ cutlass.Int32(1)
                        w1_pipe.consumer_release(st_w1)
                        w1_idx = w1_idx + cutlass.Int32(1)
                        if w1_idx == cutlass.Int32(cfg.w1_pair_stages):
                            w1_idx = cutlass.Int32(0)
                            w1_ph = w1_ph ^ cutlass.Int32(1)

                    h_idx = h_step & cutlass.Int32(1)
                    h_st = pipeline.PipelineState(
                        cfg.h_bufs, h_step, h_idx, (h_step >> 1) & 1
                    )
                    h_pipe.consumer_wait(h_st)
                    cute.copy(
                        s2t_a2, tCsSFA2[(None, None, None, None, h_idx)], tCtSFA2_d
                    )
                    tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, True)
                    st_w2 = pipeline.PipelineState(
                        cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph
                    )
                    w2_pipe.consumer_wait(st_w2)
                    cute.copy(
                        s2t_b2, tCsSF2[(None, None, None, None, w2_idx)], tCtSFB2_d
                    )
                    for kp in cutlass.range_constexpr(kphases):
                        tiled_mma_fc2.set(
                            tcgen05.Field.SFA, tCtSFA2[(None, None, kp)].iterator
                        )
                        tiled_mma_fc2.set(
                            tcgen05.Field.SFB, tCtSFB2[(None, None, kp)].iterator
                        )
                        cute.gemm(
                            tiled_mma_fc2,
                            tCtC0,
                            tCrH[(None, None, kp, h_idx)],
                            tCrW2[(None, None, kp, w2_idx)],
                            tCtC0,
                        )
                        tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, True)
                    w2_pipe.consumer_release(st_w2)
                    w2_idx = w2_idx + cutlass.Int32(1)
                    if w2_idx == cutlass.Int32(cfg.w2_stages):
                        w2_idx = cutlass.Int32(0)
                        w2_ph = w2_ph ^ cutlass.Int32(1)
                    c0_pipe.producer_commit(
                        pipeline.PipelineState(
                            1, cutlass.Int32(0), cutlass.Int32(0), c0_ph
                        )
                    )
                    c0_ph = c0_ph ^ cutlass.Int32(1)

                    tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, True)
                    st_w2 = pipeline.PipelineState(
                        cfg.w2_stages, cutlass.Int32(0), w2_idx, w2_ph
                    )
                    w2_pipe.consumer_wait(st_w2)
                    cute.copy(
                        s2t_b2, tCsSF2[(None, None, None, None, w2_idx)], tCtSFB2_d
                    )
                    for kp in cutlass.range_constexpr(kphases):
                        tiled_mma_fc2.set(
                            tcgen05.Field.SFA, tCtSFA2[(None, None, kp)].iterator
                        )
                        tiled_mma_fc2.set(
                            tcgen05.Field.SFB, tCtSFB2[(None, None, kp)].iterator
                        )
                        cute.gemm(
                            tiled_mma_fc2,
                            tCtC1,
                            tCrH[(None, None, kp, h_idx)],
                            tCrW2[(None, None, kp, w2_idx)],
                            tCtC1,
                        )
                        tiled_mma_fc2.set(tcgen05.Field.ACCUMULATE, True)
                    w2_pipe.consumer_release(st_w2)
                    w2_idx = w2_idx + cutlass.Int32(1)
                    if w2_idx == cutlass.Int32(cfg.w2_stages):
                        w2_idx = cutlass.Int32(0)
                        w2_ph = w2_ph ^ cutlass.Int32(1)
                    h_pipe.consumer_release(h_st)
                    h_step = h_step + cutlass.Int32(1)
                    c1_pipe.producer_commit(
                        pipeline.PipelineState(
                            1, cutlass.Int32(0), cutlass.Int32(0), c1_ph
                        )
                    )
                    c1_ph = c1_ph ^ cutlass.Int32(1)

                acc_pipe.producer_tail(
                    pipeline.PipelineState(
                        cfg.num_acc_stage, cutlass.Int32(0), acc_idx, acc_ph
                    )
                )
                c0_pipe.producer_tail(
                    pipeline.PipelineState(1, cutlass.Int32(0), cutlass.Int32(0), c0_ph)
                )
                c1_pipe.producer_tail(
                    pipeline.PipelineState(1, cutlass.Int32(0), cutlass.Int32(0), c1_ph)
                )

        # ---- WARPS 0..11 (WG0..WG2): Zero-Barrier Stride-3 3-WG Epilogue + epi_n=64 C0/C1 Drain ----
        else:
            cute.arch.setmaxregister_increase(cfg.epi_regs)
            wg_id = warp_idx >> 2
            epi_tid = tidx & 127
            wg_bar = pipeline.NamedBarrier(barrier_id=2 + wg_id, num_threads=128)
            epi_all_bar = pipeline.NamedBarrier(barrier_id=5, num_threads=384)

            tmem.allocate(cfg.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            acc_ptr = tmem.retrieve_ptr(cfg.acc_dtype)
            fc1_acc_shape = cute.append(
                tiled_mma_fc1.partition_shape_C(cfg.mma_tiler_fc1[:2]),
                cfg.num_acc_stage,
            )
            tCtFC1_base = cute.make_tensor(
                acc_ptr + 256, tiled_mma_fc1.make_fragment_C(fc1_acc_shape).layout
            )
            c2_shape = cute.append(
                tiled_mma_fc2.partition_shape_C(cfg.mma_tiler_fc2[:2]), 2
            )
            tCtC_base = cute.make_tensor(
                acc_ptr, tiled_mma_fc2.make_fragment_C(c2_shape).layout
            )

            copy_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(cfg.t2r_rep), tcgen05.Pack.NONE),
                cfg.acc_dtype,
            )
            tFC1_div = cute.flat_divide(
                tCtFC1_base[(None, None), 0, 0, None], (128, cfg.t2r_rep)
            )
            tiled_t2r = tcgen05.make_tmem_copy(
                copy_t2r, tFC1_div[(None, None, 0, 0, 0)]
            )
            thr_t2r = tiled_t2r.get_slice(epi_tid)
            tTR_FC1 = thr_t2r.partition_S(tFC1_div)
            r_shape = thr_t2r.partition_D(
                cute.make_identity_tensor((128, cfg.t2r_rep))
            ).shape
            rAcc0 = cute.make_rmem_tensor(r_shape, cfg.acc_dtype)
            rAcc1 = cute.make_rmem_tensor(r_shape, cfg.acc_dtype)

            sC = st.sC.get_tensor(c_lay.outer, swizzle=c_lay.inner)
            tC_div = cute.flat_divide(
                tCtC_base[(None, None), 0, 0, None], (128, cfg.epi_n)
            )
            copy_t2r_c = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(cfg.epi_n), tcgen05.Pack.NONE),
                cfg.acc_dtype,
            )
            tiled_t2r_c = tcgen05.make_tmem_copy(
                copy_t2r_c, tC_div[(None, None, 0, 0, 0)]
            )
            thr_t2r_c = tiled_t2r_c.get_slice(epi_tid)
            rCAcc = cute.make_rmem_tensor(
                thr_t2r_c.partition_D(
                    cute.make_identity_tensor((128, cfg.epi_n))
                ).shape,
                cfg.acc_dtype,
            )
            tTR_C = thr_t2r_c.partition_S(tC_div)
            tiled_r2s = cute.make_tiled_copy_D(
                sm100_utils.get_smem_store_op(
                    utils.LayoutEnum.ROW_MAJOR, cfg.c_dtype, cfg.acc_dtype, tiled_t2r_c
                ),
                tiled_t2r_c,
            )
            thr_r2s = tiled_r2s.get_slice(epi_tid)
            tRS_rAcc = tiled_r2s.retile(rCAcc)
            tRS_rC = cute.make_rmem_tensor(tRS_rAcc.shape, cfg.c_dtype)
            tRS_sC = thr_r2s.partition_D(sC)
            gC = cute.local_tile(mC, (128, cfg.epi_n), (0, None, None))
            tCsC, tCgC = cpasync.tma_partition(
                tma_c,
                0,
                cute.make_layout(1),
                cute.group_modes(sC, 0, 2),
                cute.group_modes(gC, 0, 2),
            )

            sH_u32 = _nvfp4_sm100._smem_addr_u32(st.sH.data_ptr())
            sHS_flat = cute.make_tensor(
                st.sHS.data_ptr(), cute.make_layout(cfg.h_bufs * 2048)
            )
            row_sw = epi_tid & 7
            sfa_row_off = (epi_tid & 31) * 16 + ((epi_tid >> 5) & 3) * 4

            boost, restore = mGain[0], mGain[1]
            cap_b = cutlass.Float32(_CAP_ACC) * boost
            half_alpha_r = cutlass.Float32(_HALF_ALPHA_INV32K) * restore
            up_bias_b = cutlass.Float32(_UP_BIAS) * boost
            h_gain_r = cutlass.Float32(0.5 * _HIDDEN_GAIN) * restore
            h_gain_r_div6 = cutlass.Float32(0.5 * _HIDDEN_GAIN_DIV6) * restore
            sf_min_v, sf_max_v = cutlass.Float32(0.015625), cutlass.Float32(448.0)
            fc2_sc = restore * cutlass.Float32(_FC2_SCALE)

            h_step = cutlass.Int32(0)
            c0_ph = cutlass.Int32(0)
            c1_ph = cutlass.Int32(0)
            nt_off = wg_id
            phase_i = cutlass.Int32(0)
            c_tma_iter = cutlass.Int32(0)

            wc = work_cons.clone()
            wp = wc.wait_and_advance()
            m_blk = sWork[(wp.index, 0)]
            store_out = sWork[(wp.index, 2)] != 0
            valid = sWork[(wp.index, 3)]
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                wp.release()

            while valid != 0:
                for _k2 in cutlass.range(cfg.num_k2_steps, unroll=1):
                    h_idx = h_step & cutlass.Int32(1)
                    h_st = pipeline.PipelineState(
                        cfg.h_bufs,
                        h_step,
                        h_idx,
                        ((h_step >> 1) & 1) ^ cutlass.Int32(1),
                    )
                    h_pipe.producer_acquire(h_st)
                    h_base = sH_u32 + h_idx * 16384
                    hs_base_i = h_idx * 2048

                    nt_local = nt_off
                    while nt_local < 8:
                        acc_st = pipeline.PipelineState(
                            cfg.num_acc_stage, cutlass.Int32(0), wg_id, phase_i
                        )
                        acc_pipe.consumer_wait(acc_st)
                        hs_off = (
                            hs_base_i
                            + (nt_local >> 1) * 512
                            + sfa_row_off
                            + (nt_local & 1) * 2
                        )

                        cute.copy(
                            tiled_t2r, tTR_FC1[(None, None, None, 0, 0, wg_id)], rAcc0
                        )
                        cute.copy(
                            tiled_t2r, tTR_FC1[(None, None, None, 0, 1, wg_id)], rAcc1
                        )
                        cute.arch.fence_view_async_tmem_load()
                        h0, h1, h2, h3, pk0 = _nvfp4_sm100._swiglu_8pairs_packed(
                            rAcc0[0],
                            rAcc0[1],
                            rAcc0[2],
                            rAcc0[3],
                            rAcc0[4],
                            rAcc0[5],
                            rAcc0[6],
                            rAcc0[7],
                            rAcc0[8],
                            rAcc0[9],
                            rAcc0[10],
                            rAcc0[11],
                            rAcc0[12],
                            rAcc0[13],
                            rAcc0[14],
                            rAcc0[15],
                            cap_b,
                            half_alpha_r,
                            up_bias_b,
                        )
                        h4, h5, h6, h7, pk1 = _nvfp4_sm100._swiglu_8pairs_packed(
                            rAcc1[0],
                            rAcc1[1],
                            rAcc1[2],
                            rAcc1[3],
                            rAcc1[4],
                            rAcc1[5],
                            rAcc1[6],
                            rAcc1[7],
                            rAcc1[8],
                            rAcc1[9],
                            rAcc1[10],
                            rAcc1[11],
                            rAcc1[12],
                            rAcc1[13],
                            rAcc1[14],
                            rAcc1[15],
                            cap_b,
                            half_alpha_r,
                            up_bias_b,
                        )
                        sc_e0 = cutlass.Float8E4M3FN(
                            cute.arch.fmin(
                                cute.arch.fmax(
                                    cute.arch.fmax(pk0, pk1) * h_gain_r_div6, sf_min_v
                                ),
                                sf_max_v,
                            )
                        )
                        inv0 = (
                            _nvfp4_sm100._rcp_approx_ftz(cutlass.Float32(sc_e0))
                            * h_gain_r
                        )
                        w0 = _nvfp4_sm100._quant_pack_e2m1x8_packed(
                            h0, h1, h2, h3, inv0
                        )
                        w1 = _nvfp4_sm100._quant_pack_e2m1x8_packed(
                            h4, h5, h6, h7, inv0
                        )

                        cute.copy(
                            tiled_t2r, tTR_FC1[(None, None, None, 0, 2, wg_id)], rAcc0
                        )
                        cute.copy(
                            tiled_t2r, tTR_FC1[(None, None, None, 0, 3, wg_id)], rAcc1
                        )
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(acc_st)

                        q0, q1, q2, q3, pk2 = _nvfp4_sm100._swiglu_8pairs_packed(
                            rAcc0[0],
                            rAcc0[1],
                            rAcc0[2],
                            rAcc0[3],
                            rAcc0[4],
                            rAcc0[5],
                            rAcc0[6],
                            rAcc0[7],
                            rAcc0[8],
                            rAcc0[9],
                            rAcc0[10],
                            rAcc0[11],
                            rAcc0[12],
                            rAcc0[13],
                            rAcc0[14],
                            rAcc0[15],
                            cap_b,
                            half_alpha_r,
                            up_bias_b,
                        )
                        q4, q5, q6, q7, pk3 = _nvfp4_sm100._swiglu_8pairs_packed(
                            rAcc1[0],
                            rAcc1[1],
                            rAcc1[2],
                            rAcc1[3],
                            rAcc1[4],
                            rAcc1[5],
                            rAcc1[6],
                            rAcc1[7],
                            rAcc1[8],
                            rAcc1[9],
                            rAcc1[10],
                            rAcc1[11],
                            rAcc1[12],
                            rAcc1[13],
                            rAcc1[14],
                            rAcc1[15],
                            cap_b,
                            half_alpha_r,
                            up_bias_b,
                        )
                        sc_e1 = cutlass.Float8E4M3FN(
                            cute.arch.fmin(
                                cute.arch.fmax(
                                    cute.arch.fmax(pk2, pk3) * h_gain_r_div6, sf_min_v
                                ),
                                sf_max_v,
                            )
                        )
                        inv1 = (
                            _nvfp4_sm100._rcp_approx_ftz(cutlass.Float32(sc_e1))
                            * h_gain_r
                        )
                        w2 = _nvfp4_sm100._quant_pack_e2m1x8_packed(
                            q0, q1, q2, q3, inv1
                        )
                        w3 = _nvfp4_sm100._quant_pack_e2m1x8_packed(
                            q4, q5, q6, q7, inv1
                        )

                        _nvfp4_sm100._rmem_to_smem_v4(
                            h_base + epi_tid * 128 + ((nt_local ^ row_sw) * 16),
                            w0,
                            w1,
                            w2,
                            w3,
                        )
                        sHS_flat[hs_off] = sc_e0
                        sHS_flat[hs_off + 1] = sc_e1

                        phase_i = phase_i ^ cutlass.Int32(1)
                        nt_local = nt_local + cutlass.Int32(3)
                    nt_off = nt_local - cutlass.Int32(8)

                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        h_pipe.producer_commit(h_st)
                    h_step = h_step + cutlass.Int32(1)

                # Split C0[0..127] (WG0/WG1) + C1[128..255] (WG2) epi_n=64 TMA drain
                if wg_id < 2:
                    st_c0 = pipeline.PipelineState(
                        1, cutlass.Int32(0), cutlass.Int32(0), c0_ph
                    )
                    c0_pipe.consumer_wait(st_c0)
                    if c_tma_iter >= 1 and epi_tid == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    wg_bar.arrive_and_wait()
                    cute.copy(
                        tiled_t2r_c, tTR_C[(None, None, None, 0, wg_id, 0)], rCAcc
                    )
                    cute.arch.fence_view_async_tmem_load()
                    tRS_rC.store((tRS_rAcc.load() * fc2_sc).to(cfg.c_dtype))
                    cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, wg_id)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    wg_bar.arrive_and_wait()
                    if epi_tid == 0:
                        if store_out:
                            cute.copy(
                                tma_c, tCsC[(None, wg_id)], tCgC[(None, wg_id, m_blk)]
                            )
                        cute.arch.cp_async_bulk_commit_group()
                        c0_pipe.consumer_release(st_c0)
                    c_tma_iter = c_tma_iter + cutlass.Int32(1)
                else:
                    st_c1 = pipeline.PipelineState(
                        1, cutlass.Int32(0), cutlass.Int32(0), c1_ph
                    )
                    c1_pipe.consumer_wait(st_c1)
                    for sub_l in cutlass.range(2, unroll=1):
                        s_slot = 2 + (c_tma_iter & 1)
                        if c_tma_iter >= 2 and epi_tid == 0:
                            cute.arch.cp_async_bulk_wait_group(1, read=True)
                        wg_bar.arrive_and_wait()
                        cute.copy(
                            tiled_t2r_c, tTR_C[(None, None, None, 0, sub_l, 1)], rCAcc
                        )
                        cute.arch.fence_view_async_tmem_load()
                        tRS_rC.store((tRS_rAcc.load() * fc2_sc).to(cfg.c_dtype))
                        cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, s_slot)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        wg_bar.arrive_and_wait()
                        if epi_tid == 0:
                            if store_out:
                                cute.copy(
                                    tma_c,
                                    tCsC[(None, s_slot)],
                                    tCgC[(None, 2 + sub_l, m_blk)],
                                )
                            cute.arch.cp_async_bulk_commit_group()
                        c_tma_iter = c_tma_iter + cutlass.Int32(1)
                    if epi_tid == 0:
                        c1_pipe.consumer_release(st_c1)
                c0_ph = c0_ph ^ cutlass.Int32(1)
                c1_ph = c1_ph ^ cutlass.Int32(1)

                wp = wc.wait_and_advance()
                m_blk = sWork[(wp.index, 0)]
                store_out = sWork[(wp.index, 2)] != 0
                valid = sWork[(wp.index, 3)]
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    wp.release()

            if epi_tid == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=False)
                h_pipe.producer_tail(
                    pipeline.PipelineState(
                        cfg.h_bufs,
                        h_step,
                        h_step & cutlass.Int32(1),
                        ((h_step >> 1) & 1) ^ cutlass.Int32(1),
                    )
                )
            epi_all_bar.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(acc_ptr)


@functools.cache
def _compiled_fused(cfg: CuteDslSm100Nvfp4FusedConfig, dev: int):
    maj, mn = _nvfp4_sm100._check_sm100(dev)
    return cute.compile(
        CuteDslSm100Nvfp4Fused(cfg),
        _nvfp4_sm100._fake_2d(cutlass.Uint8, cfg.dim // 2),
        _nvfp4_sm100._fake_2d(cutlass.Uint8, cfg.dim // 16),
        _nvfp4_sm100._fake_vec(cutlass.Int32),
        _nvfp4_sm100._fake_2d(cutlass.Uint8, cfg.dim // 2),
        _fake_5d(cfg.dim // 64, 32, 4, 4),
        _nvfp4_sm100._fake_2d(cutlass.Uint8, cfg.inter // 2),
        _fake_5d(cfg.inter // 64, 32, 4, 4),
        _nvfp4_sm100._fake_2d(cutlass.BFloat16, cfg.dim),
        _nvfp4_sm100._fake_vec(cutlass.Int32),
        _nvfp4_sm100._fake_vec(cutlass.Int32),
        _nvfp4_sm100._fake_vec(cutlass.Int32),
        _nvfp4_sm100._fake_vec(cutlass.Int32),
        _nvfp4_sm100._fake_vec(cutlass.Float32),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{maj}{mn}a",
    )


def run_experts_fused_nvfp4_sm100(
    aq: torch.Tensor,
    scales: torch.Tensor,
    gain: torch.Tensor,
    src: torch.Tensor,
    blk_e: torch.Tensor,
    nvb: torch.Tensor,
    units: Tuple[torch.Tensor, torch.Tensor],
    weights: Tuple[torch.Tensor, ...],
    capacity: int,
    *,
    cfg: Optional[CuteDslSm100Nvfp4FusedConfig] = None,
) -> torch.Tensor:
    """Run native 2-CTA SM100 Fused NVFP4 MLP for D=256 (zero hidden DRAM, 0/0 spill, bit-exact)."""
    cfg = CuteDslSm100Nvfp4FusedConfig() if cfg is None else cfg
    target_device = aq.device
    if (
        not aq.is_cuda
        or aq.ndim != 2
        or aq.shape[1] != cfg.dim // 2
        or aq.dtype != torch.uint8
        or not aq.is_contiguous()
        or aq.data_ptr() % 16
    ):
        raise ValueError(
            f"aq must be contiguous 16B-aligned uint8 [rows, {cfg.dim // 2}] on CUDA"
        )
    if (
        scales.device != target_device
        or scales.shape != (aq.shape[0], cfg.dim // SF_VEC_SIZE)
        or scales.dtype != torch.float8_e4m3fn
        or not scales.is_contiguous()
        or scales.data_ptr() % 16
    ):
        raise ValueError(
            f"scales must be contiguous 16B-aligned float8_e4m3fn [{aq.shape[0]}, {cfg.dim // SF_VEC_SIZE}] on {target_device}"
        )
    if (
        gain.device != target_device
        or gain.dtype != torch.float32
        or gain.numel() < 2
        or not gain.is_contiguous()
    ):
        raise ValueError(f"gain must be contiguous float32 [2] on {target_device}")
    if capacity < 0 or capacity % BLOCK_M != 0:
        raise ValueError(
            f"capacity must be a non-negative multiple of {BLOCK_M}, got {capacity}"
        )
    if len(weights) < 4:
        raise ValueError(
            f"weights must contain at least 4 tensors (w1, sf1, w2, sf2), got {len(weights)}"
        )
    w1, sf1, w2, sf2 = weights[:4]
    if (
        w1.device != target_device
        or w1.dtype != torch.uint8
        or w1.ndim != 2
        or w1.shape[1] != cfg.dim // 2
        or w1.shape[0] % (2 * cfg.inter) != 0
        or not w1.is_contiguous()
        or w1.data_ptr() % 16
    ):
        raise ValueError(f"invalid w1 tensor: {tuple(w1.shape)} {w1.dtype}")
    if (
        w2.device != target_device
        or w2.dtype != torch.uint8
        or w2.ndim != 2
        or w2.shape[1] != cfg.inter // 2
        or w2.shape[0] % cfg.dim != 0
        or not w2.is_contiguous()
        or w2.data_ptr() % 16
    ):
        raise ValueError(f"invalid w2 tensor: {tuple(w2.shape)} {w2.dtype}")
    groups_fc1 = w1.shape[0] // (2 * cfg.inter)
    groups_fc2 = w2.shape[0] // cfg.dim
    if groups_fc1 <= 0 or groups_fc1 != groups_fc2:
        raise ValueError(
            f"expert group count mismatch: w1 has {groups_fc1}, w2 has {groups_fc2}"
        )
    expected_sf1 = (groups_fc1 * (2 * cfg.inter // 128), cfg.dim // 64, 32, 4, 4)
    expected_sf2 = (groups_fc2 * (cfg.dim // 128), cfg.inter // 64, 32, 4, 4)
    if (
        sf1.device != target_device
        or sf1.dtype != torch.float8_e4m3fn
        or tuple(sf1.shape) != expected_sf1
        or not sf1.is_contiguous()
        or sf1.data_ptr() % 16
    ):
        raise ValueError(
            f"sf1 must be contiguous 16B-aligned {expected_sf1} float8_e4m3fn"
        )
    if (
        sf2.device != target_device
        or sf2.dtype != torch.float8_e4m3fn
        or tuple(sf2.shape) != expected_sf2
        or not sf2.is_contiguous()
        or sf2.data_ptr() % 16
    ):
        raise ValueError(
            f"sf2 must be contiguous 16B-aligned {expected_sf2} float8_e4m3fn"
        )
    u_buf, n_u = units
    total_tiles = capacity // BLOCK_M
    for name, t, min_n in (
        ("src", src, capacity),
        ("blk_e", blk_e, total_tiles),
        ("nvb", nvb, 1),
        ("units", u_buf, total_tiles),
        ("num_units", n_u, 1),
    ):
        if (
            t.device != target_device
            or t.dtype != torch.int32
            or not t.is_contiguous()
            or t.numel() < min_n
        ):
            raise ValueError(
                f"{name} must be contiguous int32 with numel >= {min_n} on {target_device}"
            )

    dev = (
        target_device.index
        if target_device.index is not None
        else torch.cuda.current_device()
    )
    _nvfp4_sm100._check_sm100(dev)
    slots = torch.empty((capacity, cfg.dim), dtype=torch.bfloat16, device=target_device)
    if capacity == 0:
        return slots
    _compiled_fused(cfg, dev)(
        aq,
        scales.view(torch.uint8),
        src,
        w1,
        sf1,
        w2,
        sf2,
        slots,
        blk_e,
        nvb,
        u_buf,
        n_u,
        gain,
        int(total_tiles),
        int(total_tiles),
    )
    return slots
