# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""WS persistent NVFP4 FC2 finalize with column-ready shared add and TP reduction."""

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.warp.mma as warp_mma
import cutlass.utils as utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from flashinfer.utils import ceil_div
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils import moe_epilogue
from . import scheduler as moe_scheduler
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_copy import (
    fence_smem_refill_acquire,
)
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import (
    WgScatterEpiConfig,
)
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_kernel_builder import (
    Sm12xGemmConfig,
    MmaConfig,
    LoadABConfig,
)
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.sm12x_blockscaled_layout import (
    Sm120SfConfigNvfp4,
    compute_padded_offset,
)
from .moe_tp_comm import CuteDslSm120PcieTpComm, add_completion
from ....fused_moe.cute_dsl.blackwell_sm12x.kernel_moe_fp4_fc2_finalize import (
    mma,
    make_args as make_fc2_args,
)


RELEASE_COLUMNS = (512, 1024, 2048)
REG_PROD_BY_TACTIC = {
    (bm, 128, width, fast, world_size): 88
    for bm in (8, 16)
    for width in RELEASE_COLUMNS
    for fast in (False, True)
    for world_size in (2, 4)
}


def make_cfg(
    tile,
    ab_stage,
    release_columns=1024,
    power_two_layout=True,
    enable_pdl=False,
    world_size=4,
):
    assert type(world_size) is int and world_size in (2, 4)
    assert (
        tuple(tile) in ((8, 128, 128), (16, 128, 128))
        and ab_stage == 4
        and release_columns in RELEASE_COLUMNS
    )
    fp4, f32, bf16, sf = (
        cutlass.Float4E2M1FN,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.Float8E4M3FN,
    )
    physical = (tile[1], tile[0], tile[2])
    mma = MmaConfig(warp_mma.MmaMXF4NVF4Op(fp4, f32, sf), physical[:2], 4, swap_ab=True)
    epi = WgScatterEpiConfig(
        bf16,
        mma.num_math_warps * 32,
        store_threads=WgScatterEpiConfig.store_threads_for(bf16, physical),
        swap_ab=True,
    )
    return Sm12xGemmConfig(
        mma,
        LoadABConfig(physical, ab_stage, fp4, fp4),
        Sm120SfConfigNvfp4(sf),
        epi,
        ab_stage,
        physical,
        epi_bar_id=3,
        union_smem=False,
        reg_prod=REG_PROD_BY_TACTIC[
            (tile[0], tile[1], release_columns, power_two_layout, world_size)
        ],
        enable_pdl=enable_pdl,
    )


@cute.jit
def make_a_sfa_partitions(
    tma_atom_a,
    tma_atom_sfa,
    tma_tensor_a,
    tma_tensor_sfa,
    sA,
    sSFA,
    tile_mnk,
    tile,
    sfa_tile_m,
    sfa_tiles_per_block,
):
    cta_layout = cute.make_layout(1)
    gA_mkl = cute.local_tile(
        tma_tensor_a, cute.slice_(tile_mnk, (None, 0, None)), (None, None, None)
    )
    tAsA, tAgA = cpasync.tma_partition(
        tma_atom_a,
        cutlass.Int32(0),
        cta_layout,
        cute.group_modes(sA, 0, 2),
        cute.group_modes(gA_mkl, 0, 2),
    )
    gSFA_mkl = cute.local_tile(
        tma_tensor_sfa, (sfa_tile_m, cute.size(sSFA, mode=[1])), (None, None, None)
    )
    tAsSFA, tAgSFA = cpasync.tma_partition(
        tma_atom_sfa,
        cutlass.Int32(0),
        cta_layout,
        cute.group_modes(sSFA, 0, 2),
        cute.group_modes(gSFA_mkl, 0, 2),
    )
    if cutlass.const_expr(sfa_tiles_per_block == 1):
        sfa_m_block = tile.m_block
    elif cutlass.const_expr(sfa_tiles_per_block == 2):
        sfa_m_block = tile.m_block >> 1
    elif cutlass.const_expr(sfa_tiles_per_block == 4):
        sfa_m_block = tile.m_block >> 2
    else:
        sfa_m_block = tile.m_block >> 3
    return (
        tAsA,
        tAgA,
        cute.filter_zeros(tAsSFA),
        cute.filter_zeros(tAgSFA),
        sfa_m_block,
    )


@cute.jit
def make_b_sfb_partitions(
    tma_atom_b,
    tma_atom_sfb,
    tma_tensor_b,
    tma_tensor_sfb,
    sB,
    sSFB,
    tile_mnk,
    tile,
    sfb_tile_n,
    sfb_tiles_per_block,
):
    cta_layout = cute.make_layout(1)
    mB = cute.domain_offset((tile.m_offset, 0), tma_tensor_b)
    gB_nkl = cute.local_tile(mB, cute.slice_(tile_mnk, (0, None, None)), (None, None))
    sf_m_off = compute_padded_offset(tile.m_offset, tile.group, cutlass.Int32(128))
    mSFB = cute.domain_offset((sf_m_off, 0, 0), tma_tensor_sfb)
    gSFB_nkl = cute.local_tile(
        mSFB, (sfb_tile_n, cute.size(sSFB, mode=[1])), (None, None, None)
    )
    tBsB, tBgB = cpasync.tma_partition(
        tma_atom_b,
        cutlass.Int32(0),
        cta_layout,
        cute.group_modes(sB, 0, 2),
        cute.group_modes(gB_nkl, 0, 2),
    )
    tBsSFB, tBgSFB = cpasync.tma_partition(
        tma_atom_sfb,
        cutlass.Int32(0),
        cta_layout,
        cute.group_modes(sSFB, 0, 2),
        cute.group_modes(gSFB_nkl, 0, 2),
    )
    if cutlass.const_expr(sfb_tiles_per_block == 1):
        sfb_n_block = tile.n_block
    elif cutlass.const_expr(sfb_tiles_per_block == 2):
        sfb_n_block = tile.n_block >> 1
    elif cutlass.const_expr(sfb_tiles_per_block == 4):
        sfb_n_block = tile.n_block >> 2
    elif cutlass.const_expr(sfb_tiles_per_block == 8):
        sfb_n_block = tile.n_block >> 3
    else:
        sfb_n_block = tile.n_block >> 4
    return (
        tBsB,
        tBgB,
        cute.filter_zeros(tBsSFB),
        cute.filter_zeros(tBgSFB),
        sfb_n_block,
    )


@cute.jit
def copy_a_sfa(
    tma_atom_a,
    tma_atom_sfa,
    tAgA,
    tAsA,
    tAgSFA,
    tAsSFA,
    tile,
    sfa_m_block,
    a_full,
    a_empty,
    tx_bytes,
    k_tile_count,
    ab_stages,
    stage,
    phase,
):
    for kt in cutlass.range(0, k_tile_count):
        cute.arch.mbarrier_wait(a_empty + stage, phase)
        fence_smem_refill_acquire()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, tx_bytes)
        cute.copy(
            tma_atom_a,
            tAgA[(None, tile.m_block, kt, tile.group)],
            tAsA[(None, stage)],
            tma_bar_ptr=a_full + stage,
        )
        cute.copy(
            tma_atom_sfa,
            tAgSFA[(None, sfa_m_block, kt, tile.group)],
            tAsSFA[(None, stage)],
            tma_bar_ptr=a_full + stage,
        )
        stage += 1
        if stage == ab_stages:
            stage = cutlass.Int32(0)
            phase ^= 1
    return stage, phase


@cute.jit
def copy_b_sfb(
    tma_atom_b,
    tma_atom_sfb,
    tBgB,
    tBsB,
    tBgSFB,
    tBsSFB,
    tile,
    sfb_n_block,
    b_full,
    b_empty,
    tx_bytes,
    k_tile_count,
    ab_stages,
    stage,
    phase,
):
    for kt in cutlass.range(0, k_tile_count):
        cute.arch.mbarrier_wait(b_empty + stage, phase)
        fence_smem_refill_acquire()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(b_full + stage, tx_bytes)
        cute.copy(
            tma_atom_b,
            tBgB[(None, tile.n_block, kt)],
            tBsB[(None, stage)],
            tma_bar_ptr=b_full + stage,
        )
        cute.copy(
            tma_atom_sfb,
            tBgSFB[(None, sfb_n_block, kt, 0)],
            tBsSFB[(None, stage)],
            tma_bar_ptr=b_full + stage,
        )
        stage += 1
        if stage == ab_stages:
            stage = cutlass.Int32(0)
            phase ^= 1
    return stage, phase


class CuteDslSm120MoeNvfp4Fc2TpFusion:
    def __init__(
        self,
        cfg,
        grid_x,
        release_columns,
        power_two_layout,
        world_size=4,
        *,
        collective,
    ):
        self.collective = collective
        self.cfg, self.grid_x = cfg, grid_x
        self.mma, self.sf = cfg.mma, cfg.load_sf
        self.num_math_warps, self.mma_threads = cfg.num_math_warps, cfg.mma_threads
        self.sched_warp = cfg.sched_warp
        self.load_warp_0, self.load_warp_1 = cfg.load_warp_0, cfg.load_warp_1
        self.num_sched_consumers = cfg.num_sched_consumers
        self.num_ipc_warps = cfg.WARPS_PER_WG
        self.first_ipc_warp = cfg.threads // cute.arch.WARP_SIZE
        assert self.first_ipc_warp % self.num_ipc_warps == 0
        self.threads = cfg.threads + self.num_ipc_warps * cute.arch.WARP_SIZE
        producer_warps = self.threads // cute.arch.WARP_SIZE - cfg.num_math_warps
        self.reg_prod = cfg.reg_prod
        self.reg_math = cfg._reg_math(cfg.num_math_warps, producer_warps, self.reg_prod)
        assert (
            self.reg_math * cfg.mma_threads
            + producer_warps * cute.arch.WARP_SIZE * self.reg_prod
            < cfg.REGS_PER_SM
        )
        self.band_columns = release_columns // cfg.TILE[0]
        self.comm = CuteDslSm120PcieTpComm(
            grid_x,
            release_columns,
            power_two_layout,
            world_size,
            collective=collective,
            num_warps=self.num_ipc_warps,
        )

    @cute.jit
    def __call__(
        self,
        gA_u8: cute.Tensor,
        gB_u8: cute.Tensor,
        gSFA_u8: cute.Tensor,
        gSFB_u8: cute.Tensor,
        gD: cute.Tensor,
        gTok: cute.Tensor,
        gWt: cute.Tensor,
        offsets: cute.Tensor,
        weight_global_scale: cute.Tensor,
        input_global_scale: cute.Tensor,
        stream,
        gShared: cute.Tensor,
        gOut: cute.Tensor,
        gPeers: cute.Tensor,
        ready: cute.Tensor,
        claimed: cute.Tensor,
        gEpoch: cute.Tensor,
        worklist: cute.Tensor,
        workcount: cute.Tensor,
        capacity_packs,
        rank,
    ):
        cfg = self.cfg
        tiledmma = cfg.mma.make_tiled_mma(cfg.TILE)
        tiled_r2s = cfg.epi.make_tiled_r2s(tiledmma)
        tiled_s2r = cfg.epi.make_tiled_s2r(cfg.TILE)
        gA = cute.recast_tensor(gA_u8, cfg.load_ab.a_dtype)
        gB_e = cute.recast_tensor(gB_u8, cfg.load_ab.b_dtype)
        E, N, K = (
            cute.size(gB_e, mode=[0]),
            cute.size(gB_e, mode=[1]),
            cute.size(gB_e, mode=[2]),
        )
        gW = cute.make_tensor(
            gB_e.iterator, cute.make_layout((N, K, E), stride=(K, 1, N * K))
        )
        bm, bn, bk = cfg.TILE[0], cfg.TILE[1], cfg.TILE[2]
        m_padded_sf = cute.size(gSFA_u8, mode=[0])
        t_a, t_b = gW, gA
        gSFA = cute.make_tensor(
            cute.recast_ptr(gSFB_u8.iterator, dtype=cfg.load_sf.sf_dtype),
            cfg.load_sf.deduce_sfa_layout(N, K, E),
        )
        gSFB = cute.make_tensor(
            cute.recast_ptr(gSFA_u8.iterator, dtype=cfg.load_sf.sf_dtype),
            cfg.load_sf.deduce_sfb_layout(m_padded_sf, K, 1),
        )
        a_layout = utils.LayoutEnum.from_tensor(t_a)
        b_layout = utils.LayoutEnum.from_tensor(t_b)
        a_smem = cfg.load_ab.make_smem_layout_a()
        b_smem = cfg.load_ab.make_smem_layout_b()
        sfa_smem = cfg.load_sf.make_smem_layout_sfa(tiledmma, cfg.TILE, cfg.ab_stage)
        sfb_smem = cfg.load_sf.make_smem_layout_sfb(tiledmma, cfg.TILE, cfg.ab_stage)
        epi_smem = cfg.epi.make_smem_layout(cfg.TILE)
        self.a_is_m_major = a_layout.is_m_major_a()
        self.b_is_n_major = b_layout.is_n_major_b()

        a_stage = cute.slice_(a_smem, (None, None, 0))
        b_stage = cute.slice_(b_smem, (None, None, 0))
        sfa_stage = cute.slice_(sfa_smem, (None, None, 0))
        sfb_stage = cute.slice_(sfb_smem, (None, None, 0))
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), t_a, a_stage, (bm, bk), num_multicast=1
        )
        tma_atom_sfa, tma_tensor_sfa = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFA,
            sfa_stage,
            cfg.load_sf.sfa_tiler(cfg.TILE),
            num_multicast=1,
            internal_type=cfg.I16,
        )
        tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), t_b, b_stage, (bn, bk), num_multicast=1
        )
        tma_atom_sfb, tma_tensor_sfb = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFB,
            sfb_stage,
            cfg.load_sf.sfb_tiler(cfg.TILE),
            num_multicast=1,
            internal_type=cfg.I16,
        )
        self.a_sfa_bytes = cute.size_in_bytes(
            cfg.load_ab.a_dtype, a_stage
        ) + cute.size_in_bytes(cfg.load_sf.sf_dtype, sfa_stage)
        self.b_sfb_bytes = cute.size_in_bytes(
            cfg.load_ab.b_dtype, b_stage
        ) + cute.size_in_bytes(cfg.load_sf.sf_dtype, sfb_stage)

        epi_elems = cute.cosize(epi_smem) if cfg.owns_epi_smem else 0
        epi_aux_elems = (
            cfg.epi.aux_smem_bytes(cfg.TILE) * 8 // cfg.epi.out_dtype.width
            if cfg.owns_epi_smem
            else 0
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            a_empty: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            b_full: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            b_empty: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            sfull: cute.struct.MemRange[cfg.I64, cfg.sched_stages]
            sempty: cute.struct.MemRange[cfg.I64, cfg.sched_stages]
            work: cute.struct.MemRange[cfg.I32, cfg.sched_stages * cfg.fields]
            sA: cute.struct.Align[
                cute.struct.MemRange[cfg.load_ab.a_dtype, cute.cosize(a_smem)], 128
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cfg.load_ab.b_dtype, cute.cosize(b_smem)], 128
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(sfa_smem)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(sfb_smem)], 128
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[cfg.epi.out_dtype, epi_elems + epi_aux_elems], 128
            ]

        smem_size = SharedStorage.size_in_bytes()  # type: ignore[attr-defined]
        assert cfg.smem_bytes <= smem_size <= cfg.smem_bytes + cfg.MBAR_RESERVE, (
            f"smem model {cfg.smem_bytes} B vs allocated {smem_size} B"
        )

        self.storage = SharedStorage
        comm_params = self.comm.make_params(gShared, rank)
        self.kernel(
            tiledmma,
            tiled_r2s,
            tiled_s2r,
            tma_atom_a,
            tma_atom_b,
            tma_atom_sfa,
            tma_atom_sfb,
            tma_tensor_a,
            tma_tensor_b,
            tma_tensor_sfa,
            tma_tensor_sfb,
            gD,
            gTok,
            gWt,
            offsets,
            weight_global_scale,
            input_global_scale,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            epi_smem,
            gShared,
            gOut,
            gPeers,
            ready,
            claimed,
            gEpoch,
            worklist,
            workcount,
            capacity_packs,
            rank,
            comm_params,
        ).launch(
            grid=[self.grid_x, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=cfg.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiledmma,
        tiled_r2s,
        tiled_s2r,
        tma_atom_a,
        tma_atom_b,
        tma_atom_sfa,
        tma_atom_sfb,
        tma_tensor_a: cute.Tensor,
        tma_tensor_b,
        tma_tensor_sfa: cute.Tensor,
        tma_tensor_sfb,
        gD: cute.Tensor,
        gTok: cute.Tensor,
        gWt: cute.Tensor,
        offsets: cute.Tensor,
        weight_global_scale: cute.Tensor,
        input_global_scale: cute.Tensor,
        a_smem,
        b_smem,
        sfa_smem,
        sfb_smem,
        epi_smem,
        gShared: cute.Tensor,
        gOut: cute.Tensor,
        gPeers: cute.Tensor,
        ready: cute.Tensor,
        claimed: cute.Tensor,
        gEpoch: cute.Tensor,
        worklist: cute.Tensor,
        workcount: cute.Tensor,
        capacity_packs,
        rank,
        comm_params,
    ):
        cfg = self.cfg
        i32 = cutlass.Int32
        if cutlass.const_expr(cfg.enable_pdl):
            cute.arch.griddepcontrol_wait()
        groups = workcount[0]
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        bm, bn, bk = cfg.TILE[0], cfg.TILE[1], cfg.TILE[2]
        N = cute.size(gD, mode=[1])
        K = cute.size(tma_tensor_a, mode=[1])
        num_n_blocks = ceil_div(N, bm)
        k_tile_count = ceil_div(K, bk)
        sfa_tile_m = cfg.load_sf.sfa_tile_m(bm)
        sfa_tiles_per_block = cfg.load_sf.sfa_tiles_per_block(bm)
        sfb_tile_n = cfg.load_sf.sfb_tile_n(bn)
        sfb_tiles_per_block = cfg.load_sf.sfb_tiles_per_block(bn)

        smem = cutlass.utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        sA = stg.sA.get_tensor(a_smem.outer, swizzle=a_smem.inner)
        sB = stg.sB.get_tensor(b_smem.outer, swizzle=b_smem.inner)
        sSFA = stg.sSFA.get_tensor(sfa_smem)
        sSFB = stg.sSFB.get_tensor(sfb_smem)
        sC_stages = stg.sC.get_tensor(epi_smem.outer, swizzle=epi_smem.inner)
        sC = cute.slice_(sC_stages, (None, None, 0))
        sMeta_ptr = stg.sC.data_ptr() + cute.cosize(epi_smem)
        sTok_ptr = cute.recast_ptr(sMeta_ptr, dtype=cfg.I32)
        meta_rows = bn
        sTok = cute.make_tensor(sTok_ptr, cute.make_layout(meta_rows))
        sWt = cute.make_tensor(
            cute.recast_ptr(sTok_ptr + meta_rows, dtype=cutlass.Float32),
            cute.make_layout(meta_rows),
        )
        a_full, a_empty = stg.a_full.data_ptr(), stg.a_empty.data_ptr()
        b_full, b_empty = stg.b_full.data_ptr(), stg.b_empty.data_ptr()
        sfull, sempty = stg.sfull.data_ptr(), stg.sempty.data_ptr()
        sWork = stg.work.get_tensor(cute.make_layout((cfg.sched_stages, cfg.fields)))

        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(cfg.ab_stage):
                    cute.arch.mbarrier_init(a_full + s, 1)
                    cute.arch.mbarrier_init(a_empty + s, self.mma_threads)
                    cute.arch.mbarrier_init(b_full + s, 1)
                    cute.arch.mbarrier_init(b_empty + s, self.mma_threads)
                for s in cutlass.range_constexpr(cfg.sched_stages):
                    cute.arch.mbarrier_init(sfull + s, 1)
                    cute.arch.mbarrier_init(sempty + s, self.num_sched_consumers)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if cfg.is_prod_wg(warp_idx):
            cute.arch.setmaxregister_decrease(self.reg_prod)

            if warp_idx == self.sched_warp:
                if bidx == i32(0):
                    with cute.arch.elect_one():
                        gEpoch[2] = gEpoch[3]
                prod = moe_scheduler.MoeSchedProducer.create(cfg.sched_stages)
                if groups == i32(0):
                    if bidx == i32(0):
                        for band in cutlass.range(
                            cute.arch.lane_idx(),
                            ceil_div(num_n_blocks, self.band_columns),
                            32,
                        ):
                            cute.arch.store(
                                ready.iterator + band,
                                gEpoch[0],
                                sem="release",
                                scope="gpu",
                            )
                else:
                    sched = moe_scheduler.MoeColumnTileScheduler.create(
                        bn, groups, num_n_blocks, self.band_columns
                    )
                    for task in cutlass.range(bidx, sched.total_blocks, self.grid_x):
                        tile = sched.get_work_tile(task, offsets, worklist)
                        prod.publish(
                            sWork,
                            sfull,
                            sempty,
                            moe_scheduler.MoeWorkTile(
                                tile.n_block,
                                tile.m_block,
                                tile.group,
                                tile.m_offset,
                                tile.m_boundary,
                                tile.valid,
                            ),
                        )
                prod.publish_sentinel(sWork, sfull, sempty)

            if warp_idx == self.load_warp_0:
                wstage, wphase = i32(0), i32(1)
                cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                while tile.valid != i32(0):
                    tAsA, tAgA, tAsSFA, tAgSFA, sfa_m_block = make_a_sfa_partitions(
                        tma_atom_a,
                        tma_atom_sfa,
                        tma_tensor_a,
                        tma_tensor_sfa,
                        sA,
                        sSFA,
                        cfg.TILE,
                        tile,
                        sfa_tile_m,
                        sfa_tiles_per_block,
                    )
                    wstage, wphase = copy_a_sfa(
                        tma_atom_a,
                        tma_atom_sfa,
                        tAgA,
                        tAsA,
                        tAgSFA,
                        tAsSFA,
                        tile,
                        sfa_m_block,
                        a_full,
                        a_empty,
                        self.a_sfa_bytes,
                        k_tile_count,
                        cfg.ab_stage,
                        wstage,
                        wphase,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)

            if warp_idx == self.load_warp_1:
                wstage, wphase = i32(0), i32(1)
                cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                while tile.valid != i32(0):
                    tBsB, tBgB, tBsSFB, tBgSFB, sfb_n_block = make_b_sfb_partitions(
                        tma_atom_b,
                        tma_atom_sfb,
                        tma_tensor_b,
                        tma_tensor_sfb,
                        sB,
                        sSFB,
                        cfg.TILE,
                        tile,
                        sfb_tile_n,
                        sfb_tiles_per_block,
                    )
                    wstage, wphase = copy_b_sfb(
                        tma_atom_b,
                        tma_atom_sfb,
                        tBgB,
                        tBsB,
                        tBgSFB,
                        tBsSFB,
                        tile,
                        sfb_n_block,
                        b_full,
                        b_empty,
                        self.b_sfb_bytes,
                        k_tile_count,
                        cfg.ab_stage,
                        wstage,
                        wphase,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)

            if warp_idx >= i32(self.first_ipc_warp) and warp_idx < i32(
                self.first_ipc_warp + self.num_ipc_warps
            ):
                self.comm(
                    gD,
                    gShared,
                    gOut,
                    gPeers,
                    ready,
                    gEpoch,
                    capacity_packs,
                    rank,
                    comm_params,
                )

        else:
            cute.arch.setmaxregister_increase(self.reg_math)
            thr_r2s = tiled_r2s.get_slice(tidx)
            thr_s2r = tiled_s2r.get_slice(tidx)
            rstage, rphase = i32(0), i32(0)
            linear = bidx
            cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
            tile = cons.get_next_tile(sWork, sfull, sempty)
            while tile.valid != i32(0):
                if cutlass.const_expr(sfa_tiles_per_block > 1):
                    sfa_tile_offset = tile.m_block & i32(sfa_tiles_per_block - 1)
                    sSFA_tile = cute.local_tile(
                        sSFA,
                        (bm, cute.size(sSFA, mode=[1])),
                        (sfa_tile_offset, 0, None),
                    )
                else:
                    sSFA_tile = sSFA
                if cutlass.const_expr(sfb_tiles_per_block > 1):
                    sfb_tile_offset = tile.n_block & i32(sfb_tiles_per_block - 1)
                    sSFB_tile = cute.local_tile(
                        sSFB,
                        (bn, cute.size(sSFB, mode=[1])),
                        (sfb_tile_offset, 0, None),
                    )
                else:
                    sSFB_tile = sSFB
                acc, rstage, rphase = mma(
                    tiledmma,
                    self.mma,
                    self.sf,
                    sA,
                    sB,
                    sSFA_tile,
                    sSFB_tile,
                    (bm, bn),
                    cfg.ACC,
                    cfg.load_ab.a_dtype,
                    cfg.load_ab.b_smem_dtype,
                    self.a_is_m_major,
                    self.b_is_n_major,
                    cfg.load_ab.b_unpack_bits,
                    tidx,
                    a_full,
                    a_empty,
                    b_full,
                    b_empty,
                    k_tile_count,
                    cfg.ab_stage,
                    rstage,
                    rphase,
                )
                acc.store(
                    acc.load()
                    * (weight_global_scale[tile.group] / input_global_scale[0]).to(
                        cutlass.Float32
                    )
                )
                moe_epilogue.store_wg_scatter_swap(
                    acc,
                    thr_r2s,
                    thr_s2r,
                    sC,
                    sTok,
                    sWt,
                    gTok,
                    gWt,
                    gD,
                    tile,
                    (bm, bn),
                    N,
                    cfg.epi.out_dtype,
                    cfg.epi_bar_id,
                    cfg.mma_threads,
                    tidx,
                    cfg.epi.num_store_threads,
                    evict_last=True,
                )
                linear, band, participants, band_done = (
                    moe_scheduler.MoeColumnTileScheduler.get_band_completion(
                        linear,
                        tile.m_block,
                        groups,
                        num_n_blocks,
                        self.band_columns,
                        self.grid_x,
                    )
                )
                if band_done:
                    cute.arch.barrier(
                        barrier_id=cfg.epi_bar_id, number_of_threads=cfg.mma_threads
                    )
                    if tidx == i32(0):
                        previous = add_completion(claimed.iterator + band)
                        if previous + i32(1) == participants:
                            cute.arch.store(
                                ready.iterator + band,
                                gEpoch[0],
                                sem="release",
                                scope="gpu",
                            )
                tile = cons.get_next_tile(sWork, sfull, sempty)


def make_args(
    a_q,
    a_scale,
    b_q,
    b_scale,
    routed,
    src_token,
    pair_scales,
    m_indptr,
    weight_global_scale,
    input_global_scale,
    epi_cfg,
    tile,
    shared_out,
    out,
    peers,
    ready,
    completed,
    epoch,
    worklist,
    workcount,
    capacity_packs,
    rank,
):
    base = make_fc2_args(
        a_q,
        a_scale,
        b_q,
        b_scale,
        routed,
        src_token,
        pair_scales,
        m_indptr,
        weight_global_scale,
        input_global_scale,
        epi_cfg,
        tile,
    )
    state = tuple(
        from_dlpack(value, assumed_align=16).mark_layout_dynamic()
        for value in (shared_out, out, peers, ready, completed, epoch)
    )
    work = (
        from_dlpack(worklist, assumed_align=4).mark_layout_dynamic(leading_dim=1),
        from_dlpack(workcount, assumed_align=4).mark_layout_dynamic(),
    )
    return (*base, *state, *work, cutlass.Int64(capacity_packs), cutlass.Int32(rank))
