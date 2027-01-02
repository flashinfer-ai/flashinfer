# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Column-band NVFP4 FC2 kernel and band state/pack helpers for SM120a."""

import functools
import inspect

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.warp.mma as warp_mma
from cutlass.cutlass_dsl import (
    Boolean,
    Int32,
    dsl_user_op,
    extract_mlir_values,
    new_from_mlir_values,
)
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
import cutlass.utils as utils
import torch

from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils import (
    moe_epilogue,
    moe_scheduler,
)
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import (
    EpiMethod,
    WgScatterEpiConfig,
    convert_acc,
    emit_scatter,
    ptr_as_int64,
    rmem_to_smem,
    stage_scatter_meta,
)
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_kernel_builder import (
    LoadABConfig,
    MmaConfig,
    Sm12xGemmConfig,
)
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.sm12x_blockscaled_layout import (
    Sm120SfConfigNvfp4,
)
from ....fused_moe.cute_dsl.blackwell_sm12x.kernel_moe_fp4_fc2_finalize import (
    copy_a_sfa,
    copy_b_sfb,
    make_a_sfa_partitions,
    make_b_sfb_partitions,
    mma,
)
from ....utils import ceil_div
from .comm.ipc_primitives import (
    add_completion,
    gmem_to_rmem,
    rmem_to_gmem,
    st_release_sys_u32,
)


def make_cfg(tile, ab_stage, epi=EpiMethod.WG_SCATTER, enable_pdl=False):
    fp4, f32, bf16, sf = (
        cutlass.Float4E2M1FN,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.Float8E4M3FN,
    )
    assert tuple(tile) in ((128, 128, 128), (64, 128, 128), (32, 128, 128))
    assert epi is EpiMethod.WG_SCATTER
    return Sm12xGemmConfig(
        MmaConfig(warp_mma.MmaMXF4NVF4Op(fp4, f32, sf), tile[:2], 8),
        LoadABConfig(tile, ab_stage, fp4, fp4),
        Sm120SfConfigNvfp4(sf),
        WgScatterEpiConfig(bf16, 8 * 32),
        ab_stage,
        tile,
        epi_bar_id=3,
        union_smem=False,
        reg_prod=40,
        enable_pdl=enable_pdl,
    )


def resolve_stage(tile, epi: EpiMethod = EpiMethod.WG_SCATTER):
    stage = Sm12xGemmConfig.max_ab_stage(
        functools.partial(make_cfg, epi=epi), tuple(tile)
    )
    return 3 if tile[0] == 128 else stage


_CREATE_L2_EVICT_LAST_POLICY = getattr(
    moe_epilogue, "create_l2_evict_last_policy", None
)
_EMIT_SCATTER_ACCEPTS_POLICY = "policy" in inspect.signature(emit_scatter).parameters
_READ_EXPERT_SCALE = getattr(moe_epilogue, "read_expert_scale", None)


@cute.jit
def _read_input_global_scale(input_global_scale, group):
    if cutlass.const_expr(_READ_EXPERT_SCALE is not None):
        return _READ_EXPERT_SCALE(input_global_scale, group)
    idx = (
        group
        if cute.size(input_global_scale.shape) > cutlass.Int32(1)
        else cutlass.Int32(0)
    )
    return input_global_scale[idx]


FC2_COLBAND_RESERVE_SMS = 8


class ColBandDynamicAtomicMoeTileScheduler:
    """Band-outer dynamic atomic work-stealing tile scheduler."""

    def __init__(
        self,
        bm,
        num_groups,
        num_bands,
        band_n_blocks,
        band_total_tiles,
        cur_band,
        window_base,
        window_start,
        lane_off,
        lane_next,
    ):
        self.bm = bm
        self.num_groups = num_groups
        self.num_bands = num_bands
        self.band_n_blocks = band_n_blocks
        self.band_total_tiles = band_total_tiles
        self.cur_band = cur_band
        self.window_base = window_base
        self.window_start = window_start
        self.lane_off = lane_off
        self.lane_next = lane_next

    @staticmethod
    @dsl_user_op
    def create(
        bm,
        num_groups,
        num_bands,
        band_n_blocks,
        band_total_tiles,
        offsets,
        *,
        loc=None,
        ip=None,
    ):
        ng = Int32(num_groups)
        lane = cute.arch.lane_idx()
        lane_off = offsets[cute.min(lane, ng)]
        lane_next = offsets[cute.min(lane + Int32(1), ng)]
        return ColBandDynamicAtomicMoeTileScheduler(
            bm,
            ng,
            Int32(num_bands),
            Int32(band_n_blocks),
            Int32(band_total_tiles),
            Int32(0),
            Int32(0),
            Int32(0),
            lane_off,
            lane_next,
        )

    def __extract_mlir_values__(self):
        vals = []
        for f in (
            self.num_groups,
            self.num_bands,
            self.band_n_blocks,
            self.band_total_tiles,
            self.cur_band,
            self.window_base,
            self.window_start,
            self.lane_off,
            self.lane_next,
        ):
            vals.extend(extract_mlir_values(f))
        return vals

    def __new_from_mlir_values__(self, values):
        fields = [
            self.num_groups,
            self.num_bands,
            self.band_n_blocks,
            self.band_total_tiles,
            self.cur_band,
            self.window_base,
            self.window_start,
            self.lane_off,
            self.lane_next,
        ]
        new_fields, i = [], 0
        for f in fields:
            w = len(extract_mlir_values(f))
            new_fields.append(new_from_mlir_values(f, values[i : i + w]))
            i += w
        return ColBandDynamicAtomicMoeTileScheduler(self.bm, *new_fields)

    @dsl_user_op
    @cute.jit
    def get_next_block(
        self,
        offsets: cute.Tensor,
        work_cnt: cute.Tensor,
        early_exit_cta: Boolean,
        *,
        loc=None,
        ip=None,
    ):
        lane = cute.arch.lane_idx()
        cg, po, cp = Int32(0), Int32(0), Int32(0)
        m_block, n_block, has = Int32(0), Int32(0), Boolean(False)
        peek_done = Boolean(False)
        if early_exit_cta:
            if self.cur_band >= Int32(1):
                peek_done = Boolean(True)
            else:
                cur_w = Int32(0)
                if lane == Int32(0):
                    cur_w = work_cnt[Int32(0)]
                cur_w = cute.arch.shuffle_sync(cur_w, Int32(0))
                if cur_w >= self.band_total_tiles:
                    peek_done = Boolean(True)
        if self.band_total_tiles > Int32(0) and not peek_done:
            nbi = Int32(0)
            if lane == Int32(0):
                nbi = cute.arch.atomic_add(
                    work_cnt.iterator, Int32(1), sem="relaxed", scope="gpu"
                )
            nbi = cute.arch.shuffle_sync(nbi, Int32(0))

            band = nbi // self.band_total_tiles
            if band < self.num_bands:
                in_band = nbi - band * self.band_total_tiles
                wbase, wstart = self.window_base, self.window_start
                loff, lnext = self.lane_off, self.lane_next
                if band != self.cur_band:
                    wbase = Int32(0)
                    wstart = Int32(0)
                    loff = offsets[cute.min(lane, self.num_groups)]
                    lnext = offsets[cute.min(lane + Int32(1), self.num_groups)]

                done = Int32(0)
                while done == Int32(0):
                    my_m_blocks = ceil_div(lnext - loff, self.bm)
                    my_tiles = my_m_blocks * self.band_n_blocks
                    incl = my_tiles
                    for i in cutlass.range_constexpr(5):
                        d = 1 << i
                        up = cute.arch.shuffle_sync_up(incl, Int32(d), mask_and_clamp=0)
                        incl = incl + up * (Int32(1) + ((lane - Int32(d)) >> Int32(31)))
                    window_total = cute.arch.shuffle_sync(incl, Int32(31))
                    local = in_band - wstart
                    owners = cute.arch.vote_ballot_sync(incl > local)
                    src = cute.arch.popc((owners & (Int32(0) - owners)) - Int32(1))
                    group_start = cute.arch.shuffle_sync(incl - my_tiles, src)
                    landed = in_band < wstart + window_total
                    exhausted = (wbase + Int32(32)) >= self.num_groups
                    if landed:
                        cg = wbase + src
                        po = cute.arch.shuffle_sync(loff, src)
                        cp = cute.arch.shuffle_sync(lnext, src)
                        src_m_blocks = cute.max(
                            cute.arch.shuffle_sync(my_m_blocks, src), Int32(1)
                        )
                        in_group = local - group_start
                        local_n = in_group // src_m_blocks
                        m_block = in_group - local_n * src_m_blocks
                        n_block = band * self.band_n_blocks + local_n
                        has = Boolean(True)
                        done = Int32(1)
                    else:
                        if exhausted:
                            has = Boolean(False)
                            done = Int32(1)
                        else:
                            wstart = wstart + window_total
                            wbase = wbase + Int32(32)
                            g2 = wbase + lane
                            loff = offsets[cute.min(g2, self.num_groups)]
                            lnext = offsets[cute.min(g2 + Int32(1), self.num_groups)]
                self.cur_band = band
                self.window_base, self.window_start = wbase, wstart
                self.lane_off, self.lane_next = loff, lnext
        return has, cg, m_block, n_block, po, cp


@cute.jit
def smem_to_gmem_scatter_colband(
    thr_s2r,
    sC,
    sTok,
    sWt,
    gOut,
    tile_mn,
    band_id,
    local_n_base,
    band_width,
    t_pad,
    m_valid,
    evict_last: cutlass.Constexpr = False,
    evict_last_policy=None,
):
    bm, bn = tile_mn
    f32, i64 = cutlass.Float32, cutlass.Int64
    tDsC = thr_s2r.partition_S(sC)
    tDcD = thr_s2r.partition_S(cute.make_identity_tensor((bm, bn)))
    m_iters, n_iters = cute.size(tDsC, mode=[1]), cute.size(tDsC, mode=[2])
    policy = evict_last_policy
    if cutlass.const_expr(
        evict_last and policy is None and _CREATE_L2_EVICT_LAST_POLICY is not None
    ):
        policy = _CREATE_L2_EVICT_LAST_POLICY()
    band_row_base = band_id.to(i64) * t_pad.to(i64)
    w64 = band_width.to(i64)
    for mi in cutlass.range_constexpr(m_iters):
        local = tDcD[0, mi, 0][0]
        if local < m_valid:
            tok = sTok[local].to(i64)
            w = sWt[local].to(f32)
            row_off = (band_row_base + tok) * w64
            for ni in cutlass.range_constexpr(n_iters):
                src = tDsC[None, mi, ni]
                reg = cute.make_fragment_like(src)
                cute.autovec_copy(src, reg)
                col = local_n_base + tDcD[0, mi, ni][1]
                base = row_off + col.to(i64)
                v0, v1 = w * reg[0].to(f32), w * reg[1].to(f32)
                v2, v3 = w * reg[2].to(f32), w * reg[3].to(f32)
                v4, v5 = w * reg[4].to(f32), w * reg[5].to(f32)
                v6, v7 = w * reg[6].to(f32), w * reg[7].to(f32)
                if cutlass.const_expr(_EMIT_SCATTER_ACCEPTS_POLICY):
                    emit_scatter(
                        gOut,
                        base,
                        v0,
                        v1,
                        v2,
                        v3,
                        v4,
                        v5,
                        v6,
                        v7,
                        evict_last=evict_last,
                        policy=policy,
                    )
                else:
                    emit_scatter(
                        gOut,
                        base,
                        v0,
                        v1,
                        v2,
                        v3,
                        v4,
                        v5,
                        v6,
                        v7,
                        evict_last=evict_last,
                    )


class CuteDslSm120MoeNvfp4Fc2ColBand:
    """Three-warpgroup NVFP4 FC2 with column-band scatter and release flags."""

    def __init__(self, cfg, grid_x: int, num_bands: int, early_exit_sms: int = 0):
        assert num_bands in (1, 2, 4)
        assert 0 <= int(early_exit_sms) < int(grid_x)
        self.cfg = cfg
        self.grid_x = int(grid_x)
        self.num_bands = int(num_bands)
        self.early_exit_sms = int(early_exit_sms)
        self.active_after_band0 = self.grid_x - self.early_exit_sms
        self.mma = cfg.mma
        self.sf = cfg.load_sf
        self.num_math_warps = cfg.num_math_warps
        self.mma_threads = cfg.mma_threads
        self.sched_warp = cfg.sched_warp
        self.load_warp_0, self.load_warp_1 = cfg.load_warp_0, cfg.load_warp_1
        self.threads = cfg.threads
        self.num_sched_consumers = cfg.num_sched_consumers
        self.reg_math, self.reg_prod = cfg.reg_math, cfg.reg_prod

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
        work_cnt: cute.Tensor,
        band_done: cute.Tensor,
        band_ready: cute.Tensor,
        band_tiles_total: cute.Tensor,
        t_pad: cutlass.Int32,
        stream,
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
        gSFA = cute.make_tensor(
            cute.recast_ptr(gSFA_u8.iterator, dtype=cfg.load_sf.sf_dtype),
            cfg.load_sf.deduce_sfa_layout(m_padded_sf, K, 1),
        )
        gSFB = cute.make_tensor(
            cute.recast_ptr(gSFB_u8.iterator, dtype=cfg.load_sf.sf_dtype),
            cfg.load_sf.deduce_sfb_layout(N, K, E),
        )
        a_layout = utils.LayoutEnum.from_tensor(gA)
        b_layout = utils.LayoutEnum.from_tensor(gW)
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
            cpasync.CopyBulkTensorTileG2SOp(), gA, a_stage, (bm, bk), num_multicast=1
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
            cpasync.CopyBulkTensorTileG2SOp(), gW, b_stage, (bn, bk), num_multicast=1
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

        epi_empty_bars = cfg.epi.num_empty_barriers if cfg.union_smem else 0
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
            epi_empty: cute.struct.MemRange[cfg.I64, epi_empty_bars]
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
            work_cnt,
            band_done,
            band_ready,
            band_tiles_total,
            cutlass.Int32(N),
            t_pad,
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
        work_cnt: cute.Tensor,
        band_done: cute.Tensor,
        band_ready: cute.Tensor,
        band_tiles_total: cute.Tensor,
        logical_n: cutlass.Int32,
        t_pad: cutlass.Int32,
    ):
        cfg = self.cfg
        i32 = cutlass.Int32
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bm, bn, bk = cfg.TILE[0], cfg.TILE[1], cfg.TILE[2]
        K = cute.size(tma_tensor_a, mode=[1])
        num_groups = cute.size(offsets, mode=[0]) - 1
        num_n_blocks = ceil_div(logical_n, bn)
        band_n_blocks = num_n_blocks // i32(self.num_bands)
        band_width = cute.size(gD, mode=[1])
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
        sTok = cute.make_tensor(sTok_ptr, cute.make_layout(bm))
        sWt = cute.make_tensor(
            cute.recast_ptr(sTok_ptr + bm, dtype=cutlass.Float32),
            cute.make_layout(bm),
        )
        a_full, a_empty = stg.a_full.data_ptr(), stg.a_empty.data_ptr()
        b_full, b_empty = stg.b_full.data_ptr(), stg.b_empty.data_ptr()
        sfull, sempty = stg.sfull.data_ptr(), stg.sempty.data_ptr()
        sWork = stg.work.get_tensor(cute.make_layout((cfg.sched_stages, cfg.fields)))

        if warp_idx == 0:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_sfa)
                cpasync.prefetch_descriptor(tma_atom_sfb)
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

        band_total = band_tiles_total[0]

        if cfg.is_prod_wg(warp_idx):
            cute.arch.setmaxregister_decrease(self.reg_prod)

            if warp_idx == self.sched_warp:
                if cutlass.const_expr(cfg.enable_pdl):
                    cute.arch.griddepcontrol_wait()
                prod = moe_scheduler.MoeSchedProducer.create(cfg.sched_stages)
                sched = ColBandDynamicAtomicMoeTileScheduler.create(
                    bm,
                    num_groups,
                    self.num_bands,
                    band_n_blocks,
                    band_total,
                    offsets,
                )
                bidx, _, _ = cute.arch.block_idx()
                early_exit_cta = (
                    bidx >= i32(self.active_after_band0)
                    if cutlass.const_expr(self.early_exit_sms > 0)
                    else Boolean(False)
                )
                has, e, m_tile, n_tile, m_off, m_bnd = sched.get_next_block(
                    offsets, work_cnt, early_exit_cta
                )
                while has:
                    prod.publish(
                        sWork,
                        sfull,
                        sempty,
                        moe_scheduler.MoeWorkTile(
                            m_tile, n_tile, e, m_off, m_bnd, i32(1)
                        ),
                    )
                    has, e, m_tile, n_tile, m_off, m_bnd = sched.get_next_block(
                        offsets, work_cnt, early_exit_cta
                    )
                prod.publish_sentinel(sWork, sfull, sempty)

            if warp_idx == self.load_warp_0:
                if cutlass.const_expr(cfg.enable_pdl):
                    cute.arch.griddepcontrol_wait()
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
                tBsB, tBgB, tBsSFB, tBgSFB = make_b_sfb_partitions(
                    tma_atom_b,
                    tma_atom_sfb,
                    tma_tensor_b,
                    tma_tensor_sfb,
                    sB,
                    sSFB,
                    cfg.TILE,
                    sfb_tile_n,
                )
                while tile.valid != i32(0):
                    wstage, wphase = copy_b_sfb(
                        tma_atom_b,
                        tma_atom_sfb,
                        tBgB,
                        tBsB,
                        tBgSFB,
                        tBsSFB,
                        tile,
                        b_full,
                        b_empty,
                        self.b_sfb_bytes,
                        k_tile_count,
                        cfg.ab_stage,
                        wstage,
                        wphase,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)

        else:
            cute.arch.setmaxregister_increase(self.reg_math)
            thr_r2s = tiled_r2s.get_slice(tidx)
            thr_s2r = tiled_s2r.get_slice(tidx)
            evict_last_policy = (
                _CREATE_L2_EVICT_LAST_POLICY()
                if cutlass.const_expr(_CREATE_L2_EVICT_LAST_POLICY is not None)
                else None
            )
            if cutlass.const_expr(cfg.enable_pdl):
                cute.arch.griddepcontrol_wait()
            rstage, rphase = i32(0), i32(0)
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
                    * (
                        weight_global_scale[tile.group]
                        / _read_input_global_scale(input_global_scale, tile.group)
                    ).to(cutlass.Float32)
                )
                cute.arch.barrier(
                    barrier_id=cfg.epi_bar_id, number_of_threads=cfg.mma_threads
                )
                rmem_to_smem(convert_acc(acc, cfg.epi.out_dtype), thr_r2s, sC)
                m_base = tile.m_offset + tile.m_block * bm
                m_valid = min(max(tile.m_boundary - m_base, i32(0)), i32(bm))
                stage_scatter_meta(sTok, sWt, gTok, gWt, m_base, m_valid, tidx, bm)
                cute.arch.barrier(
                    barrier_id=cfg.epi_bar_id, number_of_threads=cfg.mma_threads
                )
                band_id = tile.n_block // band_n_blocks
                local_n_base = (tile.n_block - band_id * band_n_blocks) * bn
                smem_to_gmem_scatter_colband(
                    thr_s2r,
                    sC,
                    sTok,
                    sWt,
                    gD,
                    (bm, bn),
                    band_id,
                    local_n_base,
                    band_width,
                    t_pad,
                    m_valid,
                    evict_last=True,
                    evict_last_policy=evict_last_policy,
                )
                # Order all math-warp scatter writes before atomic band completion release.
                cute.arch.barrier(
                    barrier_id=cfg.epi_bar_id, number_of_threads=cfg.mma_threads
                )
                if tidx == i32(0):
                    prev_done = add_completion(band_done.iterator + band_id)
                    if prev_done + i32(1) == band_total:
                        st_release_sys_u32(ptr_as_int64(band_ready, band_id), i32(1))

                tile = cons.get_next_tile(sWork, sfull, sempty)


_COMPILED_FC2: dict = {}


def make_colband_fc2_args(
    a_q,
    a_scale,
    b_q,
    b_scale,
    out_band_2d,
    src_token,
    pair_scales,
    offsets,
    weight_global_scale,
    input_global_scale,
    work_cnt,
    band_done,
    band_ready,
    band_tiles_total,
    t_pad: int,
    cfg,
    stream: torch.cuda.Stream,
):
    sf = lambda t: from_dlpack(t.contiguous(), assumed_align=16).mark_layout_dynamic()
    out_arg = (
        from_dlpack(out_band_2d, assumed_align=cfg.epi.store_bytes)
        .mark_layout_dynamic(leading_dim=1)
        .mark_compact_shape_dynamic(
            mode=1, stride_order=(0, 1), divisibility=cfg.epi.store_elements
        )
    )
    b_scale_2d = b_scale.view(torch.uint8).view(
        int(b_q.shape[0]) * int(b_q.shape[1]), ceil_div(int(b_q.shape[2]) * 2, 16)
    )
    return (
        from_dlpack(a_q).mark_layout_dynamic(),
        from_dlpack(b_q).mark_layout_dynamic(),
        sf(a_scale),
        sf(b_scale_2d),
        out_arg,
        sf(src_token),
        sf(pair_scales),
        from_dlpack(offsets).mark_layout_dynamic(),
        from_dlpack(weight_global_scale).mark_layout_dynamic(),
        from_dlpack(input_global_scale).mark_layout_dynamic(),
        from_dlpack(work_cnt, assumed_align=4).mark_layout_dynamic(),
        from_dlpack(band_done, assumed_align=4).mark_layout_dynamic(),
        from_dlpack(band_ready, assumed_align=4).mark_layout_dynamic(),
        from_dlpack(band_tiles_total, assumed_align=4).mark_layout_dynamic(),
        cutlass.Int32(t_pad),
        cuda.CUstream(stream.cuda_stream),
    )


def colband_early_exit_sms(world_size: int, num_sms: int) -> int:
    """Return SMs to early-exit after chunk 0 so RingAdd runs without static chunk-0 tax."""
    want = 8 if world_size == 4 else FC2_COLBAND_RESERVE_SMS
    return want if num_sms > want else 0


def get_compiled_colband_fc2(
    sample_args,
    *,
    tile,
    num_bands: int,
    grid_x: int,
    enable_pdl: bool,
    sm_version: str,
    early_exit_sms: int = 0,
):
    key = (
        tuple(tile),
        int(num_bands),
        int(grid_x),
        bool(enable_pdl),
        sm_version,
        int(early_exit_sms),
    )
    hit = _COMPILED_FC2.get(key)
    if hit is None:
        ab_stage = resolve_stage(tile, EpiMethod.WG_SCATTER)
        cfg = make_cfg(tile, ab_stage, epi=EpiMethod.WG_SCATTER, enable_pdl=enable_pdl)
        op = CuteDslSm120MoeNvfp4Fc2ColBand(
            cfg, grid_x, num_bands, early_exit_sms=early_exit_sms
        )
        hit = (cfg, cute.compile(op, *sample_args))
        _COMPILED_FC2[key] = hit
    return hit


class PrepareColBandStateOp:
    """Single-CTA kernel computing per-band tile counts and initializing band barriers."""

    def __init__(self, num_bands: int):
        self.num_bands = int(num_bands)

    @cute.jit
    def __call__(
        self,
        offsets: cute.Tensor,
        fc2_work_cnt: cute.Tensor,
        band_done: cute.Tensor,
        band_ready: cute.Tensor,
        band_tiles_total: cute.Tensor,
        num_experts: cutlass.Int32,
        bm: cutlass.Int32,
        band_n_blocks: cutlass.Int32,
        stream,
    ):
        @cute.struct
        class PrepStorage:
            sWarp: cute.struct.MemRange[cutlass.Int32, 8]

        self.storage = PrepStorage
        self.kernel(
            offsets,
            fc2_work_cnt,
            band_done,
            band_ready,
            band_tiles_total,
            num_experts,
            bm,
            band_n_blocks,
        ).launch(grid=[1, 1, 1], block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        offsets: cute.Tensor,
        fc2_work_cnt: cute.Tensor,
        band_done: cute.Tensor,
        band_ready: cute.Tensor,
        band_tiles_total: cute.Tensor,
        num_experts: cutlass.Int32,
        bm: cutlass.Int32,
        band_n_blocks: cutlass.Int32,
    ):
        i32 = cutlass.Int32
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx & i32(31)
        warp = tidx >> i32(5)

        smem = utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        sWarp = stg.sWarp.get_tensor(cute.make_layout(8))

        acc = i32(0)
        e = tidx
        while e < num_experts:
            cnt = offsets[e + i32(1)] - offsets[e]
            if cnt > i32(0):
                acc = acc + ceil_div(cnt, bm)
            e = e + i32(256)

        for off in cutlass.range_constexpr(5):
            acc = acc + cute.arch.shuffle_sync_bfly(acc, offset=1 << off)
        if lane == i32(0):
            sWarp[warp] = acc
        cute.arch.sync_threads()

        if tidx == i32(0):
            tot_m = i32(0)
            for w in cutlass.range_constexpr(8):
                tot_m = tot_m + sWarp[w]
            tot_tiles = tot_m * band_n_blocks
            band_tiles_total[0] = tot_tiles
            fc2_work_cnt[0] = i32(0)
            init_ready = i32(1) if tot_tiles == i32(0) else i32(0)
            for b in cutlass.range_constexpr(self.num_bands):
                band_done[b] = i32(0)
                st_release_sys_u32(ptr_as_int64(band_ready, i32(b)), init_ready)


class BandPackSharedOp:
    """Pack row-major shared_out[T, H] into band-major routed[B, T_pad, W] and zero tail."""

    def __init__(self, grid_x: int, threads: int = 512):
        self.grid_x = int(grid_x)
        self.threads = int(threads)

    @cute.jit
    def __call__(
        self,
        shared_ptr: cutlass.Int64,
        routed_ptr: cutlass.Int64,
        t_valid: cutlass.Int32,
        t_pad: cutlass.Int32,
        num_bands: cutlass.Int32,
        band_packs_shift: cutlass.Int32,
        band_packs_mask: cutlass.Int32,
        hidden_packs: cutlass.Int32,
        stream,
    ):
        self.kernel(
            shared_ptr,
            routed_ptr,
            t_valid,
            t_pad,
            num_bands,
            band_packs_shift,
            band_packs_mask,
            hidden_packs,
        ).launch(grid=[self.grid_x, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        shared_ptr: cutlass.Int64,
        routed_ptr: cutlass.Int64,
        t_valid: cutlass.Int32,
        t_pad: cutlass.Int32,
        num_bands: cutlass.Int32,
        band_packs_shift: cutlass.Int32,
        band_packs_mask: cutlass.Int32,
        hidden_packs: cutlass.Int32,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        stride = i32(self.grid_x * self.threads)
        band_total_packs = t_pad << band_packs_shift
        hp64 = hidden_packs.to(i64)
        b = i32(0)
        while b < num_bands:
            band_dst_base = routed_ptr + (b.to(i64) * band_total_packs.to(i64)) * i64(
                16
            )
            col_base = b << band_packs_shift
            idx = bidx * i32(self.threads) + tidx
            while idx < band_total_packs:
                row = idx >> band_packs_shift
                col_p = idx & band_packs_mask
                dst_ofs = idx.to(i64) * i64(16)
                if row < t_valid:
                    src_ofs = (row.to(i64) * hp64 + (col_base + col_p).to(i64)) * i64(
                        16
                    )
                    v0, v1, v2, v3 = gmem_to_rmem(shared_ptr + src_ofs, volatile=False)
                    rmem_to_gmem(
                        band_dst_base + dst_ofs, v0, v1, v2, v3, volatile=False
                    )
                else:
                    rmem_to_gmem(
                        band_dst_base + dst_ofs,
                        i32(0),
                        i32(0),
                        i32(0),
                        i32(0),
                        volatile=False,
                    )
                idx = idx + stride
            b = b + i32(1)


_COMPILED_PREP: dict = {}
_COMPILED_PACK: dict = {}


def get_compiled_prepare_colband(num_bands: int, device: torch.device):
    if num_bands not in _COMPILED_PREP:
        dummy = torch.zeros((4,), dtype=torch.int32, device=device)
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        _COMPILED_PREP[num_bands] = cute.compile(
            PrepareColBandStateOp(num_bands),
            from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(),
            cutlass.Int32(1),
            cutlass.Int32(128),
            cutlass.Int32(8),
            stream,
        )
    return _COMPILED_PREP[num_bands]


def get_compiled_band_pack_shared(grid_x: int, device: torch.device):
    if grid_x not in _COMPILED_PACK:
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        _COMPILED_PACK[grid_x] = cute.compile(
            BandPackSharedOp(grid_x=grid_x, threads=512),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(4),
            cutlass.Int32(7),
            cutlass.Int32(127),
            cutlass.Int32(512),
            stream,
        )
    return _COMPILED_PACK[grid_x]
