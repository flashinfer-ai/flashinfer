# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM120 BF16 latent projection fused with Shared reduction and Add."""

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.nvgpu import cpasync
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from flashinfer.utils import ceil_div
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import (
    convert_acc,
    rmem_to_smem,
    smem_to_gmem_vector,
)


_HAS_SMEM_READ_RELEASE = (cutlass.CUDA_VERSION.major, cutlass.CUDA_VERSION.minor) >= (
    13,
    4,
)


@dsl_user_op
def fence_smem_read_release(*, loc=None, ip=None):
    if not _HAS_SMEM_READ_RELEASE:
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        return
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_smem_refill_acquire(*, loc=None, ip=None):
    if not _HAS_SMEM_READ_RELEASE:
        return
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class CuteDslSm120LatentUpAdd:
    def __init__(self, cfg):
        self.cfg = cfg

    @cute.jit
    def work(self, tile_id, m_tiles, n_tiles):
        chunk_tiles = self.cfg.shared_piece_rows // self.cfg.tile[0]
        chunk = tile_id // (chunk_tiles * n_tiles)
        inner = tile_id - chunk * chunk_tiles * n_tiles
        active_m = min(cutlass.Int32(chunk_tiles), m_tiles - chunk * chunk_tiles)
        return chunk * chunk_tiles + inner % active_m, inner // active_m, chunk

    @cute.jit
    def load_ab(
        self,
        tma_atom_a,
        tma_atom_b,
        tma_tensor_a,
        tma_tensor_b,
        sA,
        sB,
        full,
        empty,
        m_tiles,
        n_tiles,
        k_tiles,
        block_idx,
        grid_size,
    ):
        cfg = self.cfg
        tile_id = cutlass.Int32(block_idx)
        sequence = cutlass.Int32(0)
        gA_tiles = cute.local_tile(tma_tensor_a, cfg.load_ab.tma_box_a, (None, None))
        gB_tiles = cute.local_tile(tma_tensor_b, cfg.load_ab.tma_box_b, (None, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            cutlass.Int32(0),
            cute.make_layout(1),
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_tiles, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cutlass.Int32(0),
            cute.make_layout(1),
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_tiles, 0, 2),
        )
        while tile_id < m_tiles * n_tiles:
            mb, nb, chunk = self.work(tile_id, m_tiles, n_tiles)
            for k_tile in cutlass.range(k_tiles):
                stage = sequence & (cfg.ab_stages - 1)
                phase = (sequence >> cfg.ab_shift) & 1
                cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
                fence_smem_refill_acquire()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + stage, cfg.load_ab.tma_bytes_ab
                    )
                cute.copy(
                    tma_atom_a,
                    tAgA[None, mb, k_tile],
                    tAsA[None, stage],
                    tma_bar_ptr=full + stage,
                )
                cute.copy(
                    tma_atom_b,
                    tBgB[None, nb, k_tile],
                    tBsB[None, stage],
                    tma_bar_ptr=full + stage,
                )
                sequence += 1
            tile_id += grid_size
        for i_stage in cutlass.range_constexpr(cfg.ab_stages):
            next_sequence = sequence + i_stage
            cute.arch.mbarrier_wait(
                empty + (next_sequence & (cfg.ab_stages - 1)),
                ((next_sequence >> cfg.ab_shift) & 1) ^ 1,
            )

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gLocal: cute.Tensor,
        gPeer: cute.Tensor,
        gReady: cute.Tensor,
        gY: cute.Tensor,
        grid: cutlass.Int32,
        stream,
    ):
        cfg = self.cfg
        tiled_mma = cfg.mma.make_tiled_mma()
        a_layout = cfg.load_ab.make_smem_layout_a()
        b_layout = cfg.load_ab.make_smem_layout_b()
        c_layout = cfg.epi.make_smem_layout(cfg.tile)
        shared_layout = cfg.make_shared_smem_layout()
        assert cute.cosize(shared_layout.outer) == cute.cosize(c_layout.outer)
        tma_atom_a, tma_tensor_a = cfg.load_ab.make_tma_atom_a(gA, a_layout)
        tma_atom_b, tma_tensor_b = cfg.load_ab.make_tma_atom_b(gB, b_layout)

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, cfg.ab_stages]
            empty: cute.struct.MemRange[cutlass.Int64, cfg.ab_stages]
            c_full: cute.struct.MemRange[cutlass.Int64, 1]
            c_empty: cute.struct.MemRange[cutlass.Int64, 1]
            a: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(a_layout.outer)], 128
            ]
            b: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(b_layout.outer)], 128
            ]
            c: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(c_layout.outer)], 128
            ]

        self.storage = SharedStorage
        self.smem_bytes = SharedStorage.size_in_bytes()  # type: ignore[attr-defined]
        assert self.smem_bytes <= cutlass.utils.SmemAllocator.capacity_in_bytes()
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_atom_b,
            tma_tensor_a,
            tma_tensor_b,
            a_layout,
            b_layout,
            c_layout,
            shared_layout,
            gLocal,
            gPeer,
            gReady,
            gY,
        ).launch(
            grid=(grid, 1, 1),
            block=(cfg.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma,
        tma_atom_a,
        tma_atom_b,
        tma_tensor_a: cute.Tensor,
        tma_tensor_b: cute.Tensor,
        a_layout,
        b_layout,
        c_layout,
        shared_layout,
        gLocal: cute.Tensor,
        gPeer: cute.Tensor,
        gReady: cute.Tensor,
        gY: cute.Tensor,
    ):
        cfg = self.cfg
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        block_idx, _, _ = cute.arch.block_idx()
        grid_size, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage)
        sA = storage.a.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.b.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sC = storage.c.get_tensor(c_layout.outer, swizzle=c_layout.inner)
        sShared = storage.c.get_tensor(shared_layout.outer, swizzle=shared_layout.inner)
        assert cute.size(sC) == cute.cosize(c_layout.outer)
        assert cute.size(sShared) == cute.cosize(shared_layout.outer)
        assert sShared.iterator.max_alignment * 8 >= cfg.shared_copy_bits
        full, empty = storage.full.data_ptr(), storage.empty.data_ptr()
        c_full, c_empty = storage.c_full.data_ptr(), storage.c_empty.data_ptr()
        if tidx == 0:
            for stage in cutlass.range_constexpr(cfg.ab_stages):
                cute.arch.mbarrier_init(full + stage, 1)
                cute.arch.mbarrier_init(empty + stage, cfg.math_threads)
            cute.arch.mbarrier_init(c_full, cfg.shared_threads)
            cute.arch.mbarrier_init(c_empty, cfg.math_threads)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        m_tiles = ceil_div(gY.shape[0], cfg.tile[0])
        n_tiles = ceil_div(gY.shape[1], cfg.tile[1])
        k_tiles = ceil_div(tma_tensor_a.shape[1], cfg.tile[2])
        if warp_idx >= cfg.mma.math_warps:
            if warp_idx == cfg.mma.math_warps:
                self.load_ab(
                    tma_atom_a,
                    tma_atom_b,
                    tma_tensor_a,
                    tma_tensor_b,
                    sA,
                    sB,
                    full,
                    empty,
                    m_tiles,
                    n_tiles,
                    k_tiles,
                    block_idx,
                    grid_size,
                )
            else:
                self.load_shared(
                    sShared,
                    c_full,
                    c_empty,
                    gLocal,
                    gPeer,
                    gReady,
                    gY,
                    m_tiles,
                    n_tiles,
                    block_idx,
                    grid_size,
                )
        else:
            self.mma(
                tiled_mma,
                sA,
                sB,
                sC,
                sShared,
                full,
                empty,
                c_full,
                c_empty,
                gY,
                m_tiles,
                n_tiles,
                k_tiles,
                block_idx,
                grid_size,
                tidx,
            )

    @cute.jit
    def mma(
        self,
        tiled_mma,
        sA,
        sB,
        sC,
        sShared,
        full,
        empty,
        c_full,
        c_empty,
        gY,
        m_tiles,
        n_tiles,
        k_tiles,
        block_idx,
        grid_size,
        tidx,
    ):
        cfg = self.cfg
        tile_id = cutlass.Int32(block_idx)
        sequence = cutlass.Int32(0)
        c_phase = cutlass.Int32(0)
        thr_mma = tiled_mma.get_slice(tidx)
        tAsA = thr_mma.partition_A(sA)
        tBsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tAsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tBsB[None, None, None, 0])
        s2r_a, s2r_b = cfg.mma.make_s2r_a(tiled_mma), cfg.mma.make_s2r_b(tiled_mma)
        thr_a, thr_b = s2r_a.get_slice(tidx), s2r_b.get_slice(tidx)
        tAsA, tBsB = thr_a.partition_S(sA), thr_b.partition_S(sB)
        tCrA_copy, tCrB_copy = thr_a.retile(tCrA), thr_b.retile(tCrB)
        acc = cute.make_rmem_tensor(
            tiled_mma.partition_shape_C(cfg.tile[:2]), cutlass.Float32
        )
        while tile_id < m_tiles * n_tiles:
            mb, nb, chunk = self.work(tile_id, m_tiles, n_tiles)
            acc.fill(0.0)
            for _k_tile in cutlass.range(k_tiles):
                stage = sequence & (cfg.ab_stages - 1)
                phase = (sequence >> cfg.ab_shift) & 1
                cute.arch.mbarrier_wait(full + stage, phase)
                for k_block in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                    cute.copy(
                        s2r_a,
                        tAsA[None, None, k_block, stage],
                        tCrA_copy[None, None, k_block],
                    )
                    cute.copy(
                        s2r_b,
                        tBsB[None, None, k_block, stage],
                        tCrB_copy[None, None, k_block],
                    )
                    cute.gemm(
                        tiled_mma,
                        acc,
                        tCrA[None, None, k_block],
                        tCrB[None, None, k_block],
                        acc,
                    )
                fence_smem_read_release()
                cute.arch.mbarrier_arrive(empty + stage)
                sequence += 1
            self.epilogue(
                tiled_mma, acc, sC, sShared, c_full, c_empty, gY, mb, nb, tidx, c_phase
            )
            c_phase ^= 1
            tile_id += grid_size

    @cute.jit
    def epilogue(
        self, tiled_mma, acc, sC, sShared, c_full, c_empty, gY, mb, nb, tidx, c_phase
    ):
        cfg = self.cfg
        bm, bn = cfg.tile[:2]
        cute.arch.mbarrier_wait(c_full, c_phase)
        thr_shared = cfg.make_shared_s2r(tiled_mma).get_slice(tidx)
        rShared = cute.make_fragment_like(acc, cutlass.BFloat16)
        tCsShared = thr_shared.partition_S(sShared)
        tCrShared = thr_shared.retile(rShared)
        assert tCsShared.iterator.max_alignment * 8 >= cfg.shared_read_bits
        assert (
            cute.max_common_vector(tCrShared, tCsShared) * cutlass.BFloat16.width
            >= cfg.shared_read_bits
        )
        cute.copy(thr_shared, tCsShared, tCrShared)
        acc.store(acc.load() + rShared.load().to(cutlass.Float32))
        cute.arch.barrier(barrier_id=cfg.epi_bar_id, number_of_threads=cfg.math_threads)
        rD = convert_acc(acc, cutlass.BFloat16)
        thr_r2s = cfg.epi.make_tiled_r2s(tiled_mma).get_slice(tidx)
        rmem_to_smem(rD, thr_r2s, sC[None, None, 0])
        cute.arch.barrier(barrier_id=cfg.epi_bar_id, number_of_threads=cfg.math_threads)
        thr_s2r = cfg.epi.make_tiled_s2r(cfg.tile).get_slice(tidx)
        smem_to_gmem_vector(
            cfg.epi.make_s2g_atom(),
            thr_s2r,
            sC[None, None, 0],
            cute.local_tile(gY, (bm, bn), (mb, nb)),
            (bm, bn),
            mb * bm,
            gY.shape[0],
            c_empty,
            cfg.epi_bar_id,
            cfg.math_threads,
        )

    @cute.jit
    def is_shared_ready(self, gReady, chunk, pieces):
        flag = cutlass.Int32(1)
        for peer in cutlass.range_constexpr(self.cfg.peer_count):
            ready = gReady.iterator + cute.crd2idx(
                (peer * pieces + chunk, 0), gReady.layout
            )
            flag &= cute.arch.load(ready, cutlass.Int32, sem="acquire", scope="sys")
        return cute.arch.vote_ballot_sync(flag == 1).to(
            cutlass.Uint32
        ) == cutlass.Uint32(0xFFFFFFFF)

    @cute.jit
    def load_shared(
        self,
        sShared,
        c_full,
        c_empty,
        gLocal,
        gPeer,
        gReady,
        gY,
        m_tiles,
        n_tiles,
        block_idx,
        grid_size,
    ):
        cfg = self.cfg
        bm, bn = cfg.tile[:2]
        tile_id = cutlass.Int32(block_idx)
        phase = cutlass.Int32(1)
        tiled_copy = cfg.make_shared_copy()
        thread = tiled_copy.get_slice(cute.arch.lane_idx())
        atom = cfg.make_shared_copy_atom()
        tCsC = thread.partition_D(sShared)
        assert cute.size(tCsC) * cfg.shared_threads == bm * bn
        coords = thread.partition_S(cute.make_identity_tensor((bm, bn)))
        rLocal = cute.make_fragment_like(tCsC[None, 0, 0])
        rPeer = cute.make_fragment_like(rLocal)
        rSum = cute.make_fragment_like(rLocal, cutlass.Float32)
        pieces = ceil_div(gY.shape[0], cfg.shared_piece_rows)
        while tile_id < m_tiles * n_tiles:
            cute.arch.mbarrier_wait(c_empty, phase)
            mb, nb, chunk = self.work(tile_id, m_tiles, n_tiles)
            ready_all = self.is_shared_ready(gReady, chunk, pieces)
            prefilled = ~ready_all
            local = thread.partition_S(cute.local_tile(gLocal, (bm, bn), (mb, nb)))
            assert local.iterator.max_alignment * 8 >= cfg.shared_copy_bits
            assert tCsC.iterator.max_alignment * 8 >= cfg.shared_copy_bits
            assert (
                cute.max_common_vector(rLocal, local[None, 0, 0])
                * cutlass.BFloat16.width
                >= cfg.shared_copy_bits
            )
            assert (
                cute.max_common_vector(rLocal, tCsC[None, 0, 0])
                * cutlass.BFloat16.width
                >= cfg.shared_copy_bits
            )
            if prefilled:
                for mi in cutlass.range(cute.size(tCsC, mode=[1]), unroll=1):
                    for ni in cutlass.range_constexpr(cute.size(tCsC, mode=[2])):
                        if mb * bm + coords[0, mi, ni][0] < gY.shape[0]:
                            cute.copy(atom, local[None, mi, ni], rLocal)
                        else:
                            rLocal.fill(0)
                        cute.copy(atom, rLocal, tCsC[None, mi, ni])
                while ~ready_all:
                    ready_all = self.is_shared_ready(gReady, chunk, pieces)
            for mi in cutlass.range(cute.size(tCsC, mode=[1]), unroll=1):
                for ni in cutlass.range_constexpr(cute.size(tCsC, mode=[2])):
                    if mb * bm + coords[0, mi, ni][0] < gY.shape[0]:
                        if prefilled:
                            cute.copy(atom, tCsC[None, mi, ni], rLocal)
                        else:
                            cute.copy(atom, local[None, mi, ni], rLocal)
                        rSum.store(rLocal.load().to(cutlass.Float32))
                        for peer_index in cutlass.range_constexpr(cfg.peer_count):
                            peer = thread.partition_S(
                                cute.local_tile(
                                    cute.domain_offset(
                                        (peer_index * gY.shape[0], 0), gPeer
                                    ),
                                    (bm, bn),
                                    (mb, nb),
                                )
                            )
                            assert (
                                peer.iterator.max_alignment * 8 >= cfg.shared_copy_bits
                            )
                            assert (
                                cute.max_common_vector(rPeer, peer[None, 0, 0])
                                * cutlass.BFloat16.width
                                >= cfg.shared_copy_bits
                            )
                            cute.copy(atom, peer[None, mi, ni], rPeer)
                            rSum.store(rSum.load() + rPeer.load().to(cutlass.Float32))
                        rLocal.store(rSum.load().to(cutlass.BFloat16))
                    else:
                        rLocal.fill(0)
                    cute.copy(atom, rLocal, tCsC[None, mi, ni])
            cute.arch.mbarrier_arrive(c_full)
            phase ^= 1
            tile_id += grid_size
        cute.arch.mbarrier_wait(c_empty, phase)
