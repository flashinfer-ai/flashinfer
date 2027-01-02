# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 PCIe IPC ReduceScatter schedules (TP2, TP4, and TP8)."""

import cutlass
import cutlass.cute as cute
from flashinfer.utils import ceil_div

from .ipc_primitives import (
    TP8_DEFAULT_MAX_CTAS,
    TP8_MAX_IPC_BLOCKS,
    CuteDslSm120PcieIpcBase,
    gmem_to_rmem,
    rmem_to_gmem,
)


class CuteDslSm120PcieReduceScatter(CuteDslSm120PcieIpcBase):
    """1xRTT One-Shot PCIe IPC ReduceScatter for SM120 TP2 and TP4."""

    @property
    def cache_key(self):
        return ("reduce_scatter_one_shot", self.world_size)

    @cute.jit
    def _run_one_shot_rs(
        self, routed, shared, output, peers, ready, epoch, rank_stride, rank
    ):
        W = self.world_size
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        owner_rows = ceil_div(rows, i32(W))

        own_row_begin = rank * owner_rows
        own_rows = max(i32(0), min(owner_rows, rows - own_row_begin))
        peer_ranks = tuple((rank + i32(k + 1)) & i32(W - 1) for k in range(W - 1))
        peer_row_begins = tuple(p * owner_rows for p in peer_ranks)
        peer_rows = tuple(
            max(i32(0), min(owner_rows, rows - b)) for b in peer_row_begins
        )

        bidx, _, _ = cute.arch.block_idx()
        ipc_tid = self._ipc_tid()
        max_band_packs = owner_rows * min(row_packs, i32(self.release_packs))
        eff_ctas = min(
            i32(self.grid_x), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(W) * rank_stride
            rank_stride_bytes = rank_stride * i64(16)
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)

            rank_slot_ofs = (stage + rank.to(i64) * rank_stride) * i64(16)
            w_bases = tuple(peers[p].to(i64) + rank_slot_ofs for p in peer_ranks)
            self_ipc_stage = peers[rank].to(i64) + stage * i64(16)
            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)

                peer_packs = tuple(pr * band_cols for pr in peer_rows)
                own_packs = own_rows * band_cols
                loop_packs = own_packs
                for k in cutlass.range_constexpr(W - 1):
                    loop_packs = max(loop_packs, peer_packs[k])

                for local_idx in cutlass.range(tid, loop_packs, stride):
                    local_r, col_p = self._row_col_in_band(
                        local_idx, band_cols, full_band
                    )
                    col64 = (col_pack_begin + col_p).to(i64)
                    ipc_ofs = (local_r.to(i64) * row_packs64 + col64) * i64(16)
                    for k in cutlass.range_constexpr(W - 1):
                        if local_idx < peer_packs[k]:
                            in_ofs = (
                                (peer_row_begins[k] + local_r).to(i64) * row_packs64
                                + col64
                            ) * i64(16)
                            v0, v1, v2, v3 = self._load_local_sum(
                                routed_base, shared_base, in_ofs
                            )
                            self._publish_pack(w_bases[k] + ipc_ofs, v0, v1, v2, v3)
                    if local_idx < own_packs:
                        own_in_ofs = (
                            (own_row_begin + local_r).to(i64) * row_packs64 + col64
                        ) * i64(16)
                        l0, l1, l2, l3 = self._poll_reduce_canonical(
                            routed_base,
                            shared_base,
                            self_ipc_stage,
                            rank_stride_bytes,
                            rank,
                            own_in_ofs,
                            ipc_ofs,
                        )
                        rmem_to_gmem(out_base + ipc_ofs, l0, l1, l2, l3, volatile=False)

                self._zero_pad_rows(
                    out_base,
                    own_rows,
                    owner_rows,
                    col_pack_begin,
                    band_cols,
                    full_band,
                    row_packs64,
                    tid,
                    stride,
                )

            # Enforce W-rank handshake when any rank owns 0 rows so 2-stage IPC never laps.
            if tid == i32(0):
                for k in cutlass.range_constexpr(W - 1):
                    if peer_rows[k] == i32(0):
                        rmem_to_gmem(
                            w_bases[k],
                            i32(-1),
                            i32(-1),
                            i32(-1),
                            i32(-1),
                            volatile=True,
                        )
                if own_rows == i32(0):
                    for src in cutlass.range_constexpr(W):
                        if rank != i32(src):
                            _ = self._poll_and_clear_pack(
                                self_ipc_stage + i64(src) * rank_stride_bytes
                            )

    @cute.jit
    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        self._run_one_shot_rs(
            routed, shared, output, peers, ready, epoch, rank_stride, rank
        )


class CuteDslSm120PcieReduceScatterTp8Hier(CuteDslSm120PcieIpcBase):
    """2xRTT 4+4 Island Flag-Barrier PCIe IPC ReduceScatter for SM120 TP8.

    Requires canonical 4+4 island partition ({0,1,2,3} and {4,5,6,7}) to preserve
    logical shard ownership. Uses global row offsets inside each peer's slot[rank]
    and CTA-scoped monotonic flags appended after the 2*8*capacity_packs*16B slab.
    """

    def __init__(
        self,
        grid_x,
        release_columns,
        *,
        num_warps=4,
        max_ctas=TP8_DEFAULT_MAX_CTAS,
        barrier_sc=True,
    ):
        super().__init__(grid_x, release_columns, world_size=8, num_warps=num_warps)
        self.max_ctas = min(int(grid_x), int(max_ctas), TP8_MAX_IPC_BLOCKS)
        self.barrier_sc = bool(barrier_sc)
        assert self.max_ctas > 0

    @property
    def cache_key(self):
        return ("reduce_scatter_tp8_hier_4x4", 8, self.max_ctas, self.barrier_sc)

    @cute.jit
    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        owner_rows = ceil_div(rows, i32(8))

        bidx, _, _ = cute.arch.block_idx()
        ipc_tid = self._ipc_tid()
        max_band_packs = owner_rows * min(row_packs, i32(self.release_packs))
        eff_ctas = min(
            i32(self.max_ctas), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(8) * rank_stride
            rank_stride_bytes = rank_stride * i64(16)
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)
            rank_slot_ofs = (stage + rank.to(i64) * rank_stride) * i64(16)
            self_ipc_stage = peers[rank].to(i64) + stage * i64(16)
            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)

                island_base = rank & i32(4)
                local_rank = rank & i32(3)
                for k in cutlass.range(0, 6):
                    step = (k >> i32(1)) + i32(1)
                    side = k & i32(1)
                    p = island_base + ((local_rank + step) & i32(3))
                    w_p = peers[p].to(i64) + rank_slot_ofs
                    s = p ^ (side << i32(2))
                    s_begin = s * owner_rows
                    s_rows = max(i32(0), min(owner_rows, rows - s_begin))
                    s_packs = s_rows * band_cols
                    for local_idx in cutlass.range(tid, s_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        s_ofs = (
                            (s_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        v0, v1, v2, v3 = self._load_local_sum_cached(
                            routed_base, shared_base, s_ofs
                        )
                        rmem_to_gmem(w_p + s_ofs, v0, v1, v2, v3, volatile=True)

                island_mask = i32(0x0F) if island_base == i32(0) else i32(0xF0)
                self._block_mask_barrier(
                    peers,
                    rank_stride,
                    rank,
                    bidx,
                    ipc_tid,
                    island_mask,
                    fence_before_release=self.barrier_sc,
                )

                mirror = rank ^ i32(4)
                mir_begin = mirror * owner_rows
                mir_rows = max(i32(0), min(owner_rows, rows - mir_begin))
                mir_packs = mir_rows * band_cols
                w_mirror = peers[mirror].to(i64) + rank_slot_ofs
                for local_idx in cutlass.range(tid, mir_packs, stride):
                    local_r, col_p = self._row_col_in_band(
                        local_idx, band_cols, full_band
                    )
                    mir_ofs = (
                        (mir_begin + local_r).to(i64) * row_packs64
                        + (col_pack_begin + col_p).to(i64)
                    ) * i64(16)
                    m0, m1, m2, m3 = self._reduce_island_4(
                        routed_base,
                        shared_base,
                        self_ipc_stage,
                        rank_stride_bytes,
                        island_base,
                        rank,
                        mir_ofs,
                    )
                    rmem_to_gmem(w_mirror + mir_ofs, m0, m1, m2, m3, volatile=True)

                cross_mask = (i32(1) << rank) | (i32(1) << mirror)
                self._block_mask_barrier(
                    peers,
                    rank_stride,
                    rank,
                    bidx,
                    ipc_tid,
                    cross_mask,
                    fence_before_release=self.barrier_sc,
                )

                own_begin = rank * owner_rows
                own_rows = max(i32(0), min(owner_rows, rows - own_begin))
                own_packs = own_rows * band_cols
                poll_mirror = self_ipc_stage + mirror.to(i64) * rank_stride_bytes
                for local_idx in cutlass.range(tid, own_packs, stride):
                    local_r, col_p = self._row_col_in_band(
                        local_idx, band_cols, full_band
                    )
                    col64 = (col_pack_begin + col_p).to(i64)
                    own_ofs = (
                        (own_begin + local_r).to(i64) * row_packs64 + col64
                    ) * i64(16)
                    l0, l1, l2, l3 = self._reduce_island_4(
                        routed_base,
                        shared_base,
                        self_ipc_stage,
                        rank_stride_bytes,
                        island_base,
                        rank,
                        own_ofs,
                    )
                    r0, r1, r2, r3 = gmem_to_rmem(poll_mirror + own_ofs)
                    l0, l1, l2, l3 = self._add_pack(l0, l1, l2, l3, r0, r1, r2, r3)
                    out_ofs = (local_r.to(i64) * row_packs64 + col64) * i64(16)
                    rmem_to_gmem(out_base + out_ofs, l0, l1, l2, l3, volatile=False)

                self._zero_pad_rows(
                    out_base,
                    own_rows,
                    owner_rows,
                    col_pack_begin,
                    band_cols,
                    full_band,
                    row_packs64,
                    tid,
                    stride,
                )


class CuteDslSm120PcieReduceScatterTp8Flat(CuteDslSm120PcieIpcBase):
    """1xRTT Flat Flag-Barrier PCIe IPC ReduceScatter fallback for arbitrary TP8 topologies."""

    def __init__(
        self,
        grid_x,
        release_columns,
        *,
        num_warps=4,
        max_ctas=TP8_DEFAULT_MAX_CTAS,
    ):
        super().__init__(grid_x, release_columns, world_size=8, num_warps=num_warps)
        self.max_ctas = min(int(grid_x), int(max_ctas), TP8_MAX_IPC_BLOCKS)
        assert self.max_ctas > 0

    @property
    def cache_key(self):
        return ("reduce_scatter_tp8_flat", 8, self.max_ctas)

    @cute.jit
    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        owner_rows = ceil_div(rows, i32(8))

        bidx, _, _ = cute.arch.block_idx()
        ipc_tid = self._ipc_tid()
        max_band_packs = owner_rows * min(row_packs, i32(self.release_packs))
        eff_ctas = min(
            i32(self.max_ctas), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(8) * rank_stride
            rank_stride_bytes = rank_stride * i64(16)
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)
            rank_slot_ofs = (stage + rank.to(i64) * rank_stride) * i64(16)
            self_ipc_stage = peers[rank].to(i64) + stage * i64(16)
            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)

                for step in cutlass.range(1, 8):
                    dst = (rank + step) & i32(7)
                    w_dst = peers[dst].to(i64) + rank_slot_ofs
                    dst_begin = dst * owner_rows
                    dst_rows = max(i32(0), min(owner_rows, rows - dst_begin))
                    dst_packs = dst_rows * band_cols
                    for local_idx in cutlass.range(tid, dst_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        col64 = (col_pack_begin + col_p).to(i64)
                        in_ofs = (
                            (dst_begin + local_r).to(i64) * row_packs64 + col64
                        ) * i64(16)
                        v0, v1, v2, v3 = self._load_local_sum_cached(
                            routed_base, shared_base, in_ofs
                        )
                        rmem_to_gmem(w_dst + in_ofs, v0, v1, v2, v3, volatile=True)

                self._block_mask_barrier(
                    peers, rank_stride, rank, bidx, ipc_tid, i32(0xFF)
                )

                own_begin = rank * owner_rows
                own_rows = max(i32(0), min(owner_rows, rows - own_begin))
                own_packs = own_rows * band_cols
                for half in cutlass.range(0, 2):
                    island_base = half * i32(4)
                    for local_idx in cutlass.range(tid, own_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        col64 = (col_pack_begin + col_p).to(i64)
                        own_ofs = (
                            (own_begin + local_r).to(i64) * row_packs64 + col64
                        ) * i64(16)
                        r0, r1, r2, r3 = self._reduce_island_4(
                            routed_base,
                            shared_base,
                            self_ipc_stage,
                            rank_stride_bytes,
                            island_base,
                            rank,
                            own_ofs,
                        )
                        out_ofs = (local_r.to(i64) * row_packs64 + col64) * i64(16)
                        if half == i32(0):
                            rmem_to_gmem(
                                out_base + out_ofs, r0, r1, r2, r3, volatile=False
                            )
                        else:
                            l0, l1, l2, l3 = gmem_to_rmem(
                                out_base + out_ofs, volatile=False
                            )
                            l0, l1, l2, l3 = self._add_pack(
                                l0, l1, l2, l3, r0, r1, r2, r3
                            )
                            rmem_to_gmem(
                                out_base + out_ofs, l0, l1, l2, l3, volatile=False
                            )

                self._zero_pad_rows(
                    out_base,
                    own_rows,
                    owner_rows,
                    col_pack_begin,
                    band_cols,
                    full_band,
                    row_packs64,
                    tid,
                    stride,
                )
