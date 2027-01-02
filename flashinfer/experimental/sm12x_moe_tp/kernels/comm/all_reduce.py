# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM120 PCIe IPC AllReduce schedules (flat TP2/TP4/TP8 and hierarchical TP4/TP8)."""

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


# 32 KB (2048 16-byte packs) crossover for TP4 AllReduce:
# <= 32 KB uses latency-optimal unsharded/1-shot; > 32 KB uses bandwidth-optimal sharded/2-shot.
TP4_AR_SHARD_THRESH_PACKS = 32768 // 16

# TP8 4+4 AllReduce per-band byte regime boundaries (verified on 8x SM120 PCIe):
# - <= 64 KiB: skip redundant fence.sc.sys (rely on st.release.sys, cutting MEMBAR 6->3)
# - >= 1 MiB:  lockstep per-pass island barriers with 8 CTAs to prevent PCIe credit collapse
TP8_AR_NOFENCE_MAX_BYTES = 64 * 1024
TP8_AR_RING_SYNC_MIN_BYTES = 1024 * 1024
TP8_AR_RING_SYNC_MAX_CTAS = 8


class CuteDslSm120PcieAllReduceFlat(CuteDslSm120PcieIpcBase):
    """Topology-agnostic PCIe IPC AllReduce (TP2 1-shot; TP4 1-shot / 2-shot)."""

    @property
    def cache_key(self):
        return ("all_reduce_flat", self.world_size)

    @cute.jit
    def _ar_flat_one_shot_band(
        self,
        routed_base,
        shared_base,
        out_base,
        w_bases,
        self_ipc_stage,
        rank_stride_bytes,
        rank,
        rows,
        col_pack_begin,
        band_cols,
        full_band,
        row_packs64,
        tid,
        stride,
    ):
        W = self.world_size
        i32, i64 = cutlass.Int32, cutlass.Int64
        band_packs = rows * band_cols
        for local_idx in cutlass.range(tid, band_packs, stride):
            local_r, col_p = self._row_col_in_band(local_idx, band_cols, full_band)
            byte_ofs = (
                local_r.to(i64) * row_packs64 + (col_pack_begin + col_p).to(i64)
            ) * i64(16)
            s0, s1, s2, s3 = self._load_local_sum(routed_base, shared_base, byte_ofs)
            for k in cutlass.range_constexpr(W - 1):
                self._publish_pack(w_bases[k] + byte_ofs, s0, s1, s2, s3)
            if cutlass.const_expr(W == 2):
                peer = rank ^ i32(1)
                p0, p1, p2, p3 = self._poll_and_clear_pack(
                    self_ipc_stage + peer.to(i64) * rank_stride_bytes + byte_ofs
                )
                l0, l1, l2, l3 = self._add_pack(s0, s1, s2, s3, p0, p1, p2, p3)
            else:
                l0, l1, l2, l3 = i32(0), i32(0), i32(0), i32(0)
                for src in cutlass.range_constexpr(W):
                    p0, p1, p2, p3 = s0, s1, s2, s3
                    if rank != i32(src):
                        p0, p1, p2, p3 = self._poll_and_clear_pack(
                            self_ipc_stage + i64(src) * rank_stride_bytes + byte_ofs
                        )
                    if cutlass.const_expr(src == 0):
                        l0, l1, l2, l3 = p0, p1, p2, p3
                    else:
                        l0, l1, l2, l3 = self._add_pack(l0, l1, l2, l3, p0, p1, p2, p3)
            rmem_to_gmem(out_base + byte_ofs, l0, l1, l2, l3, volatile=False)

    @cute.jit
    def _ar_tp4_two_shot_band(
        self,
        routed_base,
        shared_base,
        out_base,
        w_bases,
        self_ipc_stage,
        rank_stride_bytes,
        rank,
        peer_ranks,
        own_row_begin,
        own_rows,
        peer_row_begins,
        peer_rows,
        col_pack_begin,
        band_cols,
        full_band,
        row_packs64,
        tid,
        stride,
    ):
        i64 = cutlass.Int64
        peer_packs = tuple(pr * band_cols for pr in peer_rows)
        own_packs = own_rows * band_cols
        loop_packs = own_packs
        for k in cutlass.range_constexpr(3):
            loop_packs = max(loop_packs, peer_packs[k])
        for local_idx in cutlass.range(tid, loop_packs, stride):
            local_r, col_p = self._row_col_in_band(local_idx, band_cols, full_band)
            col64 = (col_pack_begin + col_p).to(i64)
            # Phase 1: push each peer's shard (disjoint row ranges per peer).
            for k in cutlass.range_constexpr(3):
                if local_idx < peer_packs[k]:
                    dst_ofs = (
                        (peer_row_begins[k] + local_r).to(i64) * row_packs64 + col64
                    ) * i64(16)
                    v0, v1, v2, v3 = self._load_local_sum(
                        routed_base, shared_base, dst_ofs
                    )
                    self._publish_pack(w_bases[k] + dst_ofs, v0, v1, v2, v3)
            # Phase 2: reduce own shard in canonical 0->3 order, write local out, broadcast to peers.
            if local_idx < own_packs:
                own_ofs = (
                    (own_row_begin + local_r).to(i64) * row_packs64 + col64
                ) * i64(16)
                l0, l1, l2, l3 = self._poll_reduce_canonical(
                    routed_base,
                    shared_base,
                    self_ipc_stage,
                    rank_stride_bytes,
                    rank,
                    own_ofs,
                    own_ofs,
                )
                rmem_to_gmem(out_base + own_ofs, l0, l1, l2, l3, volatile=False)
                for k in cutlass.range_constexpr(3):
                    self._publish_pack(w_bases[k] + own_ofs, l0, l1, l2, l3)
            # Phase 3: gather reduced shards owned by the 3 peers.
            for k in cutlass.range_constexpr(3):
                if local_idx < peer_packs[k]:
                    dst_ofs = (
                        (peer_row_begins[k] + local_r).to(i64) * row_packs64 + col64
                    ) * i64(16)
                    g_addr = (
                        self_ipc_stage
                        + peer_ranks[k].to(i64) * rank_stride_bytes
                        + dst_ofs
                    )
                    g0, g1, g2, g3 = self._poll_and_clear_pack(g_addr)
                    rmem_to_gmem(out_base + dst_ofs, g0, g1, g2, g3, volatile=False)

    @cute.jit
    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        W = self.world_size
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        band_cap_cols = min(row_packs, i32(self.release_packs))
        peer_ranks = tuple((rank + i32(k + 1)) & i32(W - 1) for k in range(W - 1))

        if cutlass.const_expr(W == 2):
            max_band_packs = rows * band_cap_cols
        else:
            owner_rows = ceil_div(rows, i32(4))
            # Use 1-shot when B <= 32KB or any rank owns 0 rows (guarantees 2-stage safety).
            use_one_shot = (
                (rows * band_cap_cols) <= i32(TP4_AR_SHARD_THRESH_PACKS)
            ) | (i32(3) * owner_rows >= rows)
            own_row_begin = rank * owner_rows
            own_rows = max(i32(0), min(owner_rows, rows - own_row_begin))
            peer_row_begins = tuple(p * owner_rows for p in peer_ranks)
            peer_rows = tuple(
                max(i32(0), min(owner_rows, rows - b)) for b in peer_row_begins
            )
            max_band_packs = (rows if use_one_shot else owner_rows) * band_cap_cols

        bidx, _, _ = cute.arch.block_idx()
        ipc_tid = self._ipc_tid()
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
                if cutlass.const_expr(W == 2):
                    self._ar_flat_one_shot_band(
                        routed_base,
                        shared_base,
                        out_base,
                        w_bases,
                        self_ipc_stage,
                        rank_stride_bytes,
                        rank,
                        rows,
                        col_pack_begin,
                        band_cols,
                        full_band,
                        row_packs64,
                        tid,
                        stride,
                    )
                else:
                    if use_one_shot:
                        self._ar_flat_one_shot_band(
                            routed_base,
                            shared_base,
                            out_base,
                            w_bases,
                            self_ipc_stage,
                            rank_stride_bytes,
                            rank,
                            rows,
                            col_pack_begin,
                            band_cols,
                            full_band,
                            row_packs64,
                            tid,
                            stride,
                        )
                    else:
                        self._ar_tp4_two_shot_band(
                            routed_base,
                            shared_base,
                            out_base,
                            w_bases,
                            self_ipc_stage,
                            rank_stride_bytes,
                            rank,
                            peer_ranks,
                            own_row_begin,
                            own_rows,
                            peer_row_begins,
                            peer_rows,
                            col_pack_begin,
                            band_cols,
                            full_band,
                            row_packs64,
                            tid,
                            stride,
                        )


class CuteDslSm120PcieAllReduceTp4Hier(CuteDslSm120PcieIpcBase):
    """2+2 hierarchical TP4 PCIe IPC AllReduce (unsharded <= 32KB / Halving-Doubling > 32KB)."""

    def __init__(self, grid_x, release_columns, *, num_warps=4):
        super().__init__(grid_x, release_columns, world_size=4, num_warps=num_warps)

    @property
    def cache_key(self):
        return ("all_reduce_tp4_hier", 4)

    @cute.jit
    def _tp4_hier_pair_sum(self, rank_parity, s0, s1, s2, s3, q0, q1, q2, q3):
        i32 = cutlass.Int32
        m0, m1, m2, m3 = i32(0), i32(0), i32(0), i32(0)
        if rank_parity == i32(0):
            m0, m1, m2, m3 = self._add_pack(s0, s1, s2, s3, q0, q1, q2, q3)
        else:
            m0, m1, m2, m3 = self._add_pack(q0, q1, q2, q3, s0, s1, s2, s3)
        return m0, m1, m2, m3

    @cute.jit
    def _tp4_hier_cross_sum(self, rank, m0, m1, m2, m3, c0, c1, c2, c3):
        i32 = cutlass.Int32
        t0, t1, t2, t3 = i32(0), i32(0), i32(0), i32(0)
        if rank < i32(2):
            t0, t1, t2, t3 = self._add_pack(m0, m1, m2, m3, c0, c1, c2, c3)
        else:
            t0, t1, t2, t3 = self._add_pack(c0, c1, c2, c3, m0, m1, m2, m3)
        return t0, t1, t2, t3

    @cute.jit
    def _ar_tp4_hier_unsharded_band(
        self,
        routed_base,
        shared_base,
        out_base,
        w_pair,
        w_cross,
        poll_pair,
        poll_cross,
        rank,
        rows,
        col_pack_begin,
        band_cols,
        full_band,
        row_packs64,
        tid,
        stride,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        band_packs = rows * band_cols
        rank_parity = rank & i32(1)
        for local_idx in cutlass.range(tid, band_packs, stride):
            local_r, col_p = self._row_col_in_band(local_idx, band_cols, full_band)
            byte_ofs = (
                local_r.to(i64) * row_packs64 + (col_pack_begin + col_p).to(i64)
            ) * i64(16)
            s0, s1, s2, s3 = self._load_local_sum(routed_base, shared_base, byte_ofs)
            self._publish_pack(w_pair + byte_ofs, s0, s1, s2, s3)
            q0, q1, q2, q3 = self._poll_and_clear_pack(poll_pair + byte_ofs)
            m0, m1, m2, m3 = self._tp4_hier_pair_sum(
                rank_parity, s0, s1, s2, s3, q0, q1, q2, q3
            )
            self._publish_pack(w_cross + byte_ofs, m0, m1, m2, m3)
            c0, c1, c2, c3 = self._poll_and_clear_pack(poll_cross + byte_ofs)
            t0, t1, t2, t3 = self._tp4_hier_cross_sum(
                rank, m0, m1, m2, m3, c0, c1, c2, c3
            )
            rmem_to_gmem(out_base + byte_ofs, t0, t1, t2, t3, volatile=False)

    @cute.jit
    def _ar_tp4_hier_sharded_band(
        self,
        routed_base,
        shared_base,
        out_base,
        w_pair,
        w_cross,
        poll_pair,
        poll_cross,
        rank,
        rows,
        col_pack_begin,
        band_cols,
        full_band,
        row_packs64,
        tid,
        stride,
    ):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rank_parity = rank & i32(1)
        half0 = rows >> i32(1)
        half1 = rows - half0
        own_start = i32(0) if rank_parity == i32(0) else half0
        own_rows = half0 if rank_parity == i32(0) else half1
        other_start = half0 if rank_parity == i32(0) else i32(0)
        other_rows = half1 if rank_parity == i32(0) else half0
        own_packs = own_rows * band_cols
        other_packs = other_rows * band_cols
        loop_packs = max(own_packs, other_packs)

        for local_idx in cutlass.range(tid, loop_packs, stride):
            local_r, col_p = self._row_col_in_band(local_idx, band_cols, full_band)
            col64 = (col_pack_begin + col_p).to(i64)
            # Step 1a: push pair_peer's half over fast intra-switch PXB link.
            if local_idx < other_packs:
                other_ofs = (
                    (other_start + local_r).to(i64) * row_packs64 + col64
                ) * i64(16)
                o0, o1, o2, o3 = self._load_local_sum(
                    routed_base, shared_base, other_ofs
                )
                self._publish_pack(w_pair + other_ofs, o0, o1, o2, o3)
            # Step 1b + Step 2 + Step 3a: reduce own half with pair_peer, exchange across
            # NODE with cross_peer (0.5xB lower bound), then push reduced half to pair_peer.
            if local_idx < own_packs:
                own_ofs = ((own_start + local_r).to(i64) * row_packs64 + col64) * i64(
                    16
                )
                s0, s1, s2, s3 = self._load_local_sum(routed_base, shared_base, own_ofs)
                q0, q1, q2, q3 = self._poll_and_clear_pack(poll_pair + own_ofs)
                m0, m1, m2, m3 = self._tp4_hier_pair_sum(
                    rank_parity, s0, s1, s2, s3, q0, q1, q2, q3
                )
                self._publish_pack(w_cross + own_ofs, m0, m1, m2, m3)
                c0, c1, c2, c3 = self._poll_and_clear_pack(poll_cross + own_ofs)
                t0, t1, t2, t3 = self._tp4_hier_cross_sum(
                    rank, m0, m1, m2, m3, c0, c1, c2, c3
                )
                rmem_to_gmem(out_base + own_ofs, t0, t1, t2, t3, volatile=False)
                self._publish_pack(w_pair + own_ofs, t0, t1, t2, t3)
            # Step 3b: receive pair_peer's reduced half over PXB.
            if local_idx < other_packs:
                other_ofs = (
                    (other_start + local_r).to(i64) * row_packs64 + col64
                ) * i64(16)
                u0, u1, u2, u3 = self._poll_and_clear_pack(poll_pair + other_ofs)
                rmem_to_gmem(out_base + other_ofs, u0, u1, u2, u3, volatile=False)

    @cute.jit
    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        band_cap_cols = min(row_packs, i32(self.release_packs))
        use_sharded = (rows >= i32(2)) & (
            (rows * band_cap_cols) > i32(TP4_AR_SHARD_THRESH_PACKS)
        )

        bidx, _, _ = cute.arch.block_idx()
        ipc_tid = self._ipc_tid()
        max_band_packs = (
            ceil_div(rows, i32(2)) if use_sharded else rows
        ) * band_cap_cols
        eff_ctas = min(
            i32(self.grid_x), ceil_div(max_band_packs, i32(self.ipc_threads))
        )
        if bidx < eff_ctas:
            call_epoch = epoch[0]
            stage = i64(epoch[3] & i32(1)) * i64(4) * rank_stride
            rank_stride_bytes = rank_stride * i64(16)
            routed_base = routed.iterator.toint().to(i64)
            shared_base = shared.iterator.toint().to(i64)
            out_base = output.iterator.toint().to(i64)

            pair_peer = rank ^ i32(1)
            cross_peer = rank ^ i32(2)
            rank_slot_ofs = (stage + rank.to(i64) * rank_stride) * i64(16)
            w_pair = peers[pair_peer].to(i64) + rank_slot_ofs
            w_cross = peers[cross_peer].to(i64) + rank_slot_ofs
            self_ipc_stage = peers[rank].to(i64) + stage * i64(16)
            poll_pair = self_ipc_stage + pair_peer.to(i64) * rank_stride_bytes
            poll_cross = self_ipc_stage + cross_peer.to(i64) * rank_stride_bytes
            tid = bidx * i32(self.ipc_threads) + ipc_tid
            stride = eff_ctas * i32(self.ipc_threads)
            row_packs64 = row_packs.to(i64)

            for band in cutlass.range(0, num_bands):
                self._wait_band_ready(ready, band, call_epoch, ipc_tid)
                col_pack_begin = band * i32(self.release_packs)
                band_cols = min(i32(self.release_packs), row_packs - col_pack_begin)
                full_band = band_cols == i32(self.release_packs)
                if use_sharded:
                    self._ar_tp4_hier_sharded_band(
                        routed_base,
                        shared_base,
                        out_base,
                        w_pair,
                        w_cross,
                        poll_pair,
                        poll_cross,
                        rank,
                        rows,
                        col_pack_begin,
                        band_cols,
                        full_band,
                        row_packs64,
                        tid,
                        stride,
                    )
                else:
                    self._ar_tp4_hier_unsharded_band(
                        routed_base,
                        shared_base,
                        out_base,
                        w_pair,
                        w_cross,
                        poll_pair,
                        poll_cross,
                        rank,
                        rows,
                        col_pack_begin,
                        band_cols,
                        full_band,
                        row_packs64,
                        tid,
                        stride,
                    )


class CuteDslSm120PcieAllReduceTp8Hier(CuteDslSm120PcieIpcBase):
    """3xRTT 4+4 Island Flag-Barrier PCIe IPC AllReduce for SM120 TP8.

    Islands {0,1,2,3} and {4,5,6,7} (or host-permuted 4+4 islands). Performs
    intra-island RS (0.75B) -> cross-island 1v1 exchange (0.25B, 2-socket bisection
    lower bound) -> intra-island AG (0.75B). Guarantees strict 8-rank bit-exactness.
    """

    def __init__(
        self,
        grid_x,
        release_columns,
        *,
        num_warps=4,
        max_ctas=TP8_DEFAULT_MAX_CTAS,
        barrier_sc=True,
        ring_sync=False,
    ):
        super().__init__(grid_x, release_columns, world_size=8, num_warps=num_warps)
        self.max_ctas = min(int(grid_x), int(max_ctas), TP8_MAX_IPC_BLOCKS)
        assert self.max_ctas > 0
        self.barrier_sc = bool(barrier_sc)
        self.ring_sync = bool(ring_sync)

    @property
    def cache_key(self):
        return (
            "all_reduce_tp8_hier_4x4",
            8,
            self.max_ctas,
            self.barrier_sc,
            self.ring_sync,
        )

    @cute.jit
    def __call__(self, routed, shared, output, peers, ready, epoch, rank_stride, rank):
        i32, i64 = cutlass.Int32, cutlass.Int64
        rows = i32(cute.size(shared, mode=[0]))
        row_packs = i32(cute.size(shared, mode=[1]) >> 3)
        num_bands = ceil_div(row_packs, i32(self.release_packs))
        quarter_rows = ceil_div(rows, i32(4))

        bidx, _, _ = cute.arch.block_idx()
        ipc_tid = self._ipc_tid()
        max_band_packs = quarter_rows * min(row_packs, i32(self.release_packs))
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
                island_mask = i32(0x0F) if island_base == i32(0) else i32(0xF0)

                # Step 1: Intra-island RS push (cyclic across 3 island peers, 1/4 rows each).
                for step in cutlass.range(1, 4):
                    p_local = (local_rank + step) & i32(3)
                    p = island_base + p_local
                    w_p = peers[p].to(i64) + rank_slot_ofs
                    p_begin = p_local * quarter_rows
                    p_rows = max(i32(0), min(quarter_rows, rows - p_begin))
                    p_packs = p_rows * band_cols
                    for local_idx in cutlass.range(tid, p_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        p_ofs = (
                            (p_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        v0, v1, v2, v3 = self._load_local_sum_cached(
                            routed_base, shared_base, p_ofs
                        )
                        rmem_to_gmem(w_p + p_ofs, v0, v1, v2, v3, volatile=True)
                    if cutlass.const_expr(self.ring_sync):
                        self._block_mask_barrier(
                            peers,
                            rank_stride,
                            rank,
                            bidx,
                            ipc_tid,
                            island_mask,
                            fence_before_release=self.barrier_sc,
                        )

                if cutlass.const_expr(not self.ring_sync):
                    self._block_mask_barrier(
                        peers,
                        rank_stride,
                        rank,
                        bidx,
                        ipc_tid,
                        island_mask,
                        fence_before_release=self.barrier_sc,
                    )

                # Step 2A: Reduce own 1/4 within island -> cross-island 1v1 push to mirror.
                mirror = rank ^ i32(4)
                own_begin = local_rank * quarter_rows
                own_rows = max(i32(0), min(quarter_rows, rows - own_begin))
                own_packs = own_rows * band_cols
                w_mirror = peers[mirror].to(i64) + rank_slot_ofs
                for local_idx in cutlass.range(tid, own_packs, stride):
                    local_r, col_p = self._row_col_in_band(
                        local_idx, band_cols, full_band
                    )
                    own_ofs = (
                        (own_begin + local_r).to(i64) * row_packs64
                        + (col_pack_begin + col_p).to(i64)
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
                    rmem_to_gmem(w_mirror + own_ofs, l0, l1, l2, l3, volatile=True)
                    rmem_to_gmem(out_base + own_ofs, l0, l1, l2, l3, volatile=False)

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

                # Step 2B: Combine island partial + mirror partial -> store & broadcast to island.
                poll_mirror = self_ipc_stage + mirror.to(i64) * rank_stride_bytes
                if cutlass.const_expr(self.ring_sync):
                    for local_idx in cutlass.range(tid, own_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        own_ofs = (
                            (own_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        l0, l1, l2, l3 = gmem_to_rmem(
                            out_base + own_ofs, volatile=False
                        )
                        r0, r1, r2, r3 = gmem_to_rmem(poll_mirror + own_ofs)
                        l0, l1, l2, l3 = self._add_pack(l0, l1, l2, l3, r0, r1, r2, r3)
                        rmem_to_gmem(out_base + own_ofs, l0, l1, l2, l3, volatile=False)
                    for step in cutlass.range(1, 4):
                        p = island_base + ((local_rank + step) & i32(3))
                        w_p = peers[p].to(i64) + rank_slot_ofs
                        for local_idx in cutlass.range(tid, own_packs, stride):
                            local_r, col_p = self._row_col_in_band(
                                local_idx, band_cols, full_band
                            )
                            own_ofs = (
                                (own_begin + local_r).to(i64) * row_packs64
                                + (col_pack_begin + col_p).to(i64)
                            ) * i64(16)
                            b0, b1, b2, b3 = gmem_to_rmem(
                                out_base + own_ofs, volatile=False
                            )
                            rmem_to_gmem(w_p + own_ofs, b0, b1, b2, b3, volatile=True)
                        self._block_mask_barrier(
                            peers,
                            rank_stride,
                            rank,
                            bidx,
                            ipc_tid,
                            island_mask,
                            fence_before_release=self.barrier_sc,
                        )
                else:
                    for local_idx in cutlass.range(tid, own_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        own_ofs = (
                            (own_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        l0, l1, l2, l3 = gmem_to_rmem(
                            out_base + own_ofs, volatile=False
                        )
                        r0, r1, r2, r3 = gmem_to_rmem(poll_mirror + own_ofs)
                        l0, l1, l2, l3 = self._add_pack(l0, l1, l2, l3, r0, r1, r2, r3)
                        rmem_to_gmem(out_base + own_ofs, l0, l1, l2, l3, volatile=False)
                        for step in cutlass.range(1, 4):
                            p = island_base + ((local_rank + step) & i32(3))
                            rmem_to_gmem(
                                peers[p].to(i64) + rank_slot_ofs + own_ofs,
                                l0,
                                l1,
                                l2,
                                l3,
                                volatile=True,
                            )

                    self._block_mask_barrier(
                        peers,
                        rank_stride,
                        rank,
                        bidx,
                        ipc_tid,
                        island_mask,
                        fence_before_release=self.barrier_sc,
                    )

                # Step 3: Intra-island AG store.
                for step in cutlass.range(1, 4):
                    p_local = (local_rank + step) & i32(3)
                    p = island_base + p_local
                    poll_p = self_ipc_stage + p.to(i64) * rank_stride_bytes
                    p_begin = p_local * quarter_rows
                    p_rows = max(i32(0), min(quarter_rows, rows - p_begin))
                    p_packs = p_rows * band_cols
                    for local_idx in cutlass.range(tid, p_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        p_ofs = (
                            (p_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        g0, g1, g2, g3 = gmem_to_rmem(poll_p + p_ofs)
                        rmem_to_gmem(out_base + p_ofs, g0, g1, g2, g3, volatile=False)


class CuteDslSm120PcieAllReduceTp8Flat(CuteDslSm120PcieIpcBase):
    """2xRTT Flat Two-Shot Flag-Barrier PCIe IPC AllReduce fallback for arbitrary TP8."""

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
        return ("all_reduce_tp8_flat", 8, self.max_ctas)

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

                # Phase 1: push 7 peers' 1/8 shards.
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
                        dst_ofs = (
                            (dst_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        v0, v1, v2, v3 = self._load_local_sum_cached(
                            routed_base, shared_base, dst_ofs
                        )
                        rmem_to_gmem(w_dst + dst_ofs, v0, v1, v2, v3, volatile=True)

                self._block_mask_barrier(
                    peers, rank_stride, rank, bidx, ipc_tid, i32(0xFF)
                )

                # Phase 2a: reduce own 1/8 in canonical 0->7 order and store local out.
                own_begin = rank * owner_rows
                own_rows = max(i32(0), min(owner_rows, rows - own_begin))
                own_packs = own_rows * band_cols
                for half in cutlass.range(0, 2):
                    island_base = half * i32(4)
                    for local_idx in cutlass.range(tid, own_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        own_ofs = (
                            (own_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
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
                        if half == i32(0):
                            rmem_to_gmem(
                                out_base + own_ofs, r0, r1, r2, r3, volatile=False
                            )
                        else:
                            l0, l1, l2, l3 = gmem_to_rmem(
                                out_base + own_ofs, volatile=False
                            )
                            l0, l1, l2, l3 = self._add_pack(
                                l0, l1, l2, l3, r0, r1, r2, r3
                            )
                            rmem_to_gmem(
                                out_base + own_ofs, l0, l1, l2, l3, volatile=False
                            )

                # Phase 2b: broadcast reduced own 1/8 shard one peer at a time.
                for step in cutlass.range(1, 8):
                    dst = (rank + step) & i32(7)
                    w_dst = peers[dst].to(i64) + rank_slot_ofs
                    for local_idx in cutlass.range(tid, own_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        own_ofs = (
                            (own_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        b0, b1, b2, b3 = gmem_to_rmem(
                            out_base + own_ofs, volatile=False
                        )
                        rmem_to_gmem(w_dst + own_ofs, b0, b1, b2, b3, volatile=True)

                self._block_mask_barrier(
                    peers, rank_stride, rank, bidx, ipc_tid, i32(0xFF)
                )

                # Phase 3: gather 7 peers' reduced 1/8 shards.
                for step in cutlass.range(1, 8):
                    src = (rank + step) & i32(7)
                    poll_src = self_ipc_stage + src.to(i64) * rank_stride_bytes
                    src_begin = src * owner_rows
                    src_rows = max(i32(0), min(owner_rows, rows - src_begin))
                    src_packs = src_rows * band_cols
                    for local_idx in cutlass.range(tid, src_packs, stride):
                        local_r, col_p = self._row_col_in_band(
                            local_idx, band_cols, full_band
                        )
                        src_ofs = (
                            (src_begin + local_r).to(i64) * row_packs64
                            + (col_pack_begin + col_p).to(i64)
                        ) * i64(16)
                        g0, g1, g2, g3 = gmem_to_rmem(poll_src + src_ofs)
                        rmem_to_gmem(out_base + src_ofs, g0, g1, g2, g3, volatile=False)
