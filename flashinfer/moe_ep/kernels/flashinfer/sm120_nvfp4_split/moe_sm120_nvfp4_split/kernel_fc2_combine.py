# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Physical FC2-only device body for SM120 Split-MegaMoE.

The host/workspace contract is shared with the split MegaMoE wrapper, but the
device kernel below contains only K2 scheduling, TMA, QMMA and token-back code.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- wheels without cute.iket
    try:
        from cutlass.cute.experimental import iket  # type: ignore
    except ImportError:
        from moe_sm120_nvfp4_split.support.src.iket_compat import iket
from cutlass.cute.nvgpu import cpasync
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils as utils

from .custom_ext import Sm120SwapABNvfp4Fc12SchedExtension
from .fc1_fc2_fuse_sched import BlockPhase, MoEFusedFc12SchedulerParams
from .megamoe_kernel import (
    RANK_COMBINE_MAX_GROUPS,
    Sm120MegaMoENvfp4SwapABKernel,
)
from .moe_persistent_scheduler import WorkTileState
from . import phase_stamps as _ps
from .moe_utils import hot_weight_tile, spin_wait, spin_wait_i32_ge_inline
from .rank_local_reduce import reduce_owner_partial, reduce_whole_warp
from .rank_local_reduce_warp32 import reduce_owner_partial_warp32
from .sm120_mma import (
    MMA_N,
    get_layout_sfa_tv,
    get_layout_sfb_tv,
    issue_m64n8k64_nvfp4,
    issue_m64n8k64_nvfp4_packed_sf,
    issue_m64n8k64_nvfp4_packed_sfa,
    issue_m64n8k64_nvfp4_packed_sfb,
    make_sm120_ldmatrix_atom,
    partition_fragment_sfa_for_sm120_mma,
    partition_fragment_sfb_for_sm120_mma,
)
from .split_timestamp import (
    FIELD_FIRST_TILE_ID,
    FIELD_FIRST_WORK,
    FIELD_KERNEL_ENTRY,
    FIELD_KERNEL_EXIT,
    FIELD_LAST_TILE_ID,
    FIELD_LAST_WORK,
    FIELD_MAINLOOP_NS,
    FIELD_READY_WAIT_CALLS,
    FIELD_READY_WAIT_NS,
    FIELD_STORE_NS,
    FIELD_TILE_COUNT,
    FIELD_TMA_A_TIMED_CALLS,
    FIELD_TMA_A_WAIT_CALLS,
    FIELD_TMA_A_WAIT_NS,
    FIELD_TMA_B_TIMED_CALLS,
    FIELD_TMA_B_WAIT_CALLS,
    FIELD_TMA_B_WAIT_NS,
    K2_TILE_FIELD_BF16_PACK_NS,
    K2_TILE_FIELD_DEQUEUE_BEGIN,
    K2_TILE_FIELD_DEQUEUE_END,
    K2_TILE_FIELD_LDSM_QMMA_NS,
    K2_TILE_FIELD_PEER_STORE_NS,
    K2_TILE_FIELD_PHASE_ADVANCE_NS,
    K2_TILE_FIELD_TILE_BEGIN,
    K2_TILE_FIELD_TILE_END,
    K2_TILE_FIELD_TILE_ID,
    K2_TILE_FIELD_TMA_A_WAIT_NS,
    K2_TILE_FIELD_TMA_B_WAIT_NS,
    K2_TILE_TRACE_TILES_PER_CTA,
    ROLE_K2,
    TRACE_TMA_WAIT_SAMPLE_STRIDE,
    k2_tile_trace_word,
    pack_tile_id,
    read_globaltimer,
    trace_word,
)
from .sm120_ptx_helpers import lds_b32_raw, prefetch_global_l2
from .rank_local_reduce import _store128
from moe_sm120_nvfp4_split.support.src.ptx_helpers import fns_b32, ldg_f32_raw
from moe_sm120_nvfp4_split.support.src.token_comm import TokenSrcMetadata


UseScaleTma = True


class Sm120Fc2CombineKernel(Sm120MegaMoENvfp4SwapABKernel):
    """SM120 K2 with a physically separate FC2-only device kernel body."""

    def __init__(
        self,
        *args,
        producer_sm_count: int,
        compact_k2: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            split_role="k2",
            producer_sm_count=producer_sm_count,
            compact_k2=compact_k2,
            **kwargs,
        )
        # Rank-local route rows are device-local and do not use the packed
        # peer-store lane mapping.  Keep explicit JIT diagnostics authoritative.
        if self.rank_local_combine and self.jit_config.fc2_packed_store is None:
            self.fc2_packed_store = False
        self.k2_tile_trace_enabled = self.jit_config.enable_k2_tile_trace

    @cute.jit
    def _k2_staged_store_rows(
        self,
        sOut,
        fc2_output,
        token_comm_args,
        work_tile_info,
        tidx,
    ):
        """Write the staged M64 x N128 BF16 tile as 128-byte token rows.

        mainloop_opt bit 32. Each token row of the tile is 64 hidden BF16 =
        eight 16-byte vectors; consecutive threads store consecutive vectors
        of one row, so every warp store instruction covers four whole rows.
        The destination row is the one the per-thread path writes (local pool
        row for rank-local combine / token-back-by-dispatch, the source
        rank's peer-mapped row otherwise). Barriers bracket the SMEM reuse.
        """
        num_threads = 32 * len(self.compute_warp_id)
        cute.arch.barrier(
            barrier_id=self.epilog_sync_bar_id,
            number_of_threads=num_threads,
        )
        hidden_base = work_tile_info.tile_m_idx * cutlass.Int32(self.mma_tiler[0])
        tile_token_base = work_tile_info.tile_n_idx * cutlass.Int32(self.mma_tiler[1])
        sOut32 = cute.recast_tensor(sOut, cutlass.Int32)
        vecs_per_row: cutlass.Constexpr[int] = self.mma_tiler[0] // 8
        vecs = self.mma_tiler[1] * vecs_per_row
        for it in cutlass.range_constexpr(vecs // num_threads):
            v = tidx + cutlass.Int32(it * num_threads)
            token = v // cutlass.Int32(vecs_per_row)
            vec = v % cutlass.Int32(vecs_per_row)
            w0 = sOut32[token, vec * cutlass.Int32(4)]
            w1 = sOut32[token, vec * cutlass.Int32(4) + cutlass.Int32(1)]
            w2 = sOut32[token, vec * cutlass.Int32(4) + cutlass.Int32(2)]
            w3 = sOut32[token, vec * cutlass.Int32(4) + cutlass.Int32(3)]
            if token < work_tile_info.valid_tokens_in_tile:
                pool_token = (
                    work_tile_info.cumulative_data_physical_row
                    + tile_token_base
                    + token
                )
                if cutlass.const_expr(
                    token_comm_args is not None
                    and (not self.token_back_by_dispatch)
                    and (not self.rank_local_combine)
                ):
                    md = TokenSrcMetadata.load(
                        token_comm_args.token_src_metadata.iterator.toint()
                        + cutlass.Int64(pool_token)
                        * cutlass.Int64(TokenSrcMetadata.nbytes)
                    )
                    local_row = cute.slice_(
                        fc2_output, (md.src_token, md.src_topk, None)
                    )
                    row_ptr = token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                        local_row.iterator, md.src_rank
                    )
                else:
                    if cutlass.const_expr(
                        self.rank_local_combine and self.rlc_alias_hidden_elems > 0
                    ):
                        alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                        if hidden_base < alias_h:
                            dst_addr = (
                                token_comm_args.fc1_input_token_buffer.iterator.toint()
                                + (
                                    cutlass.Int64(pool_token) * cutlass.Int64(self.rlc_alias_hidden_elems)
                                    + cutlass.Int64(hidden_base + vec * cutlass.Int32(8))
                                ) * cutlass.Int64(2)
                            )
                            _store128(dst_addr, w0, w1, w2, w3)
                        else:
                            dst_addr = (
                                fc2_output.iterator.toint()
                                + (
                                    cutlass.Int64(pool_token) * cutlass.Int64(self.rlc_hi_hidden)
                                    + cutlass.Int64(hidden_base - alias_h + vec * cutlass.Int32(8))
                                ) * cutlass.Int64(2)
                            )
                            _store128(dst_addr, w0, w1, w2, w3)
                    else:
                        store_token = pool_token
                        if cutlass.const_expr(
                            (self.token_back_by_dispatch or self.rank_local_combine)
                            and self.pool_token_capacity * self.hidden >= (1 << 31)
                        ):
                            store_token = cutlass.Int64(pool_token)
                        row_ptr = cute.slice_(
                            fc2_output, (store_token, 0, None)
                        ).iterator
                        dst = row_ptr + hidden_base + vec * cutlass.Int32(8)
                        _store128(dst.toint(), w0, w1, w2, w3)
                if cutlass.const_expr(
                    token_comm_args is not None
                    and (not self.token_back_by_dispatch)
                    and (not self.rank_local_combine)
                ):
                    dst = row_ptr + hidden_base + vec * cutlass.Int32(8)
                    _store128(dst.toint(), w0, w1, w2, w3)
        cute.arch.barrier(
            barrier_id=self.epilog_sync_bar_id,
            number_of_threads=num_threads,
        )

    @cute.jit
    def _rank_first_slot(self, route_map, key):
        """First top-k slot of source key ``key`` routed to this owner: the
        row of the source's ``combine_output[token]`` that holds this owner's
        partial (owners have disjoint slot sets, so it is unique per owner and
        any EP size fits ``[tokens, topk, hidden]``; K3 reads it back in
        ascending owner order)."""
        first = cutlass.Int32(0)
        for rslot in cutlass.range_constexpr(self.num_topk):
            if route_map[key, self.num_topk - 1 - rslot] >= cutlass.Int32(0):
                first = cutlass.Int32(self.num_topk - 1 - rslot)
        return first

    @cute.jit
    def _rank_local_tile_complete(
        self,
        token_comm_args,
        route_output,
        ready_flags,
        tile_done,
        work_tile_info,
        compute_warp,
        lane_idx,
        last_tile,
    ):
        """Reduce this owner's completed BF16 routes and publish one partial.

        Hidden tiles join through device-local counters.  Only the last hidden
        tile increments contributor counts.  The last contributor for a source
        token reduces the local route rows in top-k slot order, writes one BF16
        owner partial to the source GPU, and publishes a system-release ready
        word.  No remote atomics are used.

        The partial goes to the source's ``combine_output[token, s]``, ``s`` =
        the token's first top-k slot routed to this owner (see
        ``_rank_first_slot``). p2p_split (``xnuma_rlc``): for a cross-NUMA
        source that row is the local shadow; instead of the ready word the
        partial is appended to the source's return queue, which the xnuma
        forwarder drains.
        """
        combine_groups: cutlass.Constexpr[int] = (
            RANK_COMBINE_MAX_GROUPS
            if self.hidden >= 2048
            and self.hidden
            % (RANK_COMBINE_MAX_GROUPS * max(128, self.mma_tiler[0]))
            == 0
            and self.mma_tiler[1] >= RANK_COMBINE_MAX_GROUPS
            else 1
        )
        chunk_hidden: cutlass.Constexpr[int] = self.hidden // combine_groups
        reduction_lanes: cutlass.Constexpr[int] = 16
        vector_elems: cutlass.Constexpr[int] = 16
        words_per_vector: cutlass.Constexpr[int] = vector_elems // 4
        hidden_tiles: cutlass.Constexpr[int] = (
            chunk_hidden + self.mma_tiler[0] - 1
        ) // self.mma_tiler[0]
        source_tokens: cutlass.Constexpr[int] = (
            self.world_size * self.max_tokens_per_rank
        )
        combine_group = (
            work_tile_info.tile_m_idx // cutlass.Int32(hidden_tiles)
        )
        chunk_base = combine_group * cutlass.Int32(chunk_hidden)
        chunk_end = chunk_base + cutlass.Int32(chunk_hidden)

        # Join this CTA's route stores before making the final-tile decision.
        cute.arch.barrier(
            barrier_id=self.epilog_sync_bar_id,
            number_of_threads=32 * len(self.compute_warp_id),
        )
        pool_base = (
            work_tile_info.cumulative_data_physical_row
            + work_tile_info.tile_n_idx * cutlass.Int32(self.mma_tiler[1])
        )
        if compute_warp == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
            old_tile = cute.arch.atomic_add(
                tile_done.iterator + pool_base + combine_group,
                cutlass.Int32(1),
                sem="acq_rel",
                scope="gpu",
            )
            last_tile[0] = cutlass.Int32(old_tile + 1 == hidden_tiles)
        cute.arch.barrier(
            barrier_id=self.epilog_sync_bar_id,
            number_of_threads=32 * len(self.compute_warp_id),
        )

        if last_tile[0] != cutlass.Int32(0):
            for token_batch in cutlass.range(
                0, self.mma_tiler[1], 32 * len(self.compute_warp_id)
            ):
                token_in_tile = (
                    token_batch
                    + compute_warp
                    + lane_idx * cutlass.Int32(len(self.compute_warp_id))
                )
                lane_key = cutlass.Int32(0)
                lane_src_token = cutlass.Int32(0)
                lane_src_rank = cutlass.Int32(0)
                last = cutlass.Int32(0)
                if token_in_tile < work_tile_info.valid_tokens_in_tile:
                    pool_token = pool_base + token_in_tile
                    md = TokenSrcMetadata.load(
                        token_comm_args.token_src_metadata.iterator.toint()
                        + cutlass.Int64(pool_token)
                        * cutlass.Int64(TokenSrcMetadata.nbytes)
                    )
                    lane_src_token = md.src_token
                    lane_src_rank = md.src_rank
                    lane_key = (
                        md.src_rank * cutlass.Int32(self.max_tokens_per_rank)
                        + md.src_token
                    )
                    expected = token_comm_args.fc2_done_counter[lane_key]
                    old = cute.arch.atomic_add(
                        tile_done.iterator
                        + cutlass.Int32(self.pool_token_capacity)
                        + combine_group * cutlass.Int32(source_tokens)
                        + lane_key,
                        cutlass.Int32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    last = cutlass.Int32(old + cutlass.Int32(1) == expected)

                cute.arch.sync_warp()
                winners = cutlass.Int32(
                    cute.arch.vote_ballot_sync(last != cutlass.Int32(0))
                )
                while winners != cutlass.Int32(0):
                    remaining = winners & (winners - cutlass.Int32(1))
                    has_token = (
                        lane_idx < cutlass.Int32(reduction_lanes)
                        or remaining != cutlass.Int32(0)
                    )
                    leader = fns_b32(
                        winners, cutlass.Int32(0), cutlass.Int32(1)
                    )
                    if (
                        lane_idx >= cutlass.Int32(reduction_lanes)
                        and remaining != cutlass.Int32(0)
                    ):
                        leader = fns_b32(
                            remaining, cutlass.Int32(0), cutlass.Int32(1)
                        )
                    key = cute.arch.shuffle_sync(lane_key, offset=leader)
                    src_token = cute.arch.shuffle_sync(
                        lane_src_token, offset=leader
                    )
                    src_rank = cute.arch.shuffle_sync(
                        lane_src_rank, offset=leader
                    )
                    if cutlass.const_expr(self.rank_local_vector_reduce and chunk_hidden % 1024 == 0):
                        # Preserve the original pair and pair-publication boundary.
                        # All lanes reduce A, then all lanes reduce B if present.
                        for token_item in cutlass.range(2):
                            if token_item == 0 or remaining != cutlass.Int32(0):
                                whole_key = cute.arch.shuffle_sync(key, offset=token_item * 16)
                                whole_token = cute.arch.shuffle_sync(src_token, offset=token_item * 16)
                                whole_rank = cute.arch.shuffle_sync(src_rank, offset=token_item * 16)
                                xrlc_w = getattr(self, "xnuma_rlc", None)
                                w_row_t = whole_token
                                w_row_s = cutlass.Int32(0)
                                if cutlass.const_expr(
                                    xrlc_w is not None and xrlc_w.compact_shadow_co
                                ):
                                    _ck_w = xrlc_w.combine_k if xrlc_w.combine_k > 0 else self.num_topk
                                    if (
                                        (cutlass.Int32(xrlc_w.cross_mask) >> whole_rank)
                                        & cutlass.Int32(1)
                                    ) != cutlass.Int32(0):
                                        if cutlass.const_expr(_ck_w == 1):
                                            w_row_t = whole_token
                                            w_row_s = cutlass.Int32(0)
                                        else:
                                            w_row_t = whole_token // cutlass.Int32(_ck_w)
                                            w_row_s = whole_token % cutlass.Int32(_ck_w)
                                    else:
                                        if cutlass.const_expr(xrlc_w.same_numa_slot >= 0):
                                            w_row_s = cutlass.Int32(xrlc_w.same_numa_slot)
                                        else:
                                            w_row_s = self._rank_first_slot(
                                                token_comm_args.combine_sf, whole_key
                                            )
                                else:
                                    w_row_s = self._rank_first_slot(
                                        token_comm_args.combine_sf, whole_key
                                    )
                                whole_local = cute.slice_(
                                    token_comm_args.combine_output,
                                    (w_row_t, w_row_s, None),
                                )
                                whole_peer = cute.make_tensor(
                                    token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                                        whole_local.iterator, whole_rank
                                    ), whole_local.layout,
                                )
                                if cutlass.const_expr(self.rlc_alias_hidden_elems > 0):
                                    if chunk_base < cutlass.Int32(self.rlc_alias_hidden_elems):
                                        lo_route = cute.make_tensor(
                                            cute.make_ptr(
                                                self.fc2_output_dtype,
                                                token_comm_args.fc1_input_token_buffer.iterator.toint(),
                                                cute.AddressSpace.gmem,
                                                assumed_align=16,
                                            ),
                                            cute.make_layout(
                                                (self.pool_token_capacity, 1, self.rlc_alias_hidden_elems),
                                                stride=(self.rlc_alias_hidden_elems, self.rlc_alias_hidden_elems, 1),
                                            ),
                                        )
                                        reduce_owner_partial_warp32(
                                            lo_route, whole_peer, token_comm_args.combine_sf,
                                            token_comm_args.fc2_done_counter.iterator
                                            + cutlass.Int32(source_tokens + self.world_size),
                                            whole_key, lane_idx, chunk_base, self.rlc_alias_hidden_elems,
                                            self.pool_token_capacity, self.num_topk, chunk_hidden,
                                            src_chunk_base=chunk_base,
                                        )
                                    else:
                                        reduce_owner_partial_warp32(
                                            route_output, whole_peer, token_comm_args.combine_sf,
                                            token_comm_args.fc2_done_counter.iterator
                                            + cutlass.Int32(source_tokens + self.world_size),
                                            whole_key, lane_idx, chunk_base, self.rlc_hi_hidden,
                                            self.pool_token_capacity, self.num_topk, chunk_hidden,
                                            src_chunk_base=chunk_base - cutlass.Int32(self.rlc_alias_hidden_elems),
                                        )
                                else:
                                    reduce_owner_partial_warp32(
                                        route_output, whole_peer, token_comm_args.combine_sf,
                                        token_comm_args.fc2_done_counter.iterator
                                        + cutlass.Int32(source_tokens + self.world_size),
                                        whole_key, lane_idx, chunk_base, self.hidden,
                                        self.pool_token_capacity, self.num_topk, chunk_hidden,
                                    )
                    elif cutlass.const_expr(not self.rank_local_vector_reduce and chunk_hidden % 256 == 0):
                        for token_item in cutlass.range(2):
                            if token_item == 0 or remaining != cutlass.Int32(0):
                                whole_key = cute.arch.shuffle_sync(key, offset=token_item * 16)
                                whole_token = cute.arch.shuffle_sync(src_token, offset=token_item * 16)
                                whole_rank = cute.arch.shuffle_sync(src_rank, offset=token_item * 16)
                                xrlc_w = getattr(self, "xnuma_rlc", None)
                                w_row_t = whole_token
                                w_row_s = cutlass.Int32(0)
                                if cutlass.const_expr(
                                    xrlc_w is not None and xrlc_w.compact_shadow_co
                                ):
                                    _ck_w = xrlc_w.combine_k if xrlc_w.combine_k > 0 else self.num_topk
                                    if (
                                        (cutlass.Int32(xrlc_w.cross_mask) >> whole_rank)
                                        & cutlass.Int32(1)
                                    ) != cutlass.Int32(0):
                                        if cutlass.const_expr(_ck_w == 1):
                                            w_row_t = whole_token
                                            w_row_s = cutlass.Int32(0)
                                        else:
                                            w_row_t = whole_token // cutlass.Int32(_ck_w)
                                            w_row_s = whole_token % cutlass.Int32(_ck_w)
                                    else:
                                        if cutlass.const_expr(xrlc_w.same_numa_slot >= 0):
                                            w_row_s = cutlass.Int32(xrlc_w.same_numa_slot)
                                        else:
                                            w_row_s = self._rank_first_slot(
                                                token_comm_args.combine_sf, whole_key
                                            )
                                else:
                                    w_row_s = self._rank_first_slot(
                                        token_comm_args.combine_sf, whole_key
                                    )
                                whole_local = cute.slice_(
                                    token_comm_args.combine_output,
                                    (w_row_t, w_row_s, None),
                                )
                                whole_peer = cute.make_tensor(
                                    token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                                        whole_local.iterator, whole_rank
                                    ), whole_local.layout,
                                )
                                if cutlass.const_expr(self.rlc_alias_hidden_elems > 0):
                                    if chunk_base < cutlass.Int32(self.rlc_alias_hidden_elems):
                                        lo_route = cute.make_tensor(
                                            cute.make_ptr(
                                                self.fc2_output_dtype,
                                                token_comm_args.fc1_input_token_buffer.iterator.toint(),
                                                cute.AddressSpace.gmem,
                                                assumed_align=16,
                                            ),
                                            cute.make_layout(
                                                (self.pool_token_capacity, 1, self.rlc_alias_hidden_elems),
                                                stride=(self.rlc_alias_hidden_elems, self.rlc_alias_hidden_elems, 1),
                                            ),
                                        )
                                        reduce_whole_warp(
                                            lo_route, whole_peer, token_comm_args.combine_sf,
                                            whole_key, lane_idx, chunk_base, self.rlc_alias_hidden_elems,
                                            self.pool_token_capacity, self.num_topk, chunk_hidden,
                                            src_chunk_base=chunk_base,
                                        )
                                    else:
                                        reduce_whole_warp(
                                            route_output, whole_peer, token_comm_args.combine_sf,
                                            whole_key, lane_idx, chunk_base, self.rlc_hi_hidden,
                                            self.pool_token_capacity, self.num_topk, chunk_hidden,
                                            src_chunk_base=chunk_base - cutlass.Int32(self.rlc_alias_hidden_elems),
                                        )
                                else:
                                    reduce_whole_warp(
                                        route_output, whole_peer, token_comm_args.combine_sf,
                                        whole_key, lane_idx, chunk_base, self.hidden,
                                        self.pool_token_capacity, self.num_topk, chunk_hidden,
                                    )
                    else:
                        if has_token:
                            xrlc_s = getattr(self, "xnuma_rlc", None)
                            s_row_t = src_token
                            s_row_s = cutlass.Int32(0)
                            if cutlass.const_expr(
                                xrlc_s is not None and xrlc_s.compact_shadow_co
                            ):
                                _ck_s = xrlc_s.combine_k if xrlc_s.combine_k > 0 else self.num_topk
                                if (
                                    (cutlass.Int32(xrlc_s.cross_mask) >> src_rank)
                                    & cutlass.Int32(1)
                                ) != cutlass.Int32(0):
                                    if cutlass.const_expr(_ck_s == 1):
                                        s_row_t = src_token
                                        s_row_s = cutlass.Int32(0)
                                    else:
                                        s_row_t = src_token // cutlass.Int32(_ck_s)
                                        s_row_s = src_token % cutlass.Int32(_ck_s)
                                else:
                                    if cutlass.const_expr(xrlc_s.same_numa_slot >= 0):
                                        s_row_s = cutlass.Int32(xrlc_s.same_numa_slot)
                                    else:
                                        s_row_s = self._rank_first_slot(
                                            token_comm_args.combine_sf, key
                                        )
                            else:
                                s_row_s = self._rank_first_slot(
                                    token_comm_args.combine_sf, key
                                )
                            local_row = cute.slice_(
                                token_comm_args.combine_output,
                                (s_row_t, s_row_s, None),
                            )
                            peer_row = cute.make_tensor(
                                token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                                    local_row.iterator, src_rank
                                ),
                                local_row.layout,
                            )
                            if cutlass.const_expr(self.rank_local_vector_reduce):
                                if cutlass.const_expr(self.rlc_alias_hidden_elems > 0):
                                    if chunk_base < cutlass.Int32(self.rlc_alias_hidden_elems):
                                        lo_route = cute.make_tensor(
                                            cute.make_ptr(
                                                self.fc2_output_dtype,
                                                token_comm_args.fc1_input_token_buffer.iterator.toint(),
                                                cute.AddressSpace.gmem,
                                                assumed_align=16,
                                            ),
                                            cute.make_layout(
                                                (self.pool_token_capacity, 1, self.rlc_alias_hidden_elems),
                                                stride=(self.rlc_alias_hidden_elems, self.rlc_alias_hidden_elems, 1),
                                            ),
                                        )
                                        reduce_owner_partial(
                                            lo_route, peer_row, token_comm_args.combine_sf,
                                            token_comm_args.fc2_done_counter.iterator
                                            + cutlass.Int32(source_tokens + self.world_size),
                                            key, lane_idx, chunk_base, self.rlc_alias_hidden_elems,
                                            self.pool_token_capacity, self.num_topk, chunk_hidden,
                                            src_chunk_base=chunk_base,
                                        )
                                    else:
                                        reduce_owner_partial(
                                            route_output, peer_row, token_comm_args.combine_sf,
                                            token_comm_args.fc2_done_counter.iterator
                                            + cutlass.Int32(source_tokens + self.world_size),
                                            key, lane_idx, chunk_base, self.rlc_hi_hidden,
                                            self.pool_token_capacity, self.num_topk, chunk_hidden,
                                            src_chunk_base=chunk_base - cutlass.Int32(self.rlc_alias_hidden_elems),
                                        )
                                else:
                                    reduce_owner_partial(
                                        route_output, peer_row, token_comm_args.combine_sf,
                                        token_comm_args.fc2_done_counter.iterator
                                        + cutlass.Int32(source_tokens + self.world_size),
                                        key, lane_idx, chunk_base, self.hidden,
                                        self.pool_token_capacity, self.num_topk, chunk_hidden,
                                    )
                            else:
                                values = cute.make_rmem_tensor(
                                    (vector_elems,), cutlass.Float32
                                )
                                packed = cute.make_rmem_tensor(
                                    (vector_elems,), cutlass.BFloat16
                                )
                                packed_i64 = cute.recast_tensor(packed, cutlass.Int64)
                                source = cute.make_rmem_tensor(
                                    (2 * vector_elems,), cutlass.BFloat16
                                )
                                source_i64 = cute.recast_tensor(source, cutlass.Int64)
                                offset_dtype: cutlass.Constexpr = (
                                    cutlass.Int32
                                    if self.pool_token_capacity * (self.hidden // 4)
                                    < (1 << 31)
                                    else cutlass.Int64
                                )
                                route_offsets = cute.make_rmem_tensor(
                                    (self.num_topk,), offset_dtype
                                )
                                src_h_bias_fb = cutlass.Int32(0)
                                src_stride_q_fb = offset_dtype(self.hidden // 4)
                                route_base_addr = route_output.iterator.toint()
                                if cutlass.const_expr(self.rlc_alias_hidden_elems > 0):
                                    if chunk_base < cutlass.Int32(self.rlc_alias_hidden_elems):
                                        src_stride_q_fb = offset_dtype(self.rlc_alias_hidden_elems // 4)
                                        route_base_addr = token_comm_args.fc1_input_token_buffer.iterator.toint()
                                    else:
                                        src_h_bias_fb = cutlass.Int32(self.rlc_alias_hidden_elems)
                                        src_stride_q_fb = offset_dtype(self.rlc_hi_hidden // 4)
                                route_words = cute.make_ptr(
                                    cutlass.Int64,
                                    route_base_addr,
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                )
                                peer_words = cute.recast_ptr(
                                    peer_row.iterator, dtype=cutlass.Int64
                                )
                                for slot in cutlass.range_constexpr(self.num_topk):
                                    route = token_comm_args.combine_sf[key, slot]
                                    route_offsets[slot] = (
                                        offset_dtype(route)
                                        * src_stride_q_fb
                                    )
                                for offset in cutlass.range(
                                    0,
                                    chunk_hidden,
                                    reduction_lanes * vector_elems,
                                ):
                                    h = (
                                        chunk_base
                                        + offset
                                        + (
                                            lane_idx
                                            % cutlass.Int32(reduction_lanes)
                                        )
                                        * cutlass.Int32(vector_elems)
                                    )
                                    hs = h - src_h_bias_fb
                                    values.fill(cutlass.Float32(0.0))
                                    for pair in cutlass.range_constexpr(
                                        (self.num_topk + 1) // 2
                                    ):
                                        source.fill(cutlass.BFloat16(0.0))
                                        for item in cutlass.range_constexpr(2):
                                            if cutlass.const_expr(
                                                pair * 2 + item < self.num_topk
                                            ):
                                                route_offset = route_offsets[
                                                    pair * 2 + item
                                                ]
                                                if (
                                                    route_offset >= offset_dtype(0)
                                                    and h < chunk_end
                                                ):
                                                    for word in cutlass.range_constexpr(
                                                        words_per_vector
                                                    ):
                                                        source_i64[
                                                            item * words_per_vector + word
                                                        ] = route_words[
                                                            route_offset
                                                            + offset_dtype(hs // 4 + word)
                                                        ]
                                        for item in cutlass.range_constexpr(2):
                                            if cutlass.const_expr(
                                                pair * 2 + item < self.num_topk
                                            ):
                                                for elem in cutlass.range_constexpr(
                                                    vector_elems
                                                ):
                                                    values[elem] += cutlass.Float32(
                                                        source[
                                                            item * vector_elems + elem
                                                        ]
                                                    )
                                    for elem in cutlass.range_constexpr(vector_elems):
                                        packed[elem] = values[elem].to(
                                            cutlass.BFloat16
                                        )
                                    if h < chunk_end:
                                        for word in cutlass.range_constexpr(
                                            words_per_vector
                                        ):
                                            peer_words[h // 4 + word] = packed_i64[word]

                    cute.arch.sync_warp()
                    if (
                        lane_idx % cutlass.Int32(reduction_lanes)
                        == cutlass.Int32(0)
                        and has_token
                    ):
                        publish = cutlass.Int32(1)
                        if cutlass.const_expr(combine_groups > 1):
                            old_group = cute.arch.atomic_add(
                                tile_done.iterator
                                + cutlass.Int32(
                                    self.pool_token_capacity
                                    + RANK_COMBINE_MAX_GROUPS * source_tokens
                                )
                                + key,
                                cutlass.Int32(1),
                                sem="acq_rel",
                                scope="sys",
                            )
                            publish = cutlass.Int32(
                                old_group + 1 == combine_groups
                            )
                        xrlc = getattr(self, "xnuma_rlc", None)
                        if cutlass.const_expr(xrlc is not None):
                            if publish != cutlass.Int32(0):
                                if (
                                    cutlass.Int32(xrlc.cross_mask) >> src_rank
                                ) & cutlass.Int32(1) == cutlass.Int32(1):
                                    # Cross-NUMA source: queue the shadow row
                                    # (epoch-tagged entry, see
                                    # transport/xnuma.py) for the forwarder.
                                    publish = cutlass.Int32(0)
                                    first_slot = self._rank_first_slot(
                                        token_comm_args.combine_sf, key
                                    )
                                    qpos = cute.arch.atomic_add(
                                        cute.make_ptr(
                                            cutlass.Int32,
                                            cutlass.Int64(xrlc.count_addr)
                                            + cutlass.Int64(src_rank) * cutlass.Int64(4),
                                            cute.AddressSpace.gmem,
                                            assumed_align=4,
                                        ),
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                    xepoch = cute.arch.load(
                                        cute.make_ptr(
                                            cutlass.Int64,
                                            cutlass.Int64(xrlc.epoch_addr),
                                            cute.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        cutlass.Int64,
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                                    entry = (xepoch << cutlass.Int64(32)) | cutlass.Int64(
                                        src_token * cutlass.Int32(self.num_topk)
                                        + first_slot
                                    )
                                    cute.arch.fence_acq_rel_gpu()
                                    cute.arch.store(
                                        cute.make_ptr(
                                            cutlass.Int64,
                                            cutlass.Int64(xrlc.queue_addr)
                                            + (
                                                cutlass.Int64(src_rank)
                                                * cutlass.Int64(xrlc.tokens_per_rank)
                                                + cutlass.Int64(qpos)
                                            )
                                            * cutlass.Int64(8),
                                            cute.AddressSpace.gmem,
                                            assumed_align=8,
                                        ),
                                        entry,
                                        sem="release",
                                        scope="gpu",
                                    )
                        if publish != cutlass.Int32(0):
                            local_flag = cute.slice_(
                                ready_flags,
                                (src_token, cutlass.Int32(self.local_rank)),
                            )
                            peer_flag = (
                                token_comm_args.peer_rank_ptr_mapper
                                .ptr_map_to_rank(
                                    local_flag.iterator, src_rank
                                )
                            )
                            owner_epoch = (
                                token_comm_args.fc2_done_counter.iterator
                                + cutlass.Int32(source_tokens)
                                + src_rank
                            )
                            spin_wait(
                                owner_epoch,
                                lambda value: value != cutlass.Int32(0),
                                fail_sleep_cycles=200,
                            )
                            epoch = cute.arch.load(
                                owner_epoch,
                                cutlass.Int32,
                                sem="acquire",
                                scope="sys",
                            )
                            cute.arch.store(
                                peer_flag,
                                epoch,
                                sem="release",
                                scope="sys",
                            )
                    winners = remaining & (remaining - cutlass.Int32(1))

        cute.arch.barrier(
            barrier_id=self.epilog_sync_bar_id,
            number_of_threads=32 * len(self.compute_warp_id),
        )


    @cute.kernel
    def fc2_combine_kernel_impl(self, tiled_mma: cute.TiledMma, tiled_mma_sfb: cute.TiledMma, tma_atom_fc1_weight: cute.CopyAtom, tma_tensor_fc1_weight: cute.Tensor, tma_atom_activation: cute.CopyAtom, tma_tensor_activation: cute.Tensor, tma_atom_fc1_weight_sf: cute.CopyAtom, tma_tensor_fc1_weight_sf: cute.Tensor, tma_atom_activation_sf: cute.CopyAtom, tma_tensor_activation_sf: cute.Tensor, tma_atom_fc2_weight: cute.CopyAtom, tma_tensor_fc2_weight: cute.Tensor, tma_atom_fc1_output_as_fc2_input: cute.CopyAtom, tma_tensor_fc1_output_as_fc2_input: cute.Tensor, tma_atom_fc2_weight_sf: cute.CopyAtom, tma_tensor_fc2_weight_sf: cute.Tensor, tma_atom_fc1_output_sf_as_fc2_input: cute.CopyAtom, tma_tensor_fc1_output_sf_as_fc2_input: cute.Tensor, fc1_weight_gemm: cute.Tensor, activation_gemm: cute.Tensor, fc1_output_gemm: cute.Tensor, fc1_weight_sf_gemm: cute.Tensor, activation_sf_gemm: cute.Tensor, fc1_output_sf_gemm: cute.Tensor, fc2_weight_gemm: cute.Tensor, fc2_output: cute.Tensor, fc2_weight_sf_gemm: cute.Tensor, fc1_output_sf_gemm_for_fc2_load: cute.Tensor, topk_scores: cute.Tensor, fc1_done_counter: cute.Tensor, combine_ready_flags: Optional[cute.Tensor], fc2_block_done_counter: Optional[cute.Tensor], fc1_alpha: Optional[cute.Tensor], fc2_alpha: Optional[cute.Tensor], fc1_norm_const: Optional[cute.Tensor], sched_params: MoEFusedFc12SchedulerParams, cluster_layout_vmnk: cute.Layout, cluster_layout_sfb_vmnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout, sfa_smem_layout_staged: cute.Layout, sfb_smem_layout_staged: cute.Layout, fc1_output_smem_layout_staged: cute.ComposedLayout, token_comm_args=None, green_trace: Optional[cute.Tensor]=None, k2_ready_queue_desc: Optional[cute.Tensor]=None, k2_ready_queue_ready: Optional[cute.Tensor]=None, k2_ready_queue_state: Optional[cute.Tensor]=None):
        """Device kernel for ready-aware FC2 + packed peer token-back."""
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        sfa_smem_layout = cute.slice_(sfa_smem_layout_staged, (None, None, 0))
        sfb_smem_layout = cute.slice_(sfb_smem_layout_staged, (None, None, 0))
        fc1_tiles_per_fc2_k_tile = self.mma_tiler[2] // (self.fc1_channel_tile // 2)
        ext_fc2_spin_threshold = (
            (fc2_weight_gemm.shape[1] + self.mma_tiler[2] - 1)
            // self.mma_tiler[2]
            * fc1_tiles_per_fc2_k_tile
            * (self.fc1_channel_tile // 16)
        )
        ext = Sm120SwapABNvfp4Fc12SchedExtension(sf_vec_size=self.sf_vec_size, fc1_done_counter_ptr=fc1_done_counter.iterator, fc2_spin_threshold=ext_fc2_spin_threshold, fc1_ready_counter_ptr=self.token_comm_hook_fc1_ready_counter_ptr(token_comm_args))
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        bidx, bidy, bidz = cute.arch.block_idx()
        gdimx, gdimy, gdimz = cute.arch.grid_dim()
        cta_linear_id = bidx + gdimx * (bidy + gdimy * bidz)
        trace_role = ROLE_K2
        if cutlass.const_expr(self.green_trace_role is not None):
            trace_role = self.green_trace_role
        if cutlass.const_expr(_ps.ENABLED):
            if warp_idx == cutlass.Int32(0):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    _ps.stamp('k2d_entry' if self.green_trace_role == 2 else 'k2_entry', read_globaltimer())
        if cutlass.const_expr(green_trace is not None):
            if warp_idx == cutlass.Int32(0):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_KERNEL_ENTRY), read_globaltimer(), scope='gpu')
        mma_tile_coord_v = cutlass.Int32(0)
        is_leader_cta = True
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()
        SchedCls = sched_params.get_scheduler_type()
        SchedStorage = SchedCls.make_storage_struct(sched_params, ext, num_drain_warps=0)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 4]
            sched_storage: SchedStorage
            sA: cute.struct.Align[cute.struct.MemRange[self.smem_alloc_a_dtype, cute.cosize(a_smem_layout_staged)], 128]
            sB: cute.struct.Align[cute.struct.MemRange[self.b_dtype, cute.cosize(b_smem_layout_staged)], 128]
            sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem_layout_staged)], 128]
            sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem_layout_staged)], 128]
        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        rank_combine_last_tile = None
        if cutlass.const_expr(self.rank_local_combine):
            rank_combine_last_tile = smem.allocate_array(cutlass.Int32, 1)
        sOut = None
        if cutlass.const_expr(self.k2_staged_store):
            # (token, hidden) BF16 staging; +8 BF16 (+16B) row padding keeps
            # 16-byte row reads conflict-free and aligned for M64 (72) & M128 (136).
            sout_stride: cutlass.Constexpr[int] = self.mma_tiler[0] + 8
            sOut = smem.allocate_tensor(
                cutlass.BFloat16,
                cute.make_layout((self.mma_tiler[1], sout_stride), stride=(sout_stride, 1)),
                16,
            )
        tma_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.compute_warp_id))
        a_producer, a_consumer = pipeline.PipelineTmaAsync.create(barrier_storage=storage.ab_full_mbar_ptr.data_ptr(), num_stages=self.num_ab_stage, producer_group=tma_pipeline_producer_group, consumer_group=ab_pipeline_consumer_group, tx_count=self.num_tma_a_load_bytes, cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True).make_participants()
        b_producer, b_consumer = pipeline.PipelineTmaAsync.create(barrier_storage=storage.ab_full_mbar_ptr.data_ptr() + self.num_ab_stage * 2, num_stages=self.num_ab_stage, producer_group=tma_pipeline_producer_group, consumer_group=ab_pipeline_consumer_group, tx_count=self.num_tma_b_load_bytes, cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True).make_participants()
        num_sched_consumer_threads = 32 * len((self.tma_a_warp_id, self.tma_b_warp_id, *self.compute_warp_id))
        scheduler = SchedCls.create(sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), sched_storage=storage.sched_storage, num_consumer_threads=num_sched_consumer_threads, ext=ext)
        sched_consumer = scheduler.make_consumer()
        xhead_pf = getattr(self, "xnuma_head_pf", None)
        head_pf_smem = None
        if cutlass.const_expr(xhead_pf is not None):
            head_pf_smem = smem.allocate_array(cutlass.Int32, 256)
            if warp_idx == cutlass.Int32(0) and cute.arch.lane_idx() == cutlass.Int32(0):
                from .sm120_ptx_helpers import st_volatile_shared_i32
                st_volatile_shared_i32(head_pf_smem, cutlass.Int32(0))
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        mma_tiler_k = self.mma_tiler[2]
        k_tile_cnt_fc2 = (fc2_weight_gemm.shape[1] + mma_tiler_k - 1) // mma_tiler_k
        fc2_ready_bundle_cnt = (k_tile_cnt_fc2 + self.fc2_ready_bundle_k_tiles - 1) // self.fc2_ready_bundle_k_tiles
        if warp_idx == self.sched_warp_id:
            if cutlass.const_expr(self.enable_token_comm and self.use_warpgroup_reg_realloc):
                cute.arch.warpgroup_reg_dealloc(self.task_reg_cnt)
            queue_running = cutlass.Boolean(True)
            sched_tile_seq = cutlass.Int32(0)
            while queue_running:
                dequeue_begin = cutlass.Int64(0)
                if cutlass.const_expr(
                    self.k2_tile_trace_enabled and green_trace is not None
                ):
                    if cute.arch.lane_idx() == cutlass.Int32(0):
                        dequeue_begin = read_globaltimer()
                iket.range_push("schedule_fc2_queue_claim")
                queue_idx = cutlass.Int32(0)
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    queue_idx = cute.arch.atomic_add(
                        k2_ready_queue_state.iterator,
                        cutlass.Int32(1),
                        scope="gpu",
                    )
                queue_idx = cute.arch.shuffle_sync(
                    queue_idx, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                )
                iket.range_pop()
                iket.range_push("schedule_fc2_queue_poll")
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    spin_wait(
                        k2_ready_queue_ready.iterator + queue_idx,
                        lambda ready: ready != cutlass.Int32(0),
                        fail_sleep_cycles=500,
                    )
                cute.arch.sync_warp()
                if cutlass.const_expr(xhead_pf is not None):
                    if sched_tile_seq == cutlass.Int32(0) and cute.arch.lane_idx() == cutlass.Int32(0):
                        from .sm120_ptx_helpers import st_volatile_shared_i32
                        st_volatile_shared_i32(head_pf_smem, cutlass.Int32(1))
                cute.arch.fence_acq_rel_gpu()
                iket.range_pop()
                dequeue_end = cutlass.Int64(0)
                if cutlass.const_expr(
                    self.k2_tile_trace_enabled and green_trace is not None
                ):
                    if cute.arch.lane_idx() == cutlass.Int32(0):
                        dequeue_end = read_globaltimer()

                iket.range_push("schedule_fc2_descriptor_decode")
                expert_idx = cutlass.Int32(0)
                tile_n_idx = cutlass.Int32(0)
                cumulative_data = cutlass.Int32(0)
                cumulative_sf = cutlass.Int32(0)
                cumulative_token_block = cutlass.Int32(0)
                valid_tokens = cutlass.Int32(0)
                hidden_bundle_begin = cutlass.Int32(0)
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    desc_base = queue_idx * cutlass.Int32(7)
                    expert_idx = k2_ready_queue_desc[desc_base + cutlass.Int32(0)]
                    tile_n_idx = k2_ready_queue_desc[desc_base + cutlass.Int32(1)]
                    cumulative_data = k2_ready_queue_desc[desc_base + cutlass.Int32(2)]
                    cumulative_sf = k2_ready_queue_desc[desc_base + cutlass.Int32(3)]
                    cumulative_token_block = k2_ready_queue_desc[
                        desc_base + cutlass.Int32(4)
                    ]
                    valid_tokens = k2_ready_queue_desc[desc_base + cutlass.Int32(5)]
                    hidden_bundle_begin = k2_ready_queue_desc[
                        desc_base + cutlass.Int32(6)
                    ]
                expert_idx = cute.arch.shuffle_sync(
                    expert_idx, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                )
                tile_n_idx = cute.arch.shuffle_sync(
                    tile_n_idx, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                )
                cumulative_data = cute.arch.shuffle_sync(
                    cumulative_data, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                )
                cumulative_sf = cute.arch.shuffle_sync(
                    cumulative_sf, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                )
                cumulative_token_block = cute.arch.shuffle_sync(
                    cumulative_token_block,
                    offset=0,
                    mask=0xFFFFFFFF,
                    mask_and_clamp=31,
                )
                valid_tokens = cute.arch.shuffle_sync(
                    valid_tokens, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                )
                hidden_bundle_begin = cute.arch.shuffle_sync(
                    hidden_bundle_begin,
                    offset=0,
                    mask=0xFFFFFFFF,
                    mask_and_clamp=31,
                )
                iket.range_pop()

                if expert_idx < cutlass.Int32(0):
                    queue_running = cutlass.Boolean(False)
                else:
                    ext.prefetch_for_expert(expert_idx)
                    hidden_tiles = (
                        self.hidden + self.mma_tiler[0] - 1
                    ) // self.mma_tiler[0]
                    for bundle_tile in cutlass.range_constexpr(
                        0, self.k2_ready_queue_bundle
                    ):
                        hidden_tile = (
                            hidden_bundle_begin + cutlass.Int32(bundle_tile)
                        )
                        if hidden_tile < cutlass.Int32(hidden_tiles):
                            if cutlass.const_expr(
                                self.k2_tile_trace_enabled
                                and green_trace is not None
                            ):
                                if cute.arch.lane_idx() == cutlass.Int32(0):
                                    if (
                                        sched_tile_seq
                                        < cutlass.Int32(
                                            K2_TILE_TRACE_TILES_PER_CTA
                                        )
                                    ):
                                        tile_dequeue_begin = dequeue_end
                                        if cutlass.const_expr(bundle_tile == 0):
                                            tile_dequeue_begin = dequeue_begin
                                        record_base = k2_tile_trace_word(
                                            cta_linear_id,
                                            sched_tile_seq,
                                            cutlass.Int32(0),
                                        )
                                        cute.arch.store(
                                            green_trace.iterator
                                            + record_base
                                            + K2_TILE_FIELD_TILE_ID,
                                            pack_tile_id(
                                                expert_idx,
                                                tile_n_idx,
                                                hidden_tile,
                                            ),
                                            scope="gpu",
                                        )
                                        cute.arch.store(
                                            green_trace.iterator
                                            + record_base
                                            + K2_TILE_FIELD_DEQUEUE_BEGIN,
                                            tile_dequeue_begin,
                                            scope="gpu",
                                        )
                                        cute.arch.store(
                                            green_trace.iterator
                                            + record_base
                                            + K2_TILE_FIELD_DEQUEUE_END,
                                            dequeue_end,
                                            scope="gpu",
                                        )
                            scheduler.current_work = ext.enrich_work_tile_info(
                                ext.WorkTileInfo(
                                    expert_idx=expert_idx,
                                    tile_m_idx=hidden_tile,
                                    tile_n_idx=tile_n_idx,
                                    cumulative_data_physical_row=cumulative_data,
                                    cumulative_sf_physical_row=cumulative_sf,
                                    cumulative_token_block_count=(
                                        cumulative_token_block
                                    ),
                                    valid_tokens_in_tile=valid_tokens,
                                    phase_and_peek=cutlass.Int32(
                                        BlockPhase.Linear2
                                    ),
                                    fc1_counter_index=tile_n_idx,
                                    valid_tokens_in_cluster=valid_tokens,
                                )
                            )
                            iket.range_push("schedule_fc2_publish_work")
                            scheduler.publish_work()
                            iket.range_pop()
                            sched_tile_seq += cutlass.Int32(1)
            scheduler.current_work = ext.WorkTileInfo(
                expert_idx=cutlass.Int32(WorkTileState.DONE),
                tile_m_idx=cutlass.Int32(0),
                tile_n_idx=cutlass.Int32(0),
                cumulative_data_physical_row=cutlass.Int32(0),
                cumulative_sf_physical_row=cutlass.Int32(0),
                cumulative_token_block_count=cutlass.Int32(0),
                valid_tokens_in_tile=cutlass.Int32(0),
                phase_and_peek=cutlass.Int32(BlockPhase.None_),
                fc1_counter_index=cutlass.Int32(0),
                valid_tokens_in_cluster=cutlass.Int32(0),
            )
            scheduler.publish_work()
            scheduler.produce_tail()
        if cutlass.const_expr(self.enable_token_comm and self.use_warpgroup_reg_realloc):
            if warp_idx == self.sm120_aux_warp_id:
                cute.arch.warpgroup_reg_dealloc(self.task_reg_cnt)
        if warp_idx == self.tma_a_warp_id:
            if cutlass.const_expr(self.enable_token_comm and self.use_warpgroup_reg_realloc):
                cute.arch.warpgroup_reg_dealloc(self.task_reg_cnt)
            a_full_mcast_mask = None
            sfa_full_mcast_mask = None
            if cutlass.const_expr(self.is_a_mcast):
                a_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
                sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            sfa_cta_layout = a_cta_layout
            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            work_tile_info = sched_consumer.consume_work()
            while work_tile_info.is_valid_tile:
                iket.range_push('tma_weight_fc2')
                k_tile_cnt = k_tile_cnt_fc2
                iket.range_push('tma_weight_fc2_descriptor')
                real_a, desc_ptr_a = ext.get_gmem_tensor('a', tma_tensor_fc2_weight, work_tile_info)
                if cutlass.const_expr(UseScaleTma):
                    real_sfa, desc_ptr_sfa = ext.get_gmem_tensor('sfa', tma_tensor_fc2_weight_sf, work_tile_info)
                gA_mkl = cute.local_tile(real_a, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                tCgA = thr_mma.partition_A(gA_mkl)
                if cutlass.const_expr(UseScaleTma):
                    gSFA_mkl = cute.local_tile(real_sfa, cute.slice_(self.mma_tiler_sfa, (None, 0, None)), (None, None, None))
                    tCgSFA = thr_mma.partition_A(gSFA_mkl)
                tAsA, tAgA = cpasync.tma_partition(tma_atom_fc2_weight, block_in_cluster_coord_vmnk[2], a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_mkl, 0, 2))
                if cutlass.const_expr(UseScaleTma):
                    tAsSFA, tAgSFA = cpasync.tma_partition(tma_atom_fc2_weight_sf, block_in_cluster_coord_vmnk[2], sfa_cta_layout, cute.group_modes(sSFA, 0, 2), cute.group_modes(gSFA_mkl, 0, 2))
                    tAsSFA = cute.filter_zeros(tAsSFA)
                    tAgSFA = cute.filter_zeros(tAgSFA)
                mma_tile_m = work_tile_info.tile_m_idx
                tAgA_slice = tAgA[None, mma_tile_m, None, 0]
                if cutlass.const_expr(UseScaleTma):
                    sfa_tile_m = mma_tile_m
                    if cutlass.const_expr(self.mma_tiler_sfa[0] != self.mma_tiler[0]):
                        sfa_tile_m = mma_tile_m // cutlass.Int32(self.mma_tiler_sfa[0] // self.mma_tiler[0])
                    tAgSFA_slice = tAgSFA[None, sfa_tile_m, None, 0]
                iket.range_pop()
                # Weight L2 hint for this tile: evict_first except for the tiles
                # of a multi-token-tile expert under the grouped K1 publish
                # (hot_weight_normal_eviction).
                weight_cache_policy = cutlass.Int64(0x12F0000000000000 if self.weight_eviction_policy == "evict_first" else 0)
                if cutlass.const_expr(self.hot_weight_normal_eviction):
                    if hot_weight_tile(work_tile_info, self.mma_tiler[1]):
                        weight_cache_policy = cutlass.Int64(0)
                a_producer.reset()
                iket.range_push('tma_weight_fc2_stage_probe')
                peek_ab_empty_status = a_producer.try_acquire()
                iket.range_pop()
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    # Optional weight L2 prefetch: two 128 B lines per lane, `ahead` K tiles
                    # ahead, every second tile (compiled out when weight_prefetch_ahead=0).
                    if cutlass.const_expr(getattr(self, "weight_prefetch_ahead", 0) > 0):
                        if (k_tile % 2 == 0) and (k_tile + getattr(self, "weight_prefetch_ahead", 0) < k_tile_cnt):
                            for prefetch_half in cutlass.range_constexpr(self.mma_tiler[0] // 32):
                                prefetch_row = mma_tile_m * self.mma_tiler[0] + cute.arch.lane_idx() + prefetch_half * 32
                                if prefetch_row < fc2_weight_gemm.shape[0]:
                                    prefetch_ptr = cute.domain_offset(
                                        (prefetch_row, (k_tile + getattr(self, "weight_prefetch_ahead", 0)) * self.mma_tiler[2], work_tile_info.expert_idx),
                                        fc2_weight_gemm,
                                    ).iterator
                                    prefetch_global_l2(prefetch_ptr.toint())
                    iket.range_push('tma_weight_fc2_empty_wait')
                    handle = a_producer.acquire_and_advance(peek_ab_empty_status)
                    iket.range_pop()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        iket.range_push('tma_weight_fc2_stage_probe')
                        peek_ab_empty_status = a_producer.try_acquire()
                        iket.range_pop()
                    iket.range_push('tma_weight_fc2_issue')
                    cute.copy(tma_atom_fc2_weight, tAgA_slice[None, handle.count], tAsA[None, handle.index], tma_bar_ptr=handle.barrier, tma_desc_ptr=desc_ptr_a, mcast_mask=a_full_mcast_mask, cache_policy=weight_cache_policy)
                    if cutlass.const_expr(UseScaleTma):
                        if cutlass.const_expr(getattr(self, "max_tokens_per_rank", 0) <= 64):
                            cute.copy(tma_atom_fc2_weight_sf, tAgSFA_slice[None, handle.count], tAsSFA[None, handle.index], tma_bar_ptr=handle.barrier, tma_desc_ptr=desc_ptr_sfa, mcast_mask=sfa_full_mcast_mask, cache_policy=weight_cache_policy)
                        else:
                            cute.copy(tma_atom_fc2_weight_sf, tAgSFA_slice[None, handle.count], tAsSFA[None, handle.index], tma_bar_ptr=handle.barrier, tma_desc_ptr=desc_ptr_sfa, mcast_mask=sfa_full_mcast_mask)
                    iket.range_pop()
                iket.range_pop()
                work_tile_info = sched_consumer.consume_work()
            a_producer.tail()
        if warp_idx == self.tma_b_warp_id:
            if cutlass.const_expr(self.enable_token_comm and self.use_warpgroup_reg_realloc):
                cute.arch.warpgroup_reg_dealloc(self.task_reg_cnt)
            b_full_mcast_mask = None
            sfb_full_mcast_mask = None
            if cutlass.const_expr(self.is_b_mcast):
                b_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1)
                sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1)
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)
            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
            fc2_spin_threshold = ext_fc2_spin_threshold
            work_tile_info = sched_consumer.consume_work()
            k2_ready_wait_calls = cutlass.Int64(0)
            k2_ready_wait_ns = cutlass.Int64(0)
            while work_tile_info.is_valid_tile:
                iket.range_push('tma_token_fc2')
                # FC1 ready block holding this K2 token tile. Multiply before
                # dividing: with a K2 token tile narrower than the K1 ready
                # tile (e.g. N32 under N64) the constant ratio truncated to 0
                # and every tile of an expert waited only on the counters of
                # the expert's first ready block, so a later tile could read
                # FC1 output that K1 had not written yet.
                counter_slot = (
                    work_tile_info.cumulative_token_block_count
                    + (
                        work_tile_info.tile_n_idx
                        * cutlass.Int32(self.mma_tiler[1])
                    )
                    // cutlass.Int32(self.fc1_ready_tile_tokens)
                )
                if cutlass.const_expr(token_comm_args is None):
                    counter_ptr = fc1_done_counter.iterator + counter_slot
                    iket.range_push('tma_token_fc2_wait')
                    spin_wait(counter_ptr, lambda v: v >= fc2_spin_threshold, fail_sleep_cycles=500)
                    iket.range_pop()
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.fence_proxy('async.global')
                k_tile_cnt = k_tile_cnt_fc2
                real_b, desc_ptr_b = ext.get_gmem_tensor('b', tma_tensor_fc1_output_as_fc2_input, work_tile_info)
                if cutlass.const_expr(UseScaleTma):
                    real_sfb, desc_ptr_sfb = ext.get_gmem_tensor('sfb', tma_tensor_fc1_output_sf_as_fc2_input, work_tile_info)
                gB_nkl = cute.local_tile(real_b, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
                tCgB = thr_mma.partition_B(gB_nkl)
                if cutlass.const_expr(UseScaleTma):
                    gSFB_nkl = cute.local_tile(real_sfb, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))
                    tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
                tBsB, tBgB = cpasync.tma_partition(tma_atom_fc1_output_as_fc2_input, block_in_cluster_coord_vmnk[1], b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nkl, 0, 2))
                if cutlass.const_expr(UseScaleTma):
                    tBsSFB, tBgSFB = cpasync.tma_partition(tma_atom_fc1_output_sf_as_fc2_input, block_in_cluster_coord_sfb_vmnk[1], sfb_cta_layout, cute.group_modes(sSFB, 0, 2), cute.group_modes(gSFB_nkl, 0, 2))
                    tBsSFB = cute.filter_zeros(tBsSFB)
                    tBgSFB = cute.filter_zeros(tBgSFB)
                tBgB_slice = tBgB[None, work_tile_info.tile_n_idx, None, 0]
                if cutlass.const_expr(UseScaleTma):
                    sfb_tile_n_idx = work_tile_info.tile_n_idx
                    if cutlass.const_expr(self.mma_tiler[1] < 128):
                        sfb_tile_n_idx = work_tile_info.tile_n_idx // cutlass.Int32(128 // self.mma_tiler[1])
                    tBgSFB_slice = tBgSFB[None, sfb_tile_n_idx, None, 0]
                b_producer.reset()
                peek_ab_empty_status = b_producer.try_acquire()
                iket.range_push('tma_token_fc2_issue')
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    if cutlass.const_expr(token_comm_args is not None):
                        if k_tile % cutlass.Int32(self.fc2_ready_bundle_k_tiles) == cutlass.Int32(0):
                            ready_wait_start = cutlass.Int64(0)
                            if cutlass.const_expr(green_trace is not None):
                                if cute.arch.lane_idx() == cutlass.Int32(0):
                                    ready_wait_start = read_globaltimer()
                                    k2_ready_wait_calls += cutlass.Int64(1)
                            iket.range_push('tma_token_fc2_bundle_wait')
                            if cutlass.const_expr(self.fc2_ready_wait_enabled):
                                bundle_idx = k_tile // cutlass.Int32(self.fc2_ready_bundle_k_tiles)
                                bundle_begin = bundle_idx * cutlass.Int32(self.fc2_ready_bundle_k_tiles)
                                bundle_k_tiles = cutlass.min(cutlass.Int32(self.fc2_ready_bundle_k_tiles), k_tile_cnt_fc2 - bundle_begin)
                                producer_tiles_in_ready_block = (
                                    work_tile_info.valid_tokens_in_tile
                                    + cutlass.Int32(
                                        self.fc1_ready_tile_tokens - 1
                                    )
                                ) // cutlass.Int32(
                                    self.fc1_ready_tile_tokens
                                )
                                if cute.arch.lane_idx() == cutlass.Int32(0):
                                    spin_wait_i32_ge_inline(
                                        fc1_done_counter.iterator
                                        + counter_slot
                                        * fc2_ready_bundle_cnt
                                        + bundle_idx,
                                        bundle_k_tiles
                                        * cutlass.Int32(
                                            fc1_tiles_per_fc2_k_tile
                                        )
                                        * producer_tiles_in_ready_block,
                                        fail_sleep_cycles=500,
                                    )
                                cute.arch.sync_warp()
                            iket.range_pop()
                            if cutlass.const_expr(green_trace is not None):
                                if cute.arch.lane_idx() == cutlass.Int32(0):
                                    k2_ready_wait_ns += read_globaltimer() - ready_wait_start
                            cute.arch.fence_acq_rel_gpu()
                            cute.arch.fence_proxy('async.global')
                    handle = b_producer.acquire_and_advance(peek_ab_empty_status)
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_empty_status = b_producer.try_acquire()
                    cute.copy(tma_atom_fc1_output_as_fc2_input, tBgB_slice[None, handle.count], tBsB[None, handle.index], tma_bar_ptr=handle.barrier, tma_desc_ptr=desc_ptr_b, mcast_mask=b_full_mcast_mask, cache_policy=cutlass.Int64(0x14F0000000000000 if self.activation_eviction_policy == "evict_last" else 0))
                    if cutlass.const_expr(UseScaleTma):
                        cute.copy(tma_atom_fc1_output_sf_as_fc2_input, tBgSFB_slice[None, handle.count], tBsSFB[None, handle.index], tma_bar_ptr=handle.barrier, tma_desc_ptr=desc_ptr_sfb, mcast_mask=sfb_full_mcast_mask)
                iket.range_pop()
                iket.range_pop()
                work_tile_info = sched_consumer.consume_work()
            if cutlass.const_expr(green_trace is not None):
                if cute.arch.lane_idx() == cutlass.Int32(0):
                    cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_READY_WAIT_CALLS), k2_ready_wait_calls, scope='gpu')
                    cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_READY_WAIT_NS), k2_ready_wait_ns, scope='gpu')
            b_producer.tail()
        if warp_idx < len(self.compute_warp_id):
            if cutlass.const_expr(self.enable_token_comm and self.use_warpgroup_reg_realloc):
                cute.arch.warpgroup_reg_alloc(self.epi_reg_cnt)
            compute_warp = warp_idx
            compute_m_warp = compute_warp
            # K2 dual-N64 compute groups (mainloop_opt bit 8): warps 0-3 and
            # 4-7 own token halves 0-63 / 64-127 of the N128 tile and share its
            # A/B SMEM stages; two compute warps per SMSP.
            k2_dual = self.k2_dual_n64
            compute_n = 64 if k2_dual else self.mma_tiler[1]
            n_half = cutlass.Int32(0)
            if cutlass.const_expr(k2_dual):
                compute_m_warp = compute_warp % cutlass.Int32(4)
                n_half = compute_warp // cutlass.Int32(4)
            half_token_base = n_half * cutlass.Int32(64)
            lane_idx = cute.arch.lane_idx()
            lane_g = lane_idx >> cutlass.Int32(2)
            lane_t = lane_idx & cutlass.Int32(3)
            n_groups = compute_n // MMA_N
            rFc2Store = cute.make_rmem_tensor((8,), self.fc2_output_dtype)
            rFc2StoreI32 = cute.recast_tensor(rFc2Store, cutlass.Int32)
            if cutlass.const_expr(compute_n < 128):
                rSFBCompact = cute.make_rmem_tensor(
                    (n_groups * 8,), self.sf_dtype
                )
                rSFBCompactI32 = cute.recast_tensor(
                    rSFBCompact, cutlass.Int32
                )
            mma_tidx = tidx
            if cutlass.const_expr(k2_dual):
                mma_tidx = tidx % cutlass.Int32(128)
            compute_tiled_mma = tiled_mma
            thr_mma = compute_tiled_mma.get_slice(mma_tidx)
            tCsA = thr_mma.partition_A(sA)
            sB_compute = sB
            if cutlass.const_expr(k2_dual):
                sB_compute = cute.group_modes(
                    cute.local_tile(sB, (64, None, None), (n_half, 0, None)),
                    2,
                    4,
                )
            sSFB_compute = sSFB
            tCsB = thr_mma.partition_B(sB_compute)
            tCrA = compute_tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = compute_tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            sfa_warp_idx = mma_tidx // cutlass.Int32(32)
            sfa_lane_idx = mma_tidx % cutlass.Int32(32)
            sfa_lane_row = (
                sfa_warp_idx * cutlass.Int32(16)
                + sfa_lane_idx // cutlass.Int32(4)
                + (sfa_lane_idx % cutlass.Int32(2)) * cutlass.Int32(8)
            )
            sfa_lane_byte_base = (
                (sfa_lane_row % cutlass.Int32(32)) * cutlass.Int32(16)
                + (sfa_lane_row // cutlass.Int32(32)) * cutlass.Int32(4)
            )
            tCrSFB = partition_fragment_sfb_for_sm120_mma(
                compute_tiled_mma, sSFB_compute[None, None, 0], mma_tidx
            )
            atom_copy_ldmatrix_A = make_sm120_ldmatrix_atom(
                self.a_dtype,
                transpose=self.a_layout.is_m_major_a(),
                mixed_mode=self.mixed_mode,
            )
            atom_copy_ldmatrix_B = make_sm120_ldmatrix_atom(self.b_dtype, transpose=self.b_layout.is_n_major_b())
            smem_tiled_copy_A = cute.make_tiled_copy_A(
                atom_copy_ldmatrix_A, compute_tiled_mma
            )
            smem_tiled_copy_B = cute.make_tiled_copy_B(
                atom_copy_ldmatrix_B, compute_tiled_mma
            )
            atom_copy_scale = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.sf_dtype)
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_scale,
                get_layout_sfb_tv(compute_tiled_mma),
                (
                    cute.size(compute_tiled_mma.permutation_mnk[1]),
                    cute.size(compute_tiled_mma.permutation_mnk[2]),
                ),
            )
            thr_copy_ldmatrix_A = smem_tiled_copy_A.get_slice(mma_tidx)
            thr_copy_ldmatrix_B = smem_tiled_copy_B.get_slice(mma_tidx)
            tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
            tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB_compute)
            tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
            tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)
            thr_copy_SFB = smem_tiled_copy_SFB.get_slice(mma_tidx)
            tCsSFB_copy_view = thr_copy_SFB.partition_S(sSFB_compute)
            tCrSFB_copy_view = thr_copy_SFB.retile(tCrSFB)
            acc_shape = compute_tiled_mma.partition_shape_C(
                (self.mma_tiler[0], compute_n)
            )
            if cutlass.const_expr(xhead_pf is not None):
                from .k2_head_prefetch import run_k2_head_prefetch
                run_k2_head_prefetch(
                    xhead_pf,
                    head_pf_smem,
                    cta_linear_id,
                    gdimx * gdimy * gdimz,
                    compute_warp,
                    lane_idx,
                    len(self.compute_warp_id),
                    self.epilog_sync_bar_id,
                )
            work_tile_info = sched_consumer.consume_work()
            fc2_detail_tiles_seen = cutlass.Int32(0)
            green_trace_seen_work = cutlass.Int32(0)
            k2_trace_tile_count = cutlass.Int64(0)
            k2_trace_first_tile_id = cutlass.Int64(0)
            k2_trace_last_tile_id = cutlass.Int64(0)
            k2_trace_tma_a_wait_calls = cutlass.Int64(0)
            k2_trace_tma_a_wait_ns = cutlass.Int64(0)
            k2_trace_tma_a_timed_calls = cutlass.Int64(0)
            k2_trace_tma_b_wait_calls = cutlass.Int64(0)
            k2_trace_tma_b_wait_ns = cutlass.Int64(0)
            k2_trace_tma_b_timed_calls = cutlass.Int64(0)
            k2_trace_mainloop_ns = cutlass.Int64(0)
            k2_trace_store_ns = cutlass.Int64(0)
            compute_tile_seq = cutlass.Int32(0)
            xprog_expert = cutlass.Int32(-1)
            xprog_tokens = cutlass.Int32(0)
            while work_tile_info.is_valid_tile:
                tile_begin = cutlass.Int64(0)
                tile_tma_a_wait_ns = cutlass.Int64(0)
                tile_tma_b_wait_ns = cutlass.Int64(0)
                tile_ldsm_qmma_ns = cutlass.Int64(0)
                tile_bf16_pack_ns = cutlass.Int64(0)
                tile_peer_store_ns = cutlass.Int64(0)
                if cutlass.const_expr(
                    self.k2_tile_trace_enabled and green_trace is not None
                ):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            tile_begin = read_globaltimer()
                            if (
                                compute_tile_seq
                                < cutlass.Int32(K2_TILE_TRACE_TILES_PER_CTA)
                            ):
                                tile_record_base = k2_tile_trace_word(
                                    cta_linear_id,
                                    compute_tile_seq,
                                    cutlass.Int32(0),
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_TILE_ID,
                                    pack_tile_id(
                                        work_tile_info.expert_idx,
                                        work_tile_info.tile_n_idx,
                                        work_tile_info.tile_m_idx,
                                    ),
                                    scope="gpu",
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_TILE_BEGIN,
                                    tile_begin,
                                    scope="gpu",
                                )
                if cutlass.const_expr(_ps.ENABLED):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            _ps.stamp('k2_first_tile', read_globaltimer())
                if cutlass.const_expr(green_trace is not None):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            if green_trace_seen_work == cutlass.Int32(0):
                                cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_FIRST_WORK), read_globaltimer(), scope='gpu')
                                green_trace_seen_work = cutlass.Int32(1)
                k_tile_cnt = k_tile_cnt_fc2
                iket.range_push('sm120_fc2_tile')
                iket.range_push('sm120_fc2_mainloop')
                if cutlass.const_expr(green_trace is not None):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            packed_tile_id = pack_tile_id(work_tile_info.expert_idx, work_tile_info.tile_n_idx, work_tile_info.tile_m_idx)
                            if k2_trace_tile_count == cutlass.Int64(0):
                                k2_trace_first_tile_id = packed_tile_id
                            k2_trace_last_tile_id = packed_tile_id
                            k2_trace_tile_count += cutlass.Int64(1)
                trace_compute_detail = cutlass.Int32(0)
                trace_all_k_detail = cutlass.Int32(0)
                if bidx == cutlass.Int32(0):
                    if fc2_detail_tiles_seen == cutlass.Int32(0):
                        trace_compute_detail = cutlass.Int32(1)
                    if bidz == cutlass.Int32(0) and fc2_detail_tiles_seen < cutlass.Int32(4):
                        trace_compute_detail = cutlass.Int32(1)
                        trace_all_k_detail = cutlass.Int32(1)
                k2_trace_mainloop_start = cutlass.Int64(0)
                if cutlass.const_expr(green_trace is not None):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            k2_trace_mainloop_start = read_globaltimer()
                if cutlass.const_expr(self.compact_token_rows and self.mma_tiler[1] == 128 and not self.k2_dual_n64):
                    _compact_bucket = cutlass.Int32(2)
                    if work_tile_info.valid_tokens_in_tile <= cutlass.Int32(32):
                        _compact_bucket = cutlass.Int32(0)
                    elif work_tile_info.valid_tokens_in_tile <= cutlass.Int32(64):
                        _compact_bucket = cutlass.Int32(1)
                    for _cb_idx in cutlass.range_constexpr(0, 3):
                        if _compact_bucket == cutlass.Int32(_cb_idx):
                            accumulators = cute.make_rmem_tensor(
                                compute_tiled_mma.partition_shape_C((self.mma_tiler[0], 32 if _cb_idx == 0 else 64))
                                if _cb_idx < 2 else acc_shape,
                                self.acc_dtype,
                            )
                            accumulators.fill(0.0)
                            a_consumer.reset()
                            b_consumer.reset()
                            peek_a_full_status = cutlass.Boolean(1)
                            peek_b_full_status = cutlass.Boolean(1)
                            if k_tile_cnt > 0:
                                peek_a_full_status = a_consumer.try_wait()
                                peek_b_full_status = b_consumer.try_wait()
                            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                                trace_k_detail = cutlass.Int32(0)
                                if trace_compute_detail != cutlass.Int32(0):
                                    if trace_all_k_detail != cutlass.Int32(0):
                                        trace_k_detail = cutlass.Int32(1)
                                    if k_tile < cutlass.Int32(2):
                                        trace_k_detail = cutlass.Int32(1)
                                    if k_tile == cutlass.Int32(11):
                                        trace_k_detail = cutlass.Int32(1)
                                    if k_tile == cutlass.Int32(12):
                                        trace_k_detail = cutlass.Int32(1)
                                    if k_tile == cutlass.Int32(23):
                                        trace_k_detail = cutlass.Int32(1)
                                    if k_tile == cutlass.Int32(24):
                                        trace_k_detail = cutlass.Int32(1)
                                    if k_tile + cutlass.Int32(2) >= k_tile_cnt:
                                        trace_k_detail = cutlass.Int32(1)
                                if trace_k_detail != cutlass.Int32(0):
                                    iket.range_push('sm120_fc2_wait_a')
                                k2_trace_a_wait_start = cutlass.Int64(0)
                                k2_trace_a_wait_active = cutlass.Boolean(0)
                                tile_a_wait_start = cutlass.Int64(0)
                                if cutlass.const_expr(
                                    self.k2_tile_trace_enabled and green_trace is not None
                                ):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            tile_a_wait_start = read_globaltimer()
                                if cutlass.const_expr(green_trace is not None):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            if peek_a_full_status == cutlass.Boolean(0):
                                                k2_trace_tma_a_wait_calls += cutlass.Int64(1)
                                                if (k_tile + fc2_detail_tiles_seen + cta_linear_id) % cutlass.Int32(TRACE_TMA_WAIT_SAMPLE_STRIDE) == cutlass.Int32(0):
                                                    k2_trace_a_wait_start = read_globaltimer()
                                                    k2_trace_a_wait_active = cutlass.Boolean(1)
                                                    k2_trace_tma_a_timed_calls += cutlass.Int64(1)
                                handle_a = a_consumer.wait_and_advance(peek_a_full_status)
                                if cutlass.const_expr(
                                    self.k2_tile_trace_enabled and green_trace is not None
                                ):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            tile_tma_a_wait_ns += (
                                                read_globaltimer() - tile_a_wait_start
                                            )
                                if cutlass.const_expr(green_trace is not None):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            if k2_trace_a_wait_active:
                                                k2_trace_tma_a_wait_ns += read_globaltimer() - k2_trace_a_wait_start
                                if trace_k_detail != cutlass.Int32(0):
                                    iket.range_pop()
                                    iket.range_push('sm120_fc2_wait_b')
                                k2_trace_b_wait_start = cutlass.Int64(0)
                                k2_trace_b_wait_active = cutlass.Boolean(0)
                                tile_b_wait_start = cutlass.Int64(0)
                                if cutlass.const_expr(
                                    self.k2_tile_trace_enabled and green_trace is not None
                                ):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            tile_b_wait_start = read_globaltimer()
                                if cutlass.const_expr(green_trace is not None):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            if peek_b_full_status == cutlass.Boolean(0):
                                                k2_trace_tma_b_wait_calls += cutlass.Int64(1)
                                                if (k_tile + fc2_detail_tiles_seen + cta_linear_id) % cutlass.Int32(TRACE_TMA_WAIT_SAMPLE_STRIDE) == cutlass.Int32(0):
                                                    k2_trace_b_wait_start = read_globaltimer()
                                                    k2_trace_b_wait_active = cutlass.Boolean(1)
                                                    k2_trace_tma_b_timed_calls += cutlass.Int64(1)
                                handle_b = b_consumer.wait_and_advance(peek_b_full_status)
                                if cutlass.const_expr(
                                    self.k2_tile_trace_enabled and green_trace is not None
                                ):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            tile_tma_b_wait_ns += (
                                                read_globaltimer() - tile_b_wait_start
                                            )
                                if cutlass.const_expr(green_trace is not None):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            if k2_trace_b_wait_active:
                                                k2_trace_tma_b_wait_ns += read_globaltimer() - k2_trace_b_wait_start
                                if trace_k_detail != cutlass.Int32(0):
                                    iket.range_pop()
                                peek_a_full_status = cutlass.Boolean(1)
                                peek_b_full_status = cutlass.Boolean(1)
                                if handle_a.count + 1 < k_tile_cnt:
                                    peek_a_full_status = a_consumer.try_wait()
                                if handle_b.count + 1 < k_tile_cnt:
                                    peek_b_full_status = b_consumer.try_wait()
                                tCsA_p = tCsA_copy_view[None, None, None, handle_a.index]
                                tCsB_p = tCsB_copy_view[None, None, None, handle_b.index]
                                tCsSFB_p = tCsSFB_copy_view[None, None, None, handle_b.index]
                                sfa_m_group = work_tile_info.tile_m_idx % cutlass.Int32(self.mma_tiler_sfa[0] // self.mma_tiler[0])
                                sfa_stage_byte_offset = (
                                    sfa_lane_byte_base
                                    + sfa_m_group * cutlass.Int32(8)
                                    + handle_a.index * cutlass.Int32(cute.cosize(sfa_smem_layout))
                                )
                                sfa_word_k0 = lds_b32_raw(sSFA.iterator + sfa_stage_byte_offset)
                                sfa_word_k1 = lds_b32_raw(
                                    sSFA.iterator + sfa_stage_byte_offset + cutlass.Int32(512)
                                )
                                tile_compute_start = cutlass.Int64(0)
                                if cutlass.const_expr(
                                    self.k2_tile_trace_enabled and green_trace is not None
                                ):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            tile_compute_start = read_globaltimer()
                                cute.copy(smem_tiled_copy_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
                                if cutlass.const_expr(_cb_idx < 2):
                                    for row_copy in cutlass.range_constexpr(0, 1 if _cb_idx == 0 else 2):
                                        cute.copy(smem_tiled_copy_B, tCsB_p[None, row_copy, 0], tCrB_copy_view[None, row_copy, 0])
                                else:
                                    cute.copy(smem_tiled_copy_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
                                if cutlass.const_expr(self.mma_tiler[1] < 128):
                                    sfb_tiles_per_tma = 128 // self.mma_tiler[1]
                                    sfb_tile_slot = (
                                        work_tile_info.tile_n_idx
                                        % cutlass.Int32(sfb_tiles_per_tma)
                                    )
                                    sfb_stage_byte_offset = (
                                        handle_b.index
                                        * cutlass.Int32(cute.cosize(sfb_smem_layout))
                                    )
                                    for ng in cutlass.range_constexpr(0, 4 if _cb_idx == 0 else (8 if _cb_idx == 1 else n_groups)):
                                        lane_scale_row = (
                                            sfb_tile_slot
                                            * cutlass.Int32(self.mma_tiler[1])
                                            + cutlass.Int32(ng * MMA_N)
                                            + lane_idx // cutlass.Int32(4)
                                        )
                                        sfb_lane_byte_base = (
                                            (lane_scale_row % cutlass.Int32(32))
                                            * cutlass.Int32(16)
                                            + (lane_scale_row // cutlass.Int32(32))
                                            * cutlass.Int32(4)
                                            + sfb_stage_byte_offset
                                        )
                                        rSFBCompactI32[ng * 2] = lds_b32_raw(
                                            sSFB.iterator + sfb_lane_byte_base
                                        )
                                        rSFBCompactI32[ng * 2 + 1] = lds_b32_raw(
                                            sSFB.iterator
                                            + sfb_lane_byte_base
                                            + cutlass.Int32(512)
                                        )
                                else:
                                    tCsSFB_p_filtered = cute.filter_zeros(tCsSFB_p)
                                    tCrSFB_copy_view_filtered = cute.filter_zeros(
                                        tCrSFB_copy_view
                                    )
                                    cute.copy(
                                        smem_tiled_copy_SFB,
                                        tCsSFB_p_filtered[None, None, 0],
                                        tCrSFB_copy_view_filtered[None, 0, None, 0],
                                    )
                                if trace_k_detail != cutlass.Int32(0):
                                    iket.range_push('sm120_fc2_k128_compute')
                                for k_inner_mma in cutlass.range_constexpr(0, 2):
                                    if cutlass.const_expr(k_inner_mma + 1 < 2):
                                        k_inner_next = k_inner_mma + 1
                                        cute.copy(smem_tiled_copy_A, tCsA_p[None, None, k_inner_next], tCrA_copy_view[None, None, k_inner_next])
                                        for row_copy in cutlass.range_constexpr(0, 1):
                                            cute.copy(smem_tiled_copy_B, tCsB_p[None, row_copy, k_inner_next], tCrB_copy_view[None, row_copy, k_inner_next])
                                        if cutlass.const_expr(self.mma_tiler[1] == 128):
                                            cute.copy(
                                                smem_tiled_copy_SFB,
                                                tCsSFB_p_filtered[
                                                    None, None, k_inner_next
                                                ],
                                                tCrSFB_copy_view_filtered[
                                                    None, 0, None, k_inner_next
                                                ],
                                            )
                                    for ng in cutlass.range_constexpr(0, 4 if _cb_idx == 0 else (8 if _cb_idx == 1 else n_groups)):
                                        if cutlass.const_expr(self.mma_tiler[1] < 128):
                                            issue_m64n8k64_nvfp4_packed_sf(
                                                compute_tiled_mma,
                                                accumulators[None, None, ng],
                                                tCrA,
                                                tCrB,
                                                sfa_word_k0 if cutlass.const_expr(k_inner_mma == 0) else sfa_word_k1,
                                                rSFBCompactI32,
                                                n_group=ng,
                                                active_n_groups=4 if _cb_idx == 0 else (8 if _cb_idx == 1 else n_groups),
                                                k_inner=k_inner_mma,
                                                a_dtype=self.a_dtype,
                                                b_dtype=self.b_dtype,
                                                sf_dtype=self.sf_dtype,
                                            )
                                        else:
                                            issue_m64n8k64_nvfp4_packed_sfa(
                                                compute_tiled_mma,
                                                accumulators[None, None, ng],
                                                tCrA,
                                                tCrB,
                                                sfa_word_k0 if cutlass.const_expr(k_inner_mma == 0) else sfa_word_k1,
                                                tCrSFB,
                                                n_group=ng,
                                                active_n_groups=4 if _cb_idx == 0 else (8 if _cb_idx == 1 else n_groups),
                                                k_inner=k_inner_mma,
                                                a_dtype=self.a_dtype,
                                                b_dtype=self.b_dtype,
                                                sf_dtype=self.sf_dtype,
                                            )
                                if cutlass.const_expr(
                                    self.k2_tile_trace_enabled and green_trace is not None
                                ):
                                    if compute_warp == cutlass.Int32(0):
                                        if lane_idx == cutlass.Int32(0):
                                            tile_ldsm_qmma_ns += (
                                                read_globaltimer() - tile_compute_start
                                            )
                                if trace_k_detail != cutlass.Int32(0):
                                    iket.range_pop()
                                # The A/B stages are refilled by TMA (async proxy) once released; order
                                # this warp's ldmatrix/ld.shared reads (generic proxy) before the release,
                                # or a fast (L2-prefetched) refill can overwrite rows still being read.
                                cute.arch.fence_view_async_shared()
                                handle_a.release()
                                handle_b.release()
                            if cutlass.const_expr(green_trace is not None):
                                if compute_warp == cutlass.Int32(0):
                                    if lane_idx == cutlass.Int32(0):
                                        k2_trace_mainloop_ns += read_globaltimer() - k2_trace_mainloop_start
                            iket.range_pop()
                            iket.range_push('sm120_fc2_store')
                            k2_trace_store_start = cutlass.Int64(0)
                            if cutlass.const_expr(green_trace is not None):
                                if compute_warp == cutlass.Int32(0):
                                    if lane_idx == cutlass.Int32(0):
                                        k2_trace_store_start = read_globaltimer()
                            hidden_base = work_tile_info.tile_m_idx * cutlass.Int32(self.mma_tiler[0])
                            tile_token_base = work_tile_info.tile_n_idx * cutlass.Int32(self.mma_tiler[1])
                            fc2_alpha_value = cutlass.Float32(1.0)
                            if cutlass.const_expr(fc2_alpha is not None):
                                fc2_alpha_value = ldg_f32_raw(
                                    fc2_alpha.iterator.toint()
                                    + cutlass.Int64(work_tile_info.expert_idx)
                                    * cutlass.Int64(4)
                                )
                            for ng in cutlass.range_constexpr(0, 4 if _cb_idx == 0 else (8 if _cb_idx == 1 else n_groups)):
                                acc = accumulators[None, None, ng]
                                scaled_acc0 = acc[0] * fc2_alpha_value
                                scaled_acc1 = acc[1] * fc2_alpha_value
                                scaled_acc2 = acc[2] * fc2_alpha_value
                                scaled_acc3 = acc[3] * fc2_alpha_value
                                token0 = cutlass.Int32(ng * MMA_N) + lane_t * cutlass.Int32(2)
                                token1 = token0 + cutlass.Int32(1)
                                valid_token0 = token0
                                valid_token1 = token1
                                hidden0 = (
                                    hidden_base
                                    + compute_m_warp * cutlass.Int32(16)
                                    + lane_g
                                )
                                hidden1 = hidden0 + cutlass.Int32(8)
                                if cutlass.const_expr(self.k2_staged_store):
                                    # mainloop_opt bit 32: stage (token, hidden) BF16 in SMEM;
                                    # _k2_staged_store_rows writes whole token rows.
                                    staged_h0 = compute_m_warp * cutlass.Int32(16) + lane_g
                                    staged_h1 = staged_h0 + cutlass.Int32(8)
                                    sOut[token0, staged_h0] = scaled_acc0.to(cutlass.BFloat16)
                                    sOut[token0, staged_h1] = scaled_acc2.to(cutlass.BFloat16)
                                    sOut[token1, staged_h0] = scaled_acc1.to(cutlass.BFloat16)
                                    sOut[token1, staged_h1] = scaled_acc3.to(cutlass.BFloat16)
                                else:
                                    pool_token0 = work_tile_info.cumulative_data_physical_row + tile_token_base + token0
                                    pool_token1 = work_tile_info.cumulative_data_physical_row + tile_token_base + token1
                                    tile_pack_start = cutlass.Int64(0)
                                    if cutlass.const_expr(
                                        self.k2_tile_trace_enabled and green_trace is not None
                                    ):
                                        if compute_warp == cutlass.Int32(0):
                                            if lane_idx == cutlass.Int32(0):
                                                tile_pack_start = read_globaltimer()
                                    iket.range_push('sm120_fc2_store_bf16_pack')
                                    if cutlass.const_expr(self.fc2_packed_store):
                                        partner_lane = lane_idx ^ cutlass.Int32(4)
                                        rFc2Store[0] = scaled_acc0.to(self.fc2_output_dtype)
                                        rFc2Store[1] = cute.arch.shuffle_sync(scaled_acc0, partner_lane).to(self.fc2_output_dtype)
                                        rFc2Store[2] = scaled_acc2.to(self.fc2_output_dtype)
                                        rFc2Store[3] = cute.arch.shuffle_sync(scaled_acc2, partner_lane).to(self.fc2_output_dtype)
                                        rFc2Store[4] = scaled_acc1.to(self.fc2_output_dtype)
                                        rFc2Store[5] = cute.arch.shuffle_sync(scaled_acc1, partner_lane).to(self.fc2_output_dtype)
                                        rFc2Store[6] = scaled_acc3.to(self.fc2_output_dtype)
                                        rFc2Store[7] = cute.arch.shuffle_sync(scaled_acc3, partner_lane).to(self.fc2_output_dtype)
                                    iket.range_pop()
                                    if cutlass.const_expr(
                                        self.k2_tile_trace_enabled and green_trace is not None
                                    ):
                                        if compute_warp == cutlass.Int32(0):
                                            if lane_idx == cutlass.Int32(0):
                                                tile_bf16_pack_ns += (
                                                    read_globaltimer() - tile_pack_start
                                                )
                                    tile_peer_store_start = cutlass.Int64(0)
                                    if cutlass.const_expr(
                                        self.k2_tile_trace_enabled and green_trace is not None
                                    ):
                                        if compute_warp == cutlass.Int32(0):
                                            if lane_idx == cutlass.Int32(0):
                                                tile_peer_store_start = read_globaltimer()
                                    if valid_token0 < work_tile_info.valid_tokens_in_tile:
                                        fc2_store_token0 = pool_token0
                                        if cutlass.const_expr(
                                            self.rank_local_combine
                                            and self.pool_token_capacity * self.hidden >= (1 << 31)
                                        ):
                                            fc2_store_token0 = cutlass.Int64(pool_token0)
                                        if cutlass.const_expr(self.ibgda_k2_direct_staging):
                                            fc2_store_token0 = cutlass.Int64(
                                                token_comm_args.combine_sf[
                                                    cutlass.Int32(self.ibgda_direct_stage_map_offset_i32) + pool_token0
                                                ]
                                            )
                                        if cutlass.const_expr(self.fc2_packed_store):
                                            if lane_g & cutlass.Int32(1) == cutlass.Int32(0):
                                                iket.range_push('sm120_fc2_store_metadata_address')
                                                if cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                                    md0 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                                    local_row0 = cute.slice_(fc2_output, (md0.src_token, md0.src_topk, None))
                                                    row0_ptr = token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row0.iterator, md0.src_rank)
                                                    h0_off, h1_off = hidden0, hidden1
                                                elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                                    alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                                    row0_addr = cutlass.Int64(0)
                                                    h0_off = hidden0
                                                    h1_off = hidden1
                                                    if hidden_base < alias_h:
                                                        row0_addr = token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(self.rlc_alias_hidden_elems * 2)
                                                    else:
                                                        row0_addr = fc2_output.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(self.rlc_hi_hidden * 2)
                                                        h0_off = hidden0 - alias_h
                                                        h1_off = hidden1 - alias_h
                                                    row0_ptr = cute.make_ptr(self.fc2_output_dtype, row0_addr, cute.AddressSpace.gmem, assumed_align=16)
                                                else:
                                                    row0_ptr = cute.slice_(fc2_output, (fc2_store_token0, 0, None)).iterator
                                                    h0_off, h1_off = hidden0, hidden1
                                                row0_hidden0 = (row0_ptr + h0_off).align(4)
                                                row0_hidden1 = (row0_ptr + h1_off).align(4)
                                                row0_i32_0 = cute.make_tensor(cute.recast_ptr(row0_hidden0, dtype=cutlass.Int32), cute.make_layout(1))
                                                row0_i32_1 = cute.make_tensor(cute.recast_ptr(row0_hidden1, dtype=cutlass.Int32), cute.make_layout(1))
                                                iket.range_pop()
                                                iket.range_push('sm120_fc2_store_stg_issue')
                                                row0_i32_0[0] = rFc2StoreI32[0]
                                                row0_i32_1[0] = rFc2StoreI32[1]
                                                iket.range_pop()
                                        elif cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                            iket.range_push('sm120_fc2_store_metadata_address')
                                            md0 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                            local_row0 = cute.slice_(fc2_output, (md0.src_token, md0.src_topk, None))
                                            peer_row0 = cute.make_tensor(token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row0.iterator, md0.src_rank), local_row0.layout)
                                            iket.range_pop()
                                            iket.range_push('sm120_fc2_store_stg_issue')
                                            peer_row0[hidden0] = scaled_acc0.to(self.fc2_output_dtype)
                                            peer_row0[hidden1] = scaled_acc2.to(self.fc2_output_dtype)
                                            iket.range_pop()
                                        elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                            iket.range_push('sm120_fc2_store_metadata_address')
                                            iket.range_pop()
                                            iket.range_push('sm120_fc2_store_stg_issue')
                                            alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                            if hidden_base < alias_h:
                                                lo_row0 = cute.make_tensor(
                                                    cute.make_ptr(self.fc2_output_dtype, token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(self.rlc_alias_hidden_elems * 2), cute.AddressSpace.gmem, assumed_align=16),
                                                    cute.make_layout(self.rlc_alias_hidden_elems),
                                                )
                                                lo_row0[hidden0] = scaled_acc0.to(self.fc2_output_dtype)
                                                lo_row0[hidden1] = scaled_acc2.to(self.fc2_output_dtype)
                                            else:
                                                fc2_output[fc2_store_token0, 0, hidden0 - alias_h] = scaled_acc0.to(self.fc2_output_dtype)
                                                fc2_output[fc2_store_token0, 0, hidden1 - alias_h] = scaled_acc2.to(self.fc2_output_dtype)
                                            iket.range_pop()
                                        else:
                                            iket.range_push('sm120_fc2_store_metadata_address')
                                            iket.range_pop()
                                            iket.range_push('sm120_fc2_store_stg_issue')
                                            fc2_output[fc2_store_token0, 0, hidden0] = scaled_acc0.to(self.fc2_output_dtype)
                                            fc2_output[fc2_store_token0, 0, hidden1] = scaled_acc2.to(self.fc2_output_dtype)
                                            iket.range_pop()
                                    if valid_token1 < work_tile_info.valid_tokens_in_tile:
                                        fc2_store_token1 = pool_token1
                                        if cutlass.const_expr(
                                            self.rank_local_combine
                                            and self.pool_token_capacity * self.hidden >= (1 << 31)
                                        ):
                                            fc2_store_token1 = cutlass.Int64(pool_token1)
                                        if cutlass.const_expr(self.ibgda_k2_direct_staging):
                                            fc2_store_token1 = cutlass.Int64(
                                                token_comm_args.combine_sf[
                                                    cutlass.Int32(self.ibgda_direct_stage_map_offset_i32) + pool_token1
                                                ]
                                            )
                                        if cutlass.const_expr(self.fc2_packed_store):
                                            if lane_g & cutlass.Int32(1) == cutlass.Int32(0):
                                                iket.range_push('sm120_fc2_store_metadata_address')
                                                if cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                                    md1 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                                    local_row1 = cute.slice_(fc2_output, (md1.src_token, md1.src_topk, None))
                                                    row1_ptr = token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row1.iterator, md1.src_rank)
                                                    h0_off, h1_off = hidden0, hidden1
                                                elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                                    alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                                    row1_addr = cutlass.Int64(0)
                                                    h0_off = hidden0
                                                    h1_off = hidden1
                                                    if hidden_base < alias_h:
                                                        row1_addr = token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(self.rlc_alias_hidden_elems * 2)
                                                    else:
                                                        row1_addr = fc2_output.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(self.rlc_hi_hidden * 2)
                                                        h0_off = hidden0 - alias_h
                                                        h1_off = hidden1 - alias_h
                                                    row1_ptr = cute.make_ptr(self.fc2_output_dtype, row1_addr, cute.AddressSpace.gmem, assumed_align=16)
                                                else:
                                                    row1_ptr = cute.slice_(fc2_output, (fc2_store_token1, 0, None)).iterator
                                                    h0_off, h1_off = hidden0, hidden1
                                                row1_hidden0 = (row1_ptr + h0_off).align(4)
                                                row1_hidden1 = (row1_ptr + h1_off).align(4)
                                                row1_i32_0 = cute.make_tensor(cute.recast_ptr(row1_hidden0, dtype=cutlass.Int32), cute.make_layout(1))
                                                row1_i32_1 = cute.make_tensor(cute.recast_ptr(row1_hidden1, dtype=cutlass.Int32), cute.make_layout(1))
                                                iket.range_pop()
                                                iket.range_push('sm120_fc2_store_stg_issue')
                                                row1_i32_0[0] = rFc2StoreI32[2]
                                                row1_i32_1[0] = rFc2StoreI32[3]
                                                iket.range_pop()
                                        elif cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                            iket.range_push('sm120_fc2_store_metadata_address')
                                            md1 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                            local_row1 = cute.slice_(fc2_output, (md1.src_token, md1.src_topk, None))
                                            peer_row1 = cute.make_tensor(token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row1.iterator, md1.src_rank), local_row1.layout)
                                            iket.range_pop()
                                            iket.range_push('sm120_fc2_store_stg_issue')
                                            peer_row1[hidden0] = scaled_acc1.to(self.fc2_output_dtype)
                                            peer_row1[hidden1] = scaled_acc3.to(self.fc2_output_dtype)
                                            iket.range_pop()
                                        elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                            iket.range_push('sm120_fc2_store_metadata_address')
                                            iket.range_pop()
                                            iket.range_push('sm120_fc2_store_stg_issue')
                                            alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                            if hidden_base < alias_h:
                                                lo_row1 = cute.make_tensor(
                                                    cute.make_ptr(self.fc2_output_dtype, token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(self.rlc_alias_hidden_elems * 2), cute.AddressSpace.gmem, assumed_align=16),
                                                    cute.make_layout(self.rlc_alias_hidden_elems),
                                                )
                                                lo_row1[hidden0] = scaled_acc1.to(self.fc2_output_dtype)
                                                lo_row1[hidden1] = scaled_acc3.to(self.fc2_output_dtype)
                                            else:
                                                fc2_output[fc2_store_token1, 0, hidden0 - alias_h] = scaled_acc1.to(self.fc2_output_dtype)
                                                fc2_output[fc2_store_token1, 0, hidden1 - alias_h] = scaled_acc3.to(self.fc2_output_dtype)
                                            iket.range_pop()
                                        else:
                                            iket.range_push('sm120_fc2_store_metadata_address')
                                            iket.range_pop()
                                            iket.range_push('sm120_fc2_store_stg_issue')
                                            fc2_output[fc2_store_token1, 0, hidden0] = scaled_acc1.to(self.fc2_output_dtype)
                                            fc2_output[fc2_store_token1, 0, hidden1] = scaled_acc3.to(self.fc2_output_dtype)
                                            iket.range_pop()
                                    if cutlass.const_expr(
                                        self.k2_tile_trace_enabled and green_trace is not None
                                    ):
                                        if compute_warp == cutlass.Int32(0):
                                            if lane_idx == cutlass.Int32(0):
                                                tile_peer_store_ns += (
                                                    read_globaltimer() - tile_peer_store_start
                                                )
                else:
                    accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
                    accumulators.fill(0.0)
                    a_consumer.reset()
                    b_consumer.reset()
                    peek_a_full_status = cutlass.Boolean(1)
                    peek_b_full_status = cutlass.Boolean(1)
                    if k_tile_cnt > 0:
                        peek_a_full_status = a_consumer.try_wait()
                        peek_b_full_status = b_consumer.try_wait()
                    # mainloop_opt bit 1 with dual-N64 groups: a token half with
                    # no valid row only waits on and releases the stages.
                    ml_trip = k_tile_cnt
                    if cutlass.const_expr(self.k2_dual_n64 and self.compact_token_rows):
                        if work_tile_info.valid_tokens_in_tile <= half_token_base:
                            ml_trip = cutlass.Int32(0)
                    for k_tile in cutlass.range(0, ml_trip, 1, unroll=1):
                        trace_k_detail = cutlass.Int32(0)
                        if trace_compute_detail != cutlass.Int32(0):
                            if trace_all_k_detail != cutlass.Int32(0):
                                trace_k_detail = cutlass.Int32(1)
                            if k_tile < cutlass.Int32(2):
                                trace_k_detail = cutlass.Int32(1)
                            if k_tile == cutlass.Int32(11):
                                trace_k_detail = cutlass.Int32(1)
                            if k_tile == cutlass.Int32(12):
                                trace_k_detail = cutlass.Int32(1)
                            if k_tile == cutlass.Int32(23):
                                trace_k_detail = cutlass.Int32(1)
                            if k_tile == cutlass.Int32(24):
                                trace_k_detail = cutlass.Int32(1)
                            if k_tile + cutlass.Int32(2) >= k_tile_cnt:
                                trace_k_detail = cutlass.Int32(1)
                        if trace_k_detail != cutlass.Int32(0):
                            iket.range_push('sm120_fc2_wait_a')
                        k2_trace_a_wait_start = cutlass.Int64(0)
                        k2_trace_a_wait_active = cutlass.Boolean(0)
                        tile_a_wait_start = cutlass.Int64(0)
                        if cutlass.const_expr(
                            self.k2_tile_trace_enabled and green_trace is not None
                        ):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    tile_a_wait_start = read_globaltimer()
                        if cutlass.const_expr(green_trace is not None):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    if peek_a_full_status == cutlass.Boolean(0):
                                        k2_trace_tma_a_wait_calls += cutlass.Int64(1)
                                        if (k_tile + fc2_detail_tiles_seen + cta_linear_id) % cutlass.Int32(TRACE_TMA_WAIT_SAMPLE_STRIDE) == cutlass.Int32(0):
                                            k2_trace_a_wait_start = read_globaltimer()
                                            k2_trace_a_wait_active = cutlass.Boolean(1)
                                            k2_trace_tma_a_timed_calls += cutlass.Int64(1)
                        handle_a = a_consumer.wait_and_advance(peek_a_full_status)
                        if cutlass.const_expr(
                            self.k2_tile_trace_enabled and green_trace is not None
                        ):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    tile_tma_a_wait_ns += (
                                        read_globaltimer() - tile_a_wait_start
                                    )
                        if cutlass.const_expr(green_trace is not None):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    if k2_trace_a_wait_active:
                                        k2_trace_tma_a_wait_ns += read_globaltimer() - k2_trace_a_wait_start
                        if trace_k_detail != cutlass.Int32(0):
                            iket.range_pop()
                            iket.range_push('sm120_fc2_wait_b')
                        k2_trace_b_wait_start = cutlass.Int64(0)
                        k2_trace_b_wait_active = cutlass.Boolean(0)
                        tile_b_wait_start = cutlass.Int64(0)
                        if cutlass.const_expr(
                            self.k2_tile_trace_enabled and green_trace is not None
                        ):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    tile_b_wait_start = read_globaltimer()
                        if cutlass.const_expr(green_trace is not None):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    if peek_b_full_status == cutlass.Boolean(0):
                                        k2_trace_tma_b_wait_calls += cutlass.Int64(1)
                                        if (k_tile + fc2_detail_tiles_seen + cta_linear_id) % cutlass.Int32(TRACE_TMA_WAIT_SAMPLE_STRIDE) == cutlass.Int32(0):
                                            k2_trace_b_wait_start = read_globaltimer()
                                            k2_trace_b_wait_active = cutlass.Boolean(1)
                                            k2_trace_tma_b_timed_calls += cutlass.Int64(1)
                        handle_b = b_consumer.wait_and_advance(peek_b_full_status)
                        if cutlass.const_expr(
                            self.k2_tile_trace_enabled and green_trace is not None
                        ):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    tile_tma_b_wait_ns += (
                                        read_globaltimer() - tile_b_wait_start
                                    )
                        if cutlass.const_expr(green_trace is not None):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    if k2_trace_b_wait_active:
                                        k2_trace_tma_b_wait_ns += read_globaltimer() - k2_trace_b_wait_start
                        if trace_k_detail != cutlass.Int32(0):
                            iket.range_pop()
                        peek_a_full_status = cutlass.Boolean(1)
                        peek_b_full_status = cutlass.Boolean(1)
                        if handle_a.count + 1 < k_tile_cnt:
                            peek_a_full_status = a_consumer.try_wait()
                        if handle_b.count + 1 < k_tile_cnt:
                            peek_b_full_status = b_consumer.try_wait()
                        tCsA_p = tCsA_copy_view[None, None, None, handle_a.index]
                        tCsB_p = tCsB_copy_view[None, None, None, handle_b.index]
                        tCsSFB_p = tCsSFB_copy_view[None, None, None, handle_b.index]
                        sfa_m_group = work_tile_info.tile_m_idx % cutlass.Int32(self.mma_tiler_sfa[0] // self.mma_tiler[0])
                        sfa_stage_byte_offset = (
                            sfa_lane_byte_base
                            + sfa_m_group * cutlass.Int32(8)
                            + handle_a.index * cutlass.Int32(cute.cosize(sfa_smem_layout))
                        )
                        sfa_word_k0 = lds_b32_raw(sSFA.iterator + sfa_stage_byte_offset)
                        sfa_word_k1 = lds_b32_raw(
                            sSFA.iterator + sfa_stage_byte_offset + cutlass.Int32(512)
                        )
                        tile_compute_start = cutlass.Int64(0)
                        if cutlass.const_expr(
                            self.k2_tile_trace_enabled and green_trace is not None
                        ):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    tile_compute_start = read_globaltimer()
                        cute.copy(smem_tiled_copy_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
                        cute.copy(smem_tiled_copy_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
                        if cutlass.const_expr(compute_n < 128):
                            sfb_tiles_per_tma = 128 // compute_n
                            sfb_tile_slot = (
                                work_tile_info.tile_n_idx
                                % cutlass.Int32(sfb_tiles_per_tma)
                            )
                            if cutlass.const_expr(k2_dual):
                                sfb_tile_slot = n_half
                            sfb_stage_byte_offset = (
                                handle_b.index
                                * cutlass.Int32(cute.cosize(sfb_smem_layout))
                            )
                            for ng in cutlass.range_constexpr(0, n_groups):
                                lane_scale_row = (
                                    sfb_tile_slot
                                    * cutlass.Int32(compute_n)
                                    + cutlass.Int32(ng * MMA_N)
                                    + lane_idx // cutlass.Int32(4)
                                )
                                sfb_lane_byte_base = (
                                    (lane_scale_row % cutlass.Int32(32))
                                    * cutlass.Int32(16)
                                    + (lane_scale_row // cutlass.Int32(32))
                                    * cutlass.Int32(4)
                                    + sfb_stage_byte_offset
                                )
                                rSFBCompactI32[ng * 2] = lds_b32_raw(
                                    sSFB.iterator + sfb_lane_byte_base
                                )
                                rSFBCompactI32[ng * 2 + 1] = lds_b32_raw(
                                    sSFB.iterator
                                    + sfb_lane_byte_base
                                    + cutlass.Int32(512)
                                )
                        else:
                            tCsSFB_p_filtered = cute.filter_zeros(tCsSFB_p)
                            tCrSFB_copy_view_filtered = cute.filter_zeros(
                                tCrSFB_copy_view
                            )
                            cute.copy(
                                smem_tiled_copy_SFB,
                                tCsSFB_p_filtered[None, None, 0],
                                tCrSFB_copy_view_filtered[None, 0, None, 0],
                            )
                        if trace_k_detail != cutlass.Int32(0):
                            iket.range_push('sm120_fc2_k128_compute')
                        for k_inner_mma in cutlass.range_constexpr(0, 2):
                            if cutlass.const_expr(k_inner_mma + 1 < 2):
                                k_inner_next = k_inner_mma + 1
                                cute.copy(smem_tiled_copy_A, tCsA_p[None, None, k_inner_next], tCrA_copy_view[None, None, k_inner_next])
                                cute.copy(smem_tiled_copy_B, tCsB_p[None, None, k_inner_next], tCrB_copy_view[None, None, k_inner_next])
                                if cutlass.const_expr(compute_n == 128):
                                    cute.copy(
                                        smem_tiled_copy_SFB,
                                        tCsSFB_p_filtered[
                                            None, None, k_inner_next
                                        ],
                                        tCrSFB_copy_view_filtered[
                                            None, 0, None, k_inner_next
                                        ],
                                    )
                            for ng in cutlass.range_constexpr(0, n_groups):
                                if cutlass.const_expr(compute_n < 128):
                                    issue_m64n8k64_nvfp4_packed_sf(
                                        compute_tiled_mma,
                                        accumulators[None, None, ng],
                                        tCrA,
                                        tCrB,
                                        sfa_word_k0 if cutlass.const_expr(k_inner_mma == 0) else sfa_word_k1,
                                        rSFBCompactI32,
                                        n_group=ng,
                                        active_n_groups=n_groups,
                                        k_inner=k_inner_mma,
                                        a_dtype=self.a_dtype,
                                        b_dtype=self.b_dtype,
                                        sf_dtype=self.sf_dtype,
                                    )
                                else:
                                    issue_m64n8k64_nvfp4_packed_sfa(
                                        compute_tiled_mma,
                                        accumulators[None, None, ng],
                                        tCrA,
                                        tCrB,
                                        sfa_word_k0 if cutlass.const_expr(k_inner_mma == 0) else sfa_word_k1,
                                        tCrSFB,
                                        n_group=ng,
                                        active_n_groups=n_groups,
                                        k_inner=k_inner_mma,
                                        a_dtype=self.a_dtype,
                                        b_dtype=self.b_dtype,
                                        sf_dtype=self.sf_dtype,
                                    )
                        if cutlass.const_expr(
                            self.k2_tile_trace_enabled and green_trace is not None
                        ):
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    tile_ldsm_qmma_ns += (
                                        read_globaltimer() - tile_compute_start
                                    )
                        if trace_k_detail != cutlass.Int32(0):
                            iket.range_pop()
                        # The A/B stages are refilled by TMA (async proxy) once released; order
                        # this warp's ldmatrix/ld.shared reads (generic proxy) before the release,
                        # or a fast (L2-prefetched) refill can overwrite rows still being read.
                        cute.arch.fence_view_async_shared()
                        handle_a.release()
                        handle_b.release()
                    if cutlass.const_expr(self.k2_dual_n64 and self.compact_token_rows):
                        for k_skip in cutlass.range(0, k_tile_cnt - ml_trip, 1, unroll=1):
                            handle_a = a_consumer.wait_and_advance()
                            handle_b = b_consumer.wait_and_advance()
                            handle_a.release()
                            handle_b.release()
                    if cutlass.const_expr(green_trace is not None):
                        if compute_warp == cutlass.Int32(0):
                            if lane_idx == cutlass.Int32(0):
                                k2_trace_mainloop_ns += read_globaltimer() - k2_trace_mainloop_start
                    iket.range_pop()
                    iket.range_push('sm120_fc2_store')
                    k2_trace_store_start = cutlass.Int64(0)
                    if cutlass.const_expr(green_trace is not None):
                        if compute_warp == cutlass.Int32(0):
                            if lane_idx == cutlass.Int32(0):
                                k2_trace_store_start = read_globaltimer()
                    hidden_base = work_tile_info.tile_m_idx * cutlass.Int32(self.mma_tiler[0])
                    tile_token_base = work_tile_info.tile_n_idx * cutlass.Int32(self.mma_tiler[1])
                    fc2_alpha_value = cutlass.Float32(1.0)
                    if cutlass.const_expr(fc2_alpha is not None):
                        fc2_alpha_value = ldg_f32_raw(
                            fc2_alpha.iterator.toint()
                            + cutlass.Int64(work_tile_info.expert_idx)
                            * cutlass.Int64(4)
                        )
                    for ng in cutlass.range_constexpr(0, n_groups):
                        acc = accumulators[None, None, ng]
                        scaled_acc0 = acc[0] * fc2_alpha_value
                        scaled_acc1 = acc[1] * fc2_alpha_value
                        scaled_acc2 = acc[2] * fc2_alpha_value
                        scaled_acc3 = acc[3] * fc2_alpha_value
                        token0 = cutlass.Int32(ng * MMA_N) + lane_t * cutlass.Int32(2) + half_token_base
                        token1 = token0 + cutlass.Int32(1)
                        valid_token0 = token0
                        valid_token1 = token1
                        hidden0 = (
                            hidden_base
                            + compute_m_warp * cutlass.Int32(16)
                            + lane_g
                        )
                        hidden1 = hidden0 + cutlass.Int32(8)
                        if cutlass.const_expr(self.k2_staged_store):
                            # mainloop_opt bit 32: stage (token, hidden) BF16 in SMEM;
                            # _k2_staged_store_rows writes whole token rows.
                            staged_h0 = compute_m_warp * cutlass.Int32(16) + lane_g
                            staged_h1 = staged_h0 + cutlass.Int32(8)
                            sOut[token0, staged_h0] = scaled_acc0.to(cutlass.BFloat16)
                            sOut[token0, staged_h1] = scaled_acc2.to(cutlass.BFloat16)
                            sOut[token1, staged_h0] = scaled_acc1.to(cutlass.BFloat16)
                            sOut[token1, staged_h1] = scaled_acc3.to(cutlass.BFloat16)
                        else:
                            pool_token0 = work_tile_info.cumulative_data_physical_row + tile_token_base + token0
                            pool_token1 = work_tile_info.cumulative_data_physical_row + tile_token_base + token1
                            tile_pack_start = cutlass.Int64(0)
                            if cutlass.const_expr(
                                self.k2_tile_trace_enabled and green_trace is not None
                            ):
                                if compute_warp == cutlass.Int32(0):
                                    if lane_idx == cutlass.Int32(0):
                                        tile_pack_start = read_globaltimer()
                            iket.range_push('sm120_fc2_store_bf16_pack')
                            if cutlass.const_expr(self.fc2_packed_store):
                                partner_lane = lane_idx ^ cutlass.Int32(4)
                                rFc2Store[0] = scaled_acc0.to(self.fc2_output_dtype)
                                rFc2Store[1] = cute.arch.shuffle_sync(scaled_acc0, partner_lane).to(self.fc2_output_dtype)
                                rFc2Store[2] = scaled_acc2.to(self.fc2_output_dtype)
                                rFc2Store[3] = cute.arch.shuffle_sync(scaled_acc2, partner_lane).to(self.fc2_output_dtype)
                                rFc2Store[4] = scaled_acc1.to(self.fc2_output_dtype)
                                rFc2Store[5] = cute.arch.shuffle_sync(scaled_acc1, partner_lane).to(self.fc2_output_dtype)
                                rFc2Store[6] = scaled_acc3.to(self.fc2_output_dtype)
                                rFc2Store[7] = cute.arch.shuffle_sync(scaled_acc3, partner_lane).to(self.fc2_output_dtype)
                            iket.range_pop()
                            if cutlass.const_expr(
                                self.k2_tile_trace_enabled and green_trace is not None
                            ):
                                if compute_warp == cutlass.Int32(0):
                                    if lane_idx == cutlass.Int32(0):
                                        tile_bf16_pack_ns += (
                                            read_globaltimer() - tile_pack_start
                                        )
                            tile_peer_store_start = cutlass.Int64(0)
                            if cutlass.const_expr(
                                self.k2_tile_trace_enabled and green_trace is not None
                            ):
                                if compute_warp == cutlass.Int32(0):
                                    if lane_idx == cutlass.Int32(0):
                                        tile_peer_store_start = read_globaltimer()
                            if valid_token0 < work_tile_info.valid_tokens_in_tile:
                                fc2_store_token0 = pool_token0
                                if cutlass.const_expr(
                                    self.rank_local_combine
                                    and self.pool_token_capacity * self.hidden >= (1 << 31)
                                ):
                                    fc2_store_token0 = cutlass.Int64(pool_token0)
                                if cutlass.const_expr(self.ibgda_k2_direct_staging):
                                    fc2_store_token0 = cutlass.Int64(
                                        token_comm_args.combine_sf[
                                            cutlass.Int32(self.ibgda_direct_stage_map_offset_i32) + pool_token0
                                        ]
                                    )
                                if cutlass.const_expr(self.fc2_packed_store):
                                    if lane_g & cutlass.Int32(1) == cutlass.Int32(0):
                                        iket.range_push('sm120_fc2_store_metadata_address')
                                        if cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                            md0 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                            local_row0 = cute.slice_(fc2_output, (md0.src_token, md0.src_topk, None))
                                            row0_ptr = token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row0.iterator, md0.src_rank)
                                            h0_off, h1_off = hidden0, hidden1
                                        elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                            alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                            row0_addr = cutlass.Int64(0)
                                            h0_off = hidden0
                                            h1_off = hidden1
                                            if hidden_base < alias_h:
                                                row0_addr = token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(self.rlc_alias_hidden_elems * 2)
                                            else:
                                                row0_addr = fc2_output.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(self.rlc_hi_hidden * 2)
                                                h0_off = hidden0 - alias_h
                                                h1_off = hidden1 - alias_h
                                            row0_ptr = cute.make_ptr(self.fc2_output_dtype, row0_addr, cute.AddressSpace.gmem, assumed_align=16)
                                        else:
                                            row0_ptr = cute.slice_(fc2_output, (fc2_store_token0, 0, None)).iterator
                                            h0_off, h1_off = hidden0, hidden1
                                        row0_hidden0 = (row0_ptr + h0_off).align(4)
                                        row0_hidden1 = (row0_ptr + h1_off).align(4)
                                        row0_i32_0 = cute.make_tensor(cute.recast_ptr(row0_hidden0, dtype=cutlass.Int32), cute.make_layout(1))
                                        row0_i32_1 = cute.make_tensor(cute.recast_ptr(row0_hidden1, dtype=cutlass.Int32), cute.make_layout(1))
                                        iket.range_pop()
                                        iket.range_push('sm120_fc2_store_stg_issue')
                                        row0_i32_0[0] = rFc2StoreI32[0]
                                        row0_i32_1[0] = rFc2StoreI32[1]
                                        iket.range_pop()
                                elif cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                    iket.range_push('sm120_fc2_store_metadata_address')
                                    md0 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                    local_row0 = cute.slice_(fc2_output, (md0.src_token, md0.src_topk, None))
                                    peer_row0 = cute.make_tensor(token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row0.iterator, md0.src_rank), local_row0.layout)
                                    iket.range_pop()
                                    iket.range_push('sm120_fc2_store_stg_issue')
                                    peer_row0[hidden0] = scaled_acc0.to(self.fc2_output_dtype)
                                    peer_row0[hidden1] = scaled_acc2.to(self.fc2_output_dtype)
                                    iket.range_pop()
                                elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                    iket.range_push('sm120_fc2_store_metadata_address')
                                    iket.range_pop()
                                    iket.range_push('sm120_fc2_store_stg_issue')
                                    alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                    if hidden_base < alias_h:
                                        lo_row0 = cute.make_tensor(
                                            cute.make_ptr(self.fc2_output_dtype, token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token0) * cutlass.Int64(self.rlc_alias_hidden_elems * 2), cute.AddressSpace.gmem, assumed_align=16),
                                            cute.make_layout(self.rlc_alias_hidden_elems),
                                        )
                                        lo_row0[hidden0] = scaled_acc0.to(self.fc2_output_dtype)
                                        lo_row0[hidden1] = scaled_acc2.to(self.fc2_output_dtype)
                                    else:
                                        fc2_output[fc2_store_token0, 0, hidden0 - alias_h] = scaled_acc0.to(self.fc2_output_dtype)
                                        fc2_output[fc2_store_token0, 0, hidden1 - alias_h] = scaled_acc2.to(self.fc2_output_dtype)
                                    iket.range_pop()
                                else:
                                    iket.range_push('sm120_fc2_store_metadata_address')
                                    iket.range_pop()
                                    iket.range_push('sm120_fc2_store_stg_issue')
                                    fc2_output[fc2_store_token0, 0, hidden0] = scaled_acc0.to(self.fc2_output_dtype)
                                    fc2_output[fc2_store_token0, 0, hidden1] = scaled_acc2.to(self.fc2_output_dtype)
                                    iket.range_pop()
                            if valid_token1 < work_tile_info.valid_tokens_in_tile:
                                fc2_store_token1 = pool_token1
                                if cutlass.const_expr(
                                    self.rank_local_combine
                                    and self.pool_token_capacity * self.hidden >= (1 << 31)
                                ):
                                    fc2_store_token1 = cutlass.Int64(pool_token1)
                                if cutlass.const_expr(self.ibgda_k2_direct_staging):
                                    fc2_store_token1 = cutlass.Int64(
                                        token_comm_args.combine_sf[
                                            cutlass.Int32(self.ibgda_direct_stage_map_offset_i32) + pool_token1
                                        ]
                                    )
                                if cutlass.const_expr(self.fc2_packed_store):
                                    if lane_g & cutlass.Int32(1) == cutlass.Int32(0):
                                        iket.range_push('sm120_fc2_store_metadata_address')
                                        if cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                            md1 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                            local_row1 = cute.slice_(fc2_output, (md1.src_token, md1.src_topk, None))
                                            row1_ptr = token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row1.iterator, md1.src_rank)
                                            h0_off, h1_off = hidden0, hidden1
                                        elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                            alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                            row1_addr = cutlass.Int64(0)
                                            h0_off = hidden0
                                            h1_off = hidden1
                                            if hidden_base < alias_h:
                                                row1_addr = token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(self.rlc_alias_hidden_elems * 2)
                                            else:
                                                row1_addr = fc2_output.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(self.rlc_hi_hidden * 2)
                                                h0_off = hidden0 - alias_h
                                                h1_off = hidden1 - alias_h
                                            row1_ptr = cute.make_ptr(self.fc2_output_dtype, row1_addr, cute.AddressSpace.gmem, assumed_align=16)
                                        else:
                                            row1_ptr = cute.slice_(fc2_output, (fc2_store_token1, 0, None)).iterator
                                            h0_off, h1_off = hidden0, hidden1
                                        row1_hidden0 = (row1_ptr + h0_off).align(4)
                                        row1_hidden1 = (row1_ptr + h1_off).align(4)
                                        row1_i32_0 = cute.make_tensor(cute.recast_ptr(row1_hidden0, dtype=cutlass.Int32), cute.make_layout(1))
                                        row1_i32_1 = cute.make_tensor(cute.recast_ptr(row1_hidden1, dtype=cutlass.Int32), cute.make_layout(1))
                                        iket.range_pop()
                                        iket.range_push('sm120_fc2_store_stg_issue')
                                        row1_i32_0[0] = rFc2StoreI32[2]
                                        row1_i32_1[0] = rFc2StoreI32[3]
                                        iket.range_pop()
                                elif cutlass.const_expr(token_comm_args is not None and (not self.token_back_by_dispatch) and (not self.rank_local_combine)):
                                    iket.range_push('sm120_fc2_store_metadata_address')
                                    md1 = TokenSrcMetadata.load(token_comm_args.token_src_metadata.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(TokenSrcMetadata.nbytes))
                                    local_row1 = cute.slice_(fc2_output, (md1.src_token, md1.src_topk, None))
                                    peer_row1 = cute.make_tensor(token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(local_row1.iterator, md1.src_rank), local_row1.layout)
                                    iket.range_pop()
                                    iket.range_push('sm120_fc2_store_stg_issue')
                                    peer_row1[hidden0] = scaled_acc1.to(self.fc2_output_dtype)
                                    peer_row1[hidden1] = scaled_acc3.to(self.fc2_output_dtype)
                                    iket.range_pop()
                                elif cutlass.const_expr(self.rank_local_combine and self.rlc_alias_hidden_elems > 0):
                                    iket.range_push('sm120_fc2_store_metadata_address')
                                    iket.range_pop()
                                    iket.range_push('sm120_fc2_store_stg_issue')
                                    alias_h = cutlass.Int32(self.rlc_alias_hidden_elems)
                                    if hidden_base < alias_h:
                                        lo_row1 = cute.make_tensor(
                                            cute.make_ptr(self.fc2_output_dtype, token_comm_args.fc1_input_token_buffer.iterator.toint() + cutlass.Int64(pool_token1) * cutlass.Int64(self.rlc_alias_hidden_elems * 2), cute.AddressSpace.gmem, assumed_align=16),
                                            cute.make_layout(self.rlc_alias_hidden_elems),
                                        )
                                        lo_row1[hidden0] = scaled_acc1.to(self.fc2_output_dtype)
                                        lo_row1[hidden1] = scaled_acc3.to(self.fc2_output_dtype)
                                    else:
                                        fc2_output[fc2_store_token1, 0, hidden0 - alias_h] = scaled_acc1.to(self.fc2_output_dtype)
                                        fc2_output[fc2_store_token1, 0, hidden1 - alias_h] = scaled_acc3.to(self.fc2_output_dtype)
                                    iket.range_pop()
                                else:
                                    iket.range_push('sm120_fc2_store_metadata_address')
                                    iket.range_pop()
                                    iket.range_push('sm120_fc2_store_stg_issue')
                                    fc2_output[fc2_store_token1, 0, hidden0] = scaled_acc1.to(self.fc2_output_dtype)
                                    fc2_output[fc2_store_token1, 0, hidden1] = scaled_acc3.to(self.fc2_output_dtype)
                                    iket.range_pop()
                            if cutlass.const_expr(
                                self.k2_tile_trace_enabled and green_trace is not None
                            ):
                                if compute_warp == cutlass.Int32(0):
                                    if lane_idx == cutlass.Int32(0):
                                        tile_peer_store_ns += (
                                            read_globaltimer() - tile_peer_store_start
                                        )
                if cutlass.const_expr(self.k2_staged_store):
                    self._k2_staged_store_rows(
                        sOut, fc2_output, token_comm_args, work_tile_info, tidx,
                    )
                tile_peer_finalize_start = cutlass.Int64(0)
                if cutlass.const_expr(
                    self.k2_tile_trace_enabled and green_trace is not None
                ):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            tile_peer_finalize_start = read_globaltimer()
                iket.range_push('sm120_fc2_store_fence_signal')
                if cutlass.const_expr(self.rank_local_combine):
                    self._rank_local_tile_complete(
                        token_comm_args,
                        fc2_output,
                        combine_ready_flags,
                        fc2_block_done_counter,
                        work_tile_info,
                        compute_warp,
                        lane_idx,
                        rank_combine_last_tile,
                    )
                elif cutlass.const_expr(combine_ready_flags is not None and fc2_block_done_counter is not None):
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=32 * len(self.compute_warp_id))
                    self.token_comm_hook_fc2_tile_complete(token_comm_args, combine_ready_flags, fc2_block_done_counter, work_tile_info, compute_warp=compute_warp, lane_idx=lane_idx)
                xtf = getattr(self, "xnuma_tile_fwd", None)
                if cutlass.const_expr(xtf is not None):
                    # p2p_split Opt 2b: per-N-tile streaming return. Join all
                    # compute warps' stores for this (hidden_tile, n_tile),
                    # count completed hidden_tiles in tile_done_cnt[pool_base],
                    # and when the last hidden_tile finishes, push this tile's
                    # cross-NUMA routes into the epoch-tagged return queue.
                    cute.arch.barrier(
                        barrier_id=self.epilog_sync_bar_id,
                        number_of_threads=32 * len(self.compute_warp_id),
                    )
                    if compute_warp == cutlass.Int32(0):
                        tile_done = cutlass.Int32(0)
                        pool_base = (
                            work_tile_info.cumulative_data_physical_row
                            + work_tile_info.tile_n_idx * cutlass.Int32(self.mma_tiler[1])
                        )
                        tile_slot = pool_base
                        if lane_idx == cutlass.Int32(0):
                            td_ptr = cute.make_ptr(
                                cutlass.Int32,
                                cutlass.Int64(xtf.tile_done_addr)
                                + cutlass.Int64(tile_slot) * cutlass.Int64(4),
                                cute.AddressSpace.gmem,
                                assumed_align=4,
                            )
                            old_ht = cute.arch.atomic_add(
                                td_ptr,
                                cutlass.Int32(1),
                                sem="acq_rel",
                                scope="gpu",
                            )
                            if old_ht + cutlass.Int32(1) == cutlass.Int32(
                                xtf.hidden_tiles
                            ):
                                cute.arch.store(
                                    td_ptr,
                                    cutlass.Int32(0),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                tile_done = cutlass.Int32(1)
                        tile_done = cute.arch.shuffle_sync(
                            tile_done,
                            offset=0,
                            mask=0xFFFFFFFF,
                            mask_and_clamp=31,
                        )
                        if tile_done != cutlass.Int32(0):
                            if cutlass.const_expr(getattr(xtf, "bridge_slot_done_addr", 0) != 0):
                                cute.arch.fence_acq_rel_sys()
                                xepoch = cute.arch.load(
                                    cute.make_ptr(
                                        cutlass.Int64,
                                        cutlass.Int64(xtf.epoch_addr),
                                        cute.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    cutlass.Int64,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                ti = lane_idx
                                while ti < work_tile_info.valid_tokens_in_tile:
                                    md_t = TokenSrcMetadata.load(
                                        token_comm_args.token_src_metadata.iterator.toint()
                                        + cutlass.Int64(pool_base + ti)
                                        * cutlass.Int64(TokenSrcMetadata.nbytes)
                                    )
                                    if (
                                        (cutlass.Int32(xtf.cross_mask) >> md_t.src_rank)
                                        & cutlass.Int32(1)
                                    ) != cutlass.Int32(0):
                                        dst_flag = token_comm_args.peer_rank_ptr_mapper.map(
                                            cutlass.Int64(xtf.bridge_slot_done_addr)
                                            - cutlass.Int64(xtf.bridge_seg1_offset),
                                            md_t.src_rank,
                                            cutlass.Int64(
                                                md_t.src_token * cutlass.Int32(self.num_topk)
                                                + md_t.src_topk
                                            )
                                            * cutlass.Int64(8),
                                        )
                                        cute.arch.store(
                                            cute.make_ptr(
                                                cutlass.Int64,
                                                dst_flag,
                                                cute.AddressSpace.gmem,
                                                assumed_align=8,
                                            ),
                                            xepoch,
                                            sem="release",
                                            scope="sys",
                                        )
                                    ti = ti + cutlass.Int32(32)
                            else:
                                cute.arch.fence_acq_rel_gpu()
                                xepoch = cute.arch.load(
                                    cute.make_ptr(
                                        cutlass.Int64,
                                        cutlass.Int64(xtf.epoch_addr),
                                        cute.AddressSpace.gmem,
                                        assumed_align=8,
                                    ),
                                    cutlass.Int64,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                xtag = xepoch & cutlass.Int64(0xFFFFFFFF)
                                ti = lane_idx
                                while ti < work_tile_info.valid_tokens_in_tile:
                                    md_t = TokenSrcMetadata.load(
                                        token_comm_args.token_src_metadata.iterator.toint()
                                        + cutlass.Int64(pool_base + ti)
                                        * cutlass.Int64(TokenSrcMetadata.nbytes)
                                    )
                                    if (
                                        (cutlass.Int32(xtf.cross_mask) >> md_t.src_rank)
                                        & cutlass.Int32(1)
                                    ) != cutlass.Int32(0):
                                        qpos = cute.arch.atomic_add(
                                            cute.make_ptr(
                                                cutlass.Int32,
                                                cutlass.Int64(xtf.count_addr)
                                                + cutlass.Int64(md_t.src_rank)
                                                * cutlass.Int64(4),
                                                cute.AddressSpace.gmem,
                                                assumed_align=4,
                                            ),
                                            cutlass.Int32(1),
                                            sem="relaxed",
                                            scope="gpu",
                                        )
                                        entry = (
                                            xtag << cutlass.Int64(32)
                                        ) | cutlass.Int64(
                                            md_t.src_token * cutlass.Int32(self.num_topk)
                                            + md_t.src_topk
                                        )
                                        cute.arch.store(
                                            cute.make_ptr(
                                                cutlass.Int64,
                                                cutlass.Int64(xtf.queue_addr)
                                                + (
                                                    cutlass.Int64(md_t.src_rank)
                                                    * cutlass.Int64(xtf.max_routes)
                                                    + cutlass.Int64(qpos)
                                                )
                                                * cutlass.Int64(8),
                                                cute.AddressSpace.gmem,
                                                assumed_align=8,
                                            ),
                                            entry,
                                            sem="release",
                                            scope="gpu",
                                        )
                                    ti = ti + cutlass.Int32(32)
                elif cutlass.const_expr(getattr(self, "xnuma_progress_addr", None) is not None):
                    # p2p_split: coalesce per-expert progress across consecutive
                    # tiles of the same expert, issuing one GPU fence + CTA
                    # barrier + release atomic_add per expert transition (and on
                    # loop exit).
                    if xprog_expert == work_tile_info.expert_idx:
                        xprog_tokens = xprog_tokens + cutlass.Int32(
                            work_tile_info.valid_tokens_in_tile
                        )
                    else:
                        if xprog_expert >= cutlass.Int32(0):
                            cute.arch.fence_acq_rel_gpu()
                            cute.arch.barrier(
                                barrier_id=self.epilog_sync_bar_id,
                                number_of_threads=32 * len(self.compute_warp_id),
                            )
                            if compute_warp == cutlass.Int32(0):
                                if lane_idx == cutlass.Int32(0):
                                    cute.arch.atomic_add(
                                        cute.make_ptr(
                                            cutlass.Int32,
                                            cutlass.Int64(self.xnuma_progress_addr)
                                            + cutlass.Int64(xprog_expert) * cutlass.Int64(4),
                                            cute.AddressSpace.gmem,
                                            assumed_align=4,
                                        ),
                                        cutlass.Int32(len(self.compute_warp_id)) * xprog_tokens,
                                        sem="release",
                                        scope="gpu",
                                    )
                        xprog_expert = work_tile_info.expert_idx
                        xprog_tokens = cutlass.Int32(work_tile_info.valid_tokens_in_tile)
                if cutlass.const_expr(self.token_back_by_dispatch):
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=32 * len(self.compute_warp_id))
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            counter_slot = work_tile_info.expert_idx
                            cute.arch.atomic_add(token_comm_args.fc2_done_counter.iterator + counter_slot, cutlass.Int32(1), sem='release', scope='sys')
                iket.range_pop()
                if cutlass.const_expr(
                    self.k2_tile_trace_enabled and green_trace is not None
                ):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            tile_peer_store_ns += (
                                read_globaltimer() - tile_peer_finalize_start
                            )
                if cutlass.const_expr(green_trace is not None):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            k2_trace_store_ns += read_globaltimer() - k2_trace_store_start
                fc2_detail_tiles_seen += cutlass.Int32(1)
                if cutlass.const_expr(_ps.ENABLED):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            _ps.stamp('k2_last_tile', read_globaltimer())
                            _ps.stamp('k2d_tiles' if self.green_trace_role == 2 else 'k2_tiles', cutlass.Int64(1))
                if cutlass.const_expr(green_trace is not None):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_LAST_WORK), read_globaltimer(), scope='gpu')
                iket.range_pop()
                iket.range_pop()
                tile_phase_start = cutlass.Int64(0)
                if cutlass.const_expr(
                    self.k2_tile_trace_enabled and green_trace is not None
                ):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            tile_phase_start = read_globaltimer()
                next_work_tile_info = sched_consumer.consume_work()
                if cutlass.const_expr(
                    self.k2_tile_trace_enabled and green_trace is not None
                ):
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            tile_phase_end = read_globaltimer()
                            if (
                                compute_tile_seq
                                < cutlass.Int32(K2_TILE_TRACE_TILES_PER_CTA)
                            ):
                                tile_record_base = k2_tile_trace_word(
                                    cta_linear_id,
                                    compute_tile_seq,
                                    cutlass.Int32(0),
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_TMA_A_WAIT_NS,
                                    tile_tma_a_wait_ns,
                                    scope="gpu",
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_TMA_B_WAIT_NS,
                                    tile_tma_b_wait_ns,
                                    scope="gpu",
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_LDSM_QMMA_NS,
                                    tile_ldsm_qmma_ns,
                                    scope="gpu",
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_BF16_PACK_NS,
                                    tile_bf16_pack_ns,
                                    scope="gpu",
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_PEER_STORE_NS,
                                    tile_peer_store_ns,
                                    scope="gpu",
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_PHASE_ADVANCE_NS,
                                    tile_phase_end - tile_phase_start,
                                    scope="gpu",
                                )
                                cute.arch.store(
                                    green_trace.iterator
                                    + tile_record_base
                                    + K2_TILE_FIELD_TILE_END,
                                    tile_phase_end,
                                    scope="gpu",
                                )
                            compute_tile_seq += cutlass.Int32(1)
                work_tile_info = next_work_tile_info
            if cutlass.const_expr(
                getattr(self, "xnuma_tile_fwd", None) is None
                and getattr(self, "xnuma_progress_addr", None) is not None
            ):
                if xprog_expert >= cutlass.Int32(0):
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.barrier(
                        barrier_id=self.epilog_sync_bar_id,
                        number_of_threads=32 * len(self.compute_warp_id),
                    )
                    if compute_warp == cutlass.Int32(0):
                        if lane_idx == cutlass.Int32(0):
                            cute.arch.atomic_add(
                                cute.make_ptr(
                                    cutlass.Int32,
                                    cutlass.Int64(self.xnuma_progress_addr)
                                    + cutlass.Int64(xprog_expert) * cutlass.Int64(4),
                                    cute.AddressSpace.gmem,
                                    assumed_align=4,
                                ),
                                cutlass.Int32(len(self.compute_warp_id)) * xprog_tokens,
                                sem="release",
                                scope="gpu",
                            )
            if cutlass.const_expr(green_trace is not None):
                if compute_warp == cutlass.Int32(0):
                    if lane_idx == cutlass.Int32(0):
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_TILE_COUNT), k2_trace_tile_count, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_FIRST_TILE_ID), k2_trace_first_tile_id, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_LAST_TILE_ID), k2_trace_last_tile_id, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_TMA_A_WAIT_CALLS), k2_trace_tma_a_wait_calls, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_TMA_A_WAIT_NS), k2_trace_tma_a_wait_ns, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_TMA_A_TIMED_CALLS), k2_trace_tma_a_timed_calls, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_TMA_B_WAIT_CALLS), k2_trace_tma_b_wait_calls, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_TMA_B_WAIT_NS), k2_trace_tma_b_wait_ns, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_TMA_B_TIMED_CALLS), k2_trace_tma_b_timed_calls, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_MAINLOOP_NS), k2_trace_mainloop_ns, scope='gpu')
                        cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_STORE_NS), k2_trace_store_ns, scope='gpu')
        lane_idx = cute.arch.lane_idx()
        self.token_comm_hook_kernel_tail(
            token_comm_args,
            k2_ready_queue_state,
            warp_idx=warp_idx,
            lane_idx=lane_idx,
            tidx=tidx,
        )
        if cutlass.const_expr(_ps.ENABLED):
            if warp_idx == cutlass.Int32(0):
                if lane_idx == cutlass.Int32(0):
                    _ps.stamp('k2_exit', read_globaltimer())
        if cutlass.const_expr(green_trace is not None):
            if warp_idx == cutlass.Int32(0):
                if lane_idx == cutlass.Int32(0):
                    cute.arch.store(green_trace.iterator + trace_word(trace_role, cta_linear_id, FIELD_KERNEL_EXIT), read_globaltimer(), scope='gpu')

    # The shared host launcher calls this base-class hook.  K2 binds it to the
    # physically separate FC2-only device body above.
    fc1fc2_kernel_impl = fc2_combine_kernel_impl


__all__ = ["Sm120Fc2CombineKernel"]
