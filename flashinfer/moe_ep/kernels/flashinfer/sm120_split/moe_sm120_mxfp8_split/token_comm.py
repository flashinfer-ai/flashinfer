"""SM120 token communication specialization for NVSHMEM GPU heaps.

The common protocol stays in :mod:`src.token_comm`.  This subclass carries the
SM120 adaptations: peer-store barriers, local receive-count reduction,
tile-ordered dispatch publication, dispatch/compute overlap, and lane-strided
token-back stores.
"""

import os
from dataclasses import dataclass
from typing import Literal, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint8, Uint32

try:
    from cutlass.cute import iket as _iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    try:
        from cutlass.cute.experimental import iket as _iket  # type: ignore
    except ImportError:
        from src.iket_compat import iket as _iket

from . import phase_stamps as _ps
from .moe_utils import spin_wait
from .split_timestamp import read_globaltimer as _gt
from .sm120_ptx_helpers import (
    atomic_cas_gpu_i32_raw,
    b32_as_f32,
    ld_relaxed_sys_b64_raw,
    ldg_acquire_gpu_b32_raw,
    lds_b32_raw,
    red_add_relaxed_sys_v2_bf16x2_raw,
)
from src.flag_batch import GpuReleaseFlagBatchTracker
from src.grid_sync import software_grid_sync
from src.ptx_helpers import (
    fns_b32,
    ldg_b32_raw,
    ldg_f32_raw,
    read_clock64,
    red_add_release_gpu_s32,
    stg_b32_raw,
    stg_b64_raw,
    tma_load_1d_raw,
    tma_store_1d,
)
from src.sf_swizzle import sf_atom_int32_offset
from src.token_comm import CombineFormat, TokenInPullTokenBackPush, TokenSrcMetadata

# Frozen SM120 split-MegaMoE defaults (proven winners).
_DIAG_JITTER_US = 0
_ELIDE_RESET_BARRIER = True
_FENCED_PUBLISH = True
_PUBLISH_SEM = "relaxed"
_XNUMA_DEDICATED_XWAIT_CTA = True
_K1_STATIC_ORDER_ENV = False
K1_EXPERT_GROUP_TILES = 4
_K1_EXPERT_NMAJOR_ENV = False


@dataclass(frozen=True)
class PushDispatchConfig:
    """Compile-time constants of the push dispatch (``token_comm.push``).

    The activation, scale and top-k weight buffers lie inside one span that
    starts at the activation buffer; ``stride`` (>= the span) separates the
    span from the shadow of source ``s``, which starts at
    ``activation + (s + 1) * stride`` with the span's layout, on every rank.
    ``peers``: same-NUMA peers this rank pushes to and whose rows it pulls
    from its shadows (``peer_mask``: the same set as a bit mask)."""

    stride: int
    peers: Tuple[int, ...]
    peer_mask: int


class Sm120SysmemTokenInPullTokenBackPush(TokenInPullTokenBackPush):
    """Specialize common token communication for the SM120 SYSMEM path."""

    # Ranks whose arrival the dispatch barrier waits for (compile-time).
    # p2p_split restricts it to the same-NUMA group; cross-NUMA sources
    # publish through the xnuma transport instead of peer stores.
    _barrier_peer_mask = None
    # p2p_split: transport.xnuma.XnumaK1Config (compile-time constants) or None.
    xnuma = None
    # Push dispatch: PushDispatchConfig (compile-time constants) or None. Each
    # source writes the rows routed to a same-NUMA peer into that peer's local
    # shadow of the source's inputs; the owner then pulls locally instead of
    # issuing PCIe P2P reads.
    push = None
    # Set by ``api.build_split_kernels`` when a K2 finalizer is built (and the
    # K1 grid is within heuristic.RESET_BARRIER_ELISION_MAX_K1_CTAS): every
    # call then ends with the finalizer's peer barriers, which run after K1
    # and K2 of the call have drained on every rank (compile-time).
    call_end_barrier = False

    @property
    def reset_barrier_elided(self) -> bool:
        """Compile-time: skip K1's replay-entry (reset) peer barrier.

        The reset barrier protects two things: (1) a source's peer writes of
        call n+1 (push shadows, dispatch counts) must not overtake an owner
        that still reads them for call n; (2) they must not land before the
        owner's replay reset clears a region they write. With the K2
        finalizer, (1) already holds: its first barrier is reached by every
        rank only after its K1 and K2 of call n drained (all pulls and shadow /
        count reads are done), its last barrier (after clearing the shared
        dispatch counts) gates the end of call n, and a source's next K1 is
        stream-ordered after its finalizer. (2) is empty here: with a
        finalizer the replay reset clears only rank-local regions (the shared
        expert_recv_count(_sum) are cleared by the finalizer itself; the
        dispatch rank cache is owner-local); the only peer-written region of
        the local workspace (the rank-local combine records in
        ``fc2_done_counter``) exists only with ``rank_local_combine``,
        excluded below. Writes after the dispatch barrier (token-back rows,
        combine flags) are ordered after every owner's reset by that barrier.
        p2p_split/xnuma and the network backends keep the barrier."""
        _allow_xnuma_elide = self.xnuma is not None
        return (
            _ELIDE_RESET_BARRIER
            and self.call_end_barrier
            and self.comm_backend == "p2p_direct"
            and not self.rank_local_combine
            and (
                (self.xnuma is None and self.barrier_peer_mask == (1 << self.world_size) - 1)
                or _allow_xnuma_elide
            )
        )

    @property
    def barrier_peer_mask(self) -> int:
        if self._barrier_peer_mask is None:
            return (1 << self.world_size) - 1
        return self._barrier_peer_mask

    @barrier_peer_mask.setter
    def barrier_peer_mask(self, mask: int) -> None:
        self._barrier_peer_mask = int(mask)

    def _xnuma_cross(self, rank: int) -> bool:
        """Compile time: ``rank`` is a p2p_split cross-NUMA peer."""
        return self.xnuma is not None and bool((self.xnuma.cross_mask >> rank) & 1)

    def __init__(
        self,
        *,
        dispatch_pull_mode: Literal[
            "token_strided", "tile_cooperative"
        ] = "token_strided",
        dispatch_warps_per_tile: int = 4,
        dispatch_compute_overlap: bool = True,
        dispatch_rank_cache: bool = False,
        dispatch_rank_cache_debug: bool = False,
        rank_local_combine: bool = False,
        streaming_fc12: bool = False,
        k1_ready_queue: bool = False,
        k1_ready_queue_m_tiles: int = 1,
        k1_ready_queue_base: int = 0,
        k1_ready_queue_m_rotation: int = 0,
        k1_expert_order: bool = False,
        k1_expert_ready_offset: int = 0,
        max_tokens_per_rank: int,
        ibgda_dispatch_chunk_tokens: int,
        comm_backend: Literal["p2p_direct", "nvshmem_ibgda"] = "p2p_direct",
        dispatch_warp_count: int = 4,
        **kwargs,
    ) -> None:
        if dispatch_warp_count not in (1, 2, 4):
            raise ValueError(
                "dispatch_warp_count must be 1, 2, or 4, got "
                f"{dispatch_warp_count}"
            )
        self.num_dispatch_warps = dispatch_warp_count
        self.num_dispatch_threads = dispatch_warp_count * self.warp_threads
        self.experts_per_dispatch_pass = self.num_dispatch_threads
        local_rank = kwargs.pop("local_rank")
        fc2_output_dtype = kwargs.pop("fc2_output_dtype", None)
        kwargs["combine_format"] = CombineFormat(
            act_dtype=(
                fc2_output_dtype
                if fc2_output_dtype is not None
                else cutlass.BFloat16
            ),
            scale_dtype=None,
            scale_block=None,
        )
        kwargs["token_back_by_dispatch"] = fc2_output_dtype is not None
        # SM120 sizes the physical dispatch group itself; every warp participates
        # in inherited dispatch_prep and the dispatch-to-scheduler rendezvous.
        super().__init__(active_dispatch_warps=dispatch_warp_count, **kwargs)
        self.local_rank = local_rank
        self.max_tokens_per_rank = max_tokens_per_rank
        if comm_backend not in ("p2p_direct", "nvshmem_ibgda"):
            raise ValueError(
                "comm_backend must be 'p2p_direct' or 'nvshmem_ibgda', got "
                f"{comm_backend!r}."
            )
        self.comm_backend = comm_backend
        self.ibgda_dispatch_chunk_tokens = ibgda_dispatch_chunk_tokens
        if self.ibgda_dispatch_chunk_tokens <= 0:
            raise ValueError("ibgda_dispatch_chunk_tokens must be positive")
        self.ibgda_dispatch_num_chunks = (
            max_tokens_per_rank + self.ibgda_dispatch_chunk_tokens - 1
        ) // self.ibgda_dispatch_chunk_tokens
        self.ibgda_dispatch_ready_words = (
            1 + self.world_size * max_tokens_per_rank
            if comm_backend == "nvshmem_ibgda"
            else 0
        )
        self.ibgda_owner_plan_ready_words = (
            self.world_size * self.num_experts_per_rank
            if comm_backend == "nvshmem_ibgda"
            else 0
        )

        if dispatch_pull_mode not in ("token_strided", "tile_cooperative"):
            raise ValueError(
                "dispatch_pull_mode must be 'token_strided' or "
                f"'tile_cooperative'; got {dispatch_pull_mode!r}."
            )
        if dispatch_warps_per_tile not in (4, 8, 16, 32):
            raise ValueError(
                "dispatch_warps_per_tile must be one of 4/8/16/32, got "
                f"{dispatch_warps_per_tile}."
            )
        if dispatch_warps_per_tile > self.cluster_tile_tokens:
            raise ValueError(
                "dispatch_warps_per_tile must not exceed cluster_tile_tokens; "
                f"got {dispatch_warps_per_tile} > {self.cluster_tile_tokens}."
            )
        self.dispatch_pull_mode = dispatch_pull_mode
        self.dispatch_warps_per_tile = dispatch_warps_per_tile
        self.dispatch_compute_overlap = dispatch_compute_overlap
        self.dispatch_rank_cache = dispatch_rank_cache
        self.dispatch_rank_cache_debug = dispatch_rank_cache_debug
        self.rank_local_combine = rank_local_combine
        self.streaming_fc12 = streaming_fc12
        self.k1_ready_queue = k1_ready_queue
        self.k1_ready_queue_m_tiles = k1_ready_queue_m_tiles
        self.k1_ready_queue_base = k1_ready_queue_base
        if k1_ready_queue_m_rotation < 0:
            raise ValueError(
                "k1_ready_queue_m_rotation must be non-negative, got "
                f"{k1_ready_queue_m_rotation}."
            )
        self.k1_ready_queue_m_rotation = (
            k1_ready_queue_m_rotation % k1_ready_queue_m_tiles
            if k1_ready_queue_m_tiles > 0
            else 0
        )
        if self.k1_ready_queue and dispatch_pull_mode != "token_strided":
            raise ValueError(
                "K1 producer-pushed ready queue requires token_strided dispatch."
            )
        # mainloop_opt bit 64: publish the K1 tiles of a group of an expert's
        # token tiles once all of them are ready (group counter at
        # fc1_ready_counter[k1_expert_ready_offset + first task tile of the
        # group]), M-tile major / token-tile minor.
        self.k1_expert_order = bool(k1_expert_order and k1_ready_queue)
        self.k1_expert_ready_offset = k1_expert_ready_offset
        if comm_backend == "nvshmem_ibgda" and dispatch_pull_mode != "token_strided":
            raise ValueError(
                "nvshmem_ibgda currently requires token_strided dispatch."
            )
    def extra_smem_storage_class(self) -> type:
        hidden_bytes = self.hidden_bytes
        num_total_experts = self.num_total_experts
        pull_buffer_bytes = self.num_dispatch_warps * hidden_bytes
        shared_scratch_i32 = max(
            num_total_experts,
            (pull_buffer_bytes + 3) // 4,
        )

        if self.token_back_standalone:
            @cute.struct
            class TokenCommStorage:
                pull_mbar: cute.struct.MemRange[Int64, self.num_dispatch_warps]
                smem_expert_count: cute.struct.Align[
                    cute.struct.MemRange[Int32, shared_scratch_i32],
                    128,
                ]
                tb_pull_mbar: cute.struct.MemRange[Int64, self.num_token_back_warps]
                tb_pull_buffer: cute.struct.Align[
                    cute.struct.MemRange[
                        Uint8, self.num_token_back_warps * self.tb_chunk_bytes
                    ],
                    128,
                ]

                @property
                def pull_buffer(self):
                    # Route counting ends before dispatch starts consuming
                    # the same bytes as its activation pull buffer.
                    return cute.make_tensor(
                        cute.recast_ptr(
                            self.smem_expert_count.data_ptr(), dtype=Uint8
                        ),
                        cute.make_layout(pull_buffer_bytes),
                    )

            return TokenCommStorage

        @cute.struct
        class TokenCommStorage:
            pull_mbar: cute.struct.MemRange[Int64, self.num_dispatch_warps]
            smem_expert_count: cute.struct.Align[
                cute.struct.MemRange[Int32, shared_scratch_i32],
                128,
            ]

            @property
            def pull_buffer(self):
                # dispatch_prep is complete before any warp reuses this
                # storage as its activation pull buffer.
                return cute.make_tensor(
                    cute.recast_ptr(
                        self.smem_expert_count.data_ptr(), dtype=Uint8
                    ),
                    cute.make_layout(pull_buffer_bytes),
                )

        return TokenCommStorage

    @cute.jit
    def fc1_tma_b_predispatch_spin(self, token_comm_args, work_tile_info):
        if cutlass.const_expr(self.is_swap_ab):
            counter_slot = work_tile_info.cumulative_token_block_count + work_tile_info.tile_n_idx
            peek_threshold = work_tile_info.valid_tokens_in_tile
        else:
            counter_slot = (
                work_tile_info.cumulative_token_block_count
                + work_tile_info.tile_m_idx // cutlass.Int32(self.cluster_shape_mn[0])
            )
            peek_threshold = work_tile_info.valid_tokens_in_cluster

        counter_ptr = token_comm_args.fc1_ready_counter.iterator + counter_slot
        if not work_tile_info.peek_ready:
            _iket.range_push("tma_token_fc1_wait")
            spin_wait(
                counter_ptr,
                lambda v: v >= peek_threshold,
                fail_sleep_cycles=1000,
            )
            _iket.range_pop()
        cute.arch.fence_acq_rel_sys()
        cute.arch.fence_proxy("async.global")

    @cute.jit
    def xnuma_wait_unpack(self, expert_recv_count, src_token_topk_idx, warp_idx, lane_idx,
                          rank_counts=None, cta_linear_id=None, num_sms=None,
                          grid_sync_counter=None):
        """p2p_split, before the dispatch barrier: wait for every cross-NUMA
        source's dispatch commit (value = epoch) and install its record
        (per-expert counts + ``token * topk + slot`` lists) locally.

        When ``cta_linear_id``, ``num_sms``, and ``grid_sync_counter`` are
        provided, all K1 CTAs stripe 2D ``(source_j, local_expert)`` pairs
        across all dispatch warps with 32-lane warp-coalesced reads, allowing
        every source of a power-law hot expert to unpack concurrently as soon
        as its own ``dsig[j]`` arrives. The immediately following
        ``dispatch_barrier`` performs ``software_grid_sync`` before any CTA
        reads ``expert_recv_count``, ``src_token_topk_idx``, or ``rank_counts``."""

        x = self.xnuma
        nthreads = self.num_dispatch_threads
        bar_id = self.dispatch_intra_cta_bar_id
        _parallel = (
            cta_linear_id is not None
            and num_sms is not None
            and grid_sync_counter is not None
        )
        epoch = cute.arch.load(
            cute.make_ptr(Int64, Int64(x.epoch_addr), AddressSpace.gmem, assumed_align=8),
            Int64, sem="acquire", scope="gpu",
        )
        if cutlass.const_expr(_ps.ENABLED):
            if (not _parallel or cta_linear_id == Int32(0)) and warp_idx == Int32(0) and lane_idx == Int32(0):
                _ps.stamp("k1_xwait_in", _gt())
        _cr = bool(getattr(x, "compact_rec", False))
        _rec_len = (
            2 * x.experts_per_rank + x.tokens_per_rank * min(self.num_topk, x.experts_per_rank)
            if _cr
            else x.experts_per_rank * (1 + x.tokens_per_rank)
        )
        tid = warp_idx * Int32(32) + lane_idx
        nwarps = self.num_dispatch_warps
        if cutlass.const_expr(_parallel):
            _n_cross: cutlass.Constexpr[int] = len(x.cross_sources)
            _E: cutlass.Constexpr[int] = x.experts_per_rank
            _total_pairs: cutlass.Constexpr[int] = _n_cross * _E
            _rec_stride: cutlass.Constexpr[int] = x.record_stride or x.record_bytes
            if cutlass.const_expr(_ps.ENABLED):
                if cta_linear_id == Int32(0) and warp_idx == Int32(0):
                    if lane_idx < Int32(_n_cross):
                        sig0 = cute.make_ptr(
                            Int64, Int64(x.dsig_addr) + Int64(lane_idx) * Int64(8),
                            AddressSpace.gmem, assumed_align=8,
                        )
                        v0 = cute.arch.load(sig0, Int64, sem="acquire", scope="sys")
                        while v0 < epoch:
                            v0 = cute.arch.load(sig0, Int64, sem="acquire", scope="sys")
                        t_arr = _gt()
                        _ps.stamp("x_arrive_first", t_arr)
                        _ps.stamp("x_arrive_last", t_arr)
            pair = cta_linear_id * Int32(nwarps) + warp_idx
            pair_stride = num_sms * Int32(nwarps)
            while pair < Int32(_total_pairs):
                j_dyn = pair // Int32(_E)
                e = pair - j_dyn * Int32(_E)
                if lane_idx == Int32(0):
                    sig = cute.make_ptr(
                        Int64, Int64(x.dsig_addr) + Int64(j_dyn) * Int64(8),
                        AddressSpace.gmem, assumed_align=8,
                    )
                    v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
                    while v < epoch:
                        v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
                cute.arch.sync_warp()
                source = Int32(0)
                for q in cutlass.range_constexpr(_n_cross):
                    if j_dyn == Int32(q):
                        source = Int32(x.cross_sources[q])
                rec = cute.make_tensor(
                    cute.make_ptr(Int32, Int64(x.inbox_addr) + Int64(j_dyn) * Int64(_rec_stride),
                                  AddressSpace.gmem, assumed_align=4),
                    cute.make_layout(_rec_len),
                )
                n = rec[e]
                if lane_idx == Int32(0):
                    expert_recv_count[source, e] = Int64(n)
                base_off = (
                    Int32(2 * _E) + rec[Int32(_E) + e]
                    if cutlass.const_expr(_cr)
                    else Int32(_E) + e * Int32(x.tokens_per_rank)
                )
                pos = lane_idx
                while pos < n:
                    entry = rec[base_off + pos]
                    src_token_topk_idx[e, source, pos] = entry
                    if cutlass.const_expr(rank_counts is not None):
                        cute.arch.atomic_add(
                            rank_counts.iterator
                            + Int32(source * self.max_tokens_per_rank)
                            + entry // Int32(self.num_topk),
                            Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
                    pos = pos + Int32(32)
                pair = pair + pair_stride
            if cutlass.const_expr(getattr(x, "chunk_wait_all", False)):
                if cta_linear_id == Int32(0) and warp_idx == Int32(0):
                    if lane_idx < Int32(_n_cross):
                        dsig = cute.make_ptr(
                            Int64, Int64(x.dsig_addr) + Int64(lane_idx) * Int64(8),
                            AddressSpace.gmem, assumed_align=8,
                        )
                        dv = cute.arch.load(dsig, Int64, sem="acquire", scope="sys")
                        while dv < epoch:
                            dv = cute.arch.load(dsig, Int64, sem="acquire", scope="sys")
                        base = Int64(x.inbox_addr) + Int64(lane_idx) * Int64(x.record_stride) + Int64(x.map_off)
                        for c in cutlass.range_constexpr(x.chunks):
                            n_c = ldg_b32_raw(base + Int64(x.tokens_per_rank * 4 + c * 4))
                            if n_c > Int32(0):
                                csig = cute.make_ptr(
                                    Int64, Int64(x.csig_addr) + (Int64(lane_idx) * Int64(x.chunks) + Int64(c)) * Int64(8),
                                    AddressSpace.gmem, assumed_align=8,
                                )
                                cv = cute.arch.load(csig, Int64, sem="acquire", scope="sys")
                                while cv < epoch:
                                    cv = cute.arch.load(csig, Int64, sem="acquire", scope="sys")
            cute.arch.fence_acq_rel_gpu()
            if cutlass.const_expr(_ps.ENABLED):
                software_grid_sync(
                    grid_sync_counter, cta_linear_id, num_sms, tid,
                    num_threads=nthreads,
                )
        else:
            for j in cutlass.range_constexpr(len(x.cross_sources)):
                if lane_idx == Int32(0):
                    sig = cute.make_ptr(
                        Int64, Int64(x.dsig_addr) + Int64(j) * Int64(8),
                        AddressSpace.gmem, assumed_align=8,
                    )
                    v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
                    while v < epoch:
                        v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
                    if cutlass.const_expr(_ps.ENABLED):
                        if warp_idx == Int32(0):
                            t_arr = _gt()
                            _ps.stamp("x_arrive_first", t_arr)
                            _ps.stamp("x_arrive_last", t_arr)
                cute.arch.sync_warp()
                source = x.cross_sources[j]
                rec = cute.make_tensor(
                    cute.make_ptr(Int32, Int64(x.inbox_addr + j * (x.record_stride or x.record_bytes)),
                                  AddressSpace.gmem, assumed_align=4),
                    cute.make_layout(_rec_len),
                )
                e = warp_idx
                while e < Int32(x.experts_per_rank):
                    n = rec[e]
                    if lane_idx == Int32(0):
                        expert_recv_count[source, e] = Int64(n)
                    base_off = (
                        Int32(2 * x.experts_per_rank) + rec[Int32(x.experts_per_rank) + e]
                        if cutlass.const_expr(_cr)
                        else Int32(x.experts_per_rank) + e * Int32(x.tokens_per_rank)
                    )
                    pos = lane_idx
                    while pos < n:
                        entry = rec[base_off + pos]
                        src_token_topk_idx[e, source, pos] = entry
                        if cutlass.const_expr(rank_counts is not None):
                            cute.arch.atomic_add(
                                rank_counts.iterator
                                + Int32(source * self.max_tokens_per_rank)
                                + entry // Int32(self.num_topk),
                                Int32(1),
                                sem="relaxed",
                                scope="gpu",
                            )
                        pos = pos + Int32(32)
                    e = e + Int32(nwarps)
            if cutlass.const_expr(getattr(x, "chunk_wait_all", False)):
                if warp_idx == Int32(0):
                    if lane_idx < Int32(len(x.cross_sources)):
                        base = Int64(x.inbox_addr) + Int64(lane_idx) * Int64(x.record_stride) + Int64(x.map_off)
                        for c in cutlass.range_constexpr(x.chunks):
                            n_c = ldg_b32_raw(base + Int64(x.tokens_per_rank * 4 + c * 4))
                            if n_c > Int32(0):
                                csig = cute.make_ptr(
                                    Int64, Int64(x.csig_addr) + (Int64(lane_idx) * Int64(x.chunks) + Int64(c)) * Int64(8),
                                    AddressSpace.gmem, assumed_align=8,
                                )
                                cv = cute.arch.load(csig, Int64, sem="acquire", scope="sys")
                                while cv < epoch:
                                    cv = cute.arch.load(csig, Int64, sem="acquire", scope="sys")
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier(barrier_id=bar_id, number_of_threads=nthreads)

    @cute.jit
    def xflag_spin(self, addr, tag):
        """Flagged xnuma record word at ``addr``: poll until its high half is
        ``tag`` (the epoch's low 32 bits); returns the whole word."""
        v = ld_relaxed_sys_b64_raw(addr)
        while (v >> Int64(32)) & Int64(0xFFFFFFFF) != tag:
            v = ld_relaxed_sys_b64_raw(addr)
        return v

    @cute.jit
    def xnuma_install_flagged(self, expert_recv_count, src_token_topk_idx, warp_idx, lane_idx,
                              rank_counts=None):
        """``xnuma_wait_unpack`` for flagged records (``XnumaK1Config.rflags``):
        no commit to wait for; each source's record words carry the epoch.
        Threads split by source (``tid % N``); per source they poll offs[E]
        (= R), their experts' offs (counts) and the lists entries
        (``entry | local expert << 24``, ``UNROLL`` loads in flight), install
        them and write the plain record (counts + lists) into the inbox for
        the forwarder. Chunked dispatch: map and aux words are polled by the
        pull. Span dispatch: the span put carries the dispatch commit, which
        the first thread of each source waits for here (the pull reads the
        span as with unflagged records)."""

        x = self.xnuma
        nthreads = self.num_dispatch_threads
        bar_id = self.dispatch_intra_cta_bar_id
        N = len(x.cross_sources)
        E = x.experts_per_rank
        T = x.tokens_per_rank
        GS = nthreads // N  # threads per source (n_cross <= 31 < 32 <= nthreads)
        UNROLL = 4
        epoch = cute.arch.load(
            cute.make_ptr(Int64, Int64(x.epoch_addr), AddressSpace.gmem, assumed_align=8),
            Int64, sem="acquire", scope="gpu",
        )
        tag = epoch & Int64(0xFFFFFFFF)
        tid = warp_idx * Int32(32) + lane_idx
        jj = tid % Int32(N)
        lane_in = tid // Int32(N)
        if lane_in < Int32(GS):
            source = Int32(0)
            for q in cutlass.range_constexpr(N):
                if jj == Int32(q):
                    source = Int32(x.cross_sources[q])
            fb = Int64(x.frx_addr) + Int64(jj) * Int64(x.fstride)
            plain = cute.make_tensor(
                cute.make_ptr(Int32, Int64(x.inbox_addr) + Int64(jj) * Int64(x.record_stride),
                              AddressSpace.gmem, assumed_align=4),
                cute.make_layout(E * (1 + T)),
            )
            if cutlass.const_expr(_ps.ENABLED):
                if lane_in == Int32(0):
                    _ps.stamp("k1_xwait_in", _gt())
            R = Int32(self.xflag_spin(fb + Int64(E * 8), tag) & Int64(0xFFFFFFFF))
            if cutlass.const_expr(_ps.ENABLED):
                if lane_in == Int32(0):
                    t_arr = _gt()
                    _ps.stamp("x_arrive_first", t_arr)
                    _ps.stamp("x_arrive_last", t_arr)
            e = lane_in
            while e < Int32(E):
                o0 = self.xflag_spin(fb + Int64(e) * Int64(8), tag)
                o1 = self.xflag_spin(fb + Int64(e + Int32(1)) * Int64(8), tag)
                n = Int32((o1 - o0) & Int64(0xFFFFFFFF))
                expert_recv_count[source, e] = Int64(n)
                plain[e] = n
                e = e + Int32(GS)
            k = lane_in
            while k < R:
                # UNROLL list words in flight (past R: re-read word E, known landed).
                words = []
                for u in cutlass.range_constexpr(UNROLL):
                    kk = k + Int32(u * GS)
                    wi = Int64(E)
                    if kk < R:
                        wi = Int64(E + 1) + Int64(kk)
                    words.append(ld_relaxed_sys_b64_raw(fb + wi * Int64(8)))
                offs = []
                ents = []
                for u in cutlass.range_constexpr(UNROLL):
                    kk = k + Int32(u * GS)
                    wa = fb + (Int64(E + 1) + Int64(kk)) * Int64(8)
                    if kk >= R:
                        wa = fb + Int64(E * 8)
                    v = words[u]
                    while (v >> Int64(32)) & Int64(0xFFFFFFFF) != tag:
                        v = ld_relaxed_sys_b64_raw(wa)
                    w = Int32(v & Int64(0xFFFFFFFF))
                    le = (w >> Int32(24)) & Int32(0xFF)
                    if kk >= R:
                        le = Int32(0)
                    ents.append(w)
                    offs.append(ld_relaxed_sys_b64_raw(fb + Int64(le) * Int64(8)))
                for u in cutlass.range_constexpr(UNROLL):
                    kk = k + Int32(u * GS)
                    if kk < R:
                        w = ents[u]
                        le = (w >> Int32(24)) & Int32(0xFF)
                        ov = offs[u]
                        oa = fb + Int64(le) * Int64(8)
                        while (ov >> Int64(32)) & Int64(0xFFFFFFFF) != tag:
                            ov = ld_relaxed_sys_b64_raw(oa)
                        pos = kk - Int32(ov & Int64(0xFFFFFFFF))
                        entry = w & Int32(0xFFFFFF)
                        src_token_topk_idx[le, source, pos] = entry
                        plain[Int32(E) + le * Int32(T) + pos] = entry
                        if cutlass.const_expr(rank_counts is not None):
                            cute.arch.atomic_add(
                                rank_counts.iterator
                                + Int32(source * self.max_tokens_per_rank)
                                + entry // Int32(self.num_topk),
                                Int32(1),
                                sem="relaxed",
                                scope="gpu",
                            )
                k = k + Int32(UNROLL * GS)
            if cutlass.const_expr(x.chunks == 0):
                if lane_in == Int32(0):
                    sig = cute.make_ptr(Int64, Int64(x.dsig_addr) + Int64(jj) * Int64(8),
                                        AddressSpace.gmem, assumed_align=8)
                    v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
                    while v < epoch:
                        v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
        cute.arch.fence_acq_rel_gpu()
        cute.arch.barrier(barrier_id=bar_id, number_of_threads=nthreads)

    @cute.jit
    def xnuma_snapshot(self, expert_recv_count_sum, warp_idx, lane_idx):
        """p2p_split, K1 CTA 0, after the dispatch barrier: publish this
        epoch's per-expert totals for the forwarder, then the epoch flag."""

        x = self.xnuma
        nthreads = self.num_dispatch_threads
        tid = warp_idx * Int32(32) + lane_idx
        e = tid
        while e < Int32(x.experts_per_rank):
            v = expert_recv_count_sum[e]
            cute.arch.store(
                cute.make_ptr(Int32, Int64(x.k2tot_addr) + Int64(e) * Int64(4), AddressSpace.gmem, assumed_align=4),
                Int32(v & Int64(0xFFFFFFFF)), sem="relaxed", scope="gpu",
            )
            e = e + Int32(nthreads)
        cute.arch.fence_acq_rel_gpu()
        cute.arch.barrier(barrier_id=self.dispatch_intra_cta_bar_id, number_of_threads=nthreads)
        if tid == Int32(0):
            epoch = cute.arch.load(
                cute.make_ptr(Int64, Int64(x.epoch_addr), AddressSpace.gmem, assumed_align=8),
                Int64, sem="relaxed", scope="gpu",
            )
            cute.arch.store(
                cute.make_ptr(Int64, Int64(x.k2meta_addr), AddressSpace.gmem, assumed_align=8),
                epoch, sem="release", scope="gpu",
            )

    @cute.jit
    def dispatch_barrier(
        self,
        expert_send_count,
        expert_recv_count,
        expert_recv_count_sum,
        nvlink_barrier_signal,
        grid_sync_counter,
        peer_rank_ptr_mapper,
        sm_idx,
        warp_idx,
        lane_idx,
        *,
        num_sms,
        nvlink_barrier_counter=None,
    ):
        # software_grid_sync expects a dispatch-group-relative thread id.
        tid_in_group = warp_idx * Int32(self.warp_threads) + lane_idx

        if cutlass.const_expr(self.rank_local_combine):
            # Contributor counts and route-map entries are peer-written by
            # every dispatch CTA. Flush them before SM0 publishes admission.
            cute.arch.fence_acq_rel_sys()
        software_grid_sync(grid_sync_counter, sm_idx, num_sms, tid_in_group,
                           num_threads=self.num_dispatch_threads)

        if sm_idx == 0:
            for offset in cutlass.range_constexpr(
                0, self.num_total_experts, self.experts_per_dispatch_pass,
            ):
                expert_id = Int32(offset + warp_idx * self.warp_threads + lane_idx)
                if expert_id < Int32(self.num_total_experts):
                    dst_rank = expert_id // Int32(self.num_experts_per_rank)
                    _do_peer_erc = Int32(1)
                    if cutlass.const_expr(self.xnuma is not None):
                        _do_peer_erc = (Int32(self.barrier_peer_mask) >> dst_rank) & Int32(1)
                    if _do_peer_erc != Int32(0):
                        dst_local_expert = expert_id % Int32(self.num_experts_per_rank)
                        status_u64 = cute.arch.load(
                            expert_send_count.iterator + expert_id,
                            Int64,
                            sem="relaxed",
                            scope="gpu",
                        )
                        token_count_u32 = Int32(status_u64 & Int64(0xFFFFFFFF))
                        erc_local_base = expert_recv_count.iterator.toint()
                        erc_elem_off = (
                            Int32(self.local_rank) * Int32(self.num_experts_per_rank) + dst_local_expert
                        ) * Int32(8)
                        erc_peer_addr = peer_rank_ptr_mapper.map(
                            erc_local_base, dst_rank, Int64(erc_elem_off),
                        )
                        stg_b64_raw(erc_peer_addr, Int64(token_count_u32))
            cute.arch.fence_acq_rel_sys()
        cute.arch.barrier(
            barrier_id=self.dispatch_intra_cta_bar_id,
            number_of_threads=self.num_dispatch_threads,
        )

        self.nvlink_barrier(
            nvlink_barrier_signal,
            nvlink_barrier_counter,
            grid_sync_counter,
            peer_rank_ptr_mapper,
            sm_idx,
            warp_idx,
            lane_idx,
            slot=0,
            num_sms=num_sms,
            prologue_grid_sync=False,
            epilogue_grid_sync=True,
        )

        if sm_idx == 0:
            for offset in cutlass.range_constexpr(
                0, self.num_experts_per_rank, self.experts_per_dispatch_pass,
            ):
                local_expert = Int32(offset + warp_idx * self.warp_threads + lane_idx)
                if local_expert < Int32(self.num_experts_per_rank):
                    total_count = Int32(0)
                    for rank in cutlass.range_constexpr(0, self.world_size, 1):
                        packed = expert_recv_count[rank, local_expert]
                        total_count = total_count + Int32(packed & Int64(0xFFFFFFFF))
                    publishers = Int64(self.world_size) * Int64(num_sms)
                    expert_recv_count_sum[local_expert] = (
                        (publishers << Int64(32))
                        | (Int64(total_count) & Int64(0xFFFFFFFF))
                    )
            cute.arch.fence_acq_rel_gpu()

        software_grid_sync(
            grid_sync_counter,
            sm_idx,
            num_sms,
            tid_in_group,
            num_threads=self.num_dispatch_threads,
        )

    @cute.jit
    def _push_k1_ready_queue(
        self,
        queue_desc,
        queue_ready,
        queue_state,
        *,
        expert_idx,
        tile_m_idx,
        tile_n_idx,
        cumulative_data,
        cumulative_sf,
        cumulative_token_block,
        valid_tokens,
    ):
        queue_idx = cute.arch.atomic_add(
            queue_state.iterator + Int32(4),
            Int32(1),
            scope="gpu",
        )
        queue_pos = Int32(self.k1_ready_queue_base) + queue_idx
        desc_base = queue_pos * Int32(7)
        queue_desc[desc_base + Int32(0)] = expert_idx
        queue_desc[desc_base + Int32(1)] = tile_m_idx
        queue_desc[desc_base + Int32(2)] = tile_n_idx
        queue_desc[desc_base + Int32(3)] = cumulative_data
        queue_desc[desc_base + Int32(4)] = cumulative_sf
        queue_desc[desc_base + Int32(5)] = cumulative_token_block
        queue_desc[desc_base + Int32(6)] = valid_tokens
        cute.arch.fence_acq_rel_gpu()
        cute.arch.store(
            queue_ready.iterator + queue_pos,
            Int32(1),
            sem="release",
            scope="gpu",
        )

    @cute.jit
    def _push_k1_ready_work_tiles(
        self,
        queue_desc,
        queue_ready,
        queue_state,
        *,
        expert_idx,
        tile_n_idx,
        cumulative_data,
        cumulative_sf,
        cumulative_token_block,
        valid_tokens,
        lane_idx,
        leader_lane,
    ):
        queue_begin = Int32(0)
        if lane_idx == leader_lane:
            queue_begin = cute.arch.atomic_add(
                queue_state.iterator + Int32(4),
                Int32(self.k1_ready_queue_m_tiles),
                scope="gpu",
            )
        queue_begin = cute.arch.shuffle_sync(
            queue_begin,
            offset=leader_lane,
            mask=0xFFFFFFFF,
            mask_and_clamp=31,
        )
        if cutlass.const_expr(getattr(self, "k1_static_order", False) or _K1_STATIC_ORDER_ENV):
            # Static order: the (expert, token tile) block lands at its dense
            # expert-major position (task tiles before it x M tiles), so the
            # first queue claims are known before dispatch (t=0 weight
            # prefetch). The counter above still advances by the same amount,
            # so the DONE sentinels land right after the last tile.
            queue_begin = (
                cumulative_token_block + tile_n_idx
            ) * Int32(self.k1_ready_queue_m_tiles)
        for work_batch in cutlass.range_constexpr(
            0, (self.k1_ready_queue_m_tiles + 31) // 32
        ):
            linear_tile_m_idx = (
                Int32(work_batch * 32) + lane_idx
            )
            if linear_tile_m_idx < Int32(self.k1_ready_queue_m_tiles):
                tile_m_idx = linear_tile_m_idx
                if cutlass.const_expr(self.k1_ready_queue_m_rotation != 0):
                    # Keep queue positions dense while rotating descriptors;
                    # consumers still dequeue every tile exactly once.
                    tile_m_idx = (
                        linear_tile_m_idx
                        + tile_n_idx
                        * Int32(self.k1_ready_queue_m_rotation)
                    ) % Int32(self.k1_ready_queue_m_tiles)
                queue_pos = (
                    Int32(self.k1_ready_queue_base)
                    + queue_begin
                    + linear_tile_m_idx
                )
                desc_base = queue_pos * Int32(7)
                queue_desc[desc_base + Int32(0)] = expert_idx
                queue_desc[desc_base + Int32(1)] = tile_m_idx
                queue_desc[desc_base + Int32(2)] = tile_n_idx
                queue_desc[desc_base + Int32(3)] = cumulative_data
                queue_desc[desc_base + Int32(4)] = cumulative_sf
                queue_desc[desc_base + Int32(5)] = cumulative_token_block
                queue_desc[desc_base + Int32(6)] = valid_tokens
        cute.arch.sync_warp()
        cute.arch.fence_acq_rel_gpu()
        for work_batch in cutlass.range_constexpr(
            0, (self.k1_ready_queue_m_tiles + 31) // 32
        ):
            tile_m_idx = Int32(work_batch * 32) + lane_idx
            if tile_m_idx < Int32(self.k1_ready_queue_m_tiles):
                # fence_acq_rel_gpu above + a strong store = release pattern;
                # a per-store release would fence once per descriptor batch.
                cute.arch.store(
                    queue_ready.iterator
                    + Int32(self.k1_ready_queue_base)
                    + queue_begin
                    + tile_m_idx,
                    Int32(1),
                    sem=_PUBLISH_SEM,
                    scope="gpu",
                )

    @cute.jit
    def _push_k1_ready_expert_tiles(
        self,
        queue_desc,
        queue_ready,
        queue_state,
        *,
        expert_idx,
        expert_tokens,
        tile_n_begin,
        n_blocks,
        cumulative_data,
        cumulative_sf,
        cumulative_token_block,
        lane_idx,
        leader_lane,
    ):
        """Publish every K1 tile of token tiles ``tile_n_begin ..
        tile_n_begin + n_blocks - 1`` of one expert (mainloop_opt bit 64).

        Position ``j`` holds M tile ``j // n_blocks`` of token tile
        ``tile_n_begin + j % n_blocks``: the CTAs claiming consecutive
        positions read the same weight tile at about the same time, so each
        weight tile is streamed from DRAM once per group instead of once per
        token tile. The queue counter advances by the same total as the
        per-token-tile pushes, so the DONE sentinels still land right after
        the last tile.
        """
        tile_tokens = Int32(self.cluster_tile_tokens)
        total = n_blocks * Int32(self.k1_ready_queue_m_tiles)
        queue_begin = Int32(0)
        if lane_idx == leader_lane:
            queue_begin = cute.arch.atomic_add(
                queue_state.iterator + Int32(4),
                total,
                scope="gpu",
            )
        queue_begin = cute.arch.shuffle_sync(
            queue_begin,
            offset=leader_lane,
            mask=0xFFFFFFFF,
            mask_and_clamp=31,
        )
        if cutlass.const_expr(getattr(self, "k1_static_order", False) or _K1_STATIC_ORDER_ENV):
            # Static order (t=0 prefetch): a group covers the contiguous task
            # tiles tile_n_begin .. +n_blocks-1 of the expert, i.e. exactly the
            # dense expert-major positions the per-tile pushes would use, so
            # both kinds of publish share one collision-free layout.
            queue_begin = (
                cumulative_token_block + tile_n_begin
            ) * Int32(self.k1_ready_queue_m_tiles)
        for j in cutlass.range(lane_idx, total, 32, unroll=1):
            tile_m_idx = j // n_blocks
            tile_n_idx = j - tile_m_idx * n_blocks
            if cutlass.const_expr(_K1_EXPERT_NMAJOR_ENV):
                tile_n_idx = j // Int32(self.k1_ready_queue_m_tiles)
                tile_m_idx = j - tile_n_idx * Int32(
                    self.k1_ready_queue_m_tiles
                )
            tile_n_idx = tile_n_idx + tile_n_begin
            valid_tokens = cutlass.min(
                tile_tokens, expert_tokens - tile_n_idx * tile_tokens
            )
            desc_base = (
                Int32(self.k1_ready_queue_base) + queue_begin + j
            ) * Int32(7)
            queue_desc[desc_base + Int32(0)] = expert_idx
            queue_desc[desc_base + Int32(1)] = tile_m_idx
            queue_desc[desc_base + Int32(2)] = tile_n_idx
            queue_desc[desc_base + Int32(3)] = cumulative_data
            queue_desc[desc_base + Int32(4)] = cumulative_sf
            queue_desc[desc_base + Int32(5)] = cumulative_token_block
            queue_desc[desc_base + Int32(6)] = valid_tokens
        cute.arch.sync_warp()
        cute.arch.fence_acq_rel_gpu()
        for j in cutlass.range(lane_idx, total, 32, unroll=1):
            cute.arch.store(
                queue_ready.iterator
                + Int32(self.k1_ready_queue_base)
                + queue_begin
                + j,
                Int32(1),
                sem=_PUBLISH_SEM,
                scope="gpu",
            )

    @cute.jit
    def dispatch_pull(
        self,
        token_comm_storage,
        input_token_buffer,
        input_sf_buffer,
        input_topk_weights_buffer,
        sf_staging_buffer,
        src_token_topk_idx,
        expert_recv_count,
        expert_recv_count_sum,
        fc1_input_token_buffer,
        fc1_input_sf_buffer,
        fc1_input_topk_weights_buffer,
        fc1_ready_counter,
        k1_ready_queue_desc,
        k1_ready_queue_ready,
        k1_ready_queue_state,
        token_src_metadata,
        dispatch_rank_cache_state,
        dispatch_rank_cache_sf_axis,
        dispatch_rank_cache_debug,
        peer_rank_ptr_mapper,
        sm_idx,
        warp_idx,
        lane_idx,
        *,
        num_sms,
    ):
        if cutlass.const_expr(self.comm_backend == "nvshmem_ibgda"):
            return self._dispatch_pull_token_strided(
                token_comm_storage,
                input_token_buffer,
                input_sf_buffer,
                input_topk_weights_buffer,
                sf_staging_buffer,
                src_token_topk_idx,
                expert_recv_count,
                expert_recv_count_sum,
                fc1_input_token_buffer,
                fc1_input_sf_buffer,
                fc1_input_topk_weights_buffer,
                fc1_ready_counter,
                k1_ready_queue_desc,
                k1_ready_queue_ready,
                k1_ready_queue_state,
                token_src_metadata,
                dispatch_rank_cache_state,
                dispatch_rank_cache_sf_axis,
                dispatch_rank_cache_debug,
                peer_rank_ptr_mapper,
                sm_idx,
                warp_idx,
                lane_idx,
                num_sms=num_sms,
            )
        if cutlass.const_expr(self.dispatch_pull_mode == "tile_cooperative"):
            return self._dispatch_pull_tile_cooperative(
                token_comm_storage,
                input_token_buffer,
                input_sf_buffer,
                input_topk_weights_buffer,
                src_token_topk_idx,
                expert_recv_count,
                expert_recv_count_sum,
                fc1_input_token_buffer,
                fc1_input_sf_buffer,
                fc1_input_topk_weights_buffer,
                fc1_ready_counter,
                token_src_metadata,
                peer_rank_ptr_mapper,
                sm_idx,
                warp_idx,
                lane_idx,
                num_sms=num_sms,
            )
        return self._dispatch_pull_token_strided(
            token_comm_storage,
            input_token_buffer,
            input_sf_buffer,
            input_topk_weights_buffer,
            sf_staging_buffer,
            src_token_topk_idx,
            expert_recv_count,
            expert_recv_count_sum,
            fc1_input_token_buffer,
            fc1_input_sf_buffer,
            fc1_input_topk_weights_buffer,
            fc1_ready_counter,
            k1_ready_queue_desc,
            k1_ready_queue_ready,
            k1_ready_queue_state,
            token_src_metadata,
            dispatch_rank_cache_state,
            dispatch_rank_cache_sf_axis,
            dispatch_rank_cache_debug,
            peer_rank_ptr_mapper,
            sm_idx,
            warp_idx,
            lane_idx,
            num_sms=num_sms,
        )

    @cute.jit
    def _dispatch_pull_token_strided(
        self,
        token_comm_storage,
        input_token_buffer,
        input_sf_buffer,
        input_topk_weights_buffer,
        sf_staging_buffer,
        src_token_topk_idx,
        expert_recv_count,
        expert_recv_count_sum,
        fc1_input_token_buffer,
        fc1_input_sf_buffer,
        fc1_input_topk_weights_buffer,
        fc1_ready_counter,
        k1_ready_queue_desc,
        k1_ready_queue_ready,
        k1_ready_queue_state,
        token_src_metadata,
        dispatch_rank_cache_state,
        dispatch_rank_cache_sf_axis,
        dispatch_rank_cache_debug,
        peer_rank_ptr_mapper,
        sm_idx,
        warp_idx,
        lane_idx,
        *,
        num_sms,
    ):
        # MemRange does not support dynamic indexing here; use raw pointers.
        pull_mbar_ptr = token_comm_storage.pull_mbar.data_ptr()
        pull_buffer_ptr = token_comm_storage.pull_buffer.iterator
        mbar_ptr_warp = pull_mbar_ptr + warp_idx
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(mbar_ptr_warp, 1)
        cute.arch.sync_warp()


        phase_bit = Int32(0)

        # Chunked cross-NUMA dispatch (XnumaK1Config.chunks): bit j*chunks+c
        # is set once this warp saw chunk c of cross source j land.
        _xchunk = self.xnuma is not None and getattr(self.xnuma, "chunks", 0) > 0
        _xchunk_wide = _xchunk and (
            len(self.xnuma.cross_sources) * int(self.xnuma.chunks) > 64
        )
        xready = Int64(0)
        xready_hi = Int64(0)
        xepoch = Int64(0)
        if cutlass.const_expr(_xchunk):
            xepoch = cute.arch.load(
                cute.make_ptr(Int64, Int64(self.xnuma.epoch_addr), AddressSpace.gmem, assumed_align=8),
                Int64, sem="acquire", scope="gpu",
            )
        # Flagged records (XnumaK1Config.rflags): map / aux words of a cross
        # source are polled for this epoch's tag.
        _xflag = _xchunk and getattr(self.xnuma, "rflags", False)
        xtag = xepoch & Int64(0xFFFFFFFF)

        current_expert_idx = Int32(-1)
        expert_start_idx = Int32(0)
        expert_end_idx = Int32(0)
        expert_pool_block_offset = Int32(0)
        expert_task_tile_offset = Int32(0)
        # SF rows use their own padding; token and SF pool offsets can diverge.
        expert_sf_pool_block_offset = Int32(0)

        # ── Release-flag batching ────────────────────────────────────────
        # Delay fc1-ready counter publication with the same rotating-lane
        # tracker used by the epilogue.  Each token's TMA store to the FC1 pool
        # is drained CTA-locally by ``cp_async_bulk_wait_group(0)`` before its
        # release target is accumulated; the eventual red.release.gpu add
        # publishes the corresponding pool data to GPU scope.
        flag_tracker = GpuReleaseFlagBatchTracker(
            flag_addr=Int64(0),
            cumulated_flags=Int32(0),
            phase=Int32(0),
            tid=lane_idx,
        )

        stored_rank_count_lane = Int32(0)

        NUM_EXPERTS_PER_LANE: cutlass.Constexpr[int] = (
            self.num_experts_per_rank + 31
        ) // 32
        stored_num_tokens_per_expert = []
        for _ in cutlass.range_constexpr(0, NUM_EXPERTS_PER_LANE, 1):
            stored_num_tokens_per_expert.append(Int32(0))
        for i in cutlass.range_constexpr(0, NUM_EXPERTS_PER_LANE, 1):
            e_idx_for_lane = Int32(i * self.warp_threads) + lane_idx
            if e_idx_for_lane < Int32(self.num_experts_per_rank):
                sum_packed_init = expert_recv_count_sum[e_idx_for_lane]
                stored_num_tokens_per_expert[i] = Int32(
                    Int64(sum_packed_init) & Int64(0xFFFFFFFF)
                )
        cute.arch.sync_warp()

        num_global_warps: cutlass.Constexpr[int] = num_sms * self.num_dispatch_warps
        token_idx = sm_idx * Int32(self.num_dispatch_warps) + warp_idx

        _iket_pull_emit = (
            (sm_idx == Int32(0))
            and (warp_idx == Int32(0))
            and (lane_idx == Int32(0))
        )

        while current_expert_idx < Int32(self.num_experts_per_rank):
            if _iket_pull_emit:
                _iket.range_push("Pull.ChooseToken")
            if cutlass.const_expr(_ps.ENABLED):
                ps_t0 = _gt()
            old_expert_idx = current_expert_idx
            while (token_idx >= expert_end_idx) and (
                current_expert_idx < Int32(self.num_experts_per_rank)
            ):
                prev_valid_count = expert_end_idx - expert_start_idx
                prev_block_count = (
                    prev_valid_count + Int32(self.token_padding_block) - Int32(1)
                ) // Int32(self.token_padding_block)
                expert_pool_block_offset = (
                    expert_pool_block_offset + prev_block_count
                )
                # Mirror cumul for the release-counter granularity (self.cluster_tile_tokens).
                prev_task_tile_count = (
                    prev_valid_count + Int32(self.cluster_tile_tokens) - Int32(1)
                ) // Int32(self.cluster_tile_tokens)
                expert_task_tile_offset = (
                    expert_task_tile_offset + prev_task_tile_count
                )
                # Mirror cumul for the SF axis granularity (self.sf_padding_block).
                prev_sf_block_count = (
                    prev_valid_count + Int32(self.sf_padding_block) - Int32(1)
                ) // Int32(self.sf_padding_block)
                expert_sf_pool_block_offset = (
                    expert_sf_pool_block_offset + prev_sf_block_count
                )
                current_expert_idx = current_expert_idx + Int32(1)
                if current_expert_idx < Int32(self.num_experts_per_rank):
                    expert_start_idx = expert_end_idx
                    valid_value = Int32(0)
                    for i in cutlass.range_constexpr(
                        0, NUM_EXPERTS_PER_LANE, 1
                    ):
                        if current_expert_idx == Int32(i * self.warp_threads) + lane_idx:
                            valid_value = stored_num_tokens_per_expert[i]
                    total_for_expert = cute.arch.shuffle_sync(
                        valid_value, current_expert_idx % Int32(self.warp_threads)
                    )
                    expert_end_idx = expert_end_idx + total_for_expert

            if current_expert_idx < Int32(self.num_experts_per_rank):
                if old_expert_idx != current_expert_idx:
                    if lane_idx < Int32(self.world_size):
                        stored_rank_count_lane = Int32(
                            expert_recv_count[lane_idx, current_expert_idx]
                        )
                    else:
                        stored_rank_count_lane = Int32(0)

                token_idx_in_expert = token_idx - expert_start_idx
                slot_idx = token_idx_in_expert
                offset = Int32(0)
                remaining_lane = stored_rank_count_lane

                current_rank_in_expert_idx = Int32(0)
                token_idx_in_rank = Int32(0)

                decided = Int32(0)
                for _round in cutlass.range_constexpr(0, self.world_size + 1, 1):
                    if decided == Int32(0):
                        active = remaining_lane > Int32(0)
                        mask = cute.arch.vote_ballot_sync(active)
                        num_active_ranks = Int32(cute.arch.popc(Int32(mask)))
                        v_for_min = Int32(0x7FFFFFFF)
                        if active:
                            v_for_min = remaining_lane
                        length = Int32(
                            cute.arch.warp_redux_sync(v_for_min, "min")
                        )

                        if num_active_ranks > Int32(0):
                            num_round_tokens = length * num_active_ranks
                            if slot_idx < num_round_tokens:
                                slot_idx_in_round = slot_idx % num_active_ranks
                                current_rank_in_expert_idx = fns_b32(
                                    Int32(mask),
                                    Int32(0),
                                    slot_idx_in_round + Int32(1),
                                )
                                token_idx_in_rank = offset + (
                                    slot_idx // num_active_ranks
                                )
                                decided = Int32(1)
                            else:
                                slot_idx = slot_idx - num_round_tokens
                                offset = offset + length
                                if remaining_lane > length:
                                    remaining_lane = remaining_lane - length
                                else:
                                    remaining_lane = Int32(0)
                        else:
                            decided = Int32(1)

                if _iket_pull_emit:
                    _iket.range_pop()  # Pull.ChooseToken
                    _iket.range_push("Pull.TMA_NVLink_Roundtrip")
                if cutlass.const_expr(_ps.ENABLED):
                    ps_t1 = _gt()

                # Count/pool extents are published before K1 starts, but the
                # source/expert route list is copied independently as its
                # compact sideband chunk arrives.  Do not consume a stale
                # metadata row from the previous replay.
                if cutlass.const_expr(self.comm_backend == "nvshmem_ibgda"):
                    if lane_idx == Int32(0):
                        owner_plan_ready_idx = (
                            Int32(self.ibgda_dispatch_ready_words)
                            + current_rank_in_expert_idx
                            * Int32(self.num_experts_per_rank)
                            + current_expert_idx
                        )
                        dispatch_epoch = sf_staging_buffer[Int32(0)]
                        spin_wait(
                            sf_staging_buffer.iterator
                            + owner_plan_ready_idx,
                            lambda value: value >= dispatch_epoch,
                            fail_sleep_cycles=500,
                        )
                    cute.arch.sync_warp()
                src_token_topk = Uint32(
                    src_token_topk_idx[
                        current_expert_idx,
                        current_rank_in_expert_idx,
                        token_idx_in_rank,
                    ]
                )
                src_token = Int32(src_token_topk // Uint32(self.num_topk))
                src_topk = Int32(src_token_topk % Uint32(self.num_topk))

                sf_token_in_pool_axis = (
                    expert_sf_pool_block_offset * Int32(self.sf_padding_block)
                    + token_idx_in_expert
                )
                pool_token_idx = (
                    expert_pool_block_offset * Int32(self.token_padding_block)
                    + token_idx_in_expert
                )
                source_token_key = (
                    current_rank_in_expert_idx
                    * Int32(self.max_tokens_per_rank)
                    + src_token
                )
                cache_key = Int32(0)
                cache_old = Int32(0)
                cache_owner = Int32(0)
                cache_master_pool = Int32(0)
                cache_master_sf_axis = Int32(0)
                if cutlass.const_expr(
                    self.dispatch_rank_cache
                    and self.comm_backend == "p2p_direct"
                ):
                    cache_key = source_token_key
                    if lane_idx == Int32(0):
                        cache_old = atomic_cas_gpu_i32_raw(
                            (dispatch_rank_cache_state.iterator + cache_key).toint(),
                            Int32(0),
                            -(pool_token_idx + Int32(1)),
                        )
                    cache_old = cute.arch.shuffle_sync(cache_old, offset=0)
                    if cache_old == Int32(0):
                        cache_owner = Int32(1)
                    elif cache_old > Int32(0):
                        cache_master_pool = cache_old - Int32(1)
                        if lane_idx == Int32(0):
                            cache_master_sf_axis = ldg_acquire_gpu_b32_raw(
                                dispatch_rank_cache_sf_axis.iterator.toint()
                                + Int64(cache_key) * Int64(4)
                            )
                        cache_master_sf_axis = cute.arch.shuffle_sync(
                            cache_master_sf_axis, offset=0
                        )

                    if cutlass.const_expr(self.dispatch_rank_cache_debug):
                        if lane_idx == Int32(0):
                            if cache_old == Int32(0):
                                cute.arch.atomic_add(
                                    dispatch_rank_cache_debug.iterator,
                                    Int32(1),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            elif cache_old > Int32(0):
                                cute.arch.atomic_add(
                                    dispatch_rank_cache_debug.iterator + Int32(1),
                                    Int32(1),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            else:
                                cute.arch.atomic_add(
                                    dispatch_rank_cache_debug.iterator + Int32(2),
                                    Int32(1),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            if current_rank_in_expert_idx != Int32(self.local_rank):
                                cute.arch.atomic_add(
                                    dispatch_rank_cache_debug.iterator + Int32(3),
                                    Int32(1),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                if cache_old > Int32(0):
                                    cute.arch.atomic_add(
                                        dispatch_rank_cache_debug.iterator
                                        + Int32(4),
                                        Int32(1),
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                if cutlass.const_expr(self.rank_local_combine):
                    # One dispatch warp owns this pool row. The map is reset
                    # before every replay, so absent routes cannot reuse an old
                    # pool index.
                    source_token_key = (
                        current_rank_in_expert_idx
                        * Int32(self.max_tokens_per_rank)
                        + src_token
                    )
                    if lane_idx == Int32(0):
                        sf_staging_buffer[source_token_key, src_topk] = pool_token_idx
                sf_passes: cutlass.Constexpr[int] = (
                    self.sf_uint32_per_token + 31
                ) // 32
                sf_vals = []
                for _ in cutlass.range_constexpr(0, sf_passes, 1):
                    sf_vals.append(Int32(0))
                weight = Float32(0.0)
                if cutlass.const_expr(self.comm_backend == "nvshmem_ibgda"):
                    # Sparse streaming dispatch publishes readiness for the
                    # exact source token after activation, scale factors and
                    # top-k weights have all reached local HBM. Word zero
                    # carries the current replay epoch so stale flags from a
                    # previous invocation cannot release K1 early.
                    dispatch_ready_idx = (
                        Int32(1)
                        + current_rank_in_expert_idx
                        * Int32(self.max_tokens_per_rank)
                        + src_token
                    )
                    if lane_idx == Int32(0):
                        dispatch_epoch = sf_staging_buffer[Int32(0)]
                        spin_wait(
                            sf_staging_buffer.iterator + dispatch_ready_idx,
                            lambda value: value >= dispatch_epoch,
                            fail_sleep_cycles=500,
                        )
                    cute.arch.sync_warp()
                    staged_token = (
                        current_rank_in_expert_idx
                        * Int32(self.max_tokens_per_rank)
                        + src_token
                    )
                    src_token_i32 = cute.make_tensor(
                        cute.recast_ptr(input_token_buffer.iterator, dtype=Int32),
                        cute.make_layout(
                            input_token_buffer.shape[0]
                            * (self.hidden_bytes // 4)
                        ),
                    )
                    dst_token_i32 = cute.make_tensor(
                        cute.recast_ptr(fc1_input_token_buffer.iterator, dtype=Int32),
                        cute.make_layout(
                            fc1_input_token_buffer.shape[0]
                            * (self.hidden_bytes // 4)
                        ),
                    )
                    token_i32_base = (
                        staged_token * Int32(self.hidden_bytes // 4)
                    )
                    pool_i32_base = (
                        pool_token_idx * Int32(self.hidden_bytes // 4)
                    )
                    for j in cutlass.range(
                        lane_idx,
                        self.hidden_bytes // 4,
                        self.warp_threads,
                        unroll=1,
                    ):
                        dst_token_i32[pool_i32_base + j] = src_token_i32[
                            token_i32_base + j
                        ]

                    sf_stage_base = Int64(
                        self.ibgda_dispatch_ready_words
                        + self.ibgda_owner_plan_ready_words
                    ) + Int64(pool_token_idx) * Int64(
                        self.sf_uint32_per_token
                    )
                    staged_sf_base = Int64(staged_token) * Int64(
                        self.sf_uint32_per_token
                    )
                    input_sf_i32 = cute.make_tensor(
                        cute.recast_ptr(input_sf_buffer.iterator, dtype=Int32),
                        cute.make_layout(
                            input_sf_buffer.shape[0]
                            * self.sf_uint32_per_token
                        ),
                    )
                    for i in cutlass.range_constexpr(0, sf_passes, 1):
                        j = Int32(i * self.warp_threads) + lane_idx
                        if j < Int32(self.sf_uint32_per_token):
                            sf_value = input_sf_i32[
                                staged_sf_base + Int64(j)
                            ]
                            sf_staging_buffer[sf_stage_base + Int64(j)] = sf_value
                            sf_vals[i] = sf_value
                    if lane_idx == Int32(0):
                        # The IBGDA receive buffer is a contiguous 2-D
                        # ``(world * tokens, topk)`` tensor. A scalar CuTe
                        # coordinate follows the tensor layout and is not a
                        # raw linear pointer offset for this row-major layout.
                        # Use an explicit 1-D view before applying the packed
                        # staged-token/top-k index.
                        input_weight_f32 = cute.make_tensor(
                            cute.recast_ptr(
                                input_topk_weights_buffer.iterator,
                                dtype=Float32,
                            ),
                            cute.make_layout(
                                input_topk_weights_buffer.shape[0]
                                * self.num_topk
                            ),
                        )
                        weight = input_weight_f32[
                            Int64(staged_token) * Int64(self.num_topk)
                            + Int64(src_topk)
                        ]
                else:
                    cur_peer_offset = peer_rank_ptr_mapper.map(
                        Int64(0), current_rank_in_expert_idx, Int64(0)
                    )
                    if cutlass.const_expr(self.push is not None):
                        # Same-NUMA remote source: read its pushed rows from
                        # the local shadow (cross-NUMA sources keep their
                        # xnuma shadow segment, this rank its own inputs).
                        if current_rank_in_expert_idx != Int32(self.local_rank):
                            if (Int32(self.push.peer_mask) >> current_rank_in_expert_idx) & Int32(1) == Int32(1):
                                cur_peer_offset = (
                                    Int64(current_rank_in_expert_idx) + Int64(1)
                                ) * Int64(self.push.stride)
                        # Peer-written (generic proxy) rows feed a TMA load.
                        cute.arch.fence_proxy("async.global")
                    inp_tok_local_base = input_token_buffer.iterator.toint()
                    inp_sf_local_base = input_sf_buffer.iterator.toint()
                    inp_w_local_base = input_topk_weights_buffer.iterator.toint()
                    _xpack = self.xnuma is not None and getattr(self.xnuma, "pack", False)
                    if cutlass.const_expr(_xchunk):
                        # Chunked cross-NUMA dispatch: map[token] in the
                        # source's inbox gives the packed row and its chunk;
                        # wait (once per warp and chunk) for the chunk's
                        # commit, then read the row from the shadow and its
                        # scales / weight from the inbox aux rows.
                        xc = self.xnuma
                        row_tok = src_token
                        xflagrow = Int32(0)
                        sf_row_addr = (
                            inp_sf_local_base
                            + cur_peer_offset
                            + Int64(src_token * Int32(self.sf_uint32_per_token * 4))
                        )
                        w_row_addr = (
                            inp_w_local_base
                            + cur_peer_offset
                            + Int64(src_token * Int32(self.num_topk * 4))
                        )
                        if (Int64(xc.cross_mask) >> Int64(current_rank_in_expert_idx)) & Int64(1) == Int64(1):
                            xj = Int32(0)
                            for q in cutlass.range_constexpr(len(xc.cross_sources)):
                                if current_rank_in_expert_idx == Int32(xc.cross_sources[q]):
                                    xj = Int32(q)
                            rec_base = Int64(xc.inbox_addr) + Int64(xj) * Int64(xc.record_stride)
                            xmw = Int64(0)
                            if cutlass.const_expr(_xflag):
                                # offs[E] (R) was polled by CTA 0 before the
                                # dispatch barrier; map at word E + 1 + R.
                                rec_base = Int64(xc.frx_addr) + Int64(xj) * Int64(xc.fstride)
                                xmw = Int64(xc.experts_per_rank + 1) + (
                                    ld_relaxed_sys_b64_raw(rec_base + Int64(xc.experts_per_rank * 8)) & Int64(0xFFFFFFFF))
                                mv = Int32(self.xflag_spin(rec_base + (xmw + Int64(src_token)) * Int64(8), xtag)
                                           & Int64(0xFFFFFFFF))
                                xflagrow = Int32(1)
                            else:
                                mv = ldg_b32_raw(rec_base + Int64(xc.map_off) + Int64(src_token * Int32(4)))
                            row_tok = mv & Int32(0xFFFFFF)
                            xbit = xj * Int32(xc.chunks) + (mv >> Int32(24))
                            if cutlass.const_expr(_xchunk_wide):
                                _xr_word = xready
                                if xbit >= Int32(64):
                                    _xr_word = xready_hi
                                _xr_seen = (_xr_word >> Int64(xbit & Int32(63))) & Int64(1)
                            else:
                                _xr_seen = (xready >> Int64(xbit)) & Int64(1)
                            if _xr_seen == Int64(0):
                                if cutlass.const_expr(_ps.ENABLED):
                                    ps_xw0 = _gt()
                                if lane_idx == Int32(0):
                                    csig = cute.make_ptr(
                                        Int64, Int64(xc.csig_addr) + Int64(xbit) * Int64(8),
                                        AddressSpace.gmem, assumed_align=8,
                                    )
                                    cv = cute.arch.load(csig, Int64, sem="acquire", scope="sys")
                                    while cv < xepoch:
                                        cv = cute.arch.load(csig, Int64, sem="acquire", scope="sys")
                                cute.arch.sync_warp()
                                cute.arch.fence_acq_rel_sys()
                                # NIC-written chunk rows feed TMA loads; fence once per chunk arrival.
                                cute.arch.fence_proxy("async.global")
                                if cutlass.const_expr(_xchunk_wide):
                                    _xr_bit = Int64(1) << Int64(xbit & Int32(63))
                                    if xbit >= Int32(64):
                                        xready_hi = xready_hi | _xr_bit
                                    else:
                                        xready = xready | _xr_bit
                                else:
                                    xready = xready | (Int64(1) << Int64(xbit))
                                if cutlass.const_expr(_ps.ENABLED):
                                    if lane_idx == Int32(0):
                                        ps_xw1 = _gt()
                                        _ps.stamp("pull_xwait_ns", ps_xw1 - ps_xw0)
                                        _ps.stamp("k1_xchunk_last", ps_xw1)
                            if cutlass.const_expr(_xflag):
                                sf_row_addr = rec_base + (
                                    xmw + Int64(xc.tokens_per_rank + xc.chunks)
                                    + Int64(row_tok) * Int64(xc.aux_words)) * Int64(8)
                                w_row_addr = sf_row_addr + Int64(self.sf_uint32_per_token * 8)
                            else:
                                sf_row_addr = rec_base + Int64(xc.aux_off) + Int64(row_tok * Int32(xc.aux_row_bytes))
                                w_row_addr = sf_row_addr + Int64(self.sf_uint32_per_token * 4)
                        tma_src_addr = (
                            inp_tok_local_base
                            + cur_peer_offset
                            + Int64(row_tok * Int32(self.hidden_bytes))
                        )
                    elif cutlass.const_expr(_xpack):
                        # Packed cross-NUMA dispatch: the source shadow holds
                        # only its rows routed here (see XnumaK1Config.pack).
                        row_tok = src_token
                        sf_row_addr = (
                            inp_sf_local_base
                            + cur_peer_offset
                            + Int64(src_token * Int32(self.sf_uint32_per_token * 4))
                        )
                        w_row_addr = (
                            inp_w_local_base
                            + cur_peer_offset
                            + Int64(src_token * Int32(self.num_topk * 4))
                        )
                        if (Int64(self.xnuma.cross_mask) >> Int64(current_rank_in_expert_idx)) & Int64(1) == Int64(1):
                            pack_small = inp_sf_local_base + cur_peer_offset
                            row_tok = ldg_b32_raw(pack_small + Int64(src_token * Int32(4)))
                            w_row_addr = (
                                pack_small
                                + Int64(self.xnuma.tokens_per_rank * 4)
                                + Int64(row_tok * Int32(self.num_topk * 4))
                            )
                            sf_row_addr = (
                                pack_small
                                + Int64(self.xnuma.tokens_per_rank * 4 * (1 + self.num_topk))
                                + Int64(row_tok * Int32(self.sf_uint32_per_token * 4))
                            )
                        tma_src_addr = (
                            inp_tok_local_base
                            + cur_peer_offset
                            + Int64(row_tok * Int32(self.hidden_bytes))
                        )
                    else:
                        tma_src_addr = (
                            inp_tok_local_base
                            + cur_peer_offset
                            + Int64(src_token * Int32(self.hidden_bytes))
                        )
                    if cache_old > Int32(0):
                        tma_src_addr = (
                            fc1_input_token_buffer.iterator.toint()
                            + Int64(cache_master_pool * Int32(self.hidden_bytes))
                        )
                    with cute.arch.elect_one():
                        pull_buffer_warp_ptr = pull_buffer_ptr + (
                            warp_idx * Int32(self.hidden_bytes)
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mbar_ptr_warp, Int32(self.hidden_bytes)
                        )
                        tma_load_1d_raw(
                            pull_buffer_warp_ptr,
                            tma_src_addr,
                            mbar_ptr_warp,
                            Int32(self.hidden_bytes),
                        )
                    cute.arch.sync_warp()

                    for i in cutlass.range_constexpr(0, sf_passes, 1):
                        j = Int32(i * self.warp_threads) + lane_idx
                        if j < Int32(self.sf_uint32_per_token):
                            sf_value = Int32(0)
                            if cache_old > Int32(0):
                                cached_sf_pos = sf_atom_int32_offset(
                                    cache_master_sf_axis,
                                    j,
                                    num_k_atoms=self.sf_uint32_per_token,
                                )
                                # The lane-0 cache claim does not replace each
                                # consumer lane's ordered payload read.
                                sf_value = ldg_acquire_gpu_b32_raw(
                                    fc1_input_sf_buffer.iterator.toint()
                                    + Int64(cached_sf_pos) * Int64(4)
                                )
                            else:
                                if cutlass.const_expr(_xflag):
                                    sf_addr = sf_row_addr + Int64(j * Int32(4))
                                    if xflagrow == Int32(1):
                                        sf_addr = sf_row_addr + Int64(j * Int32(8))
                                elif cutlass.const_expr(_xpack or _xchunk):
                                    sf_addr = sf_row_addr + Int64(j * Int32(4))
                                else:
                                    sf_addr = (
                                        inp_sf_local_base
                                        + cur_peer_offset
                                        + Int64(
                                            (
                                                src_token
                                                * Int32(self.sf_uint32_per_token)
                                                + j
                                            )
                                            * Int32(4)
                                        )
                                    )
                                if cutlass.const_expr(_xflag):
                                    if xflagrow == Int32(1):
                                        sf_value = Int32(self.xflag_spin(sf_addr, xtag) & Int64(0xFFFFFFFF))
                                    else:
                                        sf_value = ldg_b32_raw(sf_addr)
                                else:
                                    sf_value = ldg_b32_raw(sf_addr)
                            sf_vals[i] = sf_value
                    if lane_idx == Int32(0):
                        if cutlass.const_expr(_xflag):
                            weight_addr = w_row_addr + Int64(src_topk * Int32(4))
                            if xflagrow == Int32(1):
                                weight_addr = w_row_addr + Int64(src_topk * Int32(8))
                        elif cutlass.const_expr(_xpack or _xchunk):
                            weight_addr = w_row_addr + Int64(src_topk * Int32(4))
                        else:
                            weight_addr = (
                                inp_w_local_base
                                + cur_peer_offset
                                + Int64(
                                    (
                                        src_token * Int32(self.num_topk)
                                        + src_topk
                                    )
                                    * Int32(4)
                                )
                            )
                        if cutlass.const_expr(_xflag):
                            if xflagrow == Int32(1):
                                weight = b32_as_f32(Int32(self.xflag_spin(weight_addr, xtag) & Int64(0xFFFFFFFF)))
                            else:
                                weight = ldg_f32_raw(weight_addr)
                        else:
                            weight = ldg_f32_raw(weight_addr)

                for i in cutlass.range_constexpr(0, sf_passes, 1):
                    j = Int32(i * self.warp_threads) + lane_idx
                    if j < Int32(self.sf_uint32_per_token):
                        sf_int32_pos = sf_atom_int32_offset(
                            sf_token_in_pool_axis,
                            j,
                            num_k_atoms=self.sf_uint32_per_token,
                        )
                        fc1_input_sf_buffer[sf_int32_pos] = sf_vals[i]
                cute.arch.sync_warp()
                if lane_idx == Int32(0):
                    fc1_input_topk_weights_buffer[pool_token_idx] = weight

                if cutlass.const_expr(self.comm_backend != "nvshmem_ibgda"):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_wait(mbar_ptr_warp, phase_bit)
                    with cute.arch.elect_one():
                        pull_buffer_warp_ptr = pull_buffer_ptr + (
                            warp_idx * Int32(self.hidden_bytes)
                        )
                        tma_store_1d(
                            fc1_input_token_buffer.iterator
                            + Int64(pool_token_idx) * Int64(self.hidden_bytes),
                            pull_buffer_warp_ptr,
                            Int32(self.hidden_bytes),
                        )

                with cute.arch.elect_one():
                    TokenSrcMetadata(
                        src_rank=current_rank_in_expert_idx,
                        src_token=src_token,
                        src_topk=src_topk,
                    ).store(
                        token_src_metadata.iterator
                        + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                    )

                if _iket_pull_emit:
                    _iket.range_pop()  # Pull.TMA_NVLink_Roundtrip
                    _iket.range_push("Pull.Arrival_Atomic")

                if cutlass.const_expr(self.comm_backend != "nvshmem_ibgda"):
                    with cute.arch.elect_one():
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0)
                        cute.arch.fence_proxy("async.global")
                if cutlass.const_expr(_ps.ENABLED):
                    ps_t2 = _gt()

                # The delayed release may be fired by a rotating lane other
                # than the elect-one lane that issued/waited the TMA store.
                # Rendezvous before publishing fc1_ready_counter so every
                # lane observes token, scale, weight, and metadata completion.
                cute.arch.sync_warp()
                cute.arch.fence_acq_rel_gpu()
                if cutlass.const_expr(self.comm_backend != "nvshmem_ibgda"):
                    cute.arch.fence_proxy("async.global")

                if cutlass.const_expr(self.dispatch_rank_cache):
                    if cache_owner != Int32(0) and lane_idx == Int32(0):
                        dispatch_rank_cache_sf_axis[cache_key] = (
                            sf_token_in_pool_axis
                        )
                        cute.arch.store(
                            dispatch_rank_cache_state.iterator + cache_key,
                            pool_token_idx + Int32(1),
                            sem="release",
                            scope="gpu",
                        )

                # Accumulate this token's release target into the rotating-lane
                # batch tracker.  task_tile_idx is warp-uniform (token_idx /
                # expert offsets are warp-wide), so every lane runs the same
                # state-machine transition while only one lane records the
                # current address.
                task_tile_idx = expert_task_tile_offset + (
                    token_idx_in_expert // Int32(self.cluster_tile_tokens)
                )
                if cutlass.const_expr(self.k1_ready_queue):
                    release_lane = token_idx & Int32(31)
                    tile_n_idx = (
                        token_idx_in_expert
                        // Int32(self.cluster_tile_tokens)
                    )
                    tile_begin = (
                        tile_n_idx * Int32(self.cluster_tile_tokens)
                    )
                    valid_tokens_in_tile = cutlass.min(
                        Int32(self.cluster_tile_tokens),
                        expert_end_idx - expert_start_idx - tile_begin,
                    )
                    publish_tile = Int32(0)
                    if lane_idx == release_lane:
                        # The fence_acq_rel_gpu above already orders this
                        # token's pool rows before the counter update.
                        old_count = cute.arch.atomic_add(
                            fc1_ready_counter.iterator + task_tile_idx,
                            Int32(1),
                            sem=_PUBLISH_SEM,
                            scope="gpu",
                        )
                        if old_count + Int32(1) == valid_tokens_in_tile:
                            publish_tile = Int32(1)
                    publish_tile = cute.arch.shuffle_sync(
                        publish_tile,
                        offset=release_lane,
                        mask=0xFFFFFFFF,
                        mask_and_clamp=31,
                    )
                    # Expert-grouped publish (k1_expert_order): an expert with
                    # one token tile (every expert of a balanced decode route)
                    # keeps the per-tile publish below.
                    publish_single = publish_tile
                    if cutlass.const_expr(self.k1_expert_order):
                        n_blocks_e = (
                            expert_end_idx
                            - expert_start_idx
                            + Int32(self.cluster_tile_tokens)
                            - Int32(1)
                        ) // Int32(self.cluster_tile_tokens)
                        if n_blocks_e > Int32(1):
                            publish_single = Int32(0)
                            # Gate on the group's last token tile: the lane
                            # that completed this tile bumps the group counter;
                            # the one that completes the group publishes it.
                            # Groups of G token tiles; the trailing partial
                            # group joins the previous one (sizes G..2G-1), so
                            # the small tail tile shares its weights with full
                            # tiles.
                            group_tiles = Int32(K1_EXPERT_GROUP_TILES)
                            last_group = cutlass.max(
                                n_blocks_e // group_tiles - Int32(1), Int32(0)
                            )
                            group_idx = cutlass.min(
                                tile_n_idx // group_tiles, last_group
                            )
                            group_begin = group_idx * group_tiles
                            group_size = group_tiles
                            if group_idx == last_group:
                                group_size = n_blocks_e - group_begin
                            publish_expert = Int32(0)
                            if publish_tile != Int32(0):
                                if lane_idx == release_lane:
                                    cute.arch.fence_acq_rel_gpu()
                                    old_blocks = cute.arch.atomic_add(
                                        fc1_ready_counter.iterator
                                        + Int32(self.k1_expert_ready_offset)
                                        + expert_task_tile_offset
                                        + group_begin,
                                        Int32(1),
                                        sem="acq_rel",
                                        scope="gpu",
                                    )
                                    if old_blocks + Int32(1) == group_size:
                                        publish_expert = Int32(1)
                                publish_expert = cute.arch.shuffle_sync(
                                    publish_expert,
                                    offset=release_lane,
                                    mask=0xFFFFFFFF,
                                    mask_and_clamp=31,
                                )
                            if publish_expert != Int32(0):
                                cute.arch.fence_acq_rel_gpu()
                                self._push_k1_ready_expert_tiles(
                                    k1_ready_queue_desc,
                                    k1_ready_queue_ready,
                                    k1_ready_queue_state,
                                    expert_idx=current_expert_idx,
                                    expert_tokens=(
                                        expert_end_idx - expert_start_idx
                                    ),
                                    tile_n_begin=group_begin,
                                    n_blocks=group_size,
                                    cumulative_data=(
                                        expert_pool_block_offset
                                        * Int32(self.token_padding_block)
                                    ),
                                    cumulative_sf=(
                                        expert_sf_pool_block_offset
                                        * Int32(self.sf_padding_block)
                                    ),
                                    cumulative_token_block=expert_task_tile_offset,
                                    lane_idx=lane_idx,
                                    leader_lane=release_lane,
                                )
                    if publish_single != Int32(0):
                        self._push_k1_ready_work_tiles(
                            k1_ready_queue_desc,
                            k1_ready_queue_ready,
                            k1_ready_queue_state,
                            expert_idx=current_expert_idx,
                            tile_n_idx=tile_n_idx,
                            cumulative_data=(
                                expert_pool_block_offset
                                * Int32(self.token_padding_block)
                            ),
                            cumulative_sf=(
                                expert_sf_pool_block_offset
                                * Int32(self.sf_padding_block)
                            ),
                            cumulative_token_block=expert_task_tile_offset,
                            valid_tokens=valid_tokens_in_tile,
                            lane_idx=lane_idx,
                            leader_lane=release_lane,
                        )
                else:
                    task_tile_addr = (
                        fc1_ready_counter.iterator + task_tile_idx
                    ).toint()
                    flag_tracker = flag_tracker.accumulate(
                        Int32(0), self._flag_batch, task_tile_addr,
                    )
                cute.arch.sync_warp()

                if cutlass.const_expr(_ps.ENABLED):
                    if lane_idx == Int32(0):
                        _ps_now = _gt()
                        _ps.stamp("k1_row_min", _ps_now)
                        _ps.stamp("k1_row_max", _ps_now)
                        _ps.stamp("pull_rows", Int64(1))
                        _ps.stamp("pull_choose_ns", ps_t1 - ps_t0)
                        _ps.stamp("pull_fetch_ns", ps_t2 - ps_t1)
                        _ps.stamp("pull_publish_ns", _ps_now - ps_t2)
                if _iket_pull_emit:
                    _iket.range_pop()  # Pull.Arrival_Atomic

                if cutlass.const_expr(self.comm_backend != "nvshmem_ibgda"):
                    phase_bit = phase_bit ^ Int32(1)

                token_idx = token_idx + Int32(num_global_warps)

        # Tail flush: publish any leftover (< self._flag_batch) accumulated release.
        if cutlass.const_expr(not self.k1_ready_queue):
            flag_tracker.fire()
        cute.arch.sync_warp()

        return phase_bit, stored_num_tokens_per_expert

    @cute.jit
    def _dispatch_pull_tile_cooperative(
        self,
        token_comm_storage,
        input_token_buffer,
        input_sf_buffer,
        input_topk_weights_buffer,
        src_token_topk_idx,
        expert_recv_count,
        expert_recv_count_sum,
        fc1_input_token_buffer,
        fc1_input_sf_buffer,
        fc1_input_topk_weights_buffer,
        fc1_ready_counter,
        token_src_metadata,
        peer_rank_ptr_mapper,
        sm_idx,
        warp_idx,
        lane_idx,
        *,
        num_sms,
    ):
        """Pull complete FC1 token tiles in scheduler-consumption order.

        A compile-time number of consecutive dispatch warps cooperates on one
        token tile.  Every warp drains all of its TMA stores, then contributes
        its completed-token count with one release reduction.  Compared with
        token-strided pull this preserves the expert-major/tile-major scheduler
        frontier and replaces per-token ready-counter traffic with one update
        per participating warp and tile.
        """
        pull_mbar_ptr = token_comm_storage.pull_mbar.data_ptr()
        pull_buffer_ptr = token_comm_storage.pull_buffer.iterator
        mbar_ptr_warp = pull_mbar_ptr + warp_idx
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(mbar_ptr_warp, 1)
        cute.arch.sync_warp()

        phase_bit = Int32(0)
        current_expert_idx = Int32(-1)
        current_expert_token_count = Int32(0)
        expert_pool_block_offset = Int32(0)
        expert_sf_pool_block_offset = Int32(0)
        expert_task_tile_start = Int32(0)
        expert_task_tile_end = Int32(0)
        stored_rank_count_lane = Int32(0)

        NUM_EXPERTS_PER_LANE: cutlass.Constexpr[int] = (
            self.num_experts_per_rank + 31
        ) // 32
        stored_num_tokens_per_expert = []
        for _ in cutlass.range_constexpr(0, NUM_EXPERTS_PER_LANE, 1):
            stored_num_tokens_per_expert.append(Int32(0))
        for i in cutlass.range_constexpr(0, NUM_EXPERTS_PER_LANE, 1):
            e_idx_for_lane = Int32(i * self.warp_threads) + lane_idx
            if e_idx_for_lane < Int32(self.num_experts_per_rank):
                sum_packed_init = expert_recv_count_sum[e_idx_for_lane]
                stored_num_tokens_per_expert[i] = Int32(
                    Int64(sum_packed_init) & Int64(0xFFFFFFFF)
                )
        cute.arch.sync_warp()

        WARPS_PER_TILE: cutlass.Constexpr[int] = self.dispatch_warps_per_tile
        num_global_warps: cutlass.Constexpr[int] = (
            num_sms * self.num_dispatch_warps
        )
        num_tile_groups: cutlass.Constexpr[int] = num_global_warps // WARPS_PER_TILE
        global_warp_idx = sm_idx * Int32(self.num_dispatch_warps) + warp_idx
        task_tile_idx = global_warp_idx // Int32(WARPS_PER_TILE)
        warp_in_tile = global_warp_idx % Int32(WARPS_PER_TILE)
        # Ignore a possible incomplete tail group.  A partial group would
        # leave some token positions without a producer and, worse, alias the
        # full groups after adding ``num_tile_groups`` to task_tile_idx.
        if global_warp_idx >= Int32(num_tile_groups * WARPS_PER_TILE):
            task_tile_idx = Int32(0x7FFFFFFF)

        inp_tok_local_base = input_token_buffer.iterator.toint()
        inp_sf_local_base = input_sf_buffer.iterator.toint()
        inp_w_local_base = input_topk_weights_buffer.iterator.toint()
        sf_passes: cutlass.Constexpr[int] = (
            self.sf_uint32_per_token + 31
        ) // 32

        while current_expert_idx < Int32(self.num_experts_per_rank):
            old_expert_idx = current_expert_idx
            while (task_tile_idx >= expert_task_tile_end) and (
                current_expert_idx < Int32(self.num_experts_per_rank)
            ):
                prev_valid_count = current_expert_token_count
                prev_block_count = (
                    prev_valid_count + Int32(self.token_padding_block) - Int32(1)
                ) // Int32(self.token_padding_block)
                expert_pool_block_offset = (
                    expert_pool_block_offset + prev_block_count
                )
                prev_sf_block_count = (
                    prev_valid_count + Int32(self.sf_padding_block) - Int32(1)
                ) // Int32(self.sf_padding_block)
                expert_sf_pool_block_offset = (
                    expert_sf_pool_block_offset + prev_sf_block_count
                )
                expert_task_tile_start = expert_task_tile_end
                current_expert_idx = current_expert_idx + Int32(1)
                if current_expert_idx < Int32(self.num_experts_per_rank):
                    valid_value = Int32(0)
                    for i in cutlass.range_constexpr(
                        0, NUM_EXPERTS_PER_LANE, 1
                    ):
                        if current_expert_idx == Int32(i * self.warp_threads) + lane_idx:
                            valid_value = stored_num_tokens_per_expert[i]
                    current_expert_token_count = cute.arch.shuffle_sync(
                        valid_value,
                        current_expert_idx % Int32(self.warp_threads),
                    )
                    current_task_tile_count = (
                        current_expert_token_count
                        + Int32(self.cluster_tile_tokens)
                        - Int32(1)
                    ) // Int32(self.cluster_tile_tokens)
                    expert_task_tile_end = (
                        expert_task_tile_end + current_task_tile_count
                    )

            if current_expert_idx < Int32(self.num_experts_per_rank):
                if old_expert_idx != current_expert_idx:
                    if lane_idx < Int32(self.world_size):
                        stored_rank_count_lane = Int32(
                            expert_recv_count[lane_idx, current_expert_idx]
                        )
                    else:
                        stored_rank_count_lane = Int32(0)

                tile_idx_in_expert = task_tile_idx - expert_task_tile_start
                first_token_in_expert = (
                    tile_idx_in_expert * Int32(self.cluster_tile_tokens)
                )
                valid_tokens_in_tile = cutlass.min(
                    current_expert_token_count - first_token_in_expert,
                    Int32(self.cluster_tile_tokens),
                )

                token_in_tile = warp_in_tile
                published_tokens = Int32(0)
                while token_in_tile < valid_tokens_in_tile:
                    token_idx_in_expert = first_token_in_expert + token_in_tile
                    slot_idx = token_idx_in_expert
                    offset = Int32(0)
                    remaining_lane = stored_rank_count_lane
                    current_rank_in_expert_idx = Int32(0)
                    token_idx_in_rank = Int32(0)

                    decided = Int32(0)
                    for _round in cutlass.range_constexpr(
                        0, self.world_size + 1, 1
                    ):
                        if decided == Int32(0):
                            active = remaining_lane > Int32(0)
                            mask = cute.arch.vote_ballot_sync(active)
                            num_active_ranks = Int32(cute.arch.popc(Int32(mask)))
                            v_for_min = Int32(0x7FFFFFFF)
                            if active:
                                v_for_min = remaining_lane
                            length = Int32(
                                cute.arch.warp_redux_sync(v_for_min, "min")
                            )

                            if num_active_ranks > Int32(0):
                                num_round_tokens = length * num_active_ranks
                                if slot_idx < num_round_tokens:
                                    slot_idx_in_round = slot_idx % num_active_ranks
                                    current_rank_in_expert_idx = fns_b32(
                                        Int32(mask),
                                        Int32(0),
                                        slot_idx_in_round + Int32(1),
                                    )
                                    token_idx_in_rank = offset + (
                                        slot_idx // num_active_ranks
                                    )
                                    decided = Int32(1)
                                else:
                                    slot_idx = slot_idx - num_round_tokens
                                    offset = offset + length
                                    if remaining_lane > length:
                                        remaining_lane = remaining_lane - length
                                    else:
                                        remaining_lane = Int32(0)
                            else:
                                decided = Int32(1)

                    src_token_topk = Uint32(
                        src_token_topk_idx[
                            current_expert_idx,
                            current_rank_in_expert_idx,
                            token_idx_in_rank,
                        ]
                    )
                    src_token = Int32(src_token_topk // Uint32(self.num_topk))
                    src_topk = Int32(src_token_topk % Uint32(self.num_topk))
                    cur_peer_offset = peer_rank_ptr_mapper.map(
                        Int64(0), current_rank_in_expert_idx, Int64(0)
                    )

                    sf_token_in_pool_axis = (
                        expert_sf_pool_block_offset * Int32(self.sf_padding_block)
                        + token_idx_in_expert
                    )
                    pool_token_idx = (
                        expert_pool_block_offset * Int32(self.token_padding_block)
                        + token_idx_in_expert
                    )

                    with cute.arch.elect_one():
                        pull_buffer_warp_ptr = pull_buffer_ptr + (
                            warp_idx * Int32(self.hidden_bytes)
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mbar_ptr_warp, Int32(self.hidden_bytes)
                        )
                        tma_src_addr = (
                            inp_tok_local_base
                            + cur_peer_offset
                            + Int64(src_token * Int32(self.hidden_bytes))
                        )
                        tma_load_1d_raw(
                            pull_buffer_warp_ptr,
                            tma_src_addr,
                            mbar_ptr_warp,
                            Int32(self.hidden_bytes),
                        )
                    cute.arch.sync_warp()

                    sf_vals = []
                    for _ in cutlass.range_constexpr(0, sf_passes, 1):
                        sf_vals.append(Int32(0))
                    for i in cutlass.range_constexpr(0, sf_passes, 1):
                        j = Int32(i * self.warp_threads) + lane_idx
                        if j < Int32(self.sf_uint32_per_token):
                            sf_addr = (
                                inp_sf_local_base
                                + cur_peer_offset
                                + Int64(
                                    (
                                        src_token * Int32(self.sf_uint32_per_token)
                                        + j
                                    )
                                    * Int32(4)
                                )
                            )
                            sf_vals[i] = ldg_b32_raw(sf_addr)

                    weight = Float32(0.0)
                    if lane_idx == Int32(0):
                        weight_addr = (
                            inp_w_local_base
                            + cur_peer_offset
                            + Int64(
                                (
                                    src_token * Int32(self.num_topk) + src_topk
                                )
                                * Int32(4)
                            )
                        )
                        weight = ldg_f32_raw(weight_addr)

                    for i in cutlass.range_constexpr(0, sf_passes, 1):
                        j = Int32(i * self.warp_threads) + lane_idx
                        if j < Int32(self.sf_uint32_per_token):
                            sf_int32_pos = sf_atom_int32_offset(
                                sf_token_in_pool_axis,
                                j,
                                num_k_atoms=self.sf_uint32_per_token,
                            )
                            fc1_input_sf_buffer[sf_int32_pos] = sf_vals[i]
                    cute.arch.sync_warp()

                    if lane_idx == Int32(0):
                        fc1_input_topk_weights_buffer[pool_token_idx] = weight

                    with cute.arch.elect_one():
                        cute.arch.mbarrier_wait(mbar_ptr_warp, phase_bit)
                        pull_buffer_warp_ptr = pull_buffer_ptr + (
                            warp_idx * Int32(self.hidden_bytes)
                        )
                        tma_store_1d(
                            fc1_input_token_buffer.iterator
                            + (Int64(pool_token_idx) * Int64(self.hidden_bytes)),
                            pull_buffer_warp_ptr,
                            Int32(self.hidden_bytes),
                        )
                        TokenSrcMetadata(
                            src_rank=current_rank_in_expert_idx,
                            src_token=src_token,
                            src_topk=src_topk,
                        ).store(
                            token_src_metadata.iterator
                            + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                        )
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0)

                    phase_bit = phase_bit ^ Int32(1)
                    published_tokens = published_tokens + Int32(1)
                    token_in_tile = token_in_tile + Int32(WARPS_PER_TILE)

                # One release update per participating warp and tile.  The
                # consumer threshold is the number of valid tokens, so the
                # tile becomes visible only after all cooperating warps have
                # drained and published their portions.
                cute.arch.sync_warp()
                cute.arch.fence_acq_rel_sys()
                cute.arch.fence_proxy("async.global")
                if published_tokens > Int32(0):
                    task_tile_addr = (
                        fc1_ready_counter.iterator + task_tile_idx
                    ).toint()
                    with cute.arch.elect_one():
                        counter_ptr = cute.make_ptr(
                            Int32,
                            task_tile_addr,
                            AddressSpace.gmem,
                            assumed_align=4,
                        )
                        red_add_release_gpu_s32(counter_ptr, published_tokens)

                task_tile_idx = task_tile_idx + Int32(num_tile_groups)

        return phase_bit, stored_num_tokens_per_expert

    @cute.jit
    def token_back_by_push(
        self,
        pull_buffer_ptr,
        pull_mbar_ptr,
        fc2_output_workspace,
        fc2_done_counter,
        token_src_metadata,
        combine_output,
        token_back_schedule_counter,
        peer_rank_ptr_mapper,
        phase_bit,
        stored_num_tokens_per_expert,
        sm_idx,
        warp_idx,
        lane_idx,
        *,
        num_sms,
        chunk_bytes: cutlass.Constexpr[int],
    ):
        _iket_emit = (sm_idx == Int32(0)) and (warp_idx == Int32(0))
        avg_token_back_window = Int32(2500)

        # Chunk the fc2 token in ``chunk_bytes`` pieces; the last piece carries
        # the remainder so any chunk_bytes works for any fc2_token_bytes.
        fc2_token_bytes: cutlass.Constexpr[int] = self.fc2_token_bytes
        num_chunks: cutlass.Constexpr[int] = (
            fc2_token_bytes + chunk_bytes - 1
        ) // chunk_bytes
        last_chunk_bytes: cutlass.Constexpr[int] = (
            fc2_token_bytes - (num_chunks - 1) * chunk_bytes
        )
        redg_bytes_per_lane: cutlass.Constexpr[int] = 8
        redg_bytes_per_warp: cutlass.Constexpr[int] = (
            self.warp_threads * redg_bytes_per_lane
        )
        redg_iters_per_full_chunk: cutlass.Constexpr[int] = (
            chunk_bytes + redg_bytes_per_warp - 1
        ) // redg_bytes_per_warp
        copy_bytes_per_lane: cutlass.Constexpr[int] = 4
        copy_bytes_per_warp: cutlass.Constexpr[int] = (
            self.warp_threads * copy_bytes_per_lane
        )
        copy_iters_per_full_chunk: cutlass.Constexpr[int] = (
            chunk_bytes + copy_bytes_per_warp - 1
        ) // copy_bytes_per_warp

        num_experts_per_lane: cutlass.Constexpr[int] = (
            self.num_experts_per_rank + 31
        ) // 32
        num_global_warps: cutlass.Constexpr[int] = (
            num_sms * self.num_dispatch_warps
        )
        schedule_mode = self.token_back_schedule_mode
        atomic_batch = self.token_back_atomic_batch

        # static: stride by the global warp count.  atomic_counter: consume one
        # slot of the current batch, refilling via one grid-scoped
        # atomicAdd(atomic_batch) when exhausted so fast warps keep stealing
        # work.  cuTeDSL forbids closures over enclosing locals -> pass all in.
        def update_token_idx(
            token_idx, batch_remaining, lane_idx, schedule_counter,
            schedule_mode, atomic_batch, num_global_warps,
        ):
            if cutlass.const_expr(schedule_mode == "atomic_counter"):
                batch_remaining = batch_remaining - Int32(1)
                if batch_remaining == Int32(0):
                    base = Int32(0)
                    if lane_idx == Int32(0):
                        base = cute.arch.atomic_add(
                            schedule_counter, Int32(atomic_batch),
                            sem="relaxed", scope="gpu",
                        )
                    token_idx = cute.arch.shuffle_sync(base, Int32(0))
                    batch_remaining = Int32(atomic_batch)
                else:
                    token_idx = token_idx + Int32(1)
            else:
                token_idx = token_idx + Int32(num_global_warps)
            return token_idx, batch_remaining

        if cutlass.const_expr(schedule_mode == "atomic_counter"):
            # Prime the first batch: batch_remaining=1 makes update_token_idx
            # decrement to 0 and pull the initial atomic batch.
            token_idx = Int32(0)
            batch_remaining = Int32(1)
            token_idx, batch_remaining = update_token_idx(
                token_idx, batch_remaining, lane_idx,
                token_back_schedule_counter,
                schedule_mode, atomic_batch, num_global_warps,
            )
        else:
            token_idx = sm_idx * Int32(self.num_dispatch_warps) + warp_idx
            batch_remaining = Int32(0)

        current_expert_idx = Int32(-1)
        confirmed_expert_idx = Int32(-1)
        confirmed_token_tile_slot = Int32(-1)
        cur_expert_expected = Int32(0)
        expert_start_idx = Int32(0)
        expert_end_idx = Int32(0)
        expert_pool_block_offset = Int32(0)
        expert_token_tile_offset = Int32(0)

        while current_expert_idx < Int32(self.num_experts_per_rank):
            while (token_idx >= expert_end_idx) and (
                current_expert_idx < Int32(self.num_experts_per_rank)
            ):
                prev_valid_count = expert_end_idx - expert_start_idx
                prev_block_count = (
                    prev_valid_count + Int32(self.token_padding_block) - Int32(1)
                ) // Int32(self.token_padding_block)
                expert_pool_block_offset = (
                    expert_pool_block_offset + prev_block_count
                )
                prev_token_tile_count = (
                    prev_valid_count
                    + Int32(self.cluster_tile_tokens)
                    - Int32(1)
                ) // Int32(self.cluster_tile_tokens)
                expert_token_tile_offset = (
                    expert_token_tile_offset + prev_token_tile_count
                )

                current_expert_idx = current_expert_idx + Int32(1)
                if current_expert_idx < Int32(self.num_experts_per_rank):
                    expert_start_idx = expert_end_idx
                    valid_value = Int32(0)
                    for i in cutlass.range_constexpr(
                        0, num_experts_per_lane, 1
                    ):
                        if current_expert_idx == Int32(
                            i * self.warp_threads
                        ) + lane_idx:
                            valid_value = stored_num_tokens_per_expert[i]
                    total_for_expert = cute.arch.shuffle_sync(
                        valid_value,
                        current_expert_idx % Int32(self.warp_threads),
                    )
                    expert_end_idx = expert_end_idx + total_for_expert

                    cluster_tile_cnt = (
                        total_for_expert
                        + Int32(self.cluster_tile_tokens)
                        - Int32(1)
                    ) // Int32(self.cluster_tile_tokens)
                    # Stash the threshold; the wait is deferred to the expert we
                    # actually land on, so stepped-over experts are never waited.
                    cur_expert_expected = cluster_tile_cnt * Int32(
                        self.fc2_publishes_per_token_cluster_tile
                    )

            if current_expert_idx < Int32(self.num_experts_per_rank):
                remain_experts = Int32(self.num_experts_per_rank) - current_expert_idx
                token_idx_in_expert = token_idx - expert_start_idx
                if cutlass.const_expr(self.streaming_fc12):
                    token_tile_slot = (
                        expert_token_tile_offset
                        + token_idx_in_expert // Int32(self.cluster_tile_tokens)
                    )
                    if token_tile_slot != confirmed_token_tile_slot:
                        if _iket_emit:
                            _iket.range_push("token_back_wait_fc2_tile")
                        spin_wait(
                            fc2_done_counter.iterator + token_tile_slot,
                            lambda v: v
                            >= Int32(self.fc2_publishes_per_token_cluster_tile),
                            fail_sleep_cycles=500,
                        )
                        if _iket_emit:
                            _iket.range_pop()
                            _iket.mark("token_back_tile_ready", token_tile_slot)
                        confirmed_token_tile_slot = token_tile_slot
                else:
                    # Grouped schedule publishes one aggregate counter per
                    # expert, so token-back waits once before entering it.
                    if current_expert_idx > confirmed_expert_idx:
                        if _iket_emit:
                            _iket.range_push("token_back_wait_fc2_expert")
                        spin_wait(
                            fc2_done_counter.iterator + current_expert_idx,
                            lambda v: v >= cur_expert_expected,
                            fail_sleep_cycles=500,
                        )
                        if _iket_emit:
                            _iket.range_pop()
                        confirmed_expert_idx = current_expert_idx

                pool_token_idx = (
                    expert_pool_block_offset * Int32(self.token_padding_block)
                    + token_idx_in_expert
                )

                md = TokenSrcMetadata.load(
                    token_src_metadata.iterator
                    + Int64(pool_token_idx) * Int64(TokenSrcMetadata.nbytes)
                )
                src_rank = md.src_rank
                src_token = md.src_token
                src_topk = md.src_topk
                is_remote_token_back = src_rank != Int32(self.local_rank)

                local_token_addr = (
                    fc2_output_workspace.iterator.toint()
                    + Int64(pool_token_idx) * Int64(fc2_token_bytes)
                )
                if cutlass.const_expr(self.token_back_reduce_topk):
                    token_offset = Int64(src_token) * Int64(fc2_token_bytes)
                else:
                    token_offset = (
                        Int64(src_token * Int32(self.num_topk) + src_topk)
                        * Int64(fc2_token_bytes)
                )
                peer_combine_base = peer_rank_ptr_mapper.map(
                    combine_output.iterator.toint(),
                    src_rank,
                    Int64(0),
                )
                peer_token_addr = peer_combine_base + token_offset
                smem_ptr_warp = (
                    pull_buffer_ptr + warp_idx * Int32(chunk_bytes)
                )
                mbar_ptr_warp = pull_mbar_ptr + warp_idx

                if _iket_emit:
                    _iket.range_push("token_back_copy")
                cute.arch.sync_warp()

                for chunk in cutlass.range(num_chunks, unroll=1):
                    t0 = read_clock64()
                    chunk_off = Int64(chunk * chunk_bytes)
                    peer_chunk_addr = peer_token_addr + chunk_off

                    this_bytes = Int32(chunk_bytes)
                    if cutlass.const_expr(last_chunk_bytes != chunk_bytes):
                        if chunk == Int32(num_chunks - 1):
                            this_bytes = Int32(last_chunk_bytes)

                    if cutlass.const_expr(self.token_back_reduce_topk):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                mbar_ptr_warp, this_bytes,
                            )
                            tma_load_1d_raw(
                                smem_ptr_warp,
                                local_token_addr + chunk_off,
                                mbar_ptr_warp,
                                this_bytes,
                            )
                            cute.arch.mbarrier_wait(mbar_ptr_warp, phase_bit)
                        cute.arch.sync_warp()
                        for redg_iter in cutlass.range_constexpr(
                            0, redg_iters_per_full_chunk, 1
                        ):
                            byte_off = Int32(
                                redg_iter * redg_bytes_per_warp
                            ) + lane_idx * Int32(redg_bytes_per_lane)
                            if (
                                byte_off + Int32(redg_bytes_per_lane)
                                <= this_bytes
                            ):
                                v0 = lds_b32_raw(smem_ptr_warp + byte_off)
                                v1 = lds_b32_raw(
                                    smem_ptr_warp
                                    + byte_off
                                    + Int32(4)
                                )
                                red_add_relaxed_sys_v2_bf16x2_raw(
                                    peer_chunk_addr + Int64(byte_off),
                                    v0,
                                    v1,
                                )
                    else:
                        for copy_iter in cutlass.range_constexpr(
                            0, copy_iters_per_full_chunk, 1
                        ):
                            byte_off = Int32(
                                copy_iter * copy_bytes_per_warp
                            ) + lane_idx * Int32(copy_bytes_per_lane)
                            if (
                                byte_off + Int32(copy_bytes_per_lane)
                                <= this_bytes
                            ):
                                v = ldg_b32_raw(
                                    local_token_addr
                                    + chunk_off
                                    + Int64(byte_off)
                                )
                                stg_b32_raw(
                                    peer_chunk_addr + Int64(byte_off), v
                                )
                        cute.arch.fence_acq_rel_sys()
                    phase_bit = phase_bit ^ Int32(1)
                    t1 = read_clock64()
                    current_window = Int32(t1 - t0)
                    if is_remote_token_back and remain_experts > Int32(4):
                        avg_token_back_window = self._adaptive_pace(
                            avg_token_back_window,
                            current_window,
                            lo=1000,
                            hi=5000,
                        )

                if _iket_emit:
                    _iket.range_pop()

                token_idx, batch_remaining = update_token_idx(
                    token_idx, batch_remaining, lane_idx,
                    token_back_schedule_counter,
                    schedule_mode, atomic_batch, num_global_warps,
                )
        # if lane_idx == 0:
        #     cute.printf("<{}>", avg_token_back_window)

        if _iket_emit:
            _iket.range_push("token_back_final_fence")
        cute.arch.fence_acq_rel_sys()
        if _iket_emit:
            _iket.range_pop()

    @cute.jit
    def nvlink_barrier(
        self,
        nvlink_barrier_signal,
        nvlink_barrier_counter,
        grid_sync_counter,
        peer_rank_ptr_mapper,
        sm_idx,
        warp_idx,
        lane_idx,
        *,
        slot: cutlass.Constexpr[int],
        num_sms,
        prologue_grid_sync: cutlass.Constexpr[bool],
        epilogue_grid_sync: cutlass.Constexpr[bool],
        signal_slot_base: cutlass.Constexpr[int] = 0,
        counter_index: cutlass.Constexpr[int] = 0,
    ):
        # software_grid_sync expects a dispatch-group-relative thread id.
        tid_in_group = warp_idx * Int32(self.warp_threads) + lane_idx

        if prologue_grid_sync:
            software_grid_sync(grid_sync_counter, sm_idx, num_sms, tid_in_group,
                               num_threads=self.num_dispatch_threads)

        if sm_idx == 0:
            if warp_idx == 0:
                signal_phase = Int32(slot)
                target = Int32(1)
                if cutlass.const_expr(nvlink_barrier_counter is not None):
                    status = nvlink_barrier_counter[counter_index]
                    signal_phase = status & Int32(1)
                    # A monotonic generation prevents a stale signal from
                    # satisfying a later replay after phase-slot reuse.
                    target = status + Int32(1)

                nbs_local_base = nvlink_barrier_signal.iterator.toint()
                if lane_idx < Int32(self.world_size):
                    if ((Int32(self.barrier_peer_mask) >> lane_idx) & Int32(1)) != Int32(0):
                        signal_slot = (
                            Int32(signal_slot_base * self.world_size)
                            + signal_phase * Int32(self.world_size)
                            + Int32(self.local_rank)
                        )
                        lane_peer_addr = peer_rank_ptr_mapper.map(
                            nbs_local_base, lane_idx,
                            Int64(signal_slot * Int32(4)),
                        )
                        stg_b32_raw(lane_peer_addr, target)
                cute.arch.fence_acq_rel_sys()
                cute.arch.sync_warp()

                if lane_idx == 0:
                    if cutlass.const_expr(nvlink_barrier_counter is not None):
                        cute.arch.atomic_add(
                            nvlink_barrier_counter.iterator + counter_index,
                            Int32(1),
                            sem="relaxed",
                            scope="gpu",
                        )
                    ready = Int32(0)
                    while ready == Int32(0):
                        all_ready = Int32(1)
                        for rank in cutlass.range_constexpr(0, self.world_size, 1):
                            if cutlass.const_expr((self.barrier_peer_mask >> rank) & 1 == 1):
                                local_signal_ptr = (
                                    nvlink_barrier_signal.iterator
                                    + Int32(signal_slot_base * self.world_size)
                                    + signal_phase * Int32(self.world_size)
                                    + Int32(rank)
                                )
                                if cute.arch.load(
                                    local_signal_ptr,
                                    Int32,
                                    sem="acquire",
                                    scope="sys",
                                ) < target:
                                    all_ready = Int32(0)
                        if all_ready != Int32(0):
                            ready = Int32(1)

        if epilogue_grid_sync:
            software_grid_sync(grid_sync_counter, sm_idx, num_sms, tid_in_group,
                               num_threads=self.num_dispatch_threads)

    @cute.jit
    def push_inputs(self, token_comm_args, sm_idx, warp_idx, lane_idx, *, num_sms=None):
        """Push dispatch, after the reset barrier: copy each token's activation,
        scale and top-k weight rows into the shadow-of-this-rank of every
        same-NUMA peer that one of its experts lives on. One warp per
        (peer, token); 8-byte stores (posted PCIe writes). The reset barrier
        orders these writes after the peer's previous-call pull, and the
        dispatch barrier orders them before this call's pull. Where the reset
        barrier is elided (``reset_barrier_elided``) the K2 finalizer barrier
        that ended the previous call gives that order."""
        c = self.push
        n_peers = len(c.peers)
        topk_idx = token_comm_args.topk_idx
        mapper = token_comm_args.peer_rank_ptr_mapper
        tokens = Int32(token_comm_args.input_token_buffer.shape[0])
        rows = (
            (token_comm_args.input_token_buffer.iterator.toint(), self.hidden_bytes),
            (token_comm_args.input_sf_buffer.iterator.toint(), self.sf_uint32_per_token * 4),
            (token_comm_args.input_topk_weights_buffer.iterator.toint(), self.num_topk * 4),
        )
        my_shadow = Int64((self.local_rank + 1) * c.stride)
        task = sm_idx * Int32(self.num_dispatch_warps) + warp_idx
        _pi_sms = token_comm_args.sm_count if num_sms is None else num_sms
        stride = _pi_sms * Int32(self.num_dispatch_warps)
        n_tasks = Int32(n_peers) * tokens
        while task < n_tasks:
            pi = task // tokens
            t = task - pi * tokens
            peer = Int32(c.peers[0])
            for q in cutlass.range_constexpr(1, n_peers):
                if pi == Int32(q):
                    peer = Int32(c.peers[q])
            routed = Int32(0)
            if lane_idx < Int32(self.num_topk):
                e = Int32(topk_idx[t, lane_idx])
                if e >= Int32(0):
                    if e // Int32(self.num_experts_per_rank) == peer:
                        routed = Int32(1)
            any_routed = Int32(cute.arch.vote_ballot_sync(routed != Int32(0)))
            if any_routed != Int32(0):
                for buf in cutlass.range_constexpr(3):
                    base, row = rows[buf]
                    src = Int64(base) + Int64(t) * Int64(row)
                    dst = mapper.map(src + my_shadow, peer, Int64(0))
                    if cutlass.const_expr(row % 8 == 0):
                        n8 = row // 8
                        st = cute.make_tensor(
                            cute.make_ptr(Int64, src, AddressSpace.gmem, assumed_align=8), cute.make_layout(n8)
                        )
                        for k0 in cutlass.range_constexpr(0, (n8 + 31) // 32, 4):
                            vals = []
                            for k in cutlass.range_constexpr(k0, min(k0 + 4, (n8 + 31) // 32)):
                                v = Int64(0)
                                if lane_idx + Int32(32 * k) < Int32(n8):
                                    v = st[lane_idx + Int32(32 * k)]
                                vals.append(v)
                            for k in cutlass.range_constexpr(k0, min(k0 + 4, (n8 + 31) // 32)):
                                if lane_idx + Int32(32 * k) < Int32(n8):
                                    stg_b64_raw(dst + Int64(8 * (lane_idx + Int32(32 * k))), vals[k - k0])
                    else:
                        n4 = row // 4
                        st = cute.make_tensor(
                            cute.make_ptr(Int32, src, AddressSpace.gmem, assumed_align=4), cute.make_layout(n4)
                        )
                        for k0 in cutlass.range_constexpr(0, (n4 + 31) // 32, 4):
                            vals = []
                            for k in cutlass.range_constexpr(k0, min(k0 + 4, (n4 + 31) // 32)):
                                v = Int32(0)
                                if lane_idx + Int32(32 * k) < Int32(n4):
                                    v = st[lane_idx + Int32(32 * k)]
                                vals.append(v)
                            for k in cutlass.range_constexpr(k0, min(k0 + 4, (n4 + 31) // 32)):
                                if lane_idx + Int32(32 * k) < Int32(n4):
                                    stg_b32_raw(dst + Int64(4 * (lane_idx + Int32(32 * k))), vals[k - k0])
            task = task + stride
        # Each writer orders its peer stores before the dispatch barrier.
        cute.arch.fence_acq_rel_sys()

    @cute.jit
    def _diag_jitter(self, salt: cutlass.Constexpr):
        if cutlass.const_expr(_DIAG_JITTER_US > 0):
            t0 = _gt()
            h = (t0 >> Int64(10)) * Int64(2654435761) + Int64(self.local_rank * 40503 + salt * 977)
            h = h ^ (h >> Int64(15))
            d = (h & Int64(0x7FFFFFFF)) % Int64(_DIAG_JITTER_US * 1000)
            t = _gt()
            while t - t0 < d:
                t = _gt()

    @cute.jit
    def _ps_cta0(self, cta_linear_id, local_warp_idx, lane_idx, name: cutlass.Constexpr):
        """Diagnostics (MEGA_SPLIT_PHASE_STAMPS): CTA 0, dispatch warp 0, lane 0."""
        if cutlass.const_expr(_ps.ENABLED):
            if cta_linear_id == Int32(0):
                if local_warp_idx == Int32(0):
                    if lane_idx == Int32(0):
                        _ps.stamp(name, _gt())

    @cute.jit
    def dispatch_warp_body(
        self,
        token_comm_args,
        token_comm_storage,
        combine_ready_flags,
        k1_ready_queue_desc,
        k1_ready_queue_ready,
        k1_ready_queue_state,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        cta_linear_id = (
            Int32(bidx)
            + Int32(self.cluster_shape_mn[1]) * Int32(bidy)
            + Int32(self.cluster_shape_mn[1] * self.cluster_shape_mn[0])
            * Int32(bidz)
        )
        local_warp_idx = Int32(warp_idx) - Int32(self.dispatch_warp_start)

        # Record CTA 0's complete four-warp dispatch group. Perfetto keeps
        # each warp on a separate track, so shared labels remain unambiguous.
        iket_active = cta_linear_id == Int32(0)
        if iket_active:
            _iket.range_push("Dispatch_Prep")

        if cutlass.const_expr(self.comm_backend == "nvshmem_ibgda"):
            # Standalone GPU NVSHMEM kernels have already pushed contiguous
            # activation/SF/weight buffers and installed the immutable route
            # control tables before K1 starts.  There are no peer pointers or
            # device-side NVSHMEM calls in the persistent compute kernel.
            pass
        else:
            # Receive counts are peer-written even when local combine is off.
            # Join after every rank's reset, before publishing any new count;
            # the later dispatch barrier cannot protect an earlier peer store.
            # Keep fine-grained dispatch/FC1 streaming after this epoch handoff.
            if cutlass.const_expr(_DIAG_JITTER_US > 0):
                if cta_linear_id == Int32(0):
                    if local_warp_idx == Int32(0):
                        if lane_idx == Int32(0):
                            self._diag_jitter(1)
                cute.arch.sync_warp()
            if cutlass.const_expr(not self.reset_barrier_elided):
                # Elided with the K2 finalizer (``reset_barrier_elided``):
                # its end-of-call barrier already orders these writes.
                self.nvlink_barrier(
                    token_comm_args.nvlink_barrier_signal,
                    token_comm_args.nvlink_barrier_counter,
                    token_comm_args.grid_sync_counter,
                    token_comm_args.peer_rank_ptr_mapper,
                    cta_linear_id,
                    local_warp_idx,
                    lane_idx,
                    slot=0,
                    num_sms=token_comm_args.sm_count,
                    prologue_grid_sync=True,
                    epilogue_grid_sync=True,
                )
            self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_bar0")
            _use_dedicated_xwait = (
                getattr(self, "xnuma", None) is not None
                and _XNUMA_DEDICATED_XWAIT_CTA
                and self.comm_backend != "nvshmem_ibgda"
                and not getattr(self.xnuma, "rflags", False)
                and not getattr(self.xnuma, "chunk_wait_all", False)
                and getattr(self.xnuma, "xwait_done_addr", 0) != 0
            )
            if cutlass.const_expr(_use_dedicated_xwait):
                x = self.xnuma
                nthreads = self.num_dispatch_threads
                bar_id = self.dispatch_intra_cta_bar_id
                tid_in_group = local_warp_idx * Int32(self.warp_threads) + lane_idx
                all_sms = token_comm_args.sm_count
                epoch = cute.arch.load(
                    cute.make_ptr(Int64, Int64(x.epoch_addr), AddressSpace.gmem, assumed_align=8),
                    Int64, sem="acquire", scope="gpu",
                )
                if cutlass.const_expr(self.push is not None):
                    self.push_inputs(token_comm_args, cta_linear_id, local_warp_idx, lane_idx, num_sms=all_sms)
                    self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_push")
                self.dispatch_prep(
                    token_comm_storage,
                    token_comm_args.topk_idx,
                    token_comm_args.expert_send_count,
                    token_comm_args.src_token_topk_idx,
                    token_comm_args.peer_rank_ptr_mapper,
                    cta_linear_id,
                    local_warp_idx,
                    lane_idx,
                    local_rank=self.local_rank,
                    num_tokens=token_comm_args.input_token_buffer.shape[0],
                    num_sms=all_sms,
                )
                if cutlass.const_expr(self.rank_local_combine):
                    source_tokens = Int32(self.world_size * self.max_tokens_per_rank)
                    if cta_linear_id == Int32(0) and local_warp_idx == Int32(0) and lane_idx == Int32(0):
                        rc_epoch = cute.arch.load(
                            combine_ready_flags.iterator + Int32(self.max_tokens_per_rank * self.world_size),
                            Int32, sem="acquire", scope="gpu",
                        )
                        for dst in cutlass.range_constexpr(self.world_size):
                            if cutlass.const_expr(not self._xnuma_cross(dst)):
                                peer_epoch = token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                                    token_comm_args.fc2_done_counter.iterator + source_tokens + Int32(self.local_rank),
                                    Int32(dst),
                                )
                                cute.arch.store(peer_epoch, rc_epoch, sem="release", scope="sys")
                    token = cta_linear_id * Int32(nthreads) + tid_in_group
                    stride = all_sms * Int32(nthreads)
                    while token < Int32(self.max_tokens_per_rank):
                        key = Int32(self.local_rank * self.max_tokens_per_rank) + token
                        for dst in cutlass.range_constexpr(self.world_size):
                            if cutlass.const_expr(not self._xnuma_cross(dst)):
                                count = Int32(0)
                                for slot in cutlass.range_constexpr(self.num_topk):
                                    expert = Int32(token_comm_args.topk_idx[token, slot])
                                    if (
                                        expert >= Int32(dst * self.num_experts_per_rank)
                                        and expert < Int32((dst + 1) * self.num_experts_per_rank)
                                    ):
                                        count += Int32(1)
                                peer_count = token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                                    token_comm_args.fc2_done_counter.iterator + key, Int32(dst)
                                )
                                cute.arch.store(peer_count, count, sem="release", scope="sys")
                        token += stride
                    cute.arch.fence_acq_rel_sys()
                self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_prep")
                sn_gsync = cute.make_tensor(
                    cute.make_ptr(Int32, Int64(x.same_numa_gsync_addr), AddressSpace.gmem, assumed_align=4),
                    cute.make_layout(1),
                )
                software_grid_sync(sn_gsync, cta_linear_id, all_sms, tid_in_group, num_threads=nthreads)
                if cta_linear_id == Int32(0):
                    for offset in cutlass.range_constexpr(0, self.num_total_experts, self.experts_per_dispatch_pass):
                        expert_id = Int32(offset + local_warp_idx * self.warp_threads + lane_idx)
                        if expert_id < Int32(self.num_total_experts):
                            dst_rank = expert_id // Int32(self.num_experts_per_rank)
                            if ((Int32(self.barrier_peer_mask) >> dst_rank) & Int32(1)) != Int32(0):
                                dst_local_expert = expert_id % Int32(self.num_experts_per_rank)
                                status_u64 = cute.arch.load(
                                    token_comm_args.expert_send_count.iterator + expert_id,
                                    Int64, sem="relaxed", scope="gpu",
                                )
                                token_count_u32 = Int32(status_u64 & Int64(0xFFFFFFFF))
                                erc_local_base = token_comm_args.expert_recv_count.iterator.toint()
                                erc_elem_off = (
                                    Int32(self.local_rank) * Int32(self.num_experts_per_rank) + dst_local_expert
                                ) * Int32(8)
                                erc_peer_addr = token_comm_args.peer_rank_ptr_mapper.map(
                                    erc_local_base, dst_rank, Int64(erc_elem_off),
                                )
                                stg_b64_raw(erc_peer_addr, Int64(token_count_u32))
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=bar_id, number_of_threads=nthreads)
                    self.nvlink_barrier(
                        token_comm_args.nvlink_barrier_signal,
                        token_comm_args.nvlink_barrier_counter,
                        token_comm_args.grid_sync_counter,
                        token_comm_args.peer_rank_ptr_mapper,
                        cta_linear_id,
                        local_warp_idx,
                        lane_idx,
                        slot=0,
                        num_sms=all_sms,
                        prologue_grid_sync=False,
                        epilogue_grid_sync=False,
                    )
                if cutlass.const_expr(_ps.ENABLED):
                    if cta_linear_id == Int32(0) and local_warp_idx == Int32(0) and lane_idx == Int32(0):
                        _ps.stamp("k1_xwait_in", _gt())
                # 2D (source_j, local_expert) parallel cross-source record unpack
                # across all K1 CTAs and dispatch warps: every source of a power-law
                # hot expert unpacks concurrently on its own warp as soon as its own
                # dsig[j] arrives, eliminating head-of-line blocking and serial unpack.
                _n_cross: cutlass.Constexpr[int] = len(x.cross_sources)
                _E: cutlass.Constexpr[int] = x.experts_per_rank
                _total_pairs: cutlass.Constexpr[int] = _n_cross * _E
                _rec_stride: cutlass.Constexpr[int] = x.record_stride or x.record_bytes
                _cr = bool(getattr(x, "compact_rec", False))
                _rec_len = (
                    2 * _E + x.tokens_per_rank * min(self.num_topk, _E)
                    if _cr
                    else _E * (1 + x.tokens_per_rank)
                )
                if cutlass.const_expr(_ps.ENABLED):
                    if cta_linear_id == Int32(0) and local_warp_idx == Int32(0):
                        if lane_idx < Int32(_n_cross):
                            sig0 = cute.make_ptr(
                                Int64, Int64(x.dsig_addr) + Int64(lane_idx) * Int64(8),
                                AddressSpace.gmem, assumed_align=8,
                            )
                            v0 = cute.arch.load(sig0, Int64, sem="acquire", scope="sys")
                            while v0 < epoch:
                                v0 = cute.arch.load(sig0, Int64, sem="acquire", scope="sys")
                            t_arr = _gt()
                            _ps.stamp("x_arrive_first", t_arr)
                            _ps.stamp("x_arrive_last", t_arr)
                pair = cta_linear_id * Int32(self.num_dispatch_warps) + local_warp_idx
                pair_stride = all_sms * Int32(self.num_dispatch_warps)
                while pair < Int32(_total_pairs):
                    j_dyn = pair // Int32(_E)
                    e = pair - j_dyn * Int32(_E)
                    if lane_idx == Int32(0):
                        sig = cute.make_ptr(
                            Int64, Int64(x.dsig_addr) + Int64(j_dyn) * Int64(8),
                            AddressSpace.gmem, assumed_align=8,
                        )
                        v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
                        while v < epoch:
                            v = cute.arch.load(sig, Int64, sem="acquire", scope="sys")
                    cute.arch.sync_warp()
                    source = Int32(0)
                    for q in cutlass.range_constexpr(_n_cross):
                        if j_dyn == Int32(q):
                            source = Int32(x.cross_sources[q])
                    rec = cute.make_tensor(
                        cute.make_ptr(
                            Int32, Int64(x.inbox_addr) + Int64(j_dyn) * Int64(_rec_stride),
                            AddressSpace.gmem, assumed_align=4,
                        ),
                        cute.make_layout(_rec_len),
                    )
                    n = rec[e]
                    if lane_idx == Int32(0):
                        token_comm_args.expert_recv_count[source, e] = Int64(n)
                    base_off = (
                        Int32(2 * _E) + rec[Int32(_E) + e]
                        if cutlass.const_expr(_cr)
                        else Int32(_E) + e * Int32(x.tokens_per_rank)
                    )
                    pos = lane_idx
                    while pos < n:
                        entry = rec[base_off + pos]
                        token_comm_args.src_token_topk_idx[e, source, pos] = entry
                        if cutlass.const_expr(self.rank_local_combine):
                            cute.arch.atomic_add(
                                token_comm_args.fc2_done_counter.iterator
                                + Int32(source * self.max_tokens_per_rank)
                                + entry // Int32(self.num_topk),
                                Int32(1),
                                sem="relaxed",
                                scope="gpu",
                            )
                        pos = pos + Int32(32)
                    pair = pair + pair_stride
                cute.arch.fence_acq_rel_gpu()
                software_grid_sync(
                    token_comm_args.grid_sync_counter,
                    cta_linear_id,
                    all_sms,
                    tid_in_group,
                    num_threads=nthreads,
                )
                if cta_linear_id == Int32(0):
                    if cutlass.const_expr(_ps.ENABLED):
                        if tid_in_group == Int32(0):
                            _ps.stamp("k1_xwait", _gt())
                    for offset in cutlass.range_constexpr(0, self.num_experts_per_rank, self.experts_per_dispatch_pass):
                        local_expert = Int32(offset + local_warp_idx * self.warp_threads + lane_idx)
                        if local_expert < Int32(self.num_experts_per_rank):
                            total_count = Int32(0)
                            for rank in cutlass.range_constexpr(0, self.world_size, 1):
                                packed = token_comm_args.expert_recv_count[rank, local_expert]
                                total_count = total_count + Int32(packed & Int64(0xFFFFFFFF))
                            publishers = Int64(self.world_size) * Int64(all_sms)
                            token_comm_args.expert_recv_count_sum[local_expert] = (
                                (publishers << Int64(32)) | (Int64(total_count) & Int64(0xFFFFFFFF))
                            )
                            cute.arch.store(
                                cute.make_ptr(Int32, Int64(x.k2tot_addr) + Int64(local_expert) * Int64(4), AddressSpace.gmem, assumed_align=4),
                                total_count, sem="relaxed", scope="gpu",
                            )
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.barrier(barrier_id=bar_id, number_of_threads=nthreads)
                    if tid_in_group == Int32(0):
                        cute.arch.store(
                            cute.make_ptr(Int64, Int64(x.k2meta_addr), AddressSpace.gmem, assumed_align=8),
                            epoch, sem="release", scope="gpu",
                        )
                software_grid_sync(
                    token_comm_args.grid_sync_counter,
                    cta_linear_id,
                    all_sms,
                    tid_in_group,
                    num_threads=nthreads,
                )
                self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_dbar")
            else:
                if cutlass.const_expr(self.push is not None):
                    self.push_inputs(token_comm_args, cta_linear_id, local_warp_idx, lane_idx)
                    self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_push")

                self.dispatch_prep(
                    token_comm_storage,
                    token_comm_args.topk_idx,
                    token_comm_args.expert_send_count,
                    token_comm_args.src_token_topk_idx,
                    token_comm_args.peer_rank_ptr_mapper,
                    cta_linear_id,
                    local_warp_idx,
                    lane_idx,
                    local_rank=self.local_rank,
                    num_tokens=token_comm_args.input_token_buffer.shape[0],
                    num_sms=token_comm_args.sm_count,
                )

                if cutlass.const_expr(self.rank_local_combine):
                    # Publish one immutable contributor count for every
                    # (source rank, source token, destination owner).  The
                    # existing dispatch admission protocol orders these remote
                    # stores before K2 can consume them.  Publish the source
                    # epoch through the same device-side path: K2 may finish a
                    # small tile before the terminal dispatch barrier, so reading
                    # the source GPU's host-written footer directly is not a
                    # valid cross-rank happens-before edge.
                    source_tokens = Int32(
                        self.world_size * self.max_tokens_per_rank
                    )
                    rlc_epoch = Int32(0)
                    if (
                        cta_linear_id == Int32(0)
                        and local_warp_idx == Int32(0)
                        and lane_idx == Int32(0)
                    ):
                        rlc_epoch = cute.arch.load(
                            combine_ready_flags.iterator
                            + Int32(self.max_tokens_per_rank * self.world_size),
                            Int32,
                            sem="acquire",
                            scope="gpu",
                        )
                        for dst in cutlass.range_constexpr(self.world_size):
                            # p2p_split: a cross-NUMA owner installs this rank's
                            # counts from the xnuma record (xnuma_wait_unpack) and
                            # returns partials through the transport, not a flag.
                            if cutlass.const_expr(not self._xnuma_cross(dst)):
                                peer_epoch = (
                                    token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                                        token_comm_args.fc2_done_counter.iterator
                                        + source_tokens
                                        + Int32(self.local_rank),
                                        Int32(dst),
                                    )
                                )
                                cute.arch.store(
                                    peer_epoch,
                                    rlc_epoch,
                                    sem="release",
                                    scope="sys",
                                )
                    token = (
                        cta_linear_id * Int32(self.num_dispatch_threads)
                        + local_warp_idx * Int32(32)
                        + lane_idx
                    )
                    stride = Int32(
                        token_comm_args.sm_count * self.num_dispatch_threads
                    )
                    while token < Int32(self.max_tokens_per_rank):
                        key = Int32(
                            self.local_rank * self.max_tokens_per_rank
                        ) + token
                        for dst in cutlass.range_constexpr(self.world_size):
                            if cutlass.const_expr(not self._xnuma_cross(dst)):
                                count = Int32(0)
                                for slot in cutlass.range_constexpr(self.num_topk):
                                    expert = Int32(
                                        token_comm_args.topk_idx[token, slot]
                                    )
                                    if (
                                        expert >= Int32(dst * self.num_experts_per_rank)
                                        and expert
                                        < Int32((dst + 1) * self.num_experts_per_rank)
                                    ):
                                        count += Int32(1)
                                peer_count = (
                                    token_comm_args.peer_rank_ptr_mapper.ptr_map_to_rank(
                                        token_comm_args.fc2_done_counter.iterator + key,
                                        Int32(dst),
                                    )
                                )
                                cute.arch.store(
                                    peer_count,
                                    count,
                                    sem="release",
                                    scope="sys",
                                )
                        token += stride
        _skip_post_dedicated = (
            getattr(self, "xnuma", None) is not None
            and _XNUMA_DEDICATED_XWAIT_CTA
            and self.comm_backend != "nvshmem_ibgda"
            and not getattr(self.xnuma, "rflags", False)
            and not getattr(self.xnuma, "chunk_wait_all", False)
            and getattr(self.xnuma, "xwait_done_addr", 0) != 0
        )
        if cutlass.const_expr(not _skip_post_dedicated):
            self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_prep")
            if iket_active:
                _iket.range_pop()
                _iket.range_push("Dispatch_Barrier")

            if cutlass.const_expr(self.xnuma is not None):
                if cutlass.const_expr(getattr(self.xnuma, "rflags", False)):
                    if cta_linear_id == Int32(0):
                        self.xnuma_install_flagged(
                            token_comm_args.expert_recv_count,
                            token_comm_args.src_token_topk_idx,
                            local_warp_idx,
                            lane_idx,
                            rank_counts=(
                                token_comm_args.fc2_done_counter
                                if self.rank_local_combine
                                else None
                            ),
                        )
                elif cutlass.const_expr(self.comm_backend != "nvshmem_ibgda"):
                    self.xnuma_wait_unpack(
                        token_comm_args.expert_recv_count,
                        token_comm_args.src_token_topk_idx,
                        local_warp_idx,
                        lane_idx,
                        rank_counts=(
                            token_comm_args.fc2_done_counter
                            if self.rank_local_combine
                            else None
                        ),
                        cta_linear_id=cta_linear_id,
                        num_sms=token_comm_args.sm_count,
                        grid_sync_counter=token_comm_args.grid_sync_counter,
                    )
                else:
                    if cta_linear_id == Int32(0):
                        self.xnuma_wait_unpack(
                            token_comm_args.expert_recv_count,
                            token_comm_args.src_token_topk_idx,
                            local_warp_idx,
                            lane_idx,
                            rank_counts=(
                                token_comm_args.fc2_done_counter
                                if self.rank_local_combine
                                else None
                            ),
                        )
                self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_xwait")

            if cutlass.const_expr(self.comm_backend != "nvshmem_ibgda"):
                self.dispatch_barrier(
                    token_comm_args.expert_send_count,
                    token_comm_args.expert_recv_count,
                    token_comm_args.expert_recv_count_sum,
                    token_comm_args.nvlink_barrier_signal,
                    token_comm_args.grid_sync_counter,
                    token_comm_args.peer_rank_ptr_mapper,
                    cta_linear_id,
                    local_warp_idx,
                    lane_idx,
                    num_sms=token_comm_args.sm_count,
                    nvlink_barrier_counter=token_comm_args.nvlink_barrier_counter,
                )
            self._ps_cta0(cta_linear_id, local_warp_idx, lane_idx, "k1_dbar")
            if cutlass.const_expr(self.xnuma is not None):
                if cta_linear_id == Int32(0):
                    self.xnuma_snapshot(
                        token_comm_args.expert_recv_count_sum, local_warp_idx, lane_idx
                    )
        nb_dispatch_to_sched = pipeline.NamedBarrier(
            barrier_id=self.dispatch_to_sched_named_barrier_id,
            num_threads=self.dispatch_to_sched_threads,
        )
        if cutlass.const_expr(self.dispatch_compute_overlap):
            # Expert sizes are globally visible.  Publish scheduler work now;
            # each FC1 tile independently waits on its dispatch-ready counter.
            nb_dispatch_to_sched.arrive()

        if iket_active:
            _iket.range_pop()
            _iket.range_push("Dispatch_Pull")
        if cutlass.const_expr(_DIAG_JITTER_US > 0):
            if lane_idx == Int32(0):
                self._diag_jitter(2)
            cute.arch.sync_warp()

        phase_bit, stored_num_tokens_per_expert = self.dispatch_pull(
            token_comm_storage,
            token_comm_args.input_token_buffer,
            token_comm_args.input_sf_buffer,
            token_comm_args.input_topk_weights_buffer,
            token_comm_args.combine_sf,
            token_comm_args.src_token_topk_idx,
            token_comm_args.expert_recv_count,
            token_comm_args.expert_recv_count_sum,
            token_comm_args.fc1_input_token_buffer,
            token_comm_args.fc1_input_sf_buffer,
            token_comm_args.fc1_input_topk_weights_buffer,
            token_comm_args.fc1_ready_counter,
            k1_ready_queue_desc,
            k1_ready_queue_ready,
            k1_ready_queue_state,
            token_comm_args.token_src_metadata,
            token_comm_args.fc2_output_workspace,
            token_comm_args.fc2_output_sf,
            token_comm_args.combine_sf,
            token_comm_args.peer_rank_ptr_mapper,
            cta_linear_id,
            local_warp_idx,
            lane_idx,
            num_sms=token_comm_args.sm_count,
        )
        if cutlass.const_expr(_ps.ENABLED):
            if lane_idx == Int32(0):
                _ps_now = _gt()
                _ps.stamp("k1_pull_done", _ps_now)
                _ps.stamp("k1_pull_exit_min", _ps_now)

        if cutlass.const_expr(self.k1_ready_queue):
            is_last_producer = Int32(0)
            if lane_idx == Int32(0):
                old_done = cute.arch.atomic_add(
                    k1_ready_queue_state.iterator + Int32(6),
                    Int32(1),
                    sem="acq_rel",
                    scope="gpu",
                )
                expected_producers = Int32(
                    token_comm_args.sm_count * self.num_dispatch_warps
                )
                if old_done + Int32(1) == expected_producers:
                    is_last_producer = Int32(1)
            is_last_producer = cute.arch.shuffle_sync(
                is_last_producer,
                offset=0,
                mask=0xFFFFFFFF,
                mask_and_clamp=31,
            )
            if is_last_producer != Int32(0):
                sentinel_base = Int32(0)
                if lane_idx == Int32(0):
                    sentinel_base = cute.arch.atomic_add(
                        k1_ready_queue_state.iterator + Int32(4),
                        Int32(token_comm_args.sm_count),
                        scope="gpu",
                    )
                sentinel_base = cute.arch.shuffle_sync(
                    sentinel_base,
                    offset=0,
                    mask=0xFFFFFFFF,
                    mask_and_clamp=31,
                )
                if cutlass.const_expr(getattr(self, "fused_interleaved_fc2", False)):
                    # Exact total (expert, tile_n) ready blocks emitted; release B+1
                    # into state[2]. Whoever brings state[2] to 1 emits k2 DONE.
                    total_ready_blocks = sentinel_base // Int32(self.k1_ready_queue_m_tiles)
                    rem_after = Int32(0)
                    if lane_idx == Int32(0):
                        old_rem = cute.arch.atomic_add(
                            k1_ready_queue_state.iterator + Int32(2),
                            total_ready_blocks + Int32(1),
                            sem="acq_rel",
                            scope="gpu",
                        )
                        rem_after = old_rem + total_ready_blocks + Int32(1)
                    rem_after = cute.arch.shuffle_sync(
                        rem_after, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                    )
                    if rem_after == Int32(1):
                        k2_sbase = Int32(0)
                        k2_nsent = Int32(getattr(self, "k2_done_sentinels", 256))
                        if lane_idx == Int32(0):
                            k2_sbase = cute.arch.atomic_add(
                                k1_ready_queue_state.iterator + Int32(1),
                                k2_nsent,
                                scope="gpu",
                            )
                        k2_sbase = cute.arch.shuffle_sync(
                            k2_sbase, offset=0, mask=0xFFFFFFFF, mask_and_clamp=31
                        )
                        k2_si = lane_idx
                        while k2_si < k2_nsent:
                            k2_pos = k2_sbase + k2_si
                            k2_db = k2_pos * Int32(7)
                            k1_ready_queue_desc[k2_db + Int32(0)] = Int32(-1)
                            k1_ready_queue_desc[k2_db + Int32(1)] = Int32(0)
                            k1_ready_queue_desc[k2_db + Int32(2)] = Int32(0)
                            k1_ready_queue_desc[k2_db + Int32(3)] = Int32(0)
                            k1_ready_queue_desc[k2_db + Int32(4)] = Int32(0)
                            k1_ready_queue_desc[k2_db + Int32(5)] = Int32(0)
                            k1_ready_queue_desc[k2_db + Int32(6)] = Int32(0)
                            k2_si = k2_si + Int32(32)
                        cute.arch.sync_warp()
                        cute.arch.fence_acq_rel_gpu()
                        k2_si = lane_idx
                        while k2_si < k2_nsent:
                            cute.arch.store(
                                k1_ready_queue_ready.iterator + k2_sbase + k2_si,
                                Int32(1),
                                sem=_PUBLISH_SEM,
                                scope="gpu",
                            )
                            k2_si = k2_si + Int32(32)
                sentinel_idx = lane_idx
                while sentinel_idx < Int32(token_comm_args.sm_count):
                    queue_pos = (
                        Int32(self.k1_ready_queue_base)
                        + sentinel_base
                        + sentinel_idx
                    )
                    desc_base = queue_pos * Int32(7)
                    k1_ready_queue_desc[desc_base + Int32(0)] = Int32(-1)
                    k1_ready_queue_desc[desc_base + Int32(1)] = Int32(0)
                    k1_ready_queue_desc[desc_base + Int32(2)] = Int32(0)
                    k1_ready_queue_desc[desc_base + Int32(3)] = Int32(0)
                    k1_ready_queue_desc[desc_base + Int32(4)] = Int32(0)
                    k1_ready_queue_desc[desc_base + Int32(5)] = Int32(0)
                    k1_ready_queue_desc[desc_base + Int32(6)] = Int32(0)
                    sentinel_idx = sentinel_idx + Int32(32)
                cute.arch.sync_warp()
                cute.arch.fence_acq_rel_gpu()
                sentinel_idx = lane_idx
                while sentinel_idx < Int32(token_comm_args.sm_count):
                    queue_pos = (
                        Int32(self.k1_ready_queue_base)
                        + sentinel_base
                        + sentinel_idx
                    )
                    cute.arch.store(
                        k1_ready_queue_ready.iterator + queue_pos,
                        Int32(1),
                        sem=_PUBLISH_SEM,
                        scope="gpu",
                    )
                    sentinel_idx = sentinel_idx + Int32(32)

        if cutlass.const_expr(not self.dispatch_compute_overlap):
            # A/B reference path: preserve the same pull algorithm and all
            # other kernel constants, but delay compute until pull completes.
            nb_dispatch_to_sched.arrive()

        if iket_active:
            _iket.range_pop()

        if cutlass.const_expr(
            self.enable_token_back
            and not self.token_back_standalone
            and self.comm_backend != "nvshmem_ibgda"
        ):
            if iket_active:
                _iket.range_push("Token_Back_By_Push")

            self.token_back_by_push(
                token_comm_storage.pull_buffer.iterator,
                token_comm_storage.pull_mbar.data_ptr(),
                token_comm_args.fc2_output_workspace,
                token_comm_args.fc2_done_counter,
                token_comm_args.token_src_metadata,
                token_comm_args.combine_output,
                token_comm_args.token_back_schedule_counter,
                token_comm_args.peer_rank_ptr_mapper,
                phase_bit,
                stored_num_tokens_per_expert,
                cta_linear_id,
                local_warp_idx,
                lane_idx,
                num_sms=token_comm_args.sm_count,
                chunk_bytes=self.hidden_bytes,
            )

            if iket_active:
                _iket.range_pop()

    @cute.jit
    def token_back_warp_body(
        self,
        token_comm_args,
        token_comm_storage,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        cta_linear_id = (
            Int32(bidx)
            + Int32(self.cluster_shape_mn[1]) * Int32(bidy)
            + Int32(self.cluster_shape_mn[1] * self.cluster_shape_mn[0])
            * Int32(bidz)
        )
        local_warp_idx = Int32(warp_idx) - Int32(self.token_back_warp_start)

        # Handshake: dispatch_barrier done => expert_recv_count_sum populated.
        nb_dispatch_to_sched = pipeline.NamedBarrier(
            barrier_id=self.dispatch_to_sched_named_barrier_id,
            num_threads=self.dispatch_to_sched_threads,
        )
        nb_dispatch_to_sched.arrive_and_wait()

        tb_pull_mbar_ptr = token_comm_storage.tb_pull_mbar.data_ptr()
        tb_pull_buffer_ptr = token_comm_storage.tb_pull_buffer.data_ptr()
        tb_mbar_ptr_warp = tb_pull_mbar_ptr + local_warp_idx
        if lane_idx == Int32(0):
            cute.arch.mbarrier_init(tb_mbar_ptr_warp, 1)
        cute.arch.sync_warp()

        NUM_EXPERTS_PER_LANE: cutlass.Constexpr[int] = (
            self.num_experts_per_rank + 31
        ) // 32
        stored_num_tokens_per_expert = []
        for _ in cutlass.range_constexpr(0, NUM_EXPERTS_PER_LANE, 1):
            stored_num_tokens_per_expert.append(Int32(0))
        for i in cutlass.range_constexpr(0, NUM_EXPERTS_PER_LANE, 1):
            e_idx_for_lane = Int32(i * self.warp_threads) + lane_idx
            if e_idx_for_lane < Int32(self.num_experts_per_rank):
                sum_packed_init = token_comm_args.expert_recv_count_sum[e_idx_for_lane]
                stored_num_tokens_per_expert[i] = Int32(
                    Int64(sum_packed_init) & Int64(0xFFFFFFFF)
                )
        cute.arch.sync_warp()

        iket_active = (cta_linear_id == Int32(0)) and (local_warp_idx == Int32(0))
        if iket_active:
            _iket.range_push("Token_Back_By_Push_Standalone")

        self.token_back_by_push(
            tb_pull_buffer_ptr,
            tb_pull_mbar_ptr,
            token_comm_args.fc2_output_workspace,
            token_comm_args.fc2_done_counter,
            token_comm_args.token_src_metadata,
            token_comm_args.combine_output,
            token_comm_args.token_back_schedule_counter,
            token_comm_args.peer_rank_ptr_mapper,
            Int32(0),
            stored_num_tokens_per_expert,
            cta_linear_id,
            local_warp_idx,
            lane_idx,
            num_sms=token_comm_args.sm_count,
            chunk_bytes=self.tb_chunk_bytes,
        )

        if iket_active:
            _iket.range_pop()

    @cute.jit
    def tail_reset_shared_counters(
        self,
        token_comm_args,
        *,
        cta_linear_id,
        local_warp_idx,
        lane_idx,
    ):
        """Reset the original SM120 workspace counters in place."""
        thread_linear = (
            (cta_linear_id * Int32(self.num_dispatch_warps) + local_warp_idx)
            * Int32(self.warp_threads)
            + lane_idx
        )
        stride = Int32(token_comm_args.sm_count * self.num_dispatch_threads)

        recv_total: cutlass.Constexpr[int] = (
            self.world_size * self.num_experts_per_rank
        )
        i = thread_linear
        while i < Int32(recv_total):
            rank_idx = i // Int32(self.num_experts_per_rank)
            expert_idx = i % Int32(self.num_experts_per_rank)
            token_comm_args.expert_recv_count[rank_idx, expert_idx] = Int64(0)
            i = i + stride

        i = thread_linear
        while i < Int32(self.num_experts_per_rank):
            token_comm_args.expert_recv_count_sum[i] = Int64(0)
            i = i + stride

        if cutlass.const_expr(self.enable_token_back):
            i = thread_linear
            while i < Int32(self.num_experts_per_rank):
                token_comm_args.fc2_done_counter[i] = Int32(0)
                i = i + stride

        if cutlass.const_expr(self.token_back_schedule_mode == "atomic_counter"):
            if thread_linear == Int32(0):
                token_comm_args.token_back_schedule_counter.store(Int32(0))

    @cute.jit
    def kernel_tail(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        """Preserve the SM120 three-barrier cleanup protocol."""
        nb_kernel_tail = pipeline.NamedBarrier(
            barrier_id=self.kernel_tail_named_barrier_id,
            num_threads=self.kernel_tail_threads,
        )
        _iket.range_push("kernel_tail_cta_rendezvous")
        nb_kernel_tail.arrive_and_wait()
        _iket.range_pop()

        if (warp_idx >= self.dispatch_warp_start) and (
            warp_idx < self.dispatch_warp_start + self.num_dispatch_warps
        ):
            bidx, bidy, bidz = cute.arch.block_idx()
            cta_linear_id = (
                Int32(bidx)
                + Int32(self.cluster_shape_mn[1]) * Int32(bidy)
                + Int32(self.cluster_shape_mn[1] * self.cluster_shape_mn[0])
                * Int32(bidz)
            )
            local_warp_idx = Int32(warp_idx) - Int32(self.dispatch_warp_start)
            _iket.range_push("kernel_tail_rank_release")
            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                cta_linear_id,
                local_warp_idx,
                lane_idx,
                slot=1,
                num_sms=token_comm_args.sm_count,
                prologue_grid_sync=True,
                epilogue_grid_sync=True,
            )
            _iket.range_pop()
            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                cta_linear_id,
                local_warp_idx,
                lane_idx,
                slot=1,
                num_sms=token_comm_args.sm_count,
                prologue_grid_sync=True,
                epilogue_grid_sync=True,
            )
            _iket.range_push("kernel_tail_counter_reset")
            self.tail_reset_shared_counters(
                token_comm_args,
                cta_linear_id=cta_linear_id,
                local_warp_idx=local_warp_idx,
                lane_idx=lane_idx,
            )
            _iket.range_pop()
            _iket.range_push("kernel_tail_final_barrier")
            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                cta_linear_id,
                local_warp_idx,
                lane_idx,
                slot=0,
                num_sms=token_comm_args.sm_count,
                prologue_grid_sync=True,
                epilogue_grid_sync=True,
            )
            _iket.range_pop()

    @cute.jit
    def kernel_tail_fused_single(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
        tidx,
    ):
        """Single-barrier cleanup for fused single-kernel p2p_split.

        All CTAs finish FC1+FC2, rendezvous CTA-locally, then run one
        software_grid_sync across all fused CTAs. CTA 0 zeroes local
        expert_recv_count(_sum), fences system-wide, and runs one same-NUMA
        nvlink_barrier. Non-zero CTAs exit immediately after the grid sync;
        the kernel does not return (and scatter_reduce cannot start) until
        CTA 0 completes the single barrier.
        """
        nb_kernel_tail = pipeline.NamedBarrier(
            barrier_id=self.kernel_tail_named_barrier_id,
            num_threads=self.kernel_tail_threads,
        )
        _iket.range_push("kernel_tail_cta_rendezvous")
        nb_kernel_tail.arrive_and_wait()
        _iket.range_pop()

        if (warp_idx >= self.dispatch_warp_start) and (
            warp_idx < self.dispatch_warp_start + self.num_dispatch_warps
        ):
            bidx, bidy, bidz = cute.arch.block_idx()
            cta_linear_id = (
                Int32(bidx)
                + Int32(self.cluster_shape_mn[1]) * Int32(bidy)
                + Int32(self.cluster_shape_mn[1] * self.cluster_shape_mn[0])
                * Int32(bidz)
            )
            local_warp_idx = Int32(warp_idx) - Int32(self.dispatch_warp_start)
            tid_in_group = local_warp_idx * Int32(self.warp_threads) + lane_idx
            software_grid_sync(
                token_comm_args.grid_sync_counter,
                cta_linear_id,
                token_comm_args.sm_count,
                tid_in_group,
                num_threads=self.num_dispatch_threads,
            )
            if cta_linear_id == Int32(0):
                thread_linear = tid_in_group
                stride = Int32(self.num_dispatch_threads)
                recv_total: cutlass.Constexpr[int] = (
                    self.world_size * self.num_experts_per_rank
                )
                i = thread_linear
                while i < Int32(recv_total):
                    rank_idx = i // Int32(self.num_experts_per_rank)
                    expert_idx = i % Int32(self.num_experts_per_rank)
                    token_comm_args.expert_recv_count[rank_idx, expert_idx] = Int64(0)
                    i = i + stride

                i = thread_linear
                while i < Int32(self.num_experts_per_rank):
                    token_comm_args.expert_recv_count_sum[i] = Int64(0)
                    i = i + stride

                cute.arch.barrier(
                    barrier_id=0, number_of_threads=self.num_dispatch_threads
                )
                cute.arch.fence_acq_rel_sys()

                self.nvlink_barrier(
                    token_comm_args.nvlink_barrier_signal,
                    token_comm_args.nvlink_barrier_counter,
                    token_comm_args.grid_sync_counter,
                    token_comm_args.peer_rank_ptr_mapper,
                    Int32(0),
                    local_warp_idx,
                    lane_idx,
                    slot=1,
                    num_sms=1,
                    prologue_grid_sync=False,
                    epilogue_grid_sync=False,
                    signal_slot_base=32,
                    counter_index=1,
                )

    @cute.jit
    def kernel_tail_after_grid_drain(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
    ):
        """Run the cross-rank tail from the elected finalizer CTA."""
        if (warp_idx >= self.dispatch_warp_start) and (
            warp_idx < self.dispatch_warp_start + self.num_dispatch_warps
        ):
            local_warp_idx = Int32(warp_idx) - Int32(self.dispatch_warp_start)
            for _ in cutlass.range_constexpr(0, 2):
                self.nvlink_barrier(
                    token_comm_args.nvlink_barrier_signal,
                    token_comm_args.nvlink_barrier_counter,
                    token_comm_args.grid_sync_counter,
                    token_comm_args.peer_rank_ptr_mapper,
                    Int32(0),
                    local_warp_idx,
                    lane_idx,
                    slot=1,
                    num_sms=1,
                    prologue_grid_sync=True,
                    epilogue_grid_sync=True,
                )

            thread_linear = (
                local_warp_idx * Int32(self.warp_threads) + lane_idx
            )
            stride = Int32(self.num_dispatch_threads)
            recv_total: cutlass.Constexpr[int] = (
                self.world_size * self.num_experts_per_rank
            )
            i = thread_linear
            while i < Int32(recv_total):
                rank_idx = i // Int32(self.num_experts_per_rank)
                expert_idx = i % Int32(self.num_experts_per_rank)
                token_comm_args.expert_recv_count[
                    rank_idx, expert_idx
                ] = Int64(0)
                i = i + stride

            i = thread_linear
            while i < Int32(self.num_experts_per_rank):
                token_comm_args.expert_recv_count_sum[i] = Int64(0)
                if cutlass.const_expr(self.enable_token_back):
                    token_comm_args.fc2_done_counter[i] = Int32(0)
                i = i + stride

            if cutlass.const_expr(
                self.token_back_schedule_mode == "atomic_counter"
            ):
                if thread_linear == Int32(0):
                    token_comm_args.token_back_schedule_counter.store(Int32(0))

            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                Int32(0),
                local_warp_idx,
                lane_idx,
                slot=0,
                num_sms=1,
                prologue_grid_sync=True,
                epilogue_grid_sync=True,
            )

    @cute.jit
    def kernel_tail_after_grid_drain_epoch(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
    ):
        """Join peer stores once after graph-ordered worker completion.

        The worker streams have already drained before this one-CTA node is
        launched. The first cross-rank barrier transfers ownership of all
        peer-written count records to their local rank. This CTA clears those
        records, then a second barrier publishes reset completion before any
        rank can begin the next replay.
        """
        if (warp_idx >= self.dispatch_warp_start) and (
            warp_idx < self.dispatch_warp_start + self.num_dispatch_warps
        ):
            local_warp_idx = Int32(warp_idx) - Int32(
                self.dispatch_warp_start
            )
            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                Int32(0),
                local_warp_idx,
                lane_idx,
                slot=1,
                num_sms=1,
                # This finalizer is a single CTA launched after both worker
                # streams have completed.  Reusing the persistent grid-sync
                # counter here advances it with num_sms=1, corrupting the next
                # epoch's 72-CTA dispatch generation.
                prologue_grid_sync=False,
                epilogue_grid_sync=False,
                # The finalizer phase pair is deliberately separated from
                # the dispatch pair by at least one full coherence line.
                signal_slot_base=32,
                counter_index=1,
            )

            thread_linear = (
                local_warp_idx * Int32(self.warp_threads) + lane_idx
            )
            stride = Int32(self.num_dispatch_threads)
            recv_total: cutlass.Constexpr[int] = (
                self.world_size * self.num_experts_per_rank
            )
            i = thread_linear
            while i < Int32(recv_total):
                rank_idx = i // Int32(self.num_experts_per_rank)
                expert_idx = i % Int32(self.num_experts_per_rank)
                token_comm_args.expert_recv_count[rank_idx, expert_idx] = Int64(0)
                i = i + stride

            i = thread_linear
            while i < Int32(self.num_experts_per_rank):
                token_comm_args.expert_recv_count_sum[i] = Int64(0)
                i = i + stride

            if cutlass.const_expr(self.rank_local_combine):
                rank_combine_records: cutlass.Constexpr[int] = (
                    self.world_size * self.max_tokens_per_rank
                    + self.world_size
                )
                # p2p_split: counts of cross-NUMA sources (outside the
                # barrier peer set) are installed by K1 from the xnuma record
                # and read by the late-joined forwarder; the xnuma bump of the
                # next call resets them instead.
                reset_all: cutlass.Constexpr[bool] = (
                    self.barrier_peer_mask == (1 << self.world_size) - 1
                )
                i = thread_linear
                while i < Int32(rank_combine_records):
                    if cutlass.const_expr(reset_all):
                        token_comm_args.fc2_done_counter[i] = Int32(0)
                    else:
                        reset = Int32(1)
                        if i < Int32(self.world_size * self.max_tokens_per_rank):
                            reset = (
                                Int32(self.barrier_peer_mask)
                                >> (i // Int32(self.max_tokens_per_rank))
                            ) & Int32(1)
                        if reset != Int32(0):
                            token_comm_args.fc2_done_counter[i] = Int32(0)
                    i = i + stride

            cute.arch.fence_acq_rel_sys()

            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                Int32(0),
                local_warp_idx,
                lane_idx,
                slot=1,
                num_sms=1,
                prologue_grid_sync=False,
                epilogue_grid_sync=False,
                signal_slot_base=32,
                counter_index=1,
            )

    @cute.jit
    def kernel_tail_after_grid_drain_single(
        self,
        token_comm_args,
        *,
        warp_idx,
        lane_idx,
    ):
        """Single-barrier finalizer for non-rank-local-combine p2p_split.

        Both K1 and K2 on this rank have finished before this CTA launches, and
        all same-NUMA writes to this rank's expert_recv_count happened before
        this call's K1 dispatch barrier. Zeroing local expert_recv_count /
        expert_recv_count_sum BEFORE the single same-NUMA nvlink_barrier
        guarantees both: (1) all same-NUMA K2 combine writes have landed, and
        (2) all same-NUMA peers have zeroed their counts before any peer can
        begin the next call's K1 (even with reset_barrier_elided).
        """
        if (warp_idx >= self.dispatch_warp_start) and (
            warp_idx < self.dispatch_warp_start + self.num_dispatch_warps
        ):
            local_warp_idx = Int32(warp_idx) - Int32(
                self.dispatch_warp_start
            )
            thread_linear = (
                local_warp_idx * Int32(self.warp_threads) + lane_idx
            )
            stride = Int32(self.num_dispatch_threads)
            recv_total: cutlass.Constexpr[int] = (
                self.world_size * self.num_experts_per_rank
            )
            i = thread_linear
            while i < Int32(recv_total):
                rank_idx = i // Int32(self.num_experts_per_rank)
                expert_idx = i % Int32(self.num_experts_per_rank)
                token_comm_args.expert_recv_count[rank_idx, expert_idx] = Int64(0)
                i = i + stride

            i = thread_linear
            while i < Int32(self.num_experts_per_rank):
                token_comm_args.expert_recv_count_sum[i] = Int64(0)
                i = i + stride

            cute.arch.barrier(
                barrier_id=0, number_of_threads=self.num_dispatch_threads
            )
            cute.arch.fence_acq_rel_sys()

            self.nvlink_barrier(
                token_comm_args.nvlink_barrier_signal,
                token_comm_args.nvlink_barrier_counter,
                token_comm_args.grid_sync_counter,
                token_comm_args.peer_rank_ptr_mapper,
                Int32(0),
                local_warp_idx,
                lane_idx,
                slot=1,
                num_sms=1,
                prologue_grid_sync=False,
                epilogue_grid_sync=False,
                signal_slot_base=32,
                counter_index=1,
            )
