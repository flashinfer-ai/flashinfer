# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused fc1 + fc2 MegaMoE scheduler."""

from enum import IntEnum
from ..common.grouping_policy import (
    WHOLE_GROUP_HINT, BALANCED_GROUP_MAX_MEAN,
)
from typing import List, Literal, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cutlass_dsl import (
    Boolean,
    Int32,
    Int64,
    Integer,
    extract_mlir_values,
    new_from_mlir_values,
    const_expr,
    dsl_user_op,
)
from cutlass._mlir import ir
from ..comm.token_segments import merged_token_segment, scheduled_token_segments
try:
    from cutlass.cute import iket  # type: ignore
except ImportError:  # pragma: no cover -- fallback for wheels without cute.iket
    from ..comm.iket_compat import iket

from .moe_persistent_scheduler import (
    MoEWorkTileInfo,
    MoESchedulerParamsBase,
    MoESchedulerBase,
    WorkTileState,
    _DEFAULT_SCHED_EXT,
)
from .moe_utils import (
    compute_expert_token_count_from_sizes,
    compute_expert_token_range,
    mbarrier_arrive_expect_tx_on_peer,
    store_i32_to_peer_cluster_smem_async,
)


# =============================================================================
# Block phase
# =============================================================================


class BlockPhase(IntEnum):
    """Fused fc1+fc2 work-tile phase. ``None_`` reserved as sentinel for sched
    invalid tiles (alongside ``WorkTileState.DONE``)."""

    None_ = 0
    Linear1 = 1
    Linear2 = 2


# WorkTileInfo.phase_and_peek bit 17: tail-split pair task (both CTAs share the
# token tile, weights are not multicast).  Bit 16 = PeekReadyBit, low 16 = phase.
TailSplitBit = 1 << 17
# Bits 18-19 (``defer_local_fc2``): the early-return signal level of a tile,
# ``max(segment - 1, 0)`` -- 0 for the node-local FC1 and the first remote
# segment, then +1 per later segment, the deferred node-local segment last.
# Every tile a CTA receives before its first tile of level L belongs to a
# segment of a lower level.
SegmentLevelShift = 18
SegmentLevelMask = 3


@cute.jit
def fc12_expert_phase_tiles(
    token_count,
    num_weight_blocks,
    cluster_tile_m: cutlass.Constexpr,
    cta_tile_m: cutlass.Constexpr,
    tail_split_pairs: cutlass.Constexpr,
):
    """Cluster tasks one expert contributes to one phase: ``ceil(T / cluster_tile_m)
    * W``, minus ``W - ceil(W/2)`` when ``tail_split_pairs`` and the CTA-tile
    count is odd."""
    token_blocks = (token_count + Int32(cluster_tile_m - 1)) // Int32(cluster_tile_m)
    tiles = token_blocks * num_weight_blocks
    if cutlass.const_expr(tail_split_pairs):
        cta_blocks = (token_count + Int32(cta_tile_m - 1)) // Int32(cta_tile_m)
        if (cta_blocks & Int32(1)) == Int32(1):
            tiles = tiles - num_weight_blocks + (num_weight_blocks + Int32(1)) // Int32(2)
    return tiles


# =============================================================================
# Persistent state objects
# =============================================================================


class _FusedFc12SchedState:
    """Sched warp register-resident state for the (group, phase, expert) state
    machine.  Field set kept flat so MLIR serialization is one extend per
    field; nested sub-states would not save anything in this footprint."""

    def __init__(
        self,
        current_group_idx: Int32,
        current_group_first_expert: Int32,
        current_group_last_expert_exclusive: Int32,
        current_phase: Int32,
        current_expert_idx: Int32,
        current_expert_tile_start: Int32,
        current_expert_tile_end: Int32,
        current_group_fc1_subphase_end: Int32,
        current_group_end: Int32,
        current_segment: Int32,
        current_group_sub1_end: Int32,
        current_group_sub2_end: Int32,
        cumulative_fc1_tiles_at_group_end: Int32,
        cumulative_fc2_tiles_at_group_end: Int32,
        # Physical-row / token-block running cumulatives.  Each invariant is
        # "(...)_cumul reflects the
        # current expert's *start* offset under that padding granularity":
        #   current_data_cumul        = sum_{e' < current_expert_idx}
        #                                   round_up(valid_e', params.token_padding_block)
        #   current_sf_cumul          = sum_{e' < current_expert_idx}
        #                                   round_up(valid_e', params.sf_padding_block)
        #   current_token_block_cumul = sum_{e' < current_expert_idx}
        #                                   ceil_div(valid_e', cluster_tile_m)
        # Each ``advance_expert_within_phase`` pushes the *previous* expert's
        # occupation into these before bumping ``current_expert_idx``.
        current_data_cumul: Int32,
        current_sf_cumul: Int32,
        current_token_block_cumul: Int32,
        # Group-start checkpoints used by ``switch_to_fc2`` to rewind cumul
        # state from group-end (fc1 phase's last expert) back to group-start
        # (fc2 phase will re-walk the same experts).  Captured at
        # ``advance_group`` time *after* pushing the previous group's tail.
        group_start_data_cumul: Int32,
        group_start_sf_cumul: Int32,
        group_start_token_block_cumul: Int32,
        current_token_block_count: Int32,
        current_token_offset: Int32,
        current_this_expert_token_cnt: Int32,
        current_work_linear_tile_idx: Int32,
        # Segment-major order (internode): segment 0 walks every expert's
        # node-local full token blocks, segment 1 the remaining blocks (with
        # two return phases, segments 1 and 2 split them; see
        # ``last_segment``); ``current_segment_block_begin`` is the current
        # expert's first cluster token block of the current segment.
        current_segment_block_begin: Int32,
        resolved_group_hint: Optional[Int32] = None,
    ):
        self.current_group_idx = current_group_idx
        self.current_group_first_expert = current_group_first_expert
        self.current_group_last_expert_exclusive = current_group_last_expert_exclusive
        self.current_phase = current_phase
        self.current_expert_idx = current_expert_idx
        self.current_expert_tile_start = current_expert_tile_start
        self.current_expert_tile_end = current_expert_tile_end
        self.current_group_fc1_subphase_end = current_group_fc1_subphase_end
        self.current_group_end = current_group_end
        self.current_segment = current_segment
        self.current_group_sub1_end = current_group_sub1_end
        self.current_group_sub2_end = current_group_sub2_end
        self.cumulative_fc1_tiles_at_group_end = cumulative_fc1_tiles_at_group_end
        self.cumulative_fc2_tiles_at_group_end = cumulative_fc2_tiles_at_group_end
        self.current_data_cumul = current_data_cumul
        self.current_sf_cumul = current_sf_cumul
        self.current_token_block_cumul = current_token_block_cumul
        self.group_start_data_cumul = group_start_data_cumul
        self.group_start_sf_cumul = group_start_sf_cumul
        self.group_start_token_block_cumul = group_start_token_block_cumul
        self.current_token_block_count = current_token_block_count
        self.current_token_offset = current_token_offset
        self.current_this_expert_token_cnt = current_this_expert_token_cnt
        self.current_work_linear_tile_idx = current_work_linear_tile_idx
        self.current_segment_block_begin = current_segment_block_begin
        self.resolved_group_hint = resolved_group_hint

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values = []
        values.extend(extract_mlir_values(self.current_group_idx))
        values.extend(extract_mlir_values(self.current_group_first_expert))
        values.extend(extract_mlir_values(self.current_group_last_expert_exclusive))
        values.extend(extract_mlir_values(self.current_phase))
        values.extend(extract_mlir_values(self.current_expert_idx))
        values.extend(extract_mlir_values(self.current_expert_tile_start))
        values.extend(extract_mlir_values(self.current_expert_tile_end))
        values.extend(extract_mlir_values(self.current_group_fc1_subphase_end))
        values.extend(extract_mlir_values(self.current_group_end))
        values.extend(extract_mlir_values(self.current_segment))
        values.extend(extract_mlir_values(self.current_group_sub1_end))
        values.extend(extract_mlir_values(self.current_group_sub2_end))
        values.extend(extract_mlir_values(self.cumulative_fc1_tiles_at_group_end))
        values.extend(extract_mlir_values(self.cumulative_fc2_tiles_at_group_end))
        values.extend(extract_mlir_values(self.current_data_cumul))
        values.extend(extract_mlir_values(self.current_sf_cumul))
        values.extend(extract_mlir_values(self.current_token_block_cumul))
        values.extend(extract_mlir_values(self.group_start_data_cumul))
        values.extend(extract_mlir_values(self.group_start_sf_cumul))
        values.extend(extract_mlir_values(self.group_start_token_block_cumul))
        values.extend(extract_mlir_values(self.current_token_block_count))
        values.extend(extract_mlir_values(self.current_token_offset))
        values.extend(extract_mlir_values(self.current_this_expert_token_cnt))
        values.extend(extract_mlir_values(self.current_work_linear_tile_idx))
        values.extend(extract_mlir_values(self.current_segment_block_begin))
        if self.resolved_group_hint is not None:
            values.extend(extract_mlir_values(self.resolved_group_hint))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "_FusedFc12SchedState":
        idx = 0

        def _take(obj):
            nonlocal idx
            n = len(extract_mlir_values(obj))
            result = new_from_mlir_values(obj, values[idx : idx + n])
            idx += n
            return result

        return _FusedFc12SchedState(
            current_group_idx=_take(self.current_group_idx),
            current_group_first_expert=_take(self.current_group_first_expert),
            current_group_last_expert_exclusive=_take(self.current_group_last_expert_exclusive),
            current_phase=_take(self.current_phase),
            current_expert_idx=_take(self.current_expert_idx),
            current_expert_tile_start=_take(self.current_expert_tile_start),
            current_expert_tile_end=_take(self.current_expert_tile_end),
            current_group_fc1_subphase_end=_take(self.current_group_fc1_subphase_end),
            current_group_end=_take(self.current_group_end),
            current_segment=_take(self.current_segment),
            current_group_sub1_end=_take(self.current_group_sub1_end),
            current_group_sub2_end=_take(self.current_group_sub2_end),
            cumulative_fc1_tiles_at_group_end=_take(self.cumulative_fc1_tiles_at_group_end),
            cumulative_fc2_tiles_at_group_end=_take(self.cumulative_fc2_tiles_at_group_end),
            current_data_cumul=_take(self.current_data_cumul),
            current_sf_cumul=_take(self.current_sf_cumul),
            current_token_block_cumul=_take(self.current_token_block_cumul),
            group_start_data_cumul=_take(self.group_start_data_cumul),
            group_start_sf_cumul=_take(self.group_start_sf_cumul),
            group_start_token_block_cumul=_take(self.group_start_token_block_cumul),
            current_token_block_count=_take(self.current_token_block_count),
            current_token_offset=_take(self.current_token_offset),
            current_this_expert_token_cnt=_take(self.current_this_expert_token_cnt),
            current_work_linear_tile_idx=_take(self.current_work_linear_tile_idx),
            current_segment_block_begin=_take(self.current_segment_block_begin),
            resolved_group_hint=(_take(self.resolved_group_hint)
                                 if self.resolved_group_hint is not None else None),
        )


class _DynamicLoadBalanceState:
    """Atomic-counter load-balance state.  Set on the scheduler only when
    ``params.load_balance_mode == 'atomic_counter'``.  ``atomic_res`` caches
    the first pre-init claim so the first advance site does not issue another
    atom.add.
    """

    def __init__(
        self,
        counter_ptr,
        broadcast_ptr,
        is_leader_cta: Boolean,
        producer_state,
        consumer_state,
        atomic_res: Int32,
    ):
        self.counter_ptr = counter_ptr
        self.broadcast_ptr = broadcast_ptr
        self.is_leader_cta = is_leader_cta
        self.producer_state = producer_state
        self.consumer_state = consumer_state
        self.atomic_res = atomic_res

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values = []
        values.extend(extract_mlir_values(self.counter_ptr))
        values.extend(extract_mlir_values(self.broadcast_ptr))
        values.extend(extract_mlir_values(self.is_leader_cta))
        values.extend(extract_mlir_values(self.producer_state))
        values.extend(extract_mlir_values(self.consumer_state))
        values.extend(extract_mlir_values(self.atomic_res))
        return values

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "_DynamicLoadBalanceState":
        idx = 0

        def _take(obj):
            nonlocal idx
            n = len(extract_mlir_values(obj))
            result = new_from_mlir_values(obj, values[idx : idx + n])
            idx += n
            return result

        return _DynamicLoadBalanceState(
            counter_ptr=_take(self.counter_ptr),
            broadcast_ptr=_take(self.broadcast_ptr),
            is_leader_cta=_take(self.is_leader_cta),
            producer_state=_take(self.producer_state),
            consumer_state=_take(self.consumer_state),
            atomic_res=_take(self.atomic_res),
        )


# =============================================================================
# Scheduler Parameters
# =============================================================================


class MoEFusedFc12SchedulerParams(MoESchedulerParamsBase):
    """Codegen-time + runtime parameters for the fused fc1+fc2 mega scheduler.

    Inherits ``expert_shape``, ``cta_tile_shape_mnk``, ``cluster_shape_mn``,
    ``scenario``, ``is_swap_ab``, ``num_sched_stages`` handling from
    ``MoESchedulerParamsBase``.  ``cta_tile_shape_mnk`` is shared by fc1 / fc2
    (v1 simplification).

    This params type currently backs the inference fc12 path.  In that path
    ``expert_shape[1]`` is ``intermediate_gateup`` (gate + up concatenated).
    Future training/non-swap MegaMoE variants should add their own params
    contract instead of overloading this one.
    """

    def __init__(
        self,
        scenario: Literal["2Dx3D"],
        expert_shape: Tuple[int | Int32, int | Int32, int | Int32],
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        group_hint: int,
        token_padding_block: int,
        sf_padding_block: int,
        load_balance_mode: Literal["static", "atomic_counter", "clc"] = "static",
        load_balance_counter_ptr=None,
        override_num_stages: Optional[int] = None,
        is_swap_ab: bool = True,
        # Exactly one of the next two must be non-None (sizes preferred when
        # the host can expose a direct view onto ``expert_recv_count_sum``;
        # prefix_sum required when only a host-precomputed cumsum is
        # available).  The scheduler picks the data source at codegen time
        # via ``cutlass.const_expr(self.expert_token_sizes is not None)``;
        # serialization is type-discriminated below.
        expert_token_sizes: Optional[cute.Tensor] = None,
        expert_token_prefix_sum: Optional[cute.Tensor] = None,
        expert_pool_base: Optional[cute.Tensor] = None,
        expert_sf_pool_base: Optional[cute.Tensor] = None,
        intra_token_sizes: Optional[cute.Tensor] = None,
        relay_pool_base: Optional[cute.Tensor] = None,
        relay_sf_pool_base: Optional[cute.Tensor] = None,
        segment_major: bool = False,
        segment_fc1_first: bool = False,
        tail_split_pairs: bool = False,
        # Segment-major order (internode pull): per-source receive counts
        # ``[source_rank, expert]`` (int64, count in the low word) and the
        # source-rank range whose rows open every expert's pool segment.
        # Node-local full token blocks of all experts are scheduled before
        # any block that needs remote rows, which land much later.
        expert_source_counts: Optional[cute.Tensor] = None,
        local_source_begin: int = 0,
        local_source_count: int = 0,
        # Segment-major only: defer the node-local blocks' FC2 to a third
        # segment (local FC1, then remote FC1 + FC2, then local FC2), so the
        # FC2 rows of remote origins are final while local FC2 still runs.
        defer_local_fc2: bool = False,
        # With defer_local_fc2: only the first this-many experts run their
        # local FC1 in segment 0 (enough to cover the remote rows' arrival);
        # the rest runs in the deferred segment.  None keeps all of it in
        # segment 0.
        seg0_fc1_experts: Optional[int] = None,
        # With defer_local_fc2: 2 splits the remote blocks into two segments,
        # the remote origins' even tokens first (their rows lead every remote
        # source's pool rows; the count's high word, summed over the
        # ``num_sources`` sources, gives their extent), then the odd ones.
        ret_phases: int = 1,
        num_sources: int = 0,
        # Within one expert, iterate the token blocks fastest (default: the
        # weight blocks fastest).  Token-fast keeps all token blocks of an
        # expert on the same weight tile at the same time, so a weight tile is
        # read from DRAM once even when the expert's weights exceed L2.
        fc1_token_fast: bool = False,
        fc2_token_fast: bool = False,
        # Load-aware grouping (grouping_policy): balanced, moderately loaded
        # ranks take every expert in one group; others keep group_hint.
        adaptive_grouping: bool = False,
        single_group_shortcut: bool = False,
    ):
        """Create fused fc12 scheduler params.

        ``tail_split_pairs``: cover an expert's tail cluster block (valid tokens
        only in CTA tile 0) with ``ceil(W/2)`` tasks in which both CTAs share
        that token tile and take adjacent weight tiles.  Needs internal
        ``cluster_shape_mn == (2, 1)``; the kernel must load the weight operand
        without multicast on those tasks (``WorkTileInfo.is_tail_split``).

        ``single_group_shortcut``: ``_advance_group`` closes a group that
        holds all remaining experts from one lane-parallel read of the counts
        (sizes mode without token segments, source segments or adaptive
        grouping; codegen-time expert count).
        """
        if scenario != "2Dx3D":
            raise ValueError(f"fused fc1+fc2 only supports 2Dx3D, got {scenario!r}")
        if load_balance_mode not in ("static", "atomic_counter", "clc"):
            raise ValueError(
                f"load_balance_mode must be one of 'static' / 'atomic_counter' / 'clc', "
                f"got {load_balance_mode!r}"
            )
        if load_balance_mode == "atomic_counter" and load_balance_counter_ptr is None:
            raise ValueError(
                "load_balance_counter_ptr must be provided when load_balance_mode == "
                "'atomic_counter' (GMEM int32 ptr, host-allocated and zero-init per launch)"
            )
        if group_hint <= 0:
            raise ValueError(f"group_hint must be positive, got {group_hint}")
        if token_padding_block <= 0:
            raise ValueError(
                f"token_padding_block must be positive, got {token_padding_block}"
            )
        if sf_padding_block <= 0:
            raise ValueError(
                f"sf_padding_block must be positive, got {sf_padding_block}"
            )
        if (expert_token_sizes is None) == (expert_token_prefix_sum is None):
            raise ValueError(
                "Exactly one of expert_token_sizes / expert_token_prefix_sum "
                "must be provided (got "
                f"sizes={'set' if expert_token_sizes is not None else 'None'}, "
                f"prefix_sum={'set' if expert_token_prefix_sum is not None else 'None'})."
            )

        super().__init__(
            scenario=scenario,
            expert_shape=expert_shape,
            cta_tile_shape_mnk=cta_tile_shape_mnk,
            cluster_shape_mn=cluster_shape_mn,
            override_num_stages=override_num_stages,
            is_swap_ab=is_swap_ab,
        )
        self.group_hint = group_hint
        self.adaptive_grouping = bool(adaptive_grouping)
        self.token_padding_block = token_padding_block
        self.sf_padding_block = sf_padding_block
        self.load_balance_mode = load_balance_mode
        if tail_split_pairs and tuple(self.cluster_shape_mn) != (2, 1):
            raise ValueError(
                "tail_split_pairs requires exactly 2 CTAs along the token axis "
                f"and 1 along the weight axis, got cluster_shape_mn={tuple(self.cluster_shape_mn)}"
            )
        self.tail_split_pairs = bool(tail_split_pairs)
        if self.tail_split_pairs and (
            intra_token_sizes is not None or segment_major
        ):
            raise ValueError(
                "tail_split_pairs cannot be combined with the intra/relay "
                "token-segment layout (intra_token_sizes / segment_major): the "
                "tail-split tile arithmetic assumes one token segment per expert"
            )
        if tail_split_pairs and (fc1_token_fast or fc2_token_fast):
            raise ValueError("token-fast tile order is not combined with tail_split_pairs")
        self.fc1_token_fast = bool(fc1_token_fast)
        self.fc2_token_fast = bool(fc2_token_fast)
        self.load_balance_counter_ptr = load_balance_counter_ptr
        self.expert_token_sizes = expert_token_sizes
        self.expert_token_prefix_sum = expert_token_prefix_sum
        if (expert_pool_base is None) != (expert_sf_pool_base is None):
            raise ValueError(
                "expert_pool_base and expert_sf_pool_base must be provided together"
            )
        self.expert_pool_base = expert_pool_base
        self.expert_sf_pool_base = expert_sf_pool_base
        relay_segment_fields = (
            intra_token_sizes,
            relay_pool_base,
            relay_sf_pool_base,
        )
        relay_segment_count = sum(v is not None for v in relay_segment_fields)
        if relay_segment_count not in (0, len(relay_segment_fields)):
            raise ValueError(
                "intra_token_sizes, relay_pool_base, and relay_sf_pool_base "
                "must be provided together"
            )
        if relay_segment_count and expert_pool_base is None:
            raise ValueError(
                "two-segment scheduling requires expert_pool_base and "
                "expert_sf_pool_base"
            )
        self.intra_token_sizes = intra_token_sizes
        self.relay_pool_base = relay_pool_base
        self.relay_sf_pool_base = relay_sf_pool_base
        if segment_major and intra_token_sizes is None:
            raise ValueError(
                "segment_major requires the two-segment relay layout "
                "(intra_token_sizes, relay_pool_base, relay_sf_pool_base)"
            )
        # Segment-major order emits, per group, all intranode FC1 tiles, then
        # all intranode FC2 tiles, then relay FC1, then relay FC2, so FC2 work
        # on NVLink-delivered tokens no longer waits behind relay arrival in
        # each cluster's static stride. Tile identities and counter indices
        # are unchanged (Invariant I7); only the emission order differs.
        self.segment_major = segment_major
        # FC1-first segment order: (FC1, intra) -> (FC1, relay) -> (FC2, intra)
        # -> (FC2, relay). Relay FC1 tiles start as soon as the intranode FC1
        # tiles are exhausted, instead of after every intranode FC2 tile, so
        # the relay FC1 critical path begins earlier and no FC2 tile is
        # claimed while its FC1 block is still in flight. Only the emission
        # order changes (Invariant I7); readiness spins stay as they are.
        if segment_fc1_first and not segment_major:
            raise ValueError("segment_fc1_first requires segment_major")
        self.segment_fc1_first = segment_fc1_first
        if expert_source_counts is not None and local_source_count <= 0:
            raise ValueError("expert_source_counts needs local_source_count > 0")
        if expert_source_counts is not None and (fc1_token_fast or fc2_token_fast):
            raise ValueError("token-fast tile order is not combined with the segment-major order")
        self.expert_source_counts = expert_source_counts
        self.local_source_begin = int(local_source_begin)
        self.local_source_count = int(local_source_count)
        if defer_local_fc2 and expert_source_counts is None:
            raise ValueError("defer_local_fc2 needs the segment-major order")
        self.defer_local_fc2 = bool(defer_local_fc2)
        if seg0_fc1_experts is not None and not defer_local_fc2:
            raise ValueError("seg0_fc1_experts needs defer_local_fc2")
        self.seg0_fc1_experts = seg0_fc1_experts
        if ret_phases not in (1, 2):
            raise ValueError(f"ret_phases must be 1 or 2, got {ret_phases}")
        if ret_phases == 2 and (not defer_local_fc2 or num_sources <= 0):
            raise ValueError("ret_phases=2 needs defer_local_fc2 and num_sources")
        self.ret_phases = int(ret_phases)
        self.num_sources = int(num_sources)
        # Codegen-time Python bool (not MLIR-serialized).
        self.single_group_shortcut = (
            bool(single_group_shortcut)
            and expert_token_sizes is not None
            and intra_token_sizes is None
            and expert_source_counts is None
            and not adaptive_grouping
            and isinstance(self.expert_cnt, int)
        )

    @property
    def segmented(self) -> bool:
        return self.expert_source_counts is not None

    @property
    def last_segment(self) -> int:
        """Index of the final segment of the segment-major walk: the node-local
        FC1 (0), ``ret_phases`` remote segments, then the deferred node-local
        segment with ``defer_local_fc2``."""
        return 1 + self.ret_phases if self.defer_local_fc2 else 1

    def get_scheduler_type(self) -> type:
        return MoEFusedFc12PersistentTileScheduler

    def get_grid_shape(
        self,
        max_active_clusters: int,
    ) -> Tuple[int, int, int]:
        if self.is_swap_ab:
            return (
                self.cluster_shape_mn[1],
                self.cluster_shape_mn[0],
                max_active_clusters,
            )
        return (
            self.cluster_shape_mn[0],
            self.cluster_shape_mn[1],
            max_active_clusters,
        )

    def __extract_mlir_values__(self) -> List[ir.Value]:
        """Type-discriminated serialization (see ``MoEStaticSchedulerParams``).

        Python int fields supplied via ``static_expert_shape`` skip the
        MLIR carry and remain inlined codegen-time literals; Int32
        fields (the dynamic ``fc1_weight.shape`` path) flow through as
        SSA values as usual.

        Exactly one of ``expert_token_sizes`` / ``expert_token_prefix_sum``
        is non-None (enforced in ``__init__``); whichever it is gets
        extended.  ``__new_from_mlir_values__`` reads the same prototype
        ``self`` to decide which side to consume.
        """
        values = []
        if isinstance(self.expert_cnt, Int32):
            values.extend(extract_mlir_values(self.expert_cnt))
        if isinstance(self.intermediate, Int32):
            values.extend(extract_mlir_values(self.intermediate))
        if isinstance(self.hidden, Int32):
            values.extend(extract_mlir_values(self.hidden))
        if self.load_balance_mode == "atomic_counter":
            values.extend(extract_mlir_values(self.load_balance_counter_ptr))
        if self.expert_token_sizes is not None:
            values.extend(extract_mlir_values(self.expert_token_sizes))
        else:
            values.extend(extract_mlir_values(self.expert_token_prefix_sum))
        if self.expert_pool_base is not None:
            values.extend(extract_mlir_values(self.expert_pool_base))
            values.extend(extract_mlir_values(self.expert_sf_pool_base))
        if self.intra_token_sizes is not None:
            values.extend(extract_mlir_values(self.intra_token_sizes))
            values.extend(extract_mlir_values(self.relay_pool_base))
            values.extend(extract_mlir_values(self.relay_sf_pool_base))
        if self.expert_source_counts is not None:
            values.extend(extract_mlir_values(self.expert_source_counts))
        return values

    def __new_from_mlir_values__(
        self, values: List[ir.Value]
    ) -> "MoEFusedFc12SchedulerParams":
        # Bypass __init__: stored cta_tile_shape_mnk / cluster_shape_mn are
        # already in post-swap form, going through __init__ would double-swap.
        # Mirrors MoEStaticSchedulerParams.__new_from_mlir_values__.
        result = MoEFusedFc12SchedulerParams.__new__(MoEFusedFc12SchedulerParams)
        result.scenario = self.scenario
        result.is_swap_ab = self.is_swap_ab
        result.cta_tile_shape_mnk = self.cta_tile_shape_mnk
        result.cluster_shape_mn = self.cluster_shape_mn
        result.num_sched_stages = self.num_sched_stages
        result.group_hint = self.group_hint
        result.adaptive_grouping = self.adaptive_grouping
        result.token_padding_block = self.token_padding_block
        result.sf_padding_block = self.sf_padding_block
        result.load_balance_mode = self.load_balance_mode
        result.segment_major = self.segment_major
        result.segment_fc1_first = self.segment_fc1_first
        result.tail_split_pairs = self.tail_split_pairs
        result.local_source_begin = self.local_source_begin
        result.local_source_count = self.local_source_count
        result.defer_local_fc2 = self.defer_local_fc2
        result.seg0_fc1_experts = self.seg0_fc1_experts
        result.ret_phases = self.ret_phases
        result.num_sources = self.num_sources
        result.fc1_token_fast = self.fc1_token_fast
        result.fc2_token_fast = self.fc2_token_fast
        result.single_group_shortcut = self.single_group_shortcut

        # Type-discriminated rebind: Python int fields copy from
        # prototype (``self``), Int32 fields consume from ``values``.
        idx = 0
        if isinstance(self.expert_cnt, Int32):
            result.expert_cnt = new_from_mlir_values(
                self.expert_cnt, [values[idx]]
            )
            idx += 1
        else:
            result.expert_cnt = self.expert_cnt
        if isinstance(self.intermediate, Int32):
            result.intermediate = new_from_mlir_values(
                self.intermediate, [values[idx]]
            )
            idx += 1
        else:
            result.intermediate = self.intermediate
        if isinstance(self.hidden, Int32):
            result.hidden = new_from_mlir_values(self.hidden, [values[idx]])
            idx += 1
        else:
            result.hidden = self.hidden
        if self.load_balance_mode == "atomic_counter":
            ptr_len = len(extract_mlir_values(self.load_balance_counter_ptr))
            result.load_balance_counter_ptr = new_from_mlir_values(
                self.load_balance_counter_ptr, values[idx : idx + ptr_len]
            )
            idx += ptr_len
        else:
            result.load_balance_counter_ptr = None
        # Sizes / prefix_sum: prototype tells us which side carries the
        # actual tensor; the other side stays None on the result.
        if self.expert_token_sizes is not None:
            t_len = len(extract_mlir_values(self.expert_token_sizes))
            result.expert_token_sizes = new_from_mlir_values(
                self.expert_token_sizes, values[idx : idx + t_len]
            )
            idx += t_len
            result.expert_token_prefix_sum = None
        else:
            t_len = len(extract_mlir_values(self.expert_token_prefix_sum))
            result.expert_token_prefix_sum = new_from_mlir_values(
                self.expert_token_prefix_sum, values[idx : idx + t_len]
            )
            idx += t_len
            result.expert_token_sizes = None
        if self.expert_pool_base is not None:
            t_len = len(extract_mlir_values(self.expert_pool_base))
            result.expert_pool_base = new_from_mlir_values(
                self.expert_pool_base, values[idx : idx + t_len]
            )
            idx += t_len
            t_len = len(extract_mlir_values(self.expert_sf_pool_base))
            result.expert_sf_pool_base = new_from_mlir_values(
                self.expert_sf_pool_base, values[idx : idx + t_len]
            )
            idx += t_len
        else:
            result.expert_pool_base = None
            result.expert_sf_pool_base = None
        if self.intra_token_sizes is not None:
            t_len = len(extract_mlir_values(self.intra_token_sizes))
            result.intra_token_sizes = new_from_mlir_values(
                self.intra_token_sizes, values[idx : idx + t_len]
            )
            idx += t_len
            t_len = len(extract_mlir_values(self.relay_pool_base))
            result.relay_pool_base = new_from_mlir_values(
                self.relay_pool_base, values[idx : idx + t_len]
            )
            idx += t_len
            t_len = len(extract_mlir_values(self.relay_sf_pool_base))
            result.relay_sf_pool_base = new_from_mlir_values(
                self.relay_sf_pool_base, values[idx : idx + t_len]
            )
            idx += t_len
        else:
            result.intra_token_sizes = None
            result.relay_pool_base = None
            result.relay_sf_pool_base = None
        if self.expert_source_counts is not None:
            t_len = len(extract_mlir_values(self.expert_source_counts))
            result.expert_source_counts = new_from_mlir_values(
                self.expert_source_counts, values[idx : idx + t_len]
            )
            idx += t_len
        else:
            result.expert_source_counts = None
        assert idx == len(values), (
            f"Fused fc12 sched params type-discrim mismatch: idx={idx} "
            f"len(values)={len(values)}"
        )
        return result


# =============================================================================
# Scheduler — Fused fc1 + fc2 Persistent (Device-side)
# =============================================================================


class MoEFusedFc12PersistentTileScheduler(MoESchedulerBase):
    """Mega scheduler for fused fc1+fc2 grouped GEMM under swap-AB.

    Tile space: ``(group, phase, expert, token_block, intermediate_or_hidden_block)``.
    Within a group: full fc1 sub-segment (all experts in expert order, each expert
    expanded as ``token_block`` slow / ``intermediate_block`` fast) → full fc2
    sub-segment (same expert order, each expert expanded short-side-first).
    """

    def __init__(
        self,
        params: MoEFusedFc12SchedulerParams,
        num_persistent_clusters: Int32,
        cta_id_in_cluster: cute.Coord,
        current_work: MoEWorkTileInfo,
        fused_state: _FusedFc12SchedState,
        dynamic_state: Optional[_DynamicLoadBalanceState],
        # Cached scheduler-wide derived constants (computed once in create()
        # from params.intermediate / params.hidden / params.cluster_tile_n;
        # avoid recomputing in the hot path of advance / decode).
        num_fc1_intermediate_blocks: Int32,
        num_fc2_hidden_blocks: Int32,
        ext,
        sched_pipeline,
        smem_buf_tensor,
        num_sched_stages: int,
        cluster_pipeline,
        producer_state,
        sched_storage=None,
    ):
        # Per-expert token range data source lives on ``params``: either
        # ``params.expert_token_sizes`` (sizes-mode, e.g. zero-copy view of
        # ``expert_recv_count_sum``) or ``params.expert_token_prefix_sum``
        # (cumulative-end, host-precomputed).  See
        # ``compute_expert_token_range`` / ``compute_expert_token_count_from_sizes``
        # in ``moe_utils.py`` for the per-mode helpers.
        self.params = params
        self.num_persistent_clusters = num_persistent_clusters
        self.cta_id_in_cluster = cta_id_in_cluster
        self.current_work = current_work
        self._fused_state = fused_state
        self._dynamic_state = dynamic_state
        self._num_fc1_intermediate_blocks = num_fc1_intermediate_blocks
        self._num_fc2_hidden_blocks = num_fc2_hidden_blocks
        self._ext = ext
        self._pipeline = sched_pipeline
        self._smem_buf_tensor = smem_buf_tensor
        self._num_sched_stages = num_sched_stages
        self._cluster_pipeline = cluster_pipeline
        self._producer_state = producer_state
        # Python-only reference to the SMEM scheduler storage struct.  Held
        # only so that ``internal_init`` can reach
        # ``sched_storage.cluster_pipeline_mbar`` /
        # ``sched_storage.cluster_broadcast_slot`` to build the
        # cluster_pipeline (atomic_counter mode); does NOT serialize.
        self._sched_storage = sched_storage
        # Codegen-time Python attribute (NOT MLIR-serialized).  Set to True
        # by ``internal_init`` to mark "scheduler state has been greedily
        # advanced one step (atomic_add cached for atomic_counter mode /
        # current_work decoded for static mode)".  ``gen_next_work``'s
        # ``cutlass.const_expr(self._first_advance_pending)`` branch reads
        # this at trace time to elide the corresponding work for the first
        # call site, then sets it back to False so the second trace site
        # (while-body) compiles the vanilla path.
        self._first_advance_pending: bool = False

    @staticmethod
    def make_storage_struct(
        params: MoEFusedFc12SchedulerParams,
        ext=_DEFAULT_SCHED_EXT,
        **kwargs,
    ) -> type:
        if params.load_balance_mode == "clc":
            raise NotImplementedError(
                "load_balance_mode='clc' is reserved; CLC path is in"
                " MoEDynamicPersistentTileScheduler, not the mega scheduler"
            )

        num_tile_stages = params.num_sched_stages
        fields_per_stage = ext.WorkTileInfo.TotalFields

        @cute.struct
        class StaticSchedulerStorage:
            sched_mbar: cute.struct.MemRange[cutlass.Int64, num_tile_stages * 2]
            sched_buf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, fields_per_stage * num_tile_stages],
                16,
            ]

        @cute.struct
        class AtomicCounterSchedulerStorage:
            sched_mbar: cute.struct.MemRange[cutlass.Int64, num_tile_stages * 2]
            sched_buf: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, fields_per_stage * num_tile_stages],
                16,
            ]
            cluster_pipeline_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            cluster_broadcast_slot: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, 1], 16,
            ]

        if params.load_balance_mode == "atomic_counter":
            return AtomicCounterSchedulerStorage
        return StaticSchedulerStorage

    @staticmethod
    @dsl_user_op
    def create(
        params: MoEFusedFc12SchedulerParams,
        block_idx: Tuple[Integer, Integer, Integer],
        grid_dim: Tuple[Integer, Integer, Integer],
        sched_storage,
        num_consumer_threads: int,
        ext=_DEFAULT_SCHED_EXT,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> "MoEFusedFc12PersistentTileScheduler":
        if num_consumer_threads <= 0:
            raise ValueError(
                f"num_consumer_threads must be positive, got {num_consumer_threads}"
            )
        if params.load_balance_mode == "clc":
            raise NotImplementedError(
                "load_balance_mode='clc' is reserved; CLC path is in"
                " MoEDynamicPersistentTileScheduler, not the mega scheduler"
            )

        num_stages = params.num_sched_stages
        fields_per_stage = ext.WorkTileInfo.TotalFields

        num_persistent_clusters = cute.size(grid_dim, loc=loc, ip=ip) // cute.size(
            params.cluster_shape_mn, loc=loc, ip=ip
        )

        bidx, bidy, bidz = block_idx

        # ``params.cluster_shape_mn`` is scheduler-internal.  Under swap-AB,
        # launch axes map to the opposite internal M/N slots.
        if const_expr(params.is_swap_ab):
            cta_id_in_cluster = (
                Int32(bidy % params.cluster_shape_mn[0]),
                Int32(bidx % params.cluster_shape_mn[1]),
                Int32(0),
            )
        else:
            cta_id_in_cluster = (
                Int32(bidx % params.cluster_shape_mn[0]),
                Int32(bidy % params.cluster_shape_mn[1]),
                Int32(0),
            )

        # State machine sentinel init.  The 0 values for current_group_end /
        # current_expert_tile_end force gen_next_work's first call to enter
        # advance_group() and advance_expert_within_phase(), which then fill
        # the rest of the state from offs.  current_group_idx / current_expert_idx
        # = -1 so that advance_* increments cleanly to 0 on first call.
        #
        # All cumul fields (current_*_cumul / group_start_*_cumul) start at 0;
        # current_this_expert_token_cnt and current_token_block_count also start
        # at 0 so that the first advance_expert call inside the first
        # advance_group call pushes a no-op (round_up(0, ...) = 0) into the
        # cumul state before reading expert 0's valid count.
        fused_state = _FusedFc12SchedState(
            current_group_idx=Int32(-1),
            current_group_first_expert=Int32(0),
            current_group_last_expert_exclusive=Int32(0),
            current_phase=Int32(BlockPhase.Linear1),
            current_expert_idx=Int32(-1),
            current_expert_tile_start=Int32(0),
            current_expert_tile_end=Int32(0),
            current_group_fc1_subphase_end=Int32(0),
            current_group_end=Int32(0),
            current_segment=Int32(0),
            current_group_sub1_end=Int32(0),
            current_group_sub2_end=Int32(0),
            cumulative_fc1_tiles_at_group_end=Int32(0),
            cumulative_fc2_tiles_at_group_end=Int32(0),
            current_data_cumul=Int32(0),
            current_sf_cumul=Int32(0),
            current_token_block_cumul=Int32(0),
            group_start_data_cumul=Int32(0),
            group_start_sf_cumul=Int32(0),
            group_start_token_block_cumul=Int32(0),
            current_token_block_count=Int32(0),
            current_token_offset=Int32(0),
            current_this_expert_token_cnt=Int32(0),
            current_work_linear_tile_idx=Int32(bidz),
            current_segment_block_begin=Int32(0),
            resolved_group_hint=(Int32(params.group_hint)
                                 if const_expr(params.adaptive_grouping) else None),
        )

        # Cached derived constants (scheduler-wide, computed once).
        #
        # ``params.intermediate`` carries ``intermediate_gateup`` semantics
        # (= ``mat_b.shape[2]``, the full gate+up-concat fc1 weight dim;
        # see ``MoESchedulerParamsBase.__init__`` docstring).  fc1 GEMM-M
        # under swap-AB IS that gateup axis, so the number of cluster work
        # tiles along intermediate per ``(expert, token_block)`` is just
        # ``ceil_div(intermediate_gateup, cluster_tile_n_post_swap)`` --
        # the same formula ``MoEStaticPersistentTileScheduler._get_cluster_
        # tile_counts`` uses for its swap-AB 2Dx3D N-axis count.  A prior
        # ``2 *`` multiplier here was a bug that doubled the per-tile-block
        # work tile count (assumed ``params.intermediate`` was the half-dim
        # ``intermediate_downproj``); removed to match the base scheduler.
        #
        # ``params.hidden`` is single-semantic (fc2 GEMM-M / fc2 output cols).
        intermediate_gateup = params.intermediate
        hidden = params.hidden
        num_fc1_intermediate_blocks = (
            intermediate_gateup + params.cluster_tile_n - 1
        ) // params.cluster_tile_n
        num_fc2_hidden_blocks = (
            hidden + params.cluster_tile_n - 1
        ) // params.cluster_tile_n

        # current_work init must use ext.WorkTileInfo to match the shape that
        # gen_next_work writes; otherwise MLIR serialization slots would differ.
        if const_expr(params.is_swap_ab):
            current_work = ext.WorkTileInfo(
                expert_idx=Int32(WorkTileState.DONE),
                tile_m_idx=Int32(0),
                tile_n_idx=Int32(0),
                cumulative_data_physical_row=Int32(0),
                cumulative_sf_physical_row=Int32(0),
                cumulative_token_block_count=Int32(0),
                valid_tokens_in_cta_tile=Int32(0),
                phase_and_peek=Int32(BlockPhase.None_),
            )
        else:
            current_work = ext.WorkTileInfo(
                expert_idx=Int32(WorkTileState.DONE),
                tile_m_idx=Int32(0),
                tile_n_idx=Int32(0),
                cumulative_data_physical_row=Int32(0),
                cumulative_sf_physical_row=Int32(0),
                cumulative_token_block_count=Int32(0),
                valid_tokens_in_cta_cluster_tile=Int32(0),
                phase_and_peek=Int32(BlockPhase.None_),
                fc1_counter_index=Int32(0),
            )

        sched_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        sched_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_consumer_threads
        )
        sched_pipeline = pipeline.PipelineAsync.create(
            num_stages=num_stages,
            producer_group=sched_producer_group,
            consumer_group=sched_consumer_group,
            barrier_storage=sched_storage.sched_mbar.data_ptr(),
            defer_sync=True,
        )
        smem_buf_tensor = cute.make_tensor(
            sched_storage.sched_buf.data_ptr(),
            cute.make_layout(
                (fields_per_stage, num_stages),
                stride=(1, fields_per_stage),
            ),
        )
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, num_stages
        )

        # Atomic-counter dynamic load-balance state.  cluster_pipeline is
        # left as None here and constructed lazily inside ``internal_init``
        # (it must be created BEFORE ``pipeline_init_arrive`` so all warps
        # participate in the cluster mbarrier init; ``create`` runs from
        # the kernel prologue, which already satisfies that).  ``atomic_res``
        # starts at 0; ``internal_init`` overwrites it with the first claimed
        # cluster-linear tile id.
        dynamic_state: Optional[_DynamicLoadBalanceState] = None
        if const_expr(params.load_balance_mode == "atomic_counter"):
            is_leader_cta = (
                cta_id_in_cluster[0] + cta_id_in_cluster[1] + cta_id_in_cluster[2]
            ) == Int32(0)
            cluster_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, 1
            )
            cluster_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            dynamic_state = _DynamicLoadBalanceState(
                counter_ptr=params.load_balance_counter_ptr,
                broadcast_ptr=sched_storage.cluster_broadcast_slot.data_ptr(),
                is_leader_cta=is_leader_cta,
                producer_state=cluster_producer_state,
                consumer_state=cluster_consumer_state,
                atomic_res=Int32(0),
            )

        return MoEFusedFc12PersistentTileScheduler(
            params=params,
            num_persistent_clusters=num_persistent_clusters,
            cta_id_in_cluster=cta_id_in_cluster,
            current_work=current_work,
            fused_state=fused_state,
            dynamic_state=dynamic_state,
            num_fc1_intermediate_blocks=num_fc1_intermediate_blocks,
            num_fc2_hidden_blocks=num_fc2_hidden_blocks,
            ext=ext,
            sched_pipeline=sched_pipeline,
            smem_buf_tensor=smem_buf_tensor,
            num_sched_stages=num_stages,
            cluster_pipeline=None,
            producer_state=producer_state,
            sched_storage=sched_storage,
        )

    # -------------------------------------------------------------------------
    # internal_init: first-tile pre-init before pipeline_init_arrive
    # -------------------------------------------------------------------------

    @dsl_user_op
    @cute.jit
    def internal_init(
        self,
        warp_idx,
        sched_warp_id: int,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        """Claim/decode the first work tile during kernel prologue."""
        if const_expr(self.params.load_balance_mode == "atomic_counter"):
            cluster_size = (
                self.params.cluster_shape_mn[0] * self.params.cluster_shape_mn[1]
            )

            # A singleton cluster keeps the claim in scheduler-warp registers.
            # Only multi-CTA clusters need the DSMEM broadcast pipeline.
            if const_expr(cluster_size > 1):
                self._cluster_pipeline = pipeline.PipelineAsync.create(
                    num_stages=1,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, 1
                    ),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, 32 * cluster_size
                    ),
                    barrier_storage=self._sched_storage.cluster_pipeline_mbar.data_ptr(),
                    defer_sync=True,
                )

            # Pre-claim and broadcast first dynamic tile id.
            if warp_idx == sched_warp_id:
                tidx, _, _ = cute.arch.thread_idx(loc=loc, ip=ip)
                atomic_res = Int32(0)
                if (
                    self._dynamic_state.is_leader_cta
                    and tidx % 32 == Int32(0)
                ):
                    atomic_res = cute.arch.atomic_add(
                        self._dynamic_state.counter_ptr,
                        Int32(1),
                        loc=loc, ip=ip,
                    )
                atomic_res = cute.arch.shuffle_sync(
                    atomic_res,
                    offset=0,
                    mask=0xFFFFFFFF,
                    mask_and_clamp=31,
                )
                self._dynamic_state.atomic_res = atomic_res
                self._dynamic_state = self._dynamic_state  # DSL carry
            else:
                self._dynamic_state = self._dynamic_state  # balance scf.if yield
        elif const_expr(self.params.load_balance_mode == "static"):
            # Static mode eagerly decodes the first tile.
            if warp_idx == sched_warp_id:
                cluster_linear_tile_idx = (
                    self._advance_work_linear_tile_idx_static(loc=loc, ip=ip)
                )
                self._gen_work_from_cluster_idx(
                    cluster_linear_tile_idx, loc=loc, ip=ip
                )
                self._fused_state = self._fused_state  # DSL carry
                self.current_work = self.current_work
            else:
                self._fused_state = self._fused_state  # balance scf.if yield
                self.current_work = self.current_work
        else:
            raise NotImplementedError(
                "load_balance_mode='clc' is reserved; CLC scheduler is "
                "MoEDynamicPersistentTileScheduler, not the mega scheduler"
            )

        # Codegen-time signal: gen_next_work's first trace site sees
        # this True and emits the first-tile-finalize path; second trace
        # site (while-body) sees False and emits the vanilla path.
        self._first_advance_pending = True

    # -------------------------------------------------------------------------
    # State-machine advance helpers (group → phase → expert)
    # -------------------------------------------------------------------------

    @dsl_user_op
    @cute.jit
    def _advance_work_linear_tile_idx_static(
        self,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> Int32:
        """Static stride mode: read current_work_linear_tile_idx, advance by
        num_persistent_clusters for next iteration, return the read value."""
        state = self._fused_state
        cluster_linear_tile_idx = state.current_work_linear_tile_idx
        state.current_work_linear_tile_idx = (
            cluster_linear_tile_idx + self.num_persistent_clusters
        )
        return cluster_linear_tile_idx

    @dsl_user_op
    @cute.jit
    def _advance_work_linear_tile_idx_dynamic(
        self,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> Int32:
        """Atomic-counter mode: returns the cluster-linear tile idx broadcast
        to all CTAs in the cluster.

        Internally const_expr-forks on ``self._first_advance_pending``
        (codegen-time Python bool):

          - True (first trace site, post-``internal_init``): use the cached
            ``self._dynamic_state.atomic_res`` ``atom.add`` result; skip
            issuing a fresh atomic.  The cached value was computed and
            shuffled across the sched warp by ``internal_init`` BEFORE
            ``pipeline_init_arrive`` so its memory round trip overlaps with
            cluster init wait.
          - False (vanilla, second-and-onward trace sites): leader CTA
            lane 0 issues a fresh ``atom.global.add.s32`` and shuffles the
            result across the sched warp.

        A singleton cluster uses the scheduler warp's register broadcast;
        publish_work subsequently passes the decoded work to the other warps
        through the ordinary CTA pipeline. Multi-CTA clusters retain the
        DSMEM broadcast + cluster_pipeline mbar wait protocol. Mirrors
        ``cute_dsl_kernel_library/dsl_kernels/moe/moe_persistent_scheduler.py``
        ``_fetch_next_cluster_idx`` (lines 838-894).
        """
        ds = self._dynamic_state
        cluster_size = (
            self.params.cluster_shape_mn[0] * self.params.cluster_shape_mn[1]
        )
        if const_expr(cluster_size == 1):
            # st.async.shared::cluster requires multiple CTAs even when its
            # destination rank is zero. All callers are the scheduler warp;
            # the cached first claim is already warp-uniform, and later
            # claims need only a lane-0 atomic followed by register shuffle.
            if cutlass.const_expr(self._first_advance_pending):
                cluster_idx = ds.atomic_res
            else:
                tidx, _, _ = cute.arch.thread_idx(loc=loc, ip=ip)
                cluster_idx = Int32(0)
                if tidx % Int32(32) == Int32(0):
                    cluster_idx = cute.arch.atomic_add(
                        ds.counter_ptr, Int32(1), loc=loc, ip=ip,
                    )
                cluster_idx = cute.arch.shuffle_sync(
                    cluster_idx,
                    offset=0,
                    mask=0xFFFFFFFF,
                    mask_and_clamp=31,
                )
        else:
            cluster_pipeline = self._cluster_pipeline
            broadcast_tensor = cute.make_tensor(
                ds.broadcast_ptr, cute.make_layout((1,))
            )

            # --- Producer side (leader CTA only) ---
            if ds.is_leader_cta:
                cluster_pipeline.producer_acquire(ds.producer_state)
                full_barrier_ptr = cluster_pipeline.sync_object_full.get_barrier(
                    ds.producer_state.index, loc=loc, ip=ip
                )
                tidx, _, _ = cute.arch.thread_idx(loc=loc, ip=ip)
                lane_idx = tidx % Int32(32)

                if cutlass.const_expr(self._first_advance_pending):
                    # First-tile path: consume the cached atomic_res that
                    # internal_init shuffled across the sched warp.
                    atomic_idx = ds.atomic_res
                else:
                    # Vanilla path: lane 0 atom.add, shuffle to all lanes.
                    atomic_idx = Int32(0)
                    if lane_idx == Int32(0):
                        atomic_idx = cute.arch.atomic_add(
                            ds.counter_ptr, Int32(1), loc=loc, ip=ip,
                        )
                    atomic_idx = cute.arch.shuffle_sync(
                        atomic_idx,
                        offset=0,
                        mask=0xFFFFFFFF,
                        mask_and_clamp=31,
                    )

                # DSMEM fan-out: lanes [0, cluster_size) each write to one peer
                # CTA.  Each lane targets a distinct peer (lane_idx == peer rank).
                if lane_idx < Int32(cluster_size):
                    store_i32_to_peer_cluster_smem_async(
                        ds.broadcast_ptr,
                        atomic_idx,
                        full_barrier_ptr,
                        lane_idx,
                        loc=loc, ip=ip,
                    )
                    # Set expect_tx on the peer mbarrier to match the 4-byte
                    # store above; pairs with the consumer_wait below.
                    mbarrier_arrive_expect_tx_on_peer(
                        full_barrier_ptr,
                        Int32(4),
                        lane_idx,
                        loc=loc, ip=ip,
                    )
            ds.producer_state.advance()

            # --- Consumer side (all CTAs sched warp threads) ---
            cluster_pipeline.consumer_wait(ds.consumer_state)
            cluster_idx = broadcast_tensor[0]
            cute.arch.fence_acq_rel_cta()
            cluster_pipeline.sync_object_empty.arrive(
                ds.consumer_state.index, Int32(0)
            )
            ds.consumer_state.advance()

        return cluster_idx

    @dsl_user_op
    @cute.jit
    def _segment_blocks(
        self,
        expert_idx,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ):
        """Segment boundaries of ``expert_idx`` in cluster token blocks.

        The pull fills an expert's pool rows source by source, node-local
        sources first, so its first ``local_blocks = floor(local_rows /
        cluster_tile_m)`` blocks never wait for remote rows.  With two return
        phases the remote origins' even tokens' rows follow, and the first
        remote segment ends at ``even_end_blocks``, the first block boundary
        past them (0 with one phase).
        """
        params = self.params
        local_rows = Int32(0)
        for j in cutlass.range_constexpr(params.local_source_count):
            local_rows = local_rows + Int32(
                Int64(params.expert_source_counts[params.local_source_begin + j, expert_idx])
                & Int64(0xFFFFFFFF)
            )
        local_blocks = local_rows // Int32(params.cluster_tile_m)
        even_end_blocks = Int32(0)
        if cutlass.const_expr(params.ret_phases == 2):
            local_end: cutlass.Constexpr[int] = (
                params.local_source_begin + params.local_source_count
            )
            even_rows = Int32(0)
            for j in cutlass.range_constexpr(params.num_sources):
                if cutlass.const_expr(j < params.local_source_begin or j >= local_end):
                    even_rows = even_rows + Int32(
                        Int64(params.expert_source_counts[j, expert_idx]) >> Int64(32)
                    )
            even_end_blocks = (
                local_rows + even_rows + Int32(params.cluster_tile_m - 1)
            ) // Int32(params.cluster_tile_m)
        return local_blocks, even_end_blocks

    @dsl_user_op
    @cute.jit
    def _segment_phase_tiles(
        self,
        token_count,
        local_blocks,
        even_end_blocks,
        num_weight_blocks,
        is_fc1: cutlass.Constexpr[bool],
        expert_idx,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> Int32:
        """Tasks one expert contributes to one phase of the current segment.

        Segment 0 holds the node-local full blocks, segment 1 the rest; with
        ``defer_local_fc2`` segment 0 is FC1-only (the first
        ``seg0_fc1_experts`` experts) and the last segment carries the rest of
        the node-local blocks' FC1 and all their FC2.  With two return phases
        segment 1 stops at ``even_end_blocks`` and segment 2 takes the
        remaining blocks (the expert's tail block is segment 1's only when the
        even tokens reach it).
        """
        params = self.params
        tiles = fc12_expert_phase_tiles(
            token_count,
            num_weight_blocks,
            params.cluster_tile_m,
            params.cta_tile_shape_mnk[0],
            params.tail_split_pairs,
        )
        if cutlass.const_expr(params.segmented):
            local_tiles = local_blocks * num_weight_blocks
            segment = self._fused_state.current_segment
            remote_tiles = tiles - local_tiles
            first_remote_tiles = remote_tiles
            if cutlass.const_expr(params.ret_phases == 2):
                total_blocks = (
                    token_count + Int32(params.cluster_tile_m - 1)
                ) // Int32(params.cluster_tile_m)
                if even_end_blocks < total_blocks:
                    first_remote_tiles = (even_end_blocks - local_blocks) * num_weight_blocks
            tiles = local_tiles
            if cutlass.const_expr(params.defer_local_fc2):
                # Local FC2 runs in the last segment; local FC1 in segment 0,
                # or in the last segment past the first seg0_fc1_experts experts.
                in_phase_segment = Int32(params.last_segment)
                if cutlass.const_expr(is_fc1):
                    in_phase_segment = Int32(0)
                    if cutlass.const_expr(params.seg0_fc1_experts is not None):
                        if expert_idx >= Int32(params.seg0_fc1_experts):
                            in_phase_segment = Int32(params.last_segment)
                if segment != in_phase_segment:
                    tiles = Int32(0)
            if segment == Int32(1):
                tiles = first_remote_tiles
            if cutlass.const_expr(params.ret_phases == 2):
                if segment == Int32(2):
                    tiles = remote_tiles - first_remote_tiles
        return tiles

    @dsl_user_op
    @cute.jit
    def _advance_expert_within_phase(
        self,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        """Advance to the next expert in the current phase."""
        state = self._fused_state
        params = self.params
        cluster_tile_m = params.cluster_tile_m

        # Push previous expert into cumul state before bumping expert_idx.
        token_padding = params.token_padding_block
        sf_padding = params.sf_padding_block
        prev_valid = state.current_this_expert_token_cnt
        state.current_data_cumul = state.current_data_cumul + (
            (prev_valid + Int32(token_padding - 1)) // Int32(token_padding)
        ) * Int32(token_padding)
        state.current_sf_cumul = state.current_sf_cumul + (
            (prev_valid + Int32(sf_padding - 1)) // Int32(sf_padding)
        ) * Int32(sf_padding)
        state.current_token_block_cumul = (
            state.current_token_block_cumul + state.current_token_block_count
        )

        # Refresh current expert token range.
        #
        # Two data-source modes (selected at codegen time by which side of
        # the params Optional pair is non-None):
        #   - prefix-sum mode: random-access ``offs[i] - offs[i-1]`` gives
        #     both offset and count in O(1).
        #   - sizes mode: ``sizes[i]`` gives only the count; the cumulative
        #     offset is maintained as a running cumul on
        #     ``state.current_token_offset`` (push prev_valid before bumping
        #     expert_idx).  This works because ``_advance_expert_within_phase``
        #     is always called in monotonically-increasing expert order
        #     (every group advance walks through residual experts of the
        #     finishing group first, so no random jumps).
        state.current_expert_idx = state.current_expert_idx + Int32(1)
        if cutlass.const_expr(self.params.expert_token_sizes is not None):
            state.current_token_offset = (
                state.current_token_offset + prev_valid
            )
            this_expert_token_cnt = compute_expert_token_count_from_sizes(
                self.params.expert_token_sizes,
                state.current_expert_idx,
                loc=loc,
                ip=ip,
            )
        else:
            token_offset, this_expert_token_cnt = compute_expert_token_range(
                self.params.expert_token_prefix_sum,
                state.current_expert_idx,
                loc=loc,
                ip=ip,
            )
            state.current_token_offset = token_offset
        state.current_this_expert_token_cnt = this_expert_token_cnt
        if cutlass.const_expr(self.params.expert_pool_base is not None):
            state.current_data_cumul = Int32(
                self.params.expert_pool_base[state.current_expert_idx]
            )
            state.current_sf_cumul = Int32(
                self.params.expert_sf_pool_base[state.current_expert_idx]
            )
        state.current_token_block_count = (
            this_expert_token_cnt + Int32(cluster_tile_m) - 1
        ) // Int32(cluster_tile_m)
        if cutlass.const_expr(self.params.intra_token_sizes is not None):
            intra_count = Int32(
                self.params.intra_token_sizes[state.current_expert_idx]
            )
            relay_count = cutlass.max(
                this_expert_token_cnt - intra_count, Int32(0)
            )
            intra_count, relay_count = scheduled_token_segments(
                intra_count, relay_count, cluster_tile_m,
            )
            state.current_token_block_count = (
                (intra_count + Int32(cluster_tile_m) - 1)
                // Int32(cluster_tile_m)
                + (relay_count + Int32(cluster_tile_m) - 1)
                // Int32(cluster_tile_m)
            )

        local_blocks = Int32(0)
        even_end_blocks = Int32(0)
        if cutlass.const_expr(params.segmented):
            local_blocks, even_end_blocks = self._segment_blocks(
                state.current_expert_idx
            )
            # Segment 1 starts past the local blocks, segment 2 (two return
            # phases) past the even tokens' blocks; the node-local segments
            # start at block 0.  The state field is set outside the dynamic
            # ifs (state fields are not carried out of them).
            segment = state.current_segment
            block_begin = Int32(0)
            if segment == Int32(1):
                block_begin = local_blocks
            if cutlass.const_expr(params.ret_phases == 2):
                if segment == Int32(2):
                    block_begin = even_end_blocks
            state.current_segment_block_begin = block_begin

        # --- Step 3: slide expert_tile_start / expert_tile_end.
        state.current_expert_tile_start = state.current_expert_tile_end
        # Prebind due to DSL AST.
        tiles_in_expert = Int32(0)
        segment_block_count = state.current_token_block_count
        if cutlass.const_expr(self.params.segment_major):
            # Segment-major order walks the group's experts once per
            # (phase, segment) sub-phase, so an expert contributes only the
            # current segment's token blocks here. The counter index space
            # still uses the total (intra + relay) block count above.
            sm_intra_count = Int32(
                self.params.intra_token_sizes[state.current_expert_idx]
            )
            sm_relay_count = cutlass.max(
                this_expert_token_cnt - sm_intra_count, Int32(0)
            )
            sm_intra_count, sm_relay_count = scheduled_token_segments(
                sm_intra_count, sm_relay_count, cluster_tile_m,
            )
            sm_intra_blocks = (
                sm_intra_count + Int32(cluster_tile_m) - 1
            ) // Int32(cluster_tile_m)
            sm_relay_blocks = (
                sm_relay_count + Int32(cluster_tile_m) - 1
            ) // Int32(cluster_tile_m)
            segment_block_count = sm_intra_blocks
            if state.current_segment != Int32(0):
                segment_block_count = sm_relay_blocks
        # The internode segments count their own tiles (tail-split pairs
        # included, see _segment_phase_tiles); the tail-split override below
        # applies to the unsegmented layouts only, as in the group sums of
        # _advance_group.
        if state.current_phase == Int32(BlockPhase.Linear1):
            if cutlass.const_expr(params.segmented):
                tiles_in_expert = self._segment_phase_tiles(
                    this_expert_token_cnt,
                    local_blocks,
                    even_end_blocks,
                    self._num_fc1_intermediate_blocks,
                    True,
                    state.current_expert_idx,
                )
            else:
                tiles_in_expert = (
                    segment_block_count * self._num_fc1_intermediate_blocks
                )
                if cutlass.const_expr(params.tail_split_pairs):
                    # Tail-split pair tasks: the last cluster block of an
                    # expert with an odd CTA-tile count is covered by
                    # ceil(W/2) pair tasks instead of W (single-segment
                    # experts only).
                    tiles_in_expert = fc12_expert_phase_tiles(
                        this_expert_token_cnt,
                        self._num_fc1_intermediate_blocks,
                        cluster_tile_m,
                        params.cta_tile_shape_mnk[0],
                        params.tail_split_pairs,
                    )
        else:
            if cutlass.const_expr(params.segmented):
                tiles_in_expert = self._segment_phase_tiles(
                    this_expert_token_cnt,
                    local_blocks,
                    even_end_blocks,
                    self._num_fc2_hidden_blocks,
                    False,
                    state.current_expert_idx,
                )
            else:
                tiles_in_expert = (
                    segment_block_count * self._num_fc2_hidden_blocks
                )
                if cutlass.const_expr(params.tail_split_pairs):
                    tiles_in_expert = fc12_expert_phase_tiles(
                        this_expert_token_cnt,
                        self._num_fc2_hidden_blocks,
                        cluster_tile_m,
                        params.cta_tile_shape_mnk[0],
                        params.tail_split_pairs,
                    )
        state.current_expert_tile_end = (
            state.current_expert_tile_start + tiles_in_expert
        )

    @dsl_user_op
    @cute.jit
    def _switch_to_fc2(
        self,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        """Switch current group from Linear1 to Linear2."""
        state = self._fused_state
        state.current_phase = Int32(BlockPhase.Linear2)
        state.current_expert_idx = state.current_group_first_expert - Int32(1)
        state.current_expert_tile_end = state.current_group_fc1_subphase_end
        # Zero previous-expert cache before rewinding to group start.
        state.current_this_expert_token_cnt = Int32(0)
        state.current_token_block_count = Int32(0)
        state.current_data_cumul = state.group_start_data_cumul
        state.current_sf_cumul = state.group_start_sf_cumul
        state.current_token_block_cumul = state.group_start_token_block_cumul
        self._advance_expert_within_phase(loc=loc, ip=ip)

    @dsl_user_op
    @cute.jit
    def _switch_subphase_segment_major(
        self,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        """Advance the group to its next (phase, segment) sub-phase.

        Segment-major order is (FC1, intra) -> (FC2, intra) -> (FC1, relay)
        -> (FC2, relay). Every sub-phase re-walks the group's experts from the
        group-start cumul checkpoint, exactly as ``_switch_to_fc2`` does for
        the expert-major order. Never called from the last sub-phase.
        """
        state = self._fused_state
        next_phase = Int32(BlockPhase.Linear2)
        next_segment = Int32(0)
        next_tile_end = state.current_group_fc1_subphase_end
        if cutlass.const_expr(self.params.segment_fc1_first):
            # (FC1, intra) -> (FC1, relay) -> (FC2, intra) -> (FC2, relay)
            next_phase = Int32(BlockPhase.Linear1)
            next_segment = Int32(1)
            if state.current_segment != Int32(0):
                # (FC1, relay) -> (FC2, intra)
                next_phase = Int32(BlockPhase.Linear2)
                next_segment = Int32(0)
                next_tile_end = state.current_group_sub1_end
            if state.current_phase == Int32(BlockPhase.Linear2):
                # (FC2, intra) -> (FC2, relay)
                next_phase = Int32(BlockPhase.Linear2)
                next_segment = Int32(1)
                next_tile_end = state.current_group_sub2_end
        else:
            if state.current_phase == Int32(BlockPhase.Linear2):
                # (FC2, intra) -> (FC1, relay)
                next_phase = Int32(BlockPhase.Linear1)
                next_segment = Int32(1)
                next_tile_end = state.current_group_sub1_end
            if state.current_segment != Int32(0):
                # (FC1, relay) -> (FC2, relay)
                next_phase = Int32(BlockPhase.Linear2)
                next_segment = Int32(1)
                next_tile_end = state.current_group_sub2_end
        state.current_phase = next_phase
        state.current_segment = next_segment
        state.current_expert_idx = state.current_group_first_expert - Int32(1)
        state.current_expert_tile_end = next_tile_end
        state.current_this_expert_token_cnt = Int32(0)
        state.current_token_block_count = Int32(0)
        state.current_data_cumul = state.group_start_data_cumul
        state.current_sf_cumul = state.group_start_sf_cumul
        state.current_token_block_cumul = state.group_start_token_block_cumul
        self._advance_expert_within_phase(loc=loc, ip=ip)

    @dsl_user_op
    @cute.jit
    def _advance_group(
        self,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        """Open the next group and prime its first Linear1 expert."""
        state = self._fused_state
        params = self.params
        cluster_tile_m = params.cluster_tile_m

        # Resolve once per scheduler from the already available receive counts.
        # The scan and selection are inside the timed kernel, not host preparation.
        if const_expr(params.adaptive_grouping):
            chosen_hint = state.resolved_group_hint
            if state.current_group_idx == Int32(-1):
                total_count = Int32(0)
                maximum_count = Int32(0)
                count_cursor = Int32(0)
                while count_cursor < self.expert_cnt:
                    if const_expr(params.expert_token_sizes is not None):
                        observed_count = compute_expert_token_count_from_sizes(
                            params.expert_token_sizes, count_cursor, loc=loc, ip=ip,
                        )
                    else:
                        _, observed_count = compute_expert_token_range(
                            params.expert_token_prefix_sum, count_cursor, loc=loc, ip=ip,
                        )
                    total_count = total_count + observed_count
                    if observed_count > maximum_count:
                        maximum_count = observed_count
                    count_cursor = count_cursor + Int32(1)
                if ((maximum_count * self.expert_cnt <= total_count * Int32(2))
                        and total_count <= self.expert_cnt * Int32(BALANCED_GROUP_MAX_MEAN)):
                    chosen_hint = Int32(WHOLE_GROUP_HINT)
            state.resolved_group_hint = chosen_hint

        # Push residual experts from the just-finished group into cumul state.
        residual_expert_idx = state.current_expert_idx
        residual_group_last_expert_exclusive = state.current_group_last_expert_exclusive
        while residual_expert_idx + Int32(1) < residual_group_last_expert_exclusive:
            self._advance_expert_within_phase(loc=loc, ip=ip)
            self._fused_state = self._fused_state
            state = self._fused_state
            residual_expert_idx = state.current_expert_idx
            residual_group_last_expert_exclusive = (
                state.current_group_last_expert_exclusive
            )
        state = self._fused_state

        # Final push; cumul now reflects the next group's first expert start.
        token_padding = params.token_padding_block
        sf_padding = params.sf_padding_block
        prev_valid = state.current_this_expert_token_cnt
        state.current_data_cumul = state.current_data_cumul + (
            (prev_valid + Int32(token_padding - 1)) // Int32(token_padding)
        ) * Int32(token_padding)
        state.current_sf_cumul = state.current_sf_cumul + (
            (prev_valid + Int32(sf_padding - 1)) // Int32(sf_padding)
        ) * Int32(sf_padding)
        state.current_token_block_cumul = (
            state.current_token_block_cumul + state.current_token_block_count
        )
        if cutlass.const_expr(params.segmented):
            # A segment covered every expert: walk them again for the next
            # segment (the blocks that need remote rows, then with
            # defer_local_fc2 the local blocks' FC2).  Branch-free (state
            # fields are not carried out of a dynamic if): keep = 0 rewinds
            # the walk.
            switch = Int32(0)
            if (state.current_segment < Int32(params.last_segment)) and (
                state.current_group_last_expert_exclusive >= self.expert_cnt
            ):
                switch = Int32(1)
            keep = Int32(1) - switch
            state.current_segment = state.current_segment + switch
            state.current_group_last_expert_exclusive = (
                state.current_group_last_expert_exclusive * keep
            )
            state.current_data_cumul = state.current_data_cumul * keep
            state.current_sf_cumul = state.current_sf_cumul * keep
            state.current_token_block_cumul = state.current_token_block_cumul * keep
            state.current_token_offset = state.current_token_offset * keep
            state.current_this_expert_token_cnt = (
                state.current_this_expert_token_cnt * keep
            )
            state.current_token_block_count = state.current_token_block_count * keep

        # --- Step 3: snapshot new group_start cumul checkpoint.
        state.group_start_data_cumul = state.current_data_cumul
        state.group_start_sf_cumul = state.current_sf_cumul
        state.group_start_token_block_cumul = state.current_token_block_cumul

        # --- Step 4: roll group state forward.
        base_fc1 = state.cumulative_fc1_tiles_at_group_end
        base_fc2 = state.cumulative_fc2_tiles_at_group_end

        state.current_group_idx = state.current_group_idx + Int32(1)
        state.current_group_first_expert = state.current_group_last_expert_exclusive

        # Greedy walk: accumulate per-expert fc1+fc2 tile counts until fc1
        # cumulative crosses (base + group_hint), or experts exhausted.
        threshold = base_fc1 + (state.resolved_group_hint
                               if const_expr(params.adaptive_grouping) else Int32(params.group_hint))
        cumulative_fc1 = base_fc1
        cumulative_fc2 = base_fc2
        expert_cursor = state.current_group_first_expert
        # Per-segment block totals for the segment-major sub-phase layout.
        group_intra_blocks = Int32(0)
        group_relay_blocks = Int32(0)

        if cutlass.const_expr(params.single_group_shortcut):
            # Tile counts are >= 0: the loop below would run through the last
            # expert exactly when the total stays under the threshold.
            rest_fc1, rest_fc2 = self._remaining_phase_tiles(
                expert_cursor, loc=loc, ip=ip
            )
            if rest_fc1 < Int32(params.group_hint):
                cumulative_fc1 = base_fc1 + rest_fc1
                cumulative_fc2 = base_fc2 + rest_fc2
                expert_cursor = Int32(self.expert_cnt)

        while expert_cursor < self.expert_cnt and cumulative_fc1 < threshold:
            # Only the per-expert token count drives the group greedy walk
            # (the offset is not consumed here), so the sizes-mode branch
            # is the simpler one.
            if cutlass.const_expr(self.params.expert_token_sizes is not None):
                token_count_e = compute_expert_token_count_from_sizes(
                    self.params.expert_token_sizes,
                    expert_cursor,
                    loc=loc,
                    ip=ip,
                )
            else:
                _, token_count_e = compute_expert_token_range(
                    self.params.expert_token_prefix_sum,
                    expert_cursor,
                    loc=loc,
                    ip=ip,
                )
            if cutlass.const_expr(params.segmented):
                local_blocks_e = Int32(0)
                even_end_blocks_e = Int32(0)
                if cutlass.const_expr(params.segmented):
                    local_blocks_e, even_end_blocks_e = self._segment_blocks(expert_cursor)
                cumulative_fc1 = cumulative_fc1 + self._segment_phase_tiles(
                    token_count_e,
                    local_blocks_e,
                    even_end_blocks_e,
                    self._num_fc1_intermediate_blocks,
                    True,
                    expert_cursor,
                )
                cumulative_fc2 = cumulative_fc2 + self._segment_phase_tiles(
                    token_count_e,
                    local_blocks_e,
                    even_end_blocks_e,
                    self._num_fc2_hidden_blocks,
                    False,
                    expert_cursor,
                )
            else:
                token_block_count_e = (
                    token_count_e + Int32(cluster_tile_m) - 1
                ) // Int32(cluster_tile_m)
                if cutlass.const_expr(self.params.intra_token_sizes is not None):
                    intra_count_e = Int32(
                        self.params.intra_token_sizes[expert_cursor]
                    )
                    relay_count_e = cutlass.max(
                        token_count_e - intra_count_e, Int32(0)
                    )
                    intra_count_e, relay_count_e = scheduled_token_segments(
                        intra_count_e, relay_count_e, cluster_tile_m,
                    )
                    token_block_count_e = (
                        (intra_count_e + Int32(cluster_tile_m) - 1)
                        // Int32(cluster_tile_m)
                        + (relay_count_e + Int32(cluster_tile_m) - 1)
                        // Int32(cluster_tile_m)
                    )
                    group_intra_blocks = group_intra_blocks + (
                        intra_count_e + Int32(cluster_tile_m) - 1
                    ) // Int32(cluster_tile_m)
                    group_relay_blocks = group_relay_blocks + (
                        relay_count_e + Int32(cluster_tile_m) - 1
                    ) // Int32(cluster_tile_m)
                fc1_tiles_e = token_block_count_e * self._num_fc1_intermediate_blocks
                fc2_tiles_e = token_block_count_e * self._num_fc2_hidden_blocks
                if cutlass.const_expr(params.tail_split_pairs):
                    fc1_tiles_e = fc12_expert_phase_tiles(
                        token_count_e,
                        self._num_fc1_intermediate_blocks,
                        cluster_tile_m,
                        params.cta_tile_shape_mnk[0],
                        params.tail_split_pairs,
                    )
                    fc2_tiles_e = fc12_expert_phase_tiles(
                        token_count_e,
                        self._num_fc2_hidden_blocks,
                        cluster_tile_m,
                        params.cta_tile_shape_mnk[0],
                        params.tail_split_pairs,
                    )
                cumulative_fc1 = cumulative_fc1 + fc1_tiles_e
                cumulative_fc2 = cumulative_fc2 + fc2_tiles_e
            expert_cursor = expert_cursor + Int32(1)

        state.current_group_last_expert_exclusive = expert_cursor
        state.cumulative_fc1_tiles_at_group_end = cumulative_fc1
        state.cumulative_fc2_tiles_at_group_end = cumulative_fc2

        group_total_fc1_tiles = cumulative_fc1 - base_fc1
        group_total_fc2_tiles = cumulative_fc2 - base_fc2

        # Previous group's end = this group's start in tile space.
        group_start_tile = state.current_group_end
        if cutlass.const_expr(self.params.segment_major):
            # Four sub-phases: intra FC1, intra FC2, relay FC1, relay FC2.
            # The totals equal group_total_fc1_tiles + group_total_fc2_tiles.
            state.current_group_fc1_subphase_end = (
                group_start_tile
                + group_intra_blocks * self._num_fc1_intermediate_blocks
            )
            if cutlass.const_expr(self.params.segment_fc1_first):
                # Sub-phase 2 = (FC1, relay), sub-phase 3 = (FC2, intra).
                state.current_group_sub1_end = (
                    state.current_group_fc1_subphase_end
                    + group_relay_blocks * self._num_fc1_intermediate_blocks
                )
                state.current_group_sub2_end = (
                    state.current_group_sub1_end
                    + group_intra_blocks * self._num_fc2_hidden_blocks
                )
            else:
                state.current_group_sub1_end = (
                    state.current_group_fc1_subphase_end
                    + group_intra_blocks * self._num_fc2_hidden_blocks
                )
                state.current_group_sub2_end = (
                    state.current_group_sub1_end
                    + group_relay_blocks * self._num_fc1_intermediate_blocks
                )
            state.current_group_end = (
                state.current_group_sub2_end
                + group_relay_blocks * self._num_fc2_hidden_blocks
            )
        else:
            state.current_group_fc1_subphase_end = (
                group_start_tile + group_total_fc1_tiles
            )
            state.current_group_end = (
                state.current_group_fc1_subphase_end + group_total_fc2_tiles
            )

        # No-op push barrier before priming the group's first expert.
        state.current_phase = Int32(BlockPhase.Linear1)
        if cutlass.const_expr(self.params.segment_major):
            # Only the segment-major order reads current_segment; leaving it
            # untouched otherwise lets the loop-carried state fold to main's.
            state.current_segment = Int32(0)
        state.current_expert_idx = state.current_group_first_expert - Int32(1)
        state.current_expert_tile_end = group_start_tile
        state.current_this_expert_token_cnt = Int32(0)
        state.current_token_block_count = Int32(0)
        self._advance_expert_within_phase(loc=loc, ip=ip)

    @dsl_user_op
    @cute.jit
    def _remaining_phase_tiles(
        self,
        first_expert: Int32,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ):
        """FC1 and FC2 cluster tiles of the experts ``first_expert .. E-1``, read
        lane-parallel by the scheduler warp (``single_group_shortcut``)."""
        params = self.params
        cluster_tile_m = params.cluster_tile_m
        tidx, _, _ = cute.arch.thread_idx(loc=loc, ip=ip)
        lane_idx = tidx % Int32(32)
        lane_fc1 = Int32(0)
        lane_fc2 = Int32(0)
        for chunk in cutlass.range_constexpr(0, self.expert_cnt, 32):
            lane_expert = Int32(chunk) + lane_idx
            lane_count = Int32(0)
            if lane_expert >= first_expert and lane_expert < Int32(self.expert_cnt):
                lane_count = compute_expert_token_count_from_sizes(
                    params.expert_token_sizes,
                    lane_expert,
                    loc=loc,
                    ip=ip,
                )
            lane_fc1 = lane_fc1 + fc12_expert_phase_tiles(
                lane_count,
                self._num_fc1_intermediate_blocks,
                cluster_tile_m,
                params.cta_tile_shape_mnk[0],
                params.tail_split_pairs,
            )
            lane_fc2 = lane_fc2 + fc12_expert_phase_tiles(
                lane_count,
                self._num_fc2_hidden_blocks,
                cluster_tile_m,
                params.cta_tile_shape_mnk[0],
                params.tail_split_pairs,
            )
        rest_fc1 = Int32(cute.arch.warp_redux_sync(lane_fc1, "add"))
        rest_fc2 = Int32(cute.arch.warp_redux_sync(lane_fc2, "add"))
        return rest_fc1, rest_fc2

    # -------------------------------------------------------------------------
    # Fast-path decode
    # -------------------------------------------------------------------------

    @dsl_user_op
    @cute.jit
    def _decode_inside_expert(
        self,
        cluster_linear_tile_idx: Int32,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> MoEWorkTileInfo:
        """Decode one cluster-linear tile using the current scheduler state."""
        state = self._fused_state
        params = self.params
        cta_tile_m = params.cta_tile_shape_mnk[0]

        local_id = cluster_linear_tile_idx - state.current_expert_tile_start

        # Prebind due to DSL AST.
        cluster_token_block_idx = Int32(0)
        cluster_intermediate_or_hidden_block_idx = Int32(0)

        is_fc1 = state.current_phase == Int32(BlockPhase.Linear1)
        num_token_blocks = state.current_token_block_count
        if cutlass.const_expr(params.segmented):
            # Tile ids count from the segment's first block.
            if is_fc1:
                local_id = local_id + state.current_segment_block_begin * Int32(
                    self._num_fc1_intermediate_blocks
                )
            else:
                local_id = local_id + state.current_segment_block_begin * Int32(
                    self._num_fc2_hidden_blocks
                )
        if is_fc1:
            num_fc1_intermediate_blocks = self._num_fc1_intermediate_blocks
            if const_expr(params.fc1_token_fast):
                cluster_intermediate_or_hidden_block_idx = local_id // num_token_blocks
                cluster_token_block_idx = (
                    local_id - cluster_intermediate_or_hidden_block_idx * num_token_blocks
                )
            else:
                cluster_token_block_idx = local_id // num_fc1_intermediate_blocks
                cluster_intermediate_or_hidden_block_idx = (
                    local_id - cluster_token_block_idx * num_fc1_intermediate_blocks
                )
        else:
            num_fc2_hidden_blocks = self._num_fc2_hidden_blocks
            if const_expr(params.fc2_token_fast):
                cluster_intermediate_or_hidden_block_idx = local_id // num_token_blocks
                cluster_token_block_idx = (
                    local_id - cluster_intermediate_or_hidden_block_idx * num_token_blocks
                )
            else:
                # Token-block as the slow axis (default).
                cluster_token_block_idx = local_id // num_fc2_hidden_blocks
                cluster_intermediate_or_hidden_block_idx = (
                    local_id - cluster_token_block_idx * num_fc2_hidden_blocks
                )

        # The relay specialization schedules two independently aligned
        # segments per expert. Map the scheduler-global block index to the
        # segment-local physical block while keeping the release/fc1-done
        # counter index unique across both segments.
        segment_token_count = state.current_this_expert_token_cnt
        segment_cluster_token_block_idx = cluster_token_block_idx
        physical_data_cumul = state.current_data_cumul
        physical_sf_cumul = state.current_sf_cumul
        counter_token_block_cumul = state.current_token_block_cumul
        if cutlass.const_expr(self.params.intra_token_sizes is not None):
            intra_count = Int32(
                self.params.intra_token_sizes[state.current_expert_idx]
            )
            relay_count = cutlass.max(
                state.current_this_expert_token_cnt - intra_count, Int32(0)
            )
            merged = Boolean(False)
            merged = merged_token_segment(
                intra_count, relay_count, params.cluster_tile_m,
            )
            intra_count, relay_count = scheduled_token_segments(
                intra_count, relay_count, params.cluster_tile_m,
            )
            # The default physical segment is intra. Its final tile threshold
            # must be clipped by the intra subtotal, not by the unified expert
            # count; otherwise an intra tile waits for relay-token credits that
            # are intentionally published into the next counter slot.
            segment_token_count = intra_count
            intra_cluster_blocks = (
                intra_count + Int32(params.cluster_tile_m) - 1
            ) // Int32(params.cluster_tile_m)
            # Expert-major order derives the segment from the block index;
            # segment-major order carries it in scheduler state and local_id
            # already indexes blocks inside that segment.
            is_relay_block = cluster_token_block_idx >= intra_cluster_blocks
            relay_block_in_segment = (
                cluster_token_block_idx - intra_cluster_blocks
            )
            if cutlass.const_expr(self.params.segment_major):
                is_relay_block = state.current_segment != Int32(0)
                relay_block_in_segment = cluster_token_block_idx
            if is_relay_block:
                segment_token_count = relay_count
                segment_cluster_token_block_idx = relay_block_in_segment
                physical_data_cumul = Int32(
                    self.params.relay_pool_base[
                        state.current_expert_idx, Int32(0)
                    ]
                )
                physical_sf_cumul = Int32(
                    self.params.relay_sf_pool_base[
                        state.current_expert_idx, Int32(0)
                    ]
                )
                if merged:
                    # A merged scheduling segment includes intranode rows.
                    # Its start is the published expert base, while the
                    # published relay base still identifies the first relay row.
                    physical_data_cumul = state.current_data_cumul
                    physical_sf_cumul = state.current_sf_cumul
                counter_token_block_cumul = (
                    counter_token_block_cumul + intra_cluster_blocks
                )

        # Cluster → CTA granularity (mirrors MoESchedulerBase._get_work_tile_for_linear_idx)
        cta_token_block_idx = (
            segment_cluster_token_block_idx * params.cluster_shape_mn[0]
            + self.cta_id_in_cluster[0]
        )
        cta_intermediate_or_hidden_block_idx = (
            cluster_intermediate_or_hidden_block_idx * params.cluster_shape_mn[1]
            + self.cta_id_in_cluster[1]
        )

        # Tail-split pair tasks: with an odd CTA-tile count the last cluster block has
        # valid tokens only in CTA tile t* = 2*(B-1); its W weight tiles are covered by
        # ceil(W/2) tasks in which CTA r takes (t*, 2j+r) and the weight operand is not
        # multicast (TailSplitBit).  An odd last weight tile keeps the multicast decode:
        # in FC1 CTA1 stays on the padding tile t*+1 so its fc1_done publish lands in
        # the unused sibling slot; in FC2 it moves onto t* with valid=0.  Both CTAs
        # decode the same mode for a cluster-linear id.
        split_bit = Int32(0)
        force_zero_valid = Boolean(False)
        if const_expr(params.tail_split_pairs):
            num_weight_blocks = Int32(0)
            if is_fc1:
                num_weight_blocks = Int32(self._num_fc1_intermediate_blocks)
            else:
                num_weight_blocks = Int32(self._num_fc2_hidden_blocks)
            cta_blocks = (
                state.current_this_expert_token_cnt + Int32(cta_tile_m - 1)
            ) // Int32(cta_tile_m)
            is_split = (cta_blocks & Int32(1)) == Int32(1)
            normal_tiles = (state.current_token_block_count - Int32(1)) * num_weight_blocks
            if is_split and local_id >= normal_tiles:
                tail_j = local_id - normal_tiles
                tail_wb0 = tail_j * Int32(2)
                tail_cluster_tb = state.current_token_block_count - Int32(1)
                cluster_token_block_idx = tail_cluster_tb
                if tail_wb0 + Int32(1) < num_weight_blocks:
                    # Pair task: same token tile on both CTAs, adjacent weights.
                    cta_token_block_idx = tail_cluster_tb * Int32(params.cluster_shape_mn[0])
                    cta_intermediate_or_hidden_block_idx = tail_wb0 + self.cta_id_in_cluster[0]
                    split_bit = Int32(TailSplitBit)
                else:
                    # Odd last weight tile: ordinary multicast decode.
                    cta_intermediate_or_hidden_block_idx = tail_wb0
                    cta_token_block_idx = (
                        tail_cluster_tb * Int32(params.cluster_shape_mn[0])
                        + self.cta_id_in_cluster[0]
                    )
                    is_fc2 = state.current_phase != Int32(BlockPhase.Linear1)
                    if is_fc2 and (self.cta_id_in_cluster[0] != Int32(0)):
                        cta_token_block_idx = tail_cluster_tb * Int32(params.cluster_shape_mn[0])
                        force_zero_valid = Boolean(True)

        # valid_tokens_in_cta_tile: clip cta_tile_m tokens at the current expert
        # right boundary.
        token_idx_start_in_expert = cta_token_block_idx * Int32(cta_tile_m)
        remaining_in_expert = (
            segment_token_count - token_idx_start_in_expert
        )
        remaining_in_expert = cutlass.max(remaining_in_expert, Int32(0))
        valid_tokens_in_cta_tile = cutlass.min(remaining_in_expert, Int32(cta_tile_m))
        if const_expr(params.tail_split_pairs):
            if force_zero_valid:
                valid_tokens_in_cta_tile = Int32(0)
        phase_and_split = state.current_phase | split_bit
        if const_expr(params.segmented and params.defer_local_fc2):
            # Early-return signal level max(segment - 1, 0) in bits 18-19.
            level = cutlass.max(state.current_segment - Int32(1), Int32(0))
            phase_and_split = phase_and_split | (level << Int32(SegmentLevelShift))

        # Swap scheduler-internal M/N back to GEMM-domain M/N on output.
        if const_expr(params.is_swap_ab):
            tile_m_idx = cta_intermediate_or_hidden_block_idx
            tile_n_idx = cta_token_block_idx
        else:
            tile_m_idx = cta_token_block_idx
            tile_n_idx = cta_intermediate_or_hidden_block_idx

        # ext.enrich_work_tile_info may OR the peek bit into phase_and_peek.
        if const_expr(params.is_swap_ab):
            return self._ext.WorkTileInfo(
                expert_idx=state.current_expert_idx,
                tile_m_idx=tile_m_idx,
                tile_n_idx=tile_n_idx,
                cumulative_data_physical_row=physical_data_cumul,
                cumulative_sf_physical_row=physical_sf_cumul,
                cumulative_token_block_count=counter_token_block_cumul,
                valid_tokens_in_cta_tile=valid_tokens_in_cta_tile,
                phase_and_peek=phase_and_split,
            )
        else:
            fc1_counter_index = segment_cluster_token_block_idx
            cluster_tile_m = params.cluster_shape_mn[0] * cta_tile_m
            cluster_start = (
                segment_cluster_token_block_idx * Int32(cluster_tile_m)
            )
            remaining_cluster = cutlass.max(
                segment_token_count - cluster_start, Int32(0)
            )
            valid_tokens_in_cluster_tile = cutlass.min(remaining_cluster, Int32(cluster_tile_m))
            # Pack: high 16b = per-CTA tile count, low 16b = cluster-level count.
            valid_tokens_in_cta_cluster_tile = (
                (valid_tokens_in_cta_tile << Int32(16)) | valid_tokens_in_cluster_tile
            )
            return self._ext.WorkTileInfo(
                expert_idx=state.current_expert_idx,
                tile_m_idx=tile_m_idx,
                tile_n_idx=tile_n_idx,
                cumulative_data_physical_row=physical_data_cumul,
                cumulative_sf_physical_row=physical_sf_cumul,
                cumulative_token_block_count=counter_token_block_cumul,
                valid_tokens_in_cta_cluster_tile=valid_tokens_in_cta_cluster_tile,
                phase_and_peek=phase_and_split,
                fc1_counter_index=fc1_counter_index,
            )

    @dsl_user_op
    @cute.jit
    def _gen_work_from_cluster_idx(
        self,
        cluster_linear_tile_idx: Int32,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        """Decode and publish current work from one cluster-linear tile id."""
        state = self._fused_state

        # Sentinel-by-default work tile; conditionally overwritten by decode.
        if const_expr(self.params.is_swap_ab):
            base_work = self._ext.WorkTileInfo(
                expert_idx=Int32(WorkTileState.DONE),
                tile_m_idx=Int32(0),
                tile_n_idx=Int32(0),
                cumulative_data_physical_row=Int32(0),
                cumulative_sf_physical_row=Int32(0),
                cumulative_token_block_count=Int32(0),
                valid_tokens_in_cta_tile=Int32(0),
                phase_and_peek=Int32(BlockPhase.None_),
            )
        else:
            base_work = self._ext.WorkTileInfo(
                expert_idx=Int32(WorkTileState.DONE),
                tile_m_idx=Int32(0),
                tile_n_idx=Int32(0),
                cumulative_data_physical_row=Int32(0),
                cumulative_sf_physical_row=Int32(0),
                cumulative_token_block_count=Int32(0),
                valid_tokens_in_cta_cluster_tile=Int32(0),
                phase_and_peek=Int32(BlockPhase.None_),
                fc1_counter_index=Int32(0),
            )

        # DSL carry for mutated self and while-condition fields.
        outer_group_end = state.current_group_end
        outer_group_last_expert_exclusive = state.current_group_last_expert_exclusive
        if cutlass.const_expr(self.params.segmented):
            outer_segment = state.current_segment
            while cluster_linear_tile_idx >= outer_group_end and (
                outer_group_last_expert_exclusive < self.expert_cnt
                or outer_segment < Int32(self.params.last_segment)
            ):
                self._advance_group(loc=loc, ip=ip)
                self._fused_state = self._fused_state  # DSL carry
                state = self._fused_state
                outer_group_end = state.current_group_end
                outer_group_last_expert_exclusive = (
                    state.current_group_last_expert_exclusive
                )
                outer_segment = state.current_segment
        else:
            while (
                cluster_linear_tile_idx >= outer_group_end
                and outer_group_last_expert_exclusive < self.expert_cnt
            ):
                self._advance_group(loc=loc, ip=ip)
                self._fused_state = self._fused_state  # DSL carry
                state = (
                    self._fused_state
                )  # re-bind alias inside body so refresh below sees new SSA
                outer_group_end = state.current_group_end
                outer_group_last_expert_exclusive = (
                    state.current_group_last_expert_exclusive
                )
        state = self._fused_state  # re-bind alias to the post-while yielded SSA

        is_valid = cluster_linear_tile_idx < state.current_group_end
        if is_valid:
            if cutlass.const_expr(self.params.segment_major):
                # Cross every completed (phase, segment) sub-phase. A cluster's
                # stride can skip more than one when a sub-phase is small, so
                # this is a loop rather than a single switch.
                subphase_end = state.current_group_fc1_subphase_end
                if cutlass.const_expr(self.params.segment_fc1_first):
                    # (FC1,intra)=fc1_subphase_end (FC1,relay)=sub1 (FC2,intra)=sub2 (FC2,relay)=end
                    if state.current_segment != Int32(0):
                        subphase_end = state.current_group_sub1_end
                    if state.current_phase == Int32(BlockPhase.Linear2):
                        subphase_end = state.current_group_sub2_end
                        if state.current_segment != Int32(0):
                            subphase_end = state.current_group_end
                else:
                    if state.current_phase == Int32(BlockPhase.Linear2):
                        subphase_end = state.current_group_sub1_end
                    if state.current_segment != Int32(0):
                        subphase_end = state.current_group_sub2_end
                        if state.current_phase == Int32(BlockPhase.Linear2):
                            subphase_end = state.current_group_end
                is_last_subphase = Int32(0)
                if state.current_segment != Int32(0):
                    if state.current_phase == Int32(BlockPhase.Linear2):
                        is_last_subphase = Int32(1)
                while (
                    cluster_linear_tile_idx >= subphase_end
                    and is_last_subphase == Int32(0)
                ):
                    self._switch_subphase_segment_major(loc=loc, ip=ip)
                    self._fused_state = self._fused_state  # DSL carry
                    state = self._fused_state
                    subphase_end = state.current_group_fc1_subphase_end
                    if cutlass.const_expr(self.params.segment_fc1_first):
                        # (FC1,intra)=fc1_subphase_end (FC1,relay)=sub1 (FC2,intra)=sub2 (FC2,relay)=end
                        if state.current_segment != Int32(0):
                            subphase_end = state.current_group_sub1_end
                        if state.current_phase == Int32(BlockPhase.Linear2):
                            subphase_end = state.current_group_sub2_end
                            if state.current_segment != Int32(0):
                                subphase_end = state.current_group_end
                    else:
                        if state.current_phase == Int32(BlockPhase.Linear2):
                            subphase_end = state.current_group_sub1_end
                        if state.current_segment != Int32(0):
                            subphase_end = state.current_group_sub2_end
                            if state.current_phase == Int32(BlockPhase.Linear2):
                                subphase_end = state.current_group_end
                    is_last_subphase = Int32(0)
                    if state.current_segment != Int32(0):
                        if state.current_phase == Int32(BlockPhase.Linear2):
                            is_last_subphase = Int32(1)
                state = self._fused_state  # re-bind alias
            else:
                # fc1 → fc2 phase transition inside current group, if crossed.
                if (
                    state.current_phase == Int32(BlockPhase.Linear1)
                    and cluster_linear_tile_idx >= state.current_group_fc1_subphase_end
                ):
                    self._switch_to_fc2(loc=loc, ip=ip)
                    self._fused_state = (
                        self._fused_state
                    )  # DSL carry
                else:
                    self._fused_state = self._fused_state  # balanced else-side rebind
                state = self._fused_state  # re-bind alias

            # Carry loop-condition fields as locals.
            inner_expert_tile_end = state.current_expert_tile_end
            while cluster_linear_tile_idx >= inner_expert_tile_end:
                self._advance_expert_within_phase(loc=loc, ip=ip)
                self._fused_state = self._fused_state  # DSL carry
                state = self._fused_state  # re-bind alias inside body
                inner_expert_tile_end = state.current_expert_tile_end
            state = self._fused_state  # re-bind alias

            base_work = self._decode_inside_expert(
                cluster_linear_tile_idx, loc=loc, ip=ip
            )
        else:
            # Balance scf.if yield for self.
            self._fused_state = self._fused_state

        self.current_work = self._ext.enrich_work_tile_info(base_work)

    @dsl_user_op
    @cute.jit
    def gen_next_work(
        self,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        """Produce the next work tile for this cluster's persistent loop.

        Codegen-time fork on ``self._first_advance_pending`` (Python bool,
        set True by ``internal_init``):

          - First trace site (kernel main loop's first
            ``scheduler.gen_next_work()``): static mode is a noop
            (``self.current_work`` was decoded by ``internal_init``);
            atomic mode runs the full ``_advance_work_linear_tile_idx_dynamic
            + _gen_work_from_cluster_idx`` pipeline, with
            ``_advance_work_linear_tile_idx_dynamic`` itself reading
            ``_first_advance_pending`` to consume the cached
            ``ds.atomic_res`` (set by ``internal_init`` BEFORE
            ``pipeline_init_arrive``) instead of issuing a fresh
            ``atom.add``.  At the tail, ``_first_advance_pending`` flips
            to False so subsequent trace sites pick the vanilla path.

          - Second trace site (inside-while-body call): vanilla
            ``_advance_work_linear_tile_idx_*`` + ``_gen_work_from_cluster_idx``
            for both modes.

        First trace site consumes pre-init work; later trace sites advance normally.
        """
        iket.range_push("produce_tile_id")
        # static mode first call short-circuits: internal_init already wrote
        # the first work tile to self.current_work, so just leave it alone.
        # All other (mode, call-site) combinations run the full advance +
        # decode pipeline.  ``_advance_work_linear_tile_idx_dynamic`` itself
        # const_expr-forks on _first_advance_pending to consume the cached
        # atomic_res on its own first trace site.
        if cutlass.const_expr(
            self._first_advance_pending
            and self.params.load_balance_mode == "static"
        ):
            pass
        else:
            if const_expr(self.params.load_balance_mode == "atomic_counter"):
                cluster_linear_tile_idx = (
                    self._advance_work_linear_tile_idx_dynamic(loc=loc, ip=ip)
                )
            elif const_expr(self.params.load_balance_mode == "static"):
                cluster_linear_tile_idx = (
                    self._advance_work_linear_tile_idx_static(loc=loc, ip=ip)
                )
                self._gen_work_from_cluster_idx(
                    cluster_linear_tile_idx, loc=loc, ip=ip
                )
            else:  # "clc"
                raise NotImplementedError(
                    "load_balance_mode='clc' is reserved; CLC scheduler is "
                    "MoEDynamicPersistentTileScheduler, not the mega scheduler"
                )
            if const_expr(self.params.load_balance_mode == "atomic_counter"):
                self._gen_work_from_cluster_idx(
                    cluster_linear_tile_idx, loc=loc, ip=ip
                )

        # Codegen-time flip after the first trace site so subsequent traces
        # (the while-body call) pick the vanilla path.  This Python
        # attribute write is observed at trace time by the next jit
        # invocation of gen_next_work / _advance_work_linear_tile_idx_dynamic.
        if cutlass.const_expr(self._first_advance_pending):
            self._first_advance_pending = False
        iket.range_pop()

    def __extract_mlir_values__(self) -> List[ir.Value]:
        values = []
        values.extend(extract_mlir_values(self.params))
        values.extend(extract_mlir_values(self.num_persistent_clusters))
        values.extend(extract_mlir_values(self.cta_id_in_cluster))
        values.extend(extract_mlir_values(self.current_work))
        values.extend(extract_mlir_values(self._fused_state))
        values.extend(extract_mlir_values(self._num_fc1_intermediate_blocks))
        values.extend(extract_mlir_values(self._num_fc2_hidden_blocks))
        if self.params.load_balance_mode == "atomic_counter":
            values.extend(extract_mlir_values(self._dynamic_state))
        values.extend(extract_mlir_values(self._producer_state))
        return values

    def __new_from_mlir_values__(
        self, values: List[ir.Value]
    ) -> "MoEFusedFc12PersistentTileScheduler":
        idx = 0

        def _take(obj):
            nonlocal idx
            n = len(extract_mlir_values(obj))
            result = new_from_mlir_values(obj, values[idx : idx + n])
            idx += n
            return result

        new_params = _take(self.params)
        new_num_persistent_clusters = _take(self.num_persistent_clusters)
        new_cta_id_in_cluster = _take(self.cta_id_in_cluster)
        new_current_work = _take(self.current_work)
        new_fused_state = _take(self._fused_state)
        new_num_fc1_intermediate_blocks = _take(self._num_fc1_intermediate_blocks)
        new_num_fc2_hidden_blocks = _take(self._num_fc2_hidden_blocks)
        new_dynamic_state = (
            _take(self._dynamic_state)
            if self.params.load_balance_mode == "atomic_counter"
            else None
        )
        new_producer_state = _take(self._producer_state)

        result = MoEFusedFc12PersistentTileScheduler.__new__(
            MoEFusedFc12PersistentTileScheduler
        )
        result.params = new_params
        result.num_persistent_clusters = new_num_persistent_clusters
        result.cta_id_in_cluster = new_cta_id_in_cluster
        result.current_work = new_current_work
        result._fused_state = new_fused_state
        result._num_fc1_intermediate_blocks = new_num_fc1_intermediate_blocks
        result._num_fc2_hidden_blocks = new_num_fc2_hidden_blocks
        result._dynamic_state = new_dynamic_state
        result._ext = self._ext
        result._pipeline = self._pipeline
        result._smem_buf_tensor = self._smem_buf_tensor
        result._num_sched_stages = self._num_sched_stages
        result._cluster_pipeline = self._cluster_pipeline
        result._producer_state = new_producer_state
        # Python-only attrs: copy from prototype, not MLIR values.
        result._sched_storage = self._sched_storage
        result._first_advance_pending = self._first_advance_pending
        return result
