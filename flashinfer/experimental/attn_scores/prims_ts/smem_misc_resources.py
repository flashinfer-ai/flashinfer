# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Work queue of the PrimsTS attention-score kernels."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Int32, Int64
from cutlass.cute.arch import WARP_SIZE
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    TaskLocalVariable,
    WorkQueue,
    WorkTileInfo,
    consumer_work,
)

from .attn_score_config import (
    AttnScoreConfig,
    TacticRejected,
    decode_load_bounded_work_unit,
    decode_request_work_unit,
    decode_work_unit_shift,
    decode_work_units_differ,
)
from .gmem_meta_resources import (
    decode_sample_bounds,
    decode_sample_count,
    live_tile_end,
    packed_tile_origin,
)
from .ts_cluster import RuntimeClusterPipelineMixin, issue_clc_claim


def _split_work_range(units: Int32, split: Int32, active: Int32) -> tuple[Int32, Int32]:
    """Partition nonnegative work units among a positive number of splits."""
    return (
        (split * units + active - 1) // active,
        ((split + 1) * units + active - 1) // active,
    )


@cute.jit
def _warp_inclusive_sum(value, lane: Int32, lanes: Constexpr[int]):
    for step in cutlass.range_constexpr((lanes - 1).bit_length()):
        distance = 1 << step
        previous = cute.arch.shuffle_sync_up(value, distance, mask_and_clamp=0)
        value += type(value)(lane >= distance) * previous
    return value


@cute.jit
def _warp_balanced_cut(
    inclusive,
    prefix,
    target,
    base: Int32,
    length: Int32,
    num_tiles: Int32,
    total,
    mixed_units,
    num_ctas: Constexpr[int],
    work_item_tokens,
    runtime_work_units: Constexpr[bool],
    tile_kv: Constexpr[int | None],
):
    # Prefix ends are monotonic. Counting the ends at or below the cut skips
    # empty tiles and chooses the next live tile on an exact boundary.
    lane = Int32(cute.arch.lane_idx())
    before_cut = (base + lane < num_tiles) & (inclusive + prefix <= target)
    owner = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(before_cut)))
    previous = cute.arch.shuffle_sync(inclusive, cutlass.max(Int32(0), owner - 1))
    start = prefix + type(prefix)(owner > 0) * previous
    end = prefix + cute.arch.shuffle_sync(inclusive, owner)
    context = cute.arch.shuffle_sync(length, owner)
    begin = Int32(target - start)
    limit = Int32(end - start)
    item_units = Int32(0)
    if cutlass.const_expr(runtime_work_units):
        if mixed_units:
            unit = decode_load_bounded_work_unit(
                Int64(context),
                num_tiles,
                num_ctas,
                tile_kv,
                work_item_tokens,
                start,
                end,
                total,
                index_type=Int32,
            )
            item_units = unit >> decode_work_unit_shift(work_item_tokens)
            begin &= -item_units
    return base + owner, begin, limit, context, item_units


@cute.jit
def _balanced_extent(
    lengths,
    tile,
    num_tiles,
    tile_q: Constexpr[int],
    next_n: Constexpr[int],
    sample_limit: Constexpr[int | None],
    sample_top_k: Constexpr[int | None],
    sample_capacity: Constexpr[int | None],
):
    if cutlass.const_expr(sample_capacity is not None):
        extent = Int32(0)
        if tile < num_tiles:
            starts, ends = lengths
            start, end = decode_sample_bounds(starts, ends, tile, next_n)
            extent = decode_sample_count(
                end - start, sample_top_k, sample_capacity, sample_limit
            )
        return extent
    return live_tile_end(lengths, tile, num_tiles, tile_q, next_n)


@cute.jit
def _extent_units(length, work_unit, *, power_of_two: Constexpr[bool]):
    if cutlass.const_expr(power_of_two):
        shift = decode_work_unit_shift(work_unit)
        return (length >> shift) + Int32((length & (work_unit - 1)) != 0)
    return length // work_unit + Int32(length % work_unit != 0)


@cute.jit
def warp_balanced_range(
    lengths,
    num_tiles: Int32,
    cta: Int32,
    *,
    tile_capacity: Constexpr[int | None],
    num_ctas,
    tile_q: Constexpr[int],
    work_item_tokens,
    min_work_item_tokens: Constexpr[int],
    next_n: Constexpr[int],
    runtime_work_units: Constexpr[bool] = False,
    tile_kv: Constexpr[int | None] = None,
    sample_top_k: Constexpr[int | None] = None,
    sample_limit: Constexpr[int | None] = None,
    sample_capacity: Constexpr[int | None] = None,
    sample_grid_divisor=None,
):
    """Resolve this warp's first item and exclusive end in scheduler units.

    Returns the first tile, its bounds and context, the exclusive CTA cut,
    and the selected item width for a mixed-unit batch.
    """
    lane = Int32(cute.arch.lane_idx())
    # The binders bound the runtime prefix. NCU shows that a 64-bit prefix
    # doubles the SHFL.UP and SHFL.BFLY counts.
    index = (
        Int32
        if cutlass.const_expr(
            sample_capacity is not None
            or tile_capacity is None
            or (
                tile_capacity is not None
                and tile_capacity
                * ((0x7FFFFFFF + min_work_item_tokens - 1) // min_work_item_tokens)
                <= 0x7FFFFFFF
            )
        )
        else Int64
    )
    total = index(0)
    inclusive = index(0)
    length = Int32(0)
    units = index(0)
    proposed = Int32(0)
    scan_lanes = WARP_SIZE
    if cutlass.const_expr(tile_capacity is None):
        single_warp = num_tiles <= WARP_SIZE
    else:
        single_warp = cutlass.const_expr(tile_capacity <= WARP_SIZE)
        scan_lanes = cutlass.const_expr(min(tile_capacity, WARP_SIZE))
    if single_warp:
        length = _balanced_extent(
            lengths,
            lane,
            num_tiles,
            tile_q,
            next_n,
            sample_limit,
            sample_top_k,
            sample_capacity,
        )
        units = index(
            _extent_units(length, work_item_tokens, power_of_two=runtime_work_units)
        )
        inclusive = _warp_inclusive_sum(units, lane, scan_lanes)
        total = cute.arch.shuffle_sync(inclusive, scan_lanes - 1)
        if cutlass.const_expr(runtime_work_units):
            if lane < num_tiles:
                proposed = decode_request_work_unit(
                    Int64(length),
                    num_tiles,
                    num_ctas,
                    tile_kv,
                    work_item_tokens,
                    index_type=Int32,
                )
    else:
        for base in cutlass.range(0, num_tiles, WARP_SIZE):
            tile = base + lane
            length = _balanced_extent(
                lengths,
                tile,
                num_tiles,
                tile_q,
                next_n,
                sample_limit,
                sample_top_k,
                sample_capacity,
            )
            units = index(
                _extent_units(length, work_item_tokens, power_of_two=runtime_work_units)
            )
            total += units
            if cutlass.const_expr(runtime_work_units):
                if tile < num_tiles:
                    proposed |= decode_request_work_unit(
                        Int64(length),
                        num_tiles,
                        num_ctas,
                        tile_kv,
                        work_item_tokens,
                        index_type=Int32,
                    )
        for step in cutlass.range_constexpr(WARP_SIZE.bit_length() - 1):
            total += cute.arch.shuffle_sync_bfly(total, 1 << step)
    mixed_units = cutlass.Boolean(False)
    if cutlass.const_expr(
        runtime_work_units and (tile_capacity is None or tile_capacity > 1)
    ):
        mixed_units = decode_work_units_differ(
            cute.arch.warp_redux_sync(proposed, "or")
        )
    if cutlass.const_expr(sample_grid_divisor is None):
        share, extra = total // num_ctas, total % num_ctas
    else:
        share, extra = total // sample_grid_divisor, total % sample_grid_divisor
    target = share * cta + cutlass.min(index(cta), extra)
    finish = target + share + index(cta < extra)

    first, begin, limit, context = num_tiles, Int32(0), Int32(0), Int32(0)
    end_tile, end_offset, item_units = num_tiles, Int32(0), Int32(0)
    if cutlass.const_expr(tile_capacity == 1 and sample_capacity is None):
        # Both live cuts belong to tile zero. SASS otherwise emits a ballot,
        # population count, and owner shuffles for each cut before CTA init.
        if target < finish:
            first, begin, limit = Int32(0), Int32(target), Int32(finish)
            context = cute.arch.shuffle_sync(length, 0)
            if finish < total:
                end_tile, end_offset = Int32(0), Int32(finish)
        return first, begin, limit, context, end_tile, end_offset, item_units

    prefix = index(0)
    base = Int32(0)
    while (
        (base < num_tiles)
        & (target < finish)
        & ((first == num_tiles) | ((finish < total) & (end_tile == num_tiles)))
    ):
        if not single_warp:
            length = _balanced_extent(
                lengths,
                base + lane,
                num_tiles,
                tile_q,
                next_n,
                sample_limit,
                sample_top_k,
                sample_capacity,
            )
            units = index(
                _extent_units(length, work_item_tokens, power_of_two=runtime_work_units)
            )
            inclusive = _warp_inclusive_sum(units, lane, WARP_SIZE)
        chunk_end = prefix + cute.arch.shuffle_sync(inclusive, scan_lanes - 1)
        if (first == num_tiles) & (target < chunk_end):
            first, begin, limit, context, item_units = _warp_balanced_cut(
                inclusive,
                prefix,
                target,
                base,
                length,
                num_tiles,
                total,
                mixed_units,
                num_ctas,
                work_item_tokens,
                runtime_work_units,
                tile_kv,
            )
        if (finish < chunk_end) & (end_tile == num_tiles):
            end_tile, end_offset, _, _, _ = _warp_balanced_cut(
                inclusive,
                prefix,
                finish,
                base,
                length,
                num_tiles,
                total,
                mixed_units,
                num_ctas,
                work_item_tokens,
                runtime_work_units,
                tile_kv,
            )
        prefix = chunk_end
        base += WARP_SIZE
    if first == end_tile:
        limit = end_offset
    return first, begin, limit, context, end_tile, end_offset, item_units


# ---------------------------------------------------------------------------
# Work queue
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class AttnScoreWorkQueue(RuntimeClusterPipelineMixin, WorkQueue):
    """Static work queue; tile coordinate ``(tile, begin, end)``.

    Work assignment (``cfg.sched``, section 16 of the CLC note):

    ``grid_stride``: walks unit ids ``cta, cta + grid, ...`` over the
    resident CTAs, Q-descending by default (``cfg.reverse_q``). The
    one-row-per-warpgroup layout walks whole tiles
    ``num_tiles - 1 - cta`` downward; the generic layouts walk the CLC item
    map (``_clc_coords``: ``(tile, split pair)`` K-minor over the pair
    partition, ``T`` active tiles), skipping empty splits. This is the
    walk that keeps a GPC's CTAs on the same wave's adjacent, equal-length
    tiles with aligned item boundaries, which the GPC L2 request coalescer
    needs to merge their KV reads, and gives every CTA the same number of
    items whatever the tile lengths.

    Balanced initialization: the load warp resolves the first item and range
    end into SMEM before the common CTA initialization fence. Every task copies
    that entry into its private cursor; later items keep the independent walk.

    CLC variant: the load warp alone talks to the hardware scheduler. In
    the item's last KV iteration, which the framework peels so that the
    steady-state loop carries no CLC code, it issues ``try_cancel`` for the
    next item before that iteration's KV loads and harvests the response
    after them (in the item prologue when the item has no KV unit), and
    writes the next item into a small SMEM ring. Every task reads its next item from the ring in its
    ``get_and_advance``: the write precedes the load warp's
    ``arrive.expect_tx`` on that KV stage (or on the Q/W stage of an empty
    item), which each task waits on before it advances (the MMA task on
    KV / Q, the math tasks on W / scores / accumulators, the store task on
    scores and, under CLC, on W). No task waits on a CLC barrier.

    Clustered CLC barrier contract (``cfg.cluster_q > 1``): the one-stage
    claim pipeline is built via TS ``create_pipeline`` from
    ``create_clc_fetch_async_pipeline_cfg`` with
    ``cta_layout_vmnk=(1, 1, cfg.cluster_q, 1)``,
    ``consumer_group=CooperativeGroup(Thread, WARP_SIZE * cfg.cluster_q)``,
    and ``runtime_cluster=cfg.fallback_cluster is not None``. One TS producer
    op (:func:`issue_clc_claim`) runs on rank 0, acquiring the cluster-scoped
    slot (arming every peer CTA's full barrier with ``expect_tx(16)`` up to
    runtime ``cute.arch.cluster_size()``) and issuing multicast
    ``clusterlaunchcontrol.try_cancel...multicast::cluster::all.b128``
    (PTX ISA §9.7.15.18-19). Every CTA waits on its local full barrier,
    decodes the 128-bit response via inherited TS
    ``WorkQueue._decode_clc_response`` (including the async shared fence),
    releases CTA 0's empty barrier, and maps ``first_cta_x + rank`` with the
    runtime cluster max stage bound.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Compile-time launch and work-assignment geometry.
    cfg: Constexpr[AttnScoreConfig] = None
    # One-stage ClcFetchAsync pipeline; the load warp produces and consumes claims.
    claim_config: Constexpr[Any] = None
    # Pre-created claim barrier pointers; state derives from the claim count.
    claim_pipeline: Constexpr[Any] = None
    # Width selected for a mixed-unit BALANCE range, in scheduler units.
    balanced_item_units: Any = None
    # CLC next-item ring, or balanced first item and range end, shared by all readers.
    clc_ring: Any = None
    # Load-warp claim response and its transaction barrier.
    clc_slot: Any = None
    # Runtime request lengths used by work assignment.
    context_lens: Any = None
    # Task-private (tile, begin, end) registers.
    cursor: Any = None
    # Metadata range end: physical ordinal for banked output, KV pair otherwise.
    end_pair: Any = None
    # End of the active query-tile range.
    end_q: Any = None
    # Monotone starts for rank-one packed prefill windows.
    kv_starts: Any = None
    # Runtime query-tile count.
    num_tiles: Any = None
    # Minimum runtime work unit in keys. The sampler's draw size is static.
    kv_per_work_item: Any = None
    split_work_unit: Any = None
    # Whether a statically unrolled stage lies inside the clipped item bound.
    live_stage: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Live request lengths for shards that compute their causal bounds inline.
    request_lengths: Any = None
    # Async-async next-item ring: load warp produces, item readers consume.
    # States derive from item indices instead of task-local pipeline registers.
    ring_config: Constexpr[Any] = None
    # Pre-created ring barrier pointers, outside the work-tile loop.
    ring_pipeline: Constexpr[Any] = None
    # Per-task item index and CLC request count; static banked paths keep a physical ordinal.
    ring_state: Any = None
    # CLC: row of schedule_meta holding the end of the planned tile prefix.
    schedule_ctas: Any = 0
    # Per-CTA weighted tile/split boundaries.
    schedule_meta: Any = None

    def __init__(
        self,
        cfg,
        schedule_meta,
        context_lens,
        num_tiles,
        schedule_ctas: int = 0,
        claim_config: Any = None,
        ring_config: Any = None,
        kv_per_work_item: Any = None,
        split_work_unit: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(tile_scheduler_config=None, **kwargs)
        self.cfg = cfg
        self.claim_config = claim_config
        self.ring_config = ring_config
        self.kv_per_work_item = kv_per_work_item
        self.split_work_unit = split_work_unit
        self.schedule_meta = schedule_meta
        self.context_lens = context_lens
        self.num_tiles = num_tiles
        # CLC carries the queue across its dynamic loop. Give the loop a
        # fixed IR type even when the launch supplies a static CTA count.
        self.schedule_ctas = Int32(schedule_ctas) if cfg.clc_queue else schedule_ctas
        self.balanced_item_units = Int32(0)
        self.end_q = Int32(0)
        self.end_pair = Int32(0)
        self.live_stage = TaskLocalVariable(
            dtype=cutlass.Boolean, default=cutlass.Boolean(False)
        )
        # Each task walks the item sequence independently; its current
        # (tile, begin, end) lives in task-private registers.
        cursor_words = 4 if self._can_split_balanced_item() else 3
        self.cursor = cutlass.Array(
            Int32, cursor_words, space=cutlass.AddressSpace.rmem
        )
        # CLC item/request indices.
        self.ring_state = cutlass.Array(Int32, 2, space=cutlass.AddressSpace.rmem)

    def create(self) -> None:
        if cutlass.const_expr(self.cfg.clc_queue):
            # No CUTLASS pipeline or tile scheduler: the load warp talks to
            # the hardware scheduler itself. Generic: end_q holds the number
            # of active tiles, the end of the planned tile prefix (the tiles
            # past it are zero-length padding).
            MemoryResource.create(self)
            self.claim_pipeline = self.create_pipeline(self.claim_config)
            self.ring_pipeline = self.create_pipeline(self.ring_config)
            self.end_q = self.num_tiles
            if cutlass.const_expr(
                self.cfg.epi_wg_kv > 1 and cute.rank(self.schedule_meta.shape) > 1
            ):
                self.end_q = Int32(self.schedule_meta[(Int32(self.schedule_ctas), 0)])
            return
        # No CUTLASS tile scheduler: the metadata walk reads its range; the
        # generic grid-stride walk reads the active tile count T (the end of
        # the planned prefix); the query-tile walks take num_tiles.
        MemoryResource.create(self)
        if cutlass.const_expr(self.cfg.inline_balanced):
            self.end_q = self.num_tiles
            return
        if cutlass.const_expr(
            self.schedule_meta is not None and cute.rank(self.schedule_meta.shape) == 1
        ):
            self.end_q = self.num_tiles
        if cutlass.const_expr(
            self.cfg.prepared_sample_ranges and not self._task_local_range_end()
        ):
            cta = cute.arch.block_idx()[0]
            self.end_q = Int32(self.schedule_meta[(cta + 1, 0)])
            self.end_pair = Int32(self.schedule_meta[(cta + 1, 1)])
        elif cutlass.const_expr(
            self.cfg.sched == "grid_stride"
            and self.cfg.epi_wg_kv > 1
            and cute.rank(self.schedule_meta.shape) > 1
        ):
            self.end_q = Int32(self.schedule_meta[(Int32(self.schedule_ctas), 0)])
        elif cutlass.const_expr(
            self.cfg.sched == "grid_stride"
            and (self.cfg.banked_candidates or self.cfg.has_store_wg)
            and self.cfg.kv_splits > 1
        ):
            self.end_q = self.num_tiles

    @staticmethod
    def guarantees_nonempty_items(cfg: AttnScoreConfig) -> bool:
        """Return whether every valid item emitted by this queue has stage_end > stage_begin."""
        return (
            cfg.sched == "balanced"
            and not cfg.prepared_sample_ranges
            and not cfg.banked_raster
        )

    @cute.jit
    def _tile_in_grid(self, tile: Int32):
        return (
            tile >= 0
            if cutlass.const_expr(self.cfg.reverse_q)
            else tile < self.num_tiles
        )

    @cute.jit
    def _row_end(self, tile: Int32, remaining: Int32, full: Constexpr[bool]) -> Int32:
        """Return the maximum live row end in this query tile."""
        if cutlass.const_expr(
            full
            and 1 < self.cfg.tile_q <= WARP_SIZE
            and (self.cfg.tile_q & (self.cfg.tile_q - 1)) == 0
        ):
            lane = Int32(cute.arch.lane_idx()) & Int32(self.cfg.tile_q - 1)
            first = cute.arch.make_warp_uniform(tile * Int32(self.cfg.tile_q))
            value = cutlass.max(Int32(0), Int32(self.context_lens[first | lane]))
            return cute.arch.warp_redux_sync(value, "max")
        row_ends = cute.local_tile(
            self.context_lens, (self.cfg.tile_q,), (Int64(tile),)
        )
        end = Int32(0)
        for offset in cutlass.range_constexpr(self.cfg.tile_q):
            if cutlass.const_expr(full) or offset < remaining:
                end = cutlass.max(end, Int32(row_ends[offset]))
        return end

    @cute.jit
    def _tile_row_end(self, q: Int32, *, aligned_rows: Constexpr[bool]) -> Int32:
        """Return the maximum live row end across a contiguous query tile."""
        rows = self.context_lens.shape[0]
        end = Int32(0)
        if cutlass.const_expr(aligned_rows):
            if (
                cutlass.const_expr(not self.cfg.packed_kv_origin)
                or q < rows // self.cfg.tile_q
            ):
                end = self._row_end(q, Int32(self.cfg.tile_q), True)
        else:
            remaining = rows - q * Int32(self.cfg.tile_q)
            # SASS otherwise predicates each global load on the row bound.
            if remaining >= self.cfg.tile_q:
                end = self._row_end(q, remaining, True)
            elif cutlass.const_expr(self.cfg.tile_q > 1):
                end = self._row_end(q, remaining, False)
        return end

    @staticmethod
    @cute.jit
    def _round_stages(
        end: Int32,
        token_units: Constexpr[int],
        stage_multiple: Constexpr[int] = 1,
    ) -> Int32:
        """Round a nonnegative token extent up to KV stages or stage-unroll groups."""
        if cutlass.const_expr(stage_multiple > 1):
            group_tokens = token_units * stage_multiple
            groups = (cutlass.Uint32(end) + group_tokens - 1) // group_tokens
            return Int32(groups) * stage_multiple
        return (end + Int32(token_units - 1)) // Int32(token_units)

    def _stage_sources(self):
        uses_request_lengths = cutlass.const_expr(
            self.request_lengths is not None
            or (self.cfg.inline_balanced and self.schedule_meta is not None)
        )
        scans_rows = cutlass.const_expr(
            not uses_request_lengths
            and self.cfg.contiguous_kv
            and (self.cfg.banked_candidates or cute.rank(self.schedule_meta.shape) == 1)
        )
        return uses_request_lengths, scans_rows

    @cute.jit
    def _num_tile_stages(
        self,
        q: Int32,
        stage_multiple: Constexpr[int] = 1,
        *,
        tile_in_bounds: Constexpr[bool] = False,
    ) -> Int32:
        units = Int32(0)
        token_units = self.cfg.mma_m * self.cfg.blocks_per_unit
        uses_request_lengths, scans_rows = self._stage_sources()
        groups_from_rows = cutlass.const_expr(
            stage_multiple > 1 and scans_rows and not self.cfg.packed_kv_origin
        )
        rows = self.context_lens.shape[0]
        aligned_rows = cutlass.const_expr(
            scans_rows and isinstance(rows, int) and rows % self.cfg.tile_q == 0
        )
        if cutlass.const_expr(tile_in_bounds):
            valid = cutlass.Boolean(True)
        elif cutlass.const_expr(aligned_rows and not self.cfg.packed_kv_origin):
            bound = cutlass.min(self.num_tiles, rows // self.cfg.tile_q)
            valid = cutlass.Uint32(q) < cutlass.Uint32(bound)
        else:
            valid = (q >= 0) & (q < self.num_tiles)
        if cutlass.const_expr(tile_in_bounds) or valid:
            if cutlass.const_expr(uses_request_lengths):
                lengths = (
                    self.schedule_meta
                    if cutlass.const_expr(self.request_lengths is None)
                    else self.request_lengths
                )
                end = live_tile_end(
                    lengths,
                    q,
                    self.num_tiles,
                    self.cfg.tile_q,
                    self.cfg.next_n,
                )
                units = end // token_units + Int32(end % token_units != 0)
            elif cutlass.const_expr(scans_rows):
                # Banked metadata has rank-two boundaries but per-row ends.
                # Every tile covers the maximum of its rows' live ranges.
                end = self._tile_row_end(q, aligned_rows=aligned_rows)
                units = self._round_stages(
                    end,
                    token_units,
                    stage_multiple if cutlass.const_expr(groups_from_rows) else 1,
                )
                if cutlass.const_expr(self.cfg.packed_kv_origin):
                    units -= packed_tile_origin(self.kv_starts, q, self.cfg)
            else:
                units = self._round_stages(Int32(self.context_lens[q]), token_units)
        if cutlass.const_expr(stage_multiple > 1 and not groups_from_rows):
            units = cute.ceil_div(units, stage_multiple) * stage_multiple
        return units

    @cute.jit
    def _num_stages(self, q: Int32) -> Int32:
        return self._num_tile_stages(q)

    @cute.jit
    def _num_units(self, q: Int32) -> Int32:
        stages = self._num_stages(q)
        return self._work_units(stages)

    @consumer_work(returns=(live_stage,))
    @cute.jit
    def stage_is_live(self, stage_info: StageInfo, *, stage: Constexpr[int]):
        _, begin, end = stage_info.work_tile.tile_idx
        return Int32(begin) + Int32(stage_info.loop_offset) + stage < Int32(end)

    @cute.jit
    def _unit_tokens(self):
        if cutlass.const_expr(self.kv_per_work_item is None):
            return self.cfg.unroll_tokens
        return self.kv_per_work_item

    @cute.jit
    def _unit_stages(self):
        return self._unit_tokens() // self.cfg.tile_kv

    @cute.jit
    def _work_units(self, stages: Int32) -> Int32:
        if cutlass.const_expr(self.split_work_unit is not None):
            unit = self.split_work_unit
            return (stages + unit.divisor - 1) // unit
        stride = self._unit_stages()
        if cutlass.const_expr(self.cfg.runtime_work_units):
            return (stages + stride - 1) >> decode_work_unit_shift(stride)
        return (stages + stride - 1) // stride

    @cute.jit
    def _work_tile(self, q: Int32, begin: Int32, end: Int32, valid) -> WorkTileInfo:
        # Scheduler cursors and split boundaries are tile-relative. All tasks
        # use pool coordinates for their stage bounds and published keys.
        if cutlass.const_expr(self.cfg.packed_kv_origin):
            if valid & (q >= 0) & (q < self.num_tiles):
                origin = packed_tile_origin(self.kv_starts, q, self.cfg)
                begin += origin
                end += origin
        return WorkTileInfo((q, begin, end), valid)

    @cute.jit
    def _publish(
        self, q: Int32, begin: Int32, end: Int32, valid, stage_end=None
    ) -> WorkTileInfo:
        stages_per_unit = self._unit_stages()
        if cutlass.const_expr(self._can_split_balanced_item()):
            self.cursor[3] = end
        if cutlass.const_expr(
            self._can_split_balanced_item() and stage_end is not None
        ):
            if self.balanced_item_units > 0:
                end = cutlass.min(end, begin + self.balanced_item_units)
                stage_end = cutlass.min(stage_end, end * stages_per_unit)
        # Keep scheduler cursors in work units. Tasks see both bounds in KV stages.
        self.cursor[0] = q
        self.cursor[1] = begin
        self.cursor[2] = end
        stage_begin = begin * stages_per_unit
        if cutlass.const_expr(not self.cfg.skips_work_item_tail or stage_end is None):
            stage_end = end * stages_per_unit
        return self._work_tile(q, stage_begin, stage_end, valid)

    def _balanced_query_stride(self):
        if self.cfg.sched != "balanced" or self.schedule_meta is None:
            return 1
        if self.cfg.inline_balanced:
            if cute.rank(self.schedule_meta.shape) == 2:
                return cute.ceil_div(self.cfg.next_n, self.cfg.tile_q)
            return 1
        return max(1, self.schedule_meta.shape[1] - 10)

    def _can_split_balanced_item(self):
        cfg = self.cfg
        if not cfg.runtime_work_units or self.schedule_meta is None:
            return False
        if not cfg.inline_balanced:
            return True
        # A runtime request extent can admit mixed work units. A static
        # single-request layout needs the extra cursor only for multiple tiles.
        requests = self.schedule_meta.shape[0]
        return (
            not isinstance(requests, int)
            or requests > 1
            or (self._balanced_query_stride() == 1 and cfg.next_n > cfg.tile_q)
        )

    @cute.jit
    def _generic_item(self, q: Int32, pair_begin: Int32) -> WorkTileInfo:
        stages = self._num_stages(q)
        num_pairs = self._work_units(stages)
        # Zero-length tiles have no work; never step past this CTA's end.
        while (
            ((num_pairs == 0) | (pair_begin >= num_pairs))
            & (q < self.num_tiles)
            & ((q < self.end_q) | ((q == self.end_q) & (pair_begin < self.end_pair)))
        ):
            q = q + self._balanced_query_stride()
            pair_begin = Int32(0)
            stages = self._num_stages(q)
            num_pairs = self._work_units(stages)
        if cutlass.const_expr(self._balanced_query_stride() > 1):
            valid = (q < self.num_tiles) & (
                (q < self.end_q) | ((q == self.end_q) & (pair_begin < self.end_pair))
            )
        else:
            valid = (q != self.end_q) | (pair_begin != self.end_pair)
        pair_end = num_pairs
        if cutlass.const_expr(self.cfg.sched == "balanced"):
            if q == self.end_q:
                pair_end = cutlass.min(pair_end, self.end_pair)
        if cutlass.const_expr(self.cfg.kv_splits > 1):
            active = cutlass.max(
                cutlass.min(num_pairs, Int32(self.cfg.kv_splits)), Int32(1)
            )
            split_idx = (pair_begin * active) // cutlass.max(num_pairs, Int32(1))
            pair_end = cutlass.min(
                cute.ceil_div((split_idx + 1) * num_pairs, active), num_pairs
            )
        stages_per_unit = self._unit_stages()
        stage_end = cutlass.min(pair_end * stages_per_unit, stages)
        if cutlass.const_expr(self.guarantees_nonempty_items(self.cfg)):
            valid = (
                valid
                & (pair_begin < pair_end)
                & (pair_begin * stages_per_unit < stage_end)
            )
        return self._publish(
            q,
            pair_begin,
            pair_end,
            valid,
            stage_end,
        )

    @cute.jit
    def _clc_coords(self, i: Int32, valid):
        """Item of unit id ``i`` (CLC: the launched or claimed CTA id; the
        generic grid-stride walk: ``cta + k * grid``), Q-descending unless
        ``cfg.reverse_q`` is off.

        CLC hands out not-yet-launched ids in ascending launch order, so id
        ``i`` takes the item ``i`` places from the top. split_kv > 1
        rasterizes K first: q = T-1 - i // S, split = i % S, over the static
        queue's pair partition, T the active tile count (``end_q``): ids past
        T * S are padding and end the CTA's loop (later ids are larger).
        Splits past the tile's active count are empty items (begin == end ==
        num_pairs; their counts are already cleared).
        """
        split_kv = Int32(self.cfg.kv_splits)
        valid = valid & (i < self.end_q * split_kv)
        q = i // split_kv
        if cutlass.const_expr(self.cfg.reverse_q):
            q = self.end_q - Int32(1) - i // split_kv
        # A padding row's context length can floor to -1 units; the claim
        # hooks need every item to carry n >= 0 (n == 0: claim in the prologue).
        stages = cutlass.max(self._num_stages(q), Int32(0))
        num_pairs = self._work_units(stages)
        begin = Int32(0)
        end = num_pairs
        if cutlass.const_expr(self.cfg.kv_splits == 2):
            middle = (num_pairs + 1) // 2
            second = (i & Int32(1)) != 0
            begin = Int32(second) * middle
            end = middle + Int32(second) * (num_pairs - middle)
        elif cutlass.const_expr(self.cfg.kv_splits > 2):
            split = i % split_kv
            active = cutlass.max(cutlass.min(num_pairs, split_kv), Int32(1))
            begin = num_pairs
            end = num_pairs
            if split < active:
                begin, end = _split_work_range(num_pairs, split, active)
                end = cutlass.min(end, num_pairs)
        stage_end = cutlass.max(
            cutlass.min(end * self._unit_stages(), stages),
            begin * self._unit_stages(),
        )
        return q, begin, end, valid & (q >= 0), stage_end

    @cute.jit
    def _clc_item(self, i: Int32, valid) -> WorkTileInfo:
        q, begin, end, ok, stage_end = self._clc_coords(i, valid)
        return self._publish(q, begin, end, ok, stage_end)

    @cute.jit
    def _cluster_stage_limit(self, q0: Int32, cluster_size: Int32) -> Int32:
        """Maximum stage-unroll-aligned KV stages across ``[q0, q0 + cluster_size)``.

        Uses a loop-free warp reduction over the runtime cluster's rows so ptxas
        keeps cached math weights in uniform registers without an inner loop
        backedge in the work-queue advance.
        """
        token_units = self.cfg.mma_m * self.cfg.blocks_per_unit
        _, scans_rows = self._stage_sources()
        if cutlass.const_expr(scans_rows and not self.cfg.packed_kv_origin):
            lane = Int32(cute.arch.lane_idx())
            first = cute.arch.make_warp_uniform(q0 * Int32(self.cfg.tile_q))
            cluster_rows = cluster_size * Int32(self.cfg.tile_q)
            rows = Int32(self.context_lens.shape[0])
            live_end = cutlass.min(rows, self.num_tiles * Int32(self.cfg.tile_q))
            chunks = cutlass.const_expr(
                (self.cfg.cluster_q * self.cfg.tile_q + WARP_SIZE - 1) // WARP_SIZE
            )
            value = Int32(0)
            for chunk in cutlass.range_constexpr(chunks):
                row_off = Int32(chunk * WARP_SIZE) + lane
                row = first + row_off
                if (row_off < cluster_rows) & (row < live_end):
                    value = cutlass.max(value, Int32(self.context_lens[row]))
            end = cute.arch.warp_redux_sync(value, "max")
            return self._round_stages(
                end,
                token_units,
                self.cfg.stage_unroll,
            )
        limit = Int32(0)
        for r in cutlass.range_constexpr(self.cfg.cluster_q):
            if Int32(r) < cluster_size:
                limit = cutlass.max(
                    limit, self._num_tile_stages(q0 + Int32(r), self.cfg.stage_unroll)
                )
        return limit

    @cute.jit
    def _cluster_item(
        self, tile: Int32, *, first_item: Constexpr[bool]
    ) -> WorkTileInfo:
        """Query-cluster item for contiguous query tiles ``[q0, q0 + cluster_size)``.

        All CTAs compute the same cluster validity and take
        ``max_{r in [0, cluster_size)} stages(q0 + r)`` so every CTA joins
        every cluster KV multicast handshake in lockstep. On an odd/partial
        tail tile or unequal causal partner lengths, shorter/padding CTAs
        (``q >= num_tiles`` or shorter context) execute the same multicast
        stages while their per-row ``[row_start, row_end)`` bounds mask
        out-of-range keys and suppress publication.
        """
        rank = cute.arch.block_idx_in_cluster()
        cluster_size = cute.arch.cluster_size()
        q0 = tile - rank
        stride = Int32(cute.arch.grid_dim()[0])
        if cutlass.const_expr(first_item):
            if cutlass.const_expr(self.cfg.reverse_q):
                if q0 < self.num_tiles:
                    q0 = q0 + ((self.num_tiles - Int32(1) - q0) // stride) * stride
                else:
                    q0 = Int32(-1)
        else:
            q0 = q0 - stride if cutlass.const_expr(self.cfg.reverse_q) else q0 + stride
        cluster_valid = self._tile_in_grid(q0)
        limit = Int32(0)
        if cluster_valid:
            limit = self._cluster_stage_limit(q0, cluster_size)
        q = q0 + rank
        self.cursor[0] = q
        return self._work_tile(q, Int32(0), limit, cluster_valid)

    def _uses_query_stride(self) -> bool:
        cfg = self.cfg
        return (cfg.epi_wg_kv == 1 or cfg.banked_candidates) and not (
            (cfg.banked_candidates or cfg.has_store_wg) and cfg.kv_splits > 1
        )

    @cute.jit
    def _query_tile_item(
        self,
        tile: Int32,
        begin=None,
        limit=None,
        *,
        first_item: Constexpr[bool] = False,
    ) -> WorkTileInfo:
        """Grid-stride item that owns a whole query tile."""
        if cutlass.const_expr(begin is None):
            begin = Int32(0)
        uses_base_stages = cutlass.const_expr(
            type(self)._num_stages is AttnScoreWorkQueue._num_stages
        )
        if cutlass.const_expr(first_item and uses_base_stages):
            # Grid-stride launches min(num_tiles, num_sms) CTAs, so every
            # launched CTA starts at a tile in [0, num_tiles).
            valid = cutlass.Boolean(True)
        else:
            valid = self._tile_in_grid(tile)
        if cutlass.const_expr(limit is None):
            if cutlass.const_expr(uses_base_stages):
                limit = Int32(0)
                if cutlass.const_expr(first_item) or valid:
                    limit = self._num_tile_stages(
                        tile, self.cfg.stage_unroll, tile_in_bounds=True
                    )
            else:
                stages = self._num_stages(tile)
                limit = (
                    cute.ceil_div(stages, self.cfg.stage_unroll) * self.cfg.stage_unroll
                )
        end = limit
        if cutlass.const_expr(self.cfg.global_pooled):
            end = cutlass.min(limit, begin + self._unit_stages())
        self.cursor[0] = tile
        if cutlass.const_expr(self.cfg.global_pooled):
            self.cursor[1] = end
            self.cursor[2] = limit
        return self._work_tile(tile, begin, end, valid)

    @cute.jit
    def _stride_item(self, u: Int32) -> WorkTileInfo:
        """Grid-stride item at physical ordinal ``u``; invalid past ``T * S``."""
        q, begin, end, ok, stage_end = self._clc_coords(u, cutlass.Boolean(True))
        # SASS: the skip-loop backedge demotes cached weights out of URs.
        # Banked empty items have no KV domain and publish no live-bank count.
        if cutlass.const_expr(not self.cfg.banked_candidates):
            stride = Int32(cute.arch.grid_dim()[0])
            while ok & (begin >= end):
                u = u + stride
                q, begin, end, ok, stage_end = self._clc_coords(
                    u, cutlass.Boolean(True)
                )
        return self._publish(q, begin, end, ok, stage_end)

    @cute.jit
    def _stride_unit(self, q: Int32, begin: Int32) -> Int32:
        """Unit id of the item ``(q, begin)`` under the grid-stride map (the
        split index as the store side derives it from ``begin``)."""
        split_kv = Int32(self.cfg.kv_splits)
        tile_ord = q
        if cutlass.const_expr(self.cfg.reverse_q):
            tile_ord = self.end_q - Int32(1) - q
        split = Int32(0)
        if cutlass.const_expr(self.cfg.kv_splits > 1):
            num_pairs = cutlass.max(self._num_units(q), Int32(1))
            active = cutlass.max(cutlass.min(num_pairs, split_kv), Int32(1))
            split = (begin * active) // num_pairs
        return tile_ord * split_kv + split

    # -- CLC claims (load task) ---------------------------------------------

    # -- CLC exchange (load warp only) --------------------------------------

    @cute.jit
    def _clc_cluster_coords(self, cta_base: Int32, is_valid):
        """Map a cluster's first CTA id ``cta_base`` to this CTA's tile and cluster stage limit.

        Uses runtime ``cute.arch.cluster_size()`` so coexisting preferred (4x1/8x1)
        and fallback (2x1) clusters partition ``[0, grid_x)`` bijectively under
        both forward and reverse Q traversal. In-grid padding clusters
        (``q0 >= num_tiles``) keep ``ok = is_valid`` with ``stage_end = 0`` so
        ``clc_claim_empty_at`` immediately advances to the next CLC claim rather
        than exiting early while valid clusters remain in the queue.
        """
        rank = cute.arch.block_idx_in_cluster()
        cluster_size = cute.arch.cluster_size()
        grid_x = Int32(cute.arch.grid_dim()[0])
        q0 = (
            grid_x - cta_base - cluster_size
            if cutlass.const_expr(self.cfg.reverse_q)
            else cta_base
        )
        in_range = is_valid & (q0 >= Int32(0)) & (q0 < self.num_tiles)
        stage_end = Int32(0)
        if in_range:
            stage_end = self._cluster_stage_limit(q0, cluster_size)
        return q0 + rank, Int32(0), is_valid, stage_end

    @cute.jit
    def _clc_step(self, issue, harvest) -> None:
        """Load warp. ``issue``: acquire the claim pipeline's slot, arm its
        full barrier (16 B) and send ``try_cancel`` into it. ``harvest``:
        wait for the response, release the slot, map the item, acquire ring
        stage (item + 1) % R, store the entry (each lane the same words, so
        its later ``arrive.expect_tx`` on a KV / Q full barrier releases
        them) and commit the stage. The pipeline states are derived from the
        claim count and item index, so the register state is updated
        branch-free: the tracer cannot carry register-array writes out of a
        branch."""
        count = self.ring_state[1]
        if issue:
            # Claim ``count``: producer side of the one-stage claim pipeline
            # (wait for the slot, arm its full barrier with 16 B, query).
            pst = pipeline.PipelineState(
                1, Int32(0), Int32(0), Int32(1) ^ (count & Int32(1))
            )
            issue_clc_claim(
                self.claim_pipeline,
                pst,
                self.clc_slot,
                clustered=cutlass.const_expr(self.cfg.cluster_q > 1),
            )
        h = Int32(0)
        if issue:
            h = Int32(1)
        count = count + h
        if harvest:
            # Consumer side of the claim pipeline for claim ``count - 1``.
            cst = pipeline.PipelineState(
                1, Int32(0), Int32(0), (count - Int32(1)) & Int32(1)
            )
            self.claim_pipeline.consumer_wait(cst)
            # Complete the response load before returning its slot to the producer.
            if cutlass.const_expr(self.cfg.cluster_q > 1):
                m_idx, _, _, is_valid = self._decode_clc_response(self.clc_slot)
            else:
                response = prims.load_ext(
                    self.clc_slot,
                    dtype=cutlass.Int128,
                    order=prims.MemOrder.ACQUIRE,
                    scope=prims.MemScope.CTA,
                )
                m_idx = prims.clusterlaunchcontrol_query_cancel(
                    prims.ClusterLaunchControlQueryType.GET_FIRST_CTA_ID_X, response
                )
                is_valid = prims.clusterlaunchcontrol_query_cancel(
                    prims.ClusterLaunchControlQueryType.IS_CANCELED, response
                )
            self.claim_pipeline.consumer_release(cst)
            if cutlass.const_expr(self.cfg.cluster_q > 1):
                q, begin, ok, stage_end = self._clc_cluster_coords(m_idx, is_valid)
            else:
                q, begin, _, ok, stage_end = self._clc_coords(m_idx, is_valid)
            okw = Int32(0)
            if ok:
                okw = Int32(1)
            # Producer side of the ring pipeline. The readers' consumer state
            # starts at stage 0 for their first advance (to item 1), so the
            # entry written during item k (for item k + 1) goes to stage
            # k % R, round k // R; the acquire waits until every reader
            # released the entry that last lived there.
            k = self.ring_state[0]
            stage = k % Int32(self.cfg.clc_stages)
            rst = pipeline.PipelineState(
                self.cfg.clc_stages,
                Int32(0),
                stage,
                Int32(1) ^ ((k // Int32(self.cfg.clc_stages)) & Int32(1)),
            )
            self.ring_pipeline.producer_acquire(rst)
            e = stage * Int32(4)
            self.clc_ring[e] = q
            self.clc_ring[e + Int32(1)] = begin
            self.clc_ring[e + Int32(2)] = stage_end
            self.clc_ring[e + Int32(3)] = okw
            self.ring_pipeline.producer_commit(rst)
        self.ring_state[1] = count

    @cute.jit
    def clc_issue_at(self, stage_info: StageInfo) -> None:
        """Load warp, the item's last KV iteration, before its KV acquires:
        issue the claim for the next item."""
        del stage_info
        self._clc_step(cutlass.Boolean(True), cutlass.Boolean(False))

    @cute.jit
    def clc_harvest_at(self, stage_info: StageInfo) -> None:
        """Load warp, the item's last KV iteration, after its KV loads were
        issued: harvest the claim (the response has had the iteration's
        loads to land) and publish the next item."""
        del stage_info
        self._clc_step(cutlass.Boolean(False), cutlass.Boolean(True))

    @cute.jit
    def clc_claim_empty_at(self, stage_info: StageInfo) -> None:
        """Load warp, item prologue (before the Q acquire): an item without a
        KV unit claims and harvests the next one here."""
        tile = stage_info.work_tile.tile_idx
        empty = Int32(tile[2]) <= Int32(tile[1])
        self._clc_step(empty, empty)

    def _task_local_range_end(self) -> bool:
        """Load the range end per task after the register split to avoid
        keeping it live across the register reallocation and spilling it."""
        return self.cfg.task_range_local

    @cute.jit
    def _resolve_inline_raster_item(self):
        cfg = self.cfg
        if cutlass.const_expr(not cfg.runtime_work_units):
            raise TacticRejected("inline raster requires runtime work units")
        stride = self._balanced_query_stride()
        cta = Int32(cute.arch.block_idx()[0])
        requests = self.schedule_meta.shape[0]
        # Every CTA in a group takes the same request cut and owns one query
        # tile along that span. Adjacent CTAs then fetch the same KV pages.
        (
            request,
            begin,
            _,
            context,
            end_request,
            self.end_pair,
            self.balanced_item_units,
        ) = warp_balanced_range(
            self.schedule_meta,
            self.num_tiles // stride,
            cta // stride,
            tile_capacity=requests if isinstance(requests, int) else None,
            num_ctas=self.schedule_ctas // stride,
            tile_q=cfg.next_n,
            work_item_tokens=self._unit_tokens(),
            min_work_item_tokens=cfg.stage_unroll * cfg.tile_kv,
            next_n=cfg.next_n,
            runtime_work_units=cfg.runtime_work_units,
            tile_kv=cfg.tile_kv,
        )
        lane = cta % stride
        self.end_q = end_request * stride + lane
        item = self._generic_item(request * stride + lane, begin)
        return self._cache_first_item(item), context

    @cute.jit
    def _inline_tile_range(self, tile_capacity: Constexpr[int | None]):
        cfg = self.cfg
        return warp_balanced_range(
            self.schedule_meta,
            self.num_tiles,
            Int32(cute.arch.block_idx()[0]),
            tile_capacity=tile_capacity,
            num_ctas=self.schedule_ctas,
            tile_q=cfg.tile_q,
            work_item_tokens=self._unit_tokens(),
            min_work_item_tokens=cfg.stage_unroll * cfg.tile_kv,
            next_n=cfg.next_n,
            runtime_work_units=cfg.runtime_work_units,
            tile_kv=cfg.tile_kv,
        )

    @cute.jit
    def resolve_inline_first_item(self):
        if cutlass.const_expr(self._balanced_query_stride() > 1):
            return self._resolve_inline_raster_item()
        cfg = self.cfg
        requests = self.schedule_meta.shape[0]
        if cutlass.const_expr(isinstance(requests, int)):
            tile_capacity = cutlass.const_expr(
                requests * cute.ceil_div(cfg.next_n, cfg.tile_q)
            )
            cut = self._inline_tile_range(tile_capacity)
        else:
            cut = self._inline_tile_range(None)
        (
            q,
            begin,
            end,
            context,
            self.end_q,
            self.end_pair,
            self.balanced_item_units,
        ) = cut
        stages = context // cfg.tile_kv + Int32(context % cfg.tile_kv != 0)
        item = self._publish(
            q,
            begin,
            end,
            begin < end,
            cutlass.min(end * self._unit_stages(), stages),
        )
        return self._cache_first_item(item), context

    @cute.jit
    def resolve_first_item(self) -> WorkTileInfo:
        """Load warp, after upstream readiness and before the common init fence."""
        cta = Int32(cute.arch.block_idx()[0])
        self.end_q = Int32(self.schedule_meta[(cta + 1, 0)])
        self.end_pair = Int32(self.schedule_meta[(cta + 1, 1)])
        if cutlass.const_expr(self._can_split_balanced_item()):
            self.balanced_item_units = Int32(self.schedule_meta[(cta, 7)]) >> 1
        if cutlass.const_expr(self._balanced_query_stride() > 1):
            self.end_q = Int32(self.schedule_meta[(cta, 8)])
            self.end_pair = Int32(self.schedule_meta[(cta, 9)])
            item = self._generic_item(
                Int32(self.schedule_meta[(cta, 4)]),
                Int32(self.schedule_meta[(cta, 5)]),
            )
        elif cutlass.const_expr(self.schedule_meta.shape[1] == 8):
            q = Int32(self.schedule_meta[(cta, 4)])
            begin = Int32(self.schedule_meta[(cta, 5)])
            end = Int32(self.schedule_meta[(cta, 2)])
            stage_end = Int32(self.schedule_meta[(cta, 6)])
            valid = ((Int32(self.schedule_meta[(cta, 7)]) & Int32(1)) != Int32(0)) & (
                begin * self._unit_stages() < stage_end
            )
            item = self._publish(q, begin, end, valid, stage_end)
        else:
            item = self._generic_item(
                Int32(self.schedule_meta[(cta, 0)]),
                Int32(self.schedule_meta[(cta, 1)]),
            )
        return self._cache_first_item(item)

    @cute.jit
    def _cache_first_item(self, item: WorkTileInfo) -> WorkTileInfo:
        with cute.arch.elect_one():
            # The load warp's first-item consume XORs against this word.
            # Keep it equal to the first tile index.
            self.clc_ring[0] = Int32(item.tile_idx[0])
            self.clc_ring[1] = self.cursor[1]
            if cutlass.const_expr(self._can_split_balanced_item()):
                self.clc_ring[2] = self.cursor[3]
            else:
                self.clc_ring[2] = self.cursor[2]
            self.clc_ring[3] = Int32(item.is_valid_tile)
            self.clc_ring[4] = self.end_q
            self.clc_ring[5] = self.end_pair
            # SASS reads the unit end and clipped stage end in two LDS.128s.
            self.clc_ring[6] = Int32(item.tile_idx[2])
            self.clc_ring[7] = self.balanced_item_units
        return item

    # Prepared-range queues supply the sample traversal.
    def _first_sample_item(self, cta: Int32) -> WorkTileInfo:
        raise NotImplementedError

    def _next_sample_item(self, q: Int32) -> WorkTileInfo:
        raise NotImplementedError

    @cute.jit
    def _raster_tile(self, col, valid) -> WorkTileInfo:
        cta = cute.arch.block_idx()[0]
        q = Int32(self.schedule_meta[(cta, col)])
        begin = Int32(self.schedule_meta[(cta, col + 1)])
        end = Int32(self.schedule_meta[(cta, col + 2)])
        live = Int32(0)
        valid = valid & (q >= 0)
        if valid:
            # Replans change live windows, never the owner of a header. Even
            # a fully clipped piece runs its prologue and publishes zero.
            lane = cute.arch.lane_idx()
            row = q * self.cfg.tile_q + lane
            limit = Int32(0)
            if cutlass.const_expr(self.cfg.tile_q < WARP_SIZE):
                # Lanes past a short tile would read the next tile's rows.
                if lane < self.cfg.tile_q:
                    limit = Int32(self.context_lens[row])
            for i in cutlass.range_constexpr(self.cfg.tile_q // WARP_SIZE):
                limit = cutlass.max(limit, self.context_lens[row + i * WARP_SIZE])
            live = self._round_stages(
                cute.arch.warp_redux_sync(limit, "max"), self.cfg.tile_kv
            )
            if self.schedule_meta[(cta + 1, 0)] != q:
                end = live
            end = cutlass.max(begin, cutlass.min(end, live))
        # TS carries three coordinates. Bias both bounds alike so the loop
        # length stays end - begin and every role sees the same live extent.
        bias = live << 16
        return self._work_tile(q, bias + begin, bias + end, valid)

    @cute.jit
    def initial_work_tile_info(self) -> WorkTileInfo:
        if cutlass.const_expr(self.cfg.banked_raster):
            self.cursor[0] = Int32(0)
            return self._raster_tile(0, cutlass.Boolean(True))
        cta = Int32(cute.arch.block_idx()[0])
        if cutlass.const_expr(self.cfg.cta_shards is not None):
            q = cta // self.cfg.cta_shards
            shard = cta % self.cfg.cta_shards
            stages = self._num_stages(q)
            width = stages // self.cfg.cta_shards
            extra = stages % self.cfg.cta_shards
            begin = shard * width + cutlass.min(shard, extra)
            end = begin + width + Int32(shard < extra)
            item = self._publish(q, begin, end, begin < end)
        elif cutlass.const_expr(self.cfg.clc_queue):
            # Item index (ring entry j is written at item j - 1) and claim count.
            self.ring_state[0] = Int32(0)
            self.ring_state[1] = Int32(0)
            if cutlass.const_expr(self.cfg.cluster_q > 1):
                cta_base = cta - cute.arch.block_idx_in_cluster()
                q, begin, ok, stage_end = self._clc_cluster_coords(
                    cta_base, cutlass.Boolean(True)
                )
                self.cursor[0] = q
                item = self._work_tile(q, begin, stage_end, ok)
            else:
                item = self._clc_item(cta, cutlass.Boolean(True))
        elif cutlass.const_expr(
            self.cfg.sched == "balanced" or self.schedule_meta is None
        ):
            self.end_q = Int32(self.clc_ring[4])
            self.end_pair = Int32(self.clc_ring[5])
            if cutlass.const_expr(self._can_split_balanced_item()):
                self.balanced_item_units = Int32(self.clc_ring[7])
            item = self._publish(
                Int32(self.clc_ring[0]),
                Int32(self.clc_ring[1]),
                Int32(self.clc_ring[2]),
                Int32(self.clc_ring[3]) != Int32(0),
                Int32(self.clc_ring[6]),
            )
        elif cutlass.const_expr(self.cfg.prepared_sample_ranges):
            item = self._first_sample_item(cta)
        elif cutlass.const_expr(self.cfg.sched == "grid_stride"):
            if cutlass.const_expr(self.cfg.cluster_q > 1):
                item = self._cluster_item(cta, first_item=True)
            else:
                if cutlass.const_expr(
                    self.cfg.banked_candidates and self.cfg.kv_splits > 1
                ):
                    self.ring_state[0] = cta
                if cutlass.const_expr(self._uses_query_stride()):
                    tile = (
                        self.num_tiles - 1 - cta
                        if cutlass.const_expr(self.cfg.reverse_q)
                        else cta
                    )
                    if cutlass.const_expr(
                        self.cfg.banked_candidates
                        and getattr(self.cfg, "rescale_q", False)
                        and self.cfg.queries_per_epi_wg > 1
                        and self.cfg.sched_reverse_q is None
                    ):
                        # SASS: grid stride assigns long causal tiles to the
                        # same CTAs each wave. Mirror only the first wave,
                        # keeping the original cursor for all later tiles.
                        first = self.num_tiles - Int32(cute.arch.grid_dim()[0]) + cta
                        item = self._query_tile_item(first, first_item=True)
                        self.cursor[0] = tile
                    else:
                        item = self._query_tile_item(tile, first_item=True)
                else:
                    item = self._stride_item(cta)
        return item

    @consumer_work(
        work_attrs=WorkAttr.AUXILIARY, returns=("work_tile", "skip_work_tile")
    )
    @cute.jit
    def init_work_tile(self, stage_info: StageInfo):
        del stage_info
        return self.initial_work_tile_info(), cutlass.Boolean(False)

    @cute.jit
    def _get_and_advance_work_tile_impl(self, stage_info: StageInfo) -> WorkTileInfo:
        if cutlass.const_expr(self.cfg.banked_raster):
            slots = self.schedule_meta.shape[1] // 4
            if cutlass.const_expr(slots == 2):
                # A constant column reads the slot with one 128-bit global load; a
                # runtime column takes three scalar loads in every role.
                first = self.cursor[0] == 0
                self.cursor[0] = Int32(1)
                return self._raster_tile(4, first)
            # Visit the CTA's later pieces in order. A past-the-end cursor
            # rereads the last slot as an invalid tile.
            slot = self.cursor[0] + Int32(1)
            self.cursor[0] = slot
            return self._raster_tile(
                4 * cutlass.min(slot, Int32(slots - 1)), slot < Int32(slots)
            )
        q = self.cursor[0]
        item = WorkTileInfo((q, Int32(0), Int32(0)), cutlass.Boolean(False))
        if cutlass.const_expr(self.cfg.cta_shards is not None):
            return item
        if cutlass.const_expr(self.cfg.clc_queue):
            # Next item: the entry the load warp wrote during this item j
            # (ring stage j % R, round j // R) before a KV / Q barrier this
            # task also waited on, so the consumer wait completes at once;
            # the release returns the stage to the load warp.
            j = self.ring_state[0]
            self.ring_state[0] = j + Int32(1)
            stage = j % Int32(self.cfg.clc_stages)
            cst = pipeline.PipelineState(
                self.cfg.clc_stages,
                Int32(0),
                stage,
                (j // Int32(self.cfg.clc_stages)) & Int32(1),
            )
            # The entry is committed before a KV / Q barrier this task has
            # already passed, so this wait completes at once; it stays so
            # that a missing entry is a hang (detectable), not a silent
            # re-execution of the stale entry in the slot.
            self.ring_pipeline.consumer_wait(cst)
            e = stage * Int32(4)
            # Acquire loads finish before the release permits a ring-slot overwrite.
            entry = prims.load_ext(
                self.clc_ring.iterator + e,
                dtype=Int32,
                count=4,
                order=prims.MemOrder.ACQUIRE,
                scope=prims.MemScope.CTA,
            )
            if cutlass.const_expr(self.cfg.cluster_q > 1):
                self.cursor[0] = entry[0]
                item = self._work_tile(
                    entry[0], entry[1], entry[2], entry[3] != Int32(0)
                )
            else:
                item = self._publish(
                    entry[0],
                    entry[1],
                    self._work_units(entry[2]),
                    entry[3] != Int32(0),
                    entry[2],
                )
            self.ring_pipeline.consumer_release(cst)
        elif cutlass.const_expr(self.cfg.sched == "balanced"):
            begin = self.cursor[2]
            done = (q == self.end_q) & (begin == self.end_pair)
            if cutlass.const_expr(self._balanced_query_stride() > 1):
                if cutlass.const_expr(self._can_split_balanced_item()):
                    done = (q > self.end_q) | (
                        (q == self.end_q) & (begin >= self.end_pair)
                    )
                else:
                    done = q >= self.end_q
            if done:
                item = self._publish(q, begin, begin, cutlass.Boolean(False), Int32(0))
            else:
                continue_row = cutlass.Boolean(False)
                if cutlass.const_expr(self._can_split_balanced_item()):
                    # The unclipped item end already accounts for the CTA cut.
                    continue_row = begin < self.cursor[3]
                if not continue_row:
                    q = q + self._balanced_query_stride()
                    begin = Int32(0)
                if (q == self.end_q) & (begin == self.end_pair):
                    item = self._publish(
                        q, begin, begin, cutlass.Boolean(False), Int32(0)
                    )
                else:
                    item = self._generic_item(q, begin)
        elif cutlass.const_expr(self.cfg.prepared_sample_ranges):
            item = self._next_sample_item(q)
        elif cutlass.const_expr(self.cfg.sched == "grid_stride"):
            if cutlass.const_expr(self.cfg.cluster_q > 1):
                item = self._cluster_item(q, first_item=False)
            elif cutlass.const_expr(self._uses_query_stride()):
                stride = Int32(cute.arch.grid_dim()[0])
                next_q = (
                    q - stride if cutlass.const_expr(self.cfg.reverse_q) else q + stride
                )
                if cutlass.const_expr(self.cfg.global_pooled):
                    begin, limit = self.cursor[1], self.cursor[2]
                    if begin < limit:
                        item = self._query_tile_item(q, begin, limit)
                    else:
                        item = self._query_tile_item(next_q)
                else:
                    item = self._query_tile_item(next_q)
            else:
                if cutlass.const_expr(self.cfg.banked_candidates):
                    u = self.ring_state[0] + Int32(cute.arch.grid_dim()[0])
                    self.ring_state[0] = u
                else:
                    u = self._stride_unit(q, self.cursor[1]) + Int32(
                        cute.arch.grid_dim()[0]
                    )
                item = self._stride_item(u)
        return item
