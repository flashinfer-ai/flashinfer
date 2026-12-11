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

"""GMEM outputs: candidate publication and counts."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    producer_work,
)

from .attn_score_config import (
    AttnScoreConfig,
)
from .attn_score_math import (
    fp32_to_i32_bits,
    i32_bits_to_fp32,
    make_warp_uniform_i64,
    selective_score_f32,
)
from .attn_score_utils import (
    _epi_wg_q,
    _store_pair_if,
    _store_u64_if,
    _warp_ballot_rank,
)
from .gmem_meta_resources import packed_tile_origin
from .smem_out_resources import ThrowawayOutLayout, WarpStagingBuffers
from .tmem_acc_resources import (
    _drain_rows,
    relu_kv_block_base,
)

_STORE_WARP_STRIPED_CURSORS = 4


def _shared_row_base(cfg):
    # SASS: four cached row addresses are spill-free; eight spill two 64-bit addresses.
    max_cached_row_addresses = 4
    return not cfg.has_store_wg and cfg.queries_per_epi_wg > max_cached_row_addresses


@cute.jit
def _publish_warp_ranked(
    base,
    score,
    threshold,
    active,
    index,
    cursor,
    span,
    skip_popc: Constexpr[bool],
    slot_offset_fits_u32: Constexpr[bool],
):
    """Append selected records at their warp ballot ranks and return the count."""
    hit = (active != 0) & (score >= threshold)
    mask = cute.arch.vote_ballot_sync(hit)
    result = cursor
    if cutlass.const_expr(not skip_popc) or mask != 0:
        if cutlass.const_expr(skip_popc):
            rank, count = _warp_ballot_rank(mask)
        else:
            rank = cute.arch.popc(mask & cute.arch.lanemask_lt())
        slot = cursor + Int32(rank)
        if cutlass.const_expr(slot_offset_fits_u32):
            # Four or more banks share the int32 row capacity. A stored
            # slot therefore fits in a uint32 byte offset at 8 bytes per record.
            offset = cutlass.Uint32(slot) << 3
        else:
            offset = cutlass.Uint64(cutlass.Uint32(slot)) * 8
        _store_pair_if(
            hit & (slot < span),
            cutlass.Uint64(base) + cutlass.Uint64(offset),
            index,
            fp32_to_i32_bits(score),
        )
        if cutlass.const_expr(skip_popc):
            result = cursor + count
        else:
            result = cursor + Int32(cute.arch.popc(mask))
    return result


@dataclass(kw_only=True)
class GmemThrowawayOutResource(MemoryResource):
    """Packed candidates and per-segment counts (terminal node).

    Banked candidates use an int64 ``[rows, 8 + 4 * selector_kv_parts * span]`` arena.
    Each logical split owns four header words and four banks of ``span``
    packed records; one split leaves the other four headers zero. The caller
    initializes the int32 row count before K2. An overflowing bank adds its
    cursor minus 2**24 so selection sends the row to recovery.

    The generic variant reproduces the store warpgroup's per-segment append
    order: within each four-token vector the even KV block precedes the odd
    one. The query-group variant uses a math-warp ballot per KV block.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Stable issuing lane for deferred bulk reservations.
    bulk_issuer: Any = None
    # Per-row cursors, halves and pending offsets, local to each task.
    bulk_state: Any = None
    # Maximum candidate records in one output row.
    capacity: Any = None
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # Live KV ends for per-row candidate bounds.
    context_lens: Any = None
    # Per-query publication cursors for the active work item.
    cursors: Any = None
    # Per-row candidate counts; global publication uses pooled cursor column one.
    index_counts: Any = None
    # Physical work ordinal for the active query tile and KV split.
    item: Any = None
    # Runtime split quantum in stages.
    split_work_unit: Any = None
    # Sampler thresholds and recovery policy for each query row.
    policy_values: Any = None
    # Task-local packed-candidate row addresses.
    row_addr: Any = None
    # Task-local final live KV position for each query row.
    row_end: Any = None
    # Nonzero when a live row in this drain has dense ballots.
    row_pair_dense: Any = None
    # Task-local first live KV position for each query row.
    row_start: Any = None
    # Task-local admission threshold for each query row.
    row_thr: Any = None
    # Maximum records in each publication segment.
    seg_cap: Any = None
    # Double-buffered bulk publication state for the global arena.
    staging: Constexpr[Any] = None
    # Query-tile request indices and causal bounds.
    tile_meta: Any = None
    # Packed candidate record arena and bank headers.
    values: Any = None

    def __init__(
        self,
        cfg,
        values,
        index_counts,
        tile_meta,
        policy_values,
        context_lens,
        capacity=None,
        seg_cap=None,
        publish_allocation=None,
        split_work_unit=None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.capacity = capacity
        self.seg_cap = seg_cap
        self.cfg = cfg
        self.split_work_unit = split_work_unit
        self.values = values
        self.index_counts = index_counts
        self.tile_meta = tile_meta
        self.policy_values = policy_values
        self.context_lens = context_lens
        self.staging = (
            WarpStagingBuffers(cfg, publish_allocation)
            if cfg.global_pooled and not cfg.publish_pipeline and not cfg.buffered_store
            else None
        )
        groups = cfg.num_q_groups if cfg.has_store_wg else cfg.queries_per_epi_wg
        rmem = cutlass.AddressSpace.rmem
        if cfg.global_pooled:
            self.bulk_issuer = cutlass.Array(cutlass.Boolean, 1, space=rmem)
            self.bulk_state = cutlass.Array(Int32, 5 * groups, space=rmem)
        address_groups = 1 if _shared_row_base(cfg) else groups
        self.row_addr = cutlass.Array(Int64, address_groups, space=rmem)
        self.row_start = cutlass.Array(Int32, groups, space=rmem)
        self.row_end = cutlass.Array(Int32, groups, space=rmem)
        self.row_thr = cutlass.Array(Float32, groups, space=rmem)
        if cfg.can_pair_banked_appends and cfg.skip_popc:
            self.row_pair_dense = cutlass.Array(Uint32, 1, space=rmem)
        # One private cursor per query-row group: each store writer owns one
        # count segment of a row per split (its cursor is that segment's
        # count, the publication ABI's index_counts entry).
        self.cursors = cutlass.Array(Int32, groups, space=rmem)
        # item[0]: out_row_base, item[1]: q_valid, item[2]: split_idx,
        # item[3]: causal_base
        self.item = cutlass.Array(Int32, 4, space=rmem)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_store_state(self, stage_info: StageInfo) -> None:
        pass

    @cute.jit
    def _begin_bulk(self, stage_info):
        self.bulk_issuer[0] = prims.elect_sync()
        groups = self.cfg.num_q_groups
        for i in cutlass.range_constexpr(5 * groups):
            self.bulk_state[i] = Int32(0)

    @cute.jit
    def _append_bulk(
        self, stage_info, group: Constexpr[int], row, local_row, hit, index, score
    ):
        mask = Int32(0)
        if cutlass.const_expr(self.cfg.skip_popc):
            mask = cute.arch.vote_ballot_sync(hit)
        if cutlass.const_expr(not self.cfg.skip_popc) or mask != 0:
            cursor = self.bulk_state[5 * group]
            half = self.bulk_state[5 * group + 1]
            pending_count = self.bulk_state[5 * group + 2]
            pending_half = self.bulk_state[5 * group + 3]
            if cutlass.const_expr(self.cfg.skip_popc):
                rank, count = _warp_ballot_rank(mask)
            else:
                mask = cute.arch.vote_ballot_sync(hit)
                rank = Int32(cute.arch.popc(mask & cute.arch.lanemask_lt()))
                count = Int32(cute.arch.popc(mask))
            for part in cutlass.range_constexpr(
                (WARP_SIZE + self.staging.capacity - 1) // self.staging.capacity
            ):
                first = Int32(part * self.staging.capacity)
                n = min(max(count - first, 0), Int32(self.staging.capacity))
                if n > 0:
                    if cursor + n > self.staging.capacity:
                        self.staging._store_pending(
                            stage_info,
                            self.values,
                            self.index_counts,
                            row,
                            local_row,
                            self.capacity,
                            self.bulk_issuer[0],
                            pending_count,
                            pending_half,
                            self.bulk_state[5 * group + 4],
                        )
                        pending_count = cursor
                        pending_half = half
                        half ^= Int32(1)
                        cursor = Int32(0)
                        if self.bulk_issuer[0]:
                            self.bulk_state[5 * group + 4] = cute.arch.atomic_add(
                                (self.index_counts.iterator + row * 2 + 1).llvm_ptr,
                                pending_count,
                                sem="relaxed",
                                scope="gpu",
                            )
                        prims.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.sync_warp()
                    slot = cursor + rank - first
                    if hit & (rank >= first) & (rank < first + n):
                        pointer = self.staging._slice(stage_info, local_row, half)
                        pointer += slot * Int32(ThrowawayOutLayout.record_words)
                        pointer.store(Int32(index))
                        (pointer + 1).store(fp32_to_i32_bits(score))
                    cursor += n
                    cute.arch.sync_warp()
            self.bulk_state[5 * group] = cursor
            self.bulk_state[5 * group + 1] = half
            self.bulk_state[5 * group + 2] = pending_count
            self.bulk_state[5 * group + 3] = pending_half

    @cute.jit
    def _finish_bulk(self, stage_info, group: Constexpr[int], row, local_row):
        self.staging.finish(
            stage_info,
            self.values,
            self.index_counts,
            row,
            local_row,
            self.capacity,
            self.bulk_issuer[0],
            self.bulk_state[5 * group],
            self.bulk_state[5 * group + 1],
            self.bulk_state[5 * group + 2],
            self.bulk_state[5 * group + 3],
            self.bulk_state[5 * group + 4],
        )

    # -- generic store-warp publication ------------------------------------

    @cute.jit
    def initialize_empty_headers(self, q: Int32, units: Int32) -> None:
        """One tile owner publishes the segments skipped by the scheduler."""
        cfg = self.cfg
        if cutlass.const_expr(cfg.global_pooled):
            return
        active = cutlass.min(units, Int32(cfg.kv_splits))
        if cutlass.const_expr(
            cfg.sched == "grid_stride"
            and (cfg.epi_wg_kv == 1 or cfg.banked_candidates)
            and not ((cfg.banked_candidates or cfg.has_store_wg) and cfg.kv_splits > 1)
        ):
            active = cutlass.min(units, Int32(1))
        if active < cfg.kv_splits:
            if cutlass.const_expr(
                cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
            ):
                base = q * Int32(cfg.tile_q)
                rows = cutlass.min(
                    Int32(cfg.tile_q), Int32(self.tile_meta.shape[0]) - base
                )
            else:
                base = Int32(self.tile_meta[q, 0])
                rows = Int32(self.tile_meta[q, 2])
            headers = cfg.num_count_segments
            if cutlass.const_expr(cfg.banked_candidates):
                headers = 8
            per_split = cfg.num_count_segments // cfg.kv_splits
            for i in cutlass.range(cute.arch.lane_idx(), rows * headers, WARP_SIZE):
                segment = i % headers
                if segment // per_split >= active:
                    row = base + i // headers
                    if cutlass.const_expr(cfg.banked_candidates):
                        self.values[row, segment] = Int64(0)
                    else:
                        self.index_counts[row, segment + 1] = Int32(0)

    @cute.jit
    def _split_for_item(self, q: Int32, stage_begin: Int32, end: Int32) -> Int32:
        if cutlass.const_expr(self.cfg.packed_kv_origin):
            origin = packed_tile_origin(self.tile_meta, q, self.cfg)
            stage_begin -= origin
            end -= origin * self.cfg.tile_kv
        if cutlass.const_expr(
            self.cfg.kv_splits == 2
            and self.cfg.banked_candidates
            and self.cfg.sched in ("grid_stride", "clc")
        ):
            # A nonempty split item starts at zero or at the aligned midpoint.
            return Int32(stage_begin != 0)
        unit = self.split_work_unit
        stages = cute.ceil_div(end, self.cfg.tile_kv)
        units = (stages + unit.divisor - 1) // unit
        active = cutlass.min(units, Int32(self.cfg.kv_splits))
        return ((stage_begin // unit) * active) // cutlass.max(units, Int32(1))

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_item(self, stage_info: StageInfo) -> None:
        cfg = self.cfg
        if cutlass.const_expr(cfg.global_pooled):
            self._begin_bulk(stage_info)
        tile = stage_info.work_tile.tile_idx
        q = Int32(tile[0])
        store_warp = cute.arch.make_warp_uniform(
            cute.arch.warp_idx() % WARPS_PER_WARPGROUP
        )
        if cutlass.const_expr(
            cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
        ):
            out_row_base = q * Int32(cfg.tile_q)
            q_valid = cutlass.min(
                Int32(cfg.tile_q), Int32(self.tile_meta.shape[0]) - out_row_base
            )
            causal_base = Int32(0)
        else:
            out_row_base = Int32(self.tile_meta[(q, 0)])
            q_valid = Int32(self.tile_meta[(q, 2)])
            causal_base = Int32(self.tile_meta[(q, 3)])
        split_idx = Int32(0)
        if cutlass.const_expr(cfg.kv_splits > 1):
            end = Int32(0)
            if cutlass.const_expr(
                cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
            ):
                for r in cutlass.range_constexpr(cfg.tile_q):
                    if r < q_valid:
                        end = cutlass.max(
                            end, Int32(self.context_lens[out_row_base + r])
                        )
            else:
                end = Int32(self.context_lens[q])
            split_idx = self._split_for_item(q, Int32(tile[1]), end)
        self.item[0] = out_row_base
        self.item[1] = q_valid
        self.item[2] = split_idx
        self.item[3] = causal_base
        logits_addr = make_warp_uniform_i64(self.values.iterator.toint())
        logits_stride = make_warp_uniform_i64(self.values.layout.stride[0])
        for g in cutlass.range_constexpr(cfg.num_q_groups):
            row = store_warp + g * self.cfg.num_store_warps
            self.row_addr[g] = Int64(0)
            self.row_start[g] = Int32(0)
            self.row_end[g] = Int32(0)
            self.row_thr[g] = Float32(0.0)
            if row < q_valid:
                out_row = out_row_base + row
                self.row_addr[g] = logits_addr + Int64(
                    cutlass.Uint64(cutlass.Uint32(out_row))
                    * cutlass.Uint64(logits_stride)
                ) * Int64(8)
                if cutlass.const_expr(
                    cfg.count_segment_span == 1 and cfg.kv_splits > 1
                ):
                    # This lane's segment is fixed for the item: fold its
                    # base into the row address (see _publish_pair).
                    segment = split_idx * Int32(WARP_SIZE) + cute.arch.lane_idx()
                    self.row_addr[g] = self.row_addr[g] + Int64(
                        segment * self.seg_cap
                    ) * Int64(8)
                if cutlass.const_expr(
                    cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
                ):
                    self.row_start[g] = Int32(self.tile_meta[out_row])
                    self.row_end[g] = Int32(self.context_lens[out_row])
                elif cutlass.const_expr(cfg.causal_bounds):
                    self.row_end[g] = causal_base + row + 1
                else:
                    self.row_start[g] = Int32(self.tile_meta[(q, 4 + row)])
                    self.row_end[g] = Int32(self.tile_meta[(q, 4 + cfg.tile_q + row)])
                if cutlass.const_expr(cfg.banked_candidates):
                    self.row_thr[g] = Float32(self.policy_values[out_row])
                else:
                    self.row_thr[g] = i32_bits_to_fp32(self.policy_values[out_row])
            self.cursors[g] = Int32(0)

    @cute.jit
    def _selected(self, valid, base, start, end, thr, score, fast: Constexpr[bool]):
        # The score plane supplies bit-preserving FP32 values.
        if cutlass.const_expr(fast):
            selected = score >= thr
        else:
            selected = valid & (base < end) & (score >= thr)
            if cutlass.const_expr(not self.cfg.causal_bounds):
                selected = selected & (base >= start)
        return selected

    @cute.jit
    def _packed(self, score, logical):
        return (
            cutlass.Uint64(cutlass.Uint32(fp32_to_i32_bits(score))) << 32
        ) | cutlass.Uint64(cutlass.Uint32(logical))

    @cute.jit
    def _append_lane(
        self,
        addr,
        sel_0,
        sel_1,
        base_0,
        base_1,
        cursor,
        segment,
        s0,
        s1,
        checked: Constexpr[bool] = True,
    ):
        seg_cap = self.seg_cap
        seg_begin = segment * seg_cap
        seg_end = seg_begin + seg_cap
        slot_0 = seg_begin + cursor
        cursor_1 = cursor + Int32(sel_0)
        slot_1 = seg_begin + cursor_1
        ok_0 = sel_0
        ok_1 = sel_1
        if cutlass.const_expr(checked):
            ok_0 = sel_0 & (slot_0 < seg_end)
            ok_1 = sel_1 & (slot_1 < seg_end)
        _store_pair_if(
            ok_0, addr + Int64(slot_0) * Int64(8), base_0, fp32_to_i32_bits(s0)
        )
        _store_pair_if(
            ok_1, addr + Int64(slot_1) * Int64(8), base_1, fp32_to_i32_bits(s1)
        )
        return cursor_1 + Int32(sel_1)

    @cute.jit
    def _append_warp(self, addr, sel_0, sel_1, base_0, base_1, cursor, segment, s0, s1):
        result = cursor
        if cutlass.const_expr(self.cfg.skip_popc):
            mask_0 = cute.arch.vote_ballot_sync(sel_0)
            mask_1 = cute.arch.vote_ballot_sync(sel_1)
            seg_begin = segment * self.seg_cap
            seg_end = seg_begin + self.seg_cap
            if mask_0 != 0:
                rank, count = _warp_ballot_rank(mask_0)
                slot = seg_begin + result + rank
                _store_u64_if(
                    sel_0 & (slot < seg_end),
                    addr + Int64(slot) * 8,
                    self._packed(s0, base_0),
                )
                result += count
            if mask_1 != 0:
                rank, count = _warp_ballot_rank(mask_1)
                slot = seg_begin + result + rank
                _store_u64_if(
                    sel_1 & (slot < seg_end),
                    addr + Int64(slot) * 8,
                    self._packed(s1, base_1),
                )
                result += count
        else:
            mask_0 = cute.arch.vote_ballot_sync(sel_0)
            mask_1 = cute.arch.vote_ballot_sync(sel_1)
            lane_mask = (
                cutlass.Uint32(1) << cutlass.Uint32(cute.arch.lane_idx())
            ) - cutlass.Uint32(1)
            seg_cap = self.seg_cap
            seg_begin = segment * seg_cap
            seg_end = (segment + 1) * seg_cap
            slot_0 = seg_begin + cursor + Int32(cute.arch.popc(mask_0 & lane_mask))
            cursor_1 = cursor + Int32(cute.arch.popc(mask_0))
            slot_1 = seg_begin + cursor_1 + Int32(cute.arch.popc(mask_1 & lane_mask))
            _store_u64_if(
                sel_0 & (slot_0 < seg_end),
                addr + Int64(slot_0) * Int64(8),
                self._packed(s0, base_0),
            )
            _store_u64_if(
                sel_1 & (slot_1 < seg_end),
                addr + Int64(slot_1) * Int64(8),
                self._packed(s1, base_1),
            )
            result = cursor_1 + Int32(cute.arch.popc(mask_1))
        return result

    @producer_work
    @cute.jit
    def publish_group(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        even,
        odd,
        block: Constexpr[int] = 0,
    ) -> None:
        cfg = self.cfg
        pair = Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
        if cutlass.const_expr(cfg.packed_kv_origin):
            # The first 128-key block of a packed tile can be odd in the pool.
            self._publish_group(
                stage_info,
                pair * cfg.blocks_per_unit + 2 * block,
                group,
                even,
                odd,
                False,
                block_index=True,
            )
            return
        pair = pair * cfg.blocks_per_unit // 2 + block
        if cutlass.const_expr(
            cfg.causal_bounds and cfg.tile_q % cfg.num_store_warps == 0
        ):
            # Full tiles whose pair ends before the first row's causal end
            # carry no row or bound predicates (the hand-scheduled peel).
            full = (self.item[1] == Int32(cfg.tile_q)) & (
                (pair + 1) * Int32(self.cfg.kv_pair_tokens) <= self.item[3] + 1
            )
            if full:
                self._publish_group(stage_info, pair, group, even, odd, True)
            else:
                self._publish_group(stage_info, pair, group, even, odd, False)
        else:
            self._publish_group(stage_info, pair, group, even, odd, False)

    @cute.jit
    def _publish_row(
        self,
        g: Constexpr[int],
        valid,
        addr,
        start,
        end,
        thr,
        even,
        odd,
        base_0,
        base_1,
        fast: Constexpr[bool],
        checked: Constexpr[bool],
    ) -> None:
        """Row ``g``'s 8 candidates of a pair (split_kv > 1, per-lane
        segments: one cursor, segment base in ``addr``)."""
        for v in cutlass.range_constexpr(4):
            s0 = even[v]
            s1 = odd[v]
            sel_0 = self._selected(valid, base_0 + v, start, end, thr, s0, fast)
            sel_1 = self._selected(valid, base_1 + v, start, end, thr, s1, fast)
            self.cursors[g] = self._append_lane(
                addr,
                sel_0,
                sel_1,
                base_0 + v,
                base_1 + v,
                self.cursors[g],
                Int32(0),
                s0,
                s1,
                checked,
            )

    @producer_work
    @cute.jit
    def publish_single_pair(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        pair: Constexpr[int],
        even,
        odd,
        has_odd: Constexpr[bool] = True,
    ) -> None:
        unit = Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
        self._publish_group(
            stage_info,
            unit * self.cfg.blocks_per_unit + 2 * pair,
            group,
            even,
            odd,
            False,
            has_odd=has_odd,
            block_index=True,
        )

    @cute.jit
    def _publish_group(
        self,
        stage_info,
        pair,
        g: Constexpr[int],
        even,
        odd,
        fast: Constexpr[bool],
        has_odd: Constexpr[bool] = True,
        block_index: Constexpr[bool] = False,
    ) -> None:
        cfg = self.cfg
        store_warp = cute.arch.make_warp_uniform(
            cute.arch.warp_idx() % WARPS_PER_WARPGROUP
        )
        lane = cute.arch.lane_idx()
        q_valid = self.item[1]
        split_idx = self.item[2]
        base_0 = (
            pair * Int32(self.cfg.mma_m if block_index else self.cfg.kv_pair_tokens)
            + lane * 4
        )
        base_1 = base_0 + Int32(self.cfg.mma_m)
        valid = (store_warp + g * self.cfg.num_store_warps) < q_valid
        addr = self.row_addr[g]
        start = self.row_start[g]
        end = self.row_end[g]
        thr = self.row_thr[g]
        if cutlass.const_expr(cfg.global_pooled):
            local_row = store_warp + g * cfg.num_store_warps
            for v in cutlass.range_constexpr(4):
                s0, s1 = even[v], odd[v]
                self._append_bulk(
                    stage_info,
                    g,
                    self.item[0] + local_row,
                    local_row,
                    self._selected(valid, base_0 + v, start, end, thr, s0, fast),
                    base_0 + v,
                    s0,
                )
                self._append_bulk(
                    stage_info,
                    g,
                    self.item[0] + local_row,
                    local_row,
                    self._selected(
                        valid & has_odd, base_1 + v, start, end, thr, s1, fast
                    ),
                    base_1 + v,
                    s1,
                )
            return
        if cutlass.const_expr(
            cfg.count_segment_span == 1 and cfg.kv_splits > 1 and has_odd
        ):
            # With room for all 8 candidates, none can overflow the
            # segment: skip the per-candidate bound checks.
            room = self.seg_cap - Int32(8)
            if self.cursors[g] <= room:
                self._publish_row(
                    g,
                    valid,
                    addr,
                    start,
                    end,
                    thr,
                    even,
                    odd,
                    base_0,
                    base_1,
                    fast,
                    False,
                )
            else:
                self._publish_row(
                    g,
                    valid,
                    addr,
                    start,
                    end,
                    thr,
                    even,
                    odd,
                    base_0,
                    base_1,
                    fast,
                    True,
                )
        else:
            for v in cutlass.range_constexpr(4):
                s0 = even[v]
                s1 = odd[v]
                sel_0 = self._selected(valid, base_0 + v, start, end, thr, s0, fast)
                sel_1 = self._selected(
                    valid & has_odd, base_1 + v, start, end, thr, s1, fast
                )
                if cutlass.const_expr(cfg.count_segment_span == 1):
                    # Split > 1: the lane's segment base is folded into
                    # addr by begin_item. Split 1: segment = lane.
                    segment = Int32(0)
                    if cutlass.const_expr(cfg.kv_splits == 1):
                        segment = lane
                    self.cursors[g] = self._append_lane(
                        addr,
                        sel_0,
                        sel_1,
                        base_0 + v,
                        base_1 + v,
                        self.cursors[g],
                        segment,
                        s0,
                        s1,
                    )
                else:
                    cursor = self.cursors[g]
                    segment = split_idx
                    if cutlass.const_expr(cfg.count_segment_span == WARP_SIZE):
                        # Lane modulo four owns the stripe's cursor; every
                        # lane receives it before the warp-wide reservation.
                        cursor = cute.arch.shuffle_sync(cursor, v)
                        segment = split_idx * Int32(
                            _STORE_WARP_STRIPED_CURSORS
                        ) + Int32(v)
                    updated = self._append_warp(
                        addr,
                        sel_0,
                        sel_1,
                        base_0 + v,
                        base_1 + v,
                        cursor,
                        segment,
                        s0,
                        s1,
                    )
                    if cutlass.const_expr(cfg.count_segment_span == WARP_SIZE):
                        if lane % _STORE_WARP_STRIPED_CURSORS == v:
                            self.cursors[g] = updated
                    else:
                        self.cursors[g] = updated

    @cute.jit
    def _publish_banked_count(self, row, segment, cursor):
        self.values[(row, segment)] = Int64(cursor)
        if cutlass.const_expr(self.cfg.selector_kv_parts == 1):
            self.values[(row, segment + 4)] = Int64(0)
        overflow = cursor > self.seg_cap
        adjustment = cursor - Int32(overflow) * Int32(1 << 24)
        cute.arch.atomic_add(
            (self.index_counts.iterator + row).llvm_ptr,
            adjustment,
            sem="relaxed",
            scope="gpu",
        )

    @producer_work
    @cute.jit
    def publish_counts(self, stage_info: StageInfo) -> None:
        cfg = self.cfg
        store_warp = cute.arch.make_warp_uniform(
            cute.arch.warp_idx() % WARPS_PER_WARPGROUP
        )
        lane = cute.arch.lane_idx()
        out_row_base = self.item[0]
        q_valid = self.item[1]
        split_idx = self.item[2]
        if cutlass.const_expr(cfg.global_pooled):
            for g in cutlass.range_constexpr(cfg.num_q_groups):
                row = store_warp + g * cfg.num_store_warps
                if row < q_valid:
                    self._finish_bulk(stage_info, g, out_row_base + row, row)
            return
        for g in cutlass.range_constexpr(cfg.num_q_groups):
            row = store_warp + g * self.cfg.num_store_warps
            out_row = out_row_base + row
            if cutlass.const_expr(cfg.count_segment_span == 1):
                if (row < q_valid) & (
                    stage_info.work_tile.tile_idx[1] < stage_info.work_tile.tile_idx[2]
                ):
                    if cutlass.const_expr(cfg.kv_splits > 1):
                        self.index_counts[
                            (out_row, split_idx * WARP_SIZE + lane + 1)
                        ] = self.cursors[g]
                    else:
                        self.index_counts[(out_row, lane + 1)] = self.cursors[g]
            else:
                if (row < q_valid) & (
                    stage_info.work_tile.tile_idx[1] < stage_info.work_tile.tile_idx[2]
                ):
                    if cutlass.const_expr(cfg.count_segment_span == WARP_SIZE):
                        if lane < _STORE_WARP_STRIPED_CURSORS:
                            self.index_counts[
                                (
                                    out_row,
                                    split_idx * _STORE_WARP_STRIPED_CURSORS + lane + 1,
                                )
                            ] = self.cursors[g]
                    else:
                        if lane == 0:
                            self.index_counts[(out_row, split_idx + 1)] = self.cursors[
                                g
                            ]

    # -- query-group math-warp publication -----------------------------------------

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_row(self, stage_info: StageInfo) -> None:
        cfg = self.cfg
        q = Int32(stage_info.work_tile.tile_idx[0])
        if cutlass.const_expr(cfg.queries_per_epi_wg == 1 and cfg.kv_splits == 1):
            slot = _epi_wg_q(cfg)
            if cutlass.const_expr(cfg.banked_candidates and cfg.contiguous_kv):
                row = q * Int32(cfg.tile_q) + slot
                active = row < self.tile_meta.shape[0]
                self.row_start[0] = Int32(0)
                self.row_end[0] = Int32(0)
                if active:
                    self.row_start[0] = Int32(self.tile_meta[row])
                    self.row_end[0] = Int32(self.context_lens[row])
            else:
                active = slot < Int32(self.tile_meta[(q, 2)])
                row = Int32(self.tile_meta[(q, 0)]) + slot
                self.row_start[0] = Int32(self.tile_meta[(q, Int32(4) + slot)])
                self.row_end[0] = Int32(
                    self.tile_meta[(q, Int32(4 + cfg.tile_q) + slot)]
                )
            threshold = Float32(float("inf"))
            if active:
                if cutlass.const_expr(cfg.banked_candidates):
                    threshold = Float32(self.policy_values[row])
                else:
                    threshold = i32_bits_to_fp32(self.policy_values[row])
            self.row_thr[0] = threshold
            span = self.seg_cap
            segment = cute.arch.make_warp_uniform(
                cute.arch.warp_idx() % WARPS_PER_WARPGROUP
            )
            if cutlass.const_expr(cfg.banked_candidates and cfg.epi_wg_kv > 1):
                stream = (
                    cute.arch.make_warp_uniform(
                        cute.arch.warp_idx() // WARPS_PER_WARPGROUP
                    )
                    % cfg.epi_wg_kv
                )
                segment += stream * Int32(WARPS_PER_WARPGROUP)
            bank_offset = Int64(segment * span)
            if cutlass.const_expr(cfg.banked_candidates):
                bank_offset += Int64(8)
            output_row = row
            self.row_addr[0] = make_warp_uniform_i64(
                Int64(self.values.iterator.toint())
                + (
                    Int64(output_row) * Int64(self.values.layout.stride[0])
                    + bank_offset
                )
                * Int64(8)
            )
            self.cursors[0] = Int32(0)
            self.item[0] = row
            self.item[1] = Int32(active)
        else:
            slot = _epi_wg_q(cfg) * Int32(cfg.queries_per_epi_wg)
            if cutlass.const_expr(cfg.banked_candidates and cfg.contiguous_kv):
                base = q * Int32(cfg.tile_q)
                self.item[0] = base + slot
                self.item[1] = cutlass.min(
                    Int32(cfg.tile_q), Int32(self.tile_meta.shape[0]) - base
                )
            else:
                self.item[0] = Int32(self.tile_meta[(q, 0)]) + slot
                self.item[1] = Int32(self.tile_meta[(q, 2)])
            self.item[2] = slot
            split = Int32(0)
            if cutlass.const_expr(cfg.banked_candidates and cfg.kv_splits > 1):
                end = Int32(0)
                if cutlass.const_expr(cfg.contiguous_kv):
                    for r in cutlass.range_constexpr(cfg.tile_q):
                        row = q * Int32(cfg.tile_q) + Int32(r)
                        if row < self.context_lens.shape[0]:
                            end = cutlass.max(end, Int32(self.context_lens[row]))
                else:
                    end = Int32(self.context_lens[q])
                if stage_info.work_tile.tile_idx[1] < stage_info.work_tile.tile_idx[2]:
                    split = self._split_for_item(
                        q, Int32(stage_info.work_tile.tile_idx[1]), end
                    )
            if cutlass.const_expr(cfg.kv_splits > 1 and not cfg.banked_candidates):
                split = self._split_for_item(
                    q,
                    Int32(stage_info.work_tile.tile_idx[1]),
                    Int32(self.context_lens[q]),
                )
            self.item[3] = split
            span = self.seg_cap
            segment = cute.arch.make_warp_uniform(
                cute.arch.warp_idx() % WARPS_PER_WARPGROUP
            )
            if cutlass.const_expr(cfg.banked_candidates and cfg.epi_wg_kv > 1):
                stream = (
                    cute.arch.make_warp_uniform(
                        cute.arch.warp_idx() // WARPS_PER_WARPGROUP
                    )
                    % cfg.epi_wg_kv
                )
                segment += stream * Int32(WARPS_PER_WARPGROUP)
            if cutlass.const_expr(not cfg.banked_candidates or cfg.kv_splits > 1):
                segment += split * Int32(WARPS_PER_WARPGROUP)
            bank_offset = Int64(segment * span)
            if cutlass.const_expr(cfg.banked_candidates):
                bank_offset += Int64(8)
            if cutlass.const_expr(_shared_row_base(cfg)):
                self.row_addr[0] = make_warp_uniform_i64(
                    Int64(self.values.iterator.toint())
                    + (
                        Int64(self.item[0]) * Int64(self.values.layout.stride[0])
                        + bank_offset
                    )
                    * Int64(8)
                )
            for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                local_row = slot + Int32(g)
                row = self.item[0] + Int32(g)
                if cutlass.const_expr(cfg.banked_candidates and cfg.contiguous_kv):
                    self.row_start[g] = Int32(0)
                    self.row_end[g] = Int32(0)
                    if local_row < self.item[1]:
                        self.row_start[g] = Int32(self.tile_meta[row])
                        self.row_end[g] = Int32(self.context_lens[row])
                else:
                    self.row_start[g] = Int32(self.tile_meta[(q, Int32(4) + local_row)])
                    self.row_end[g] = Int32(
                        self.tile_meta[(q, Int32(4 + cfg.tile_q) + local_row)]
                    )
                threshold = Float32(float("inf"))
                if local_row < self.item[1]:
                    if cutlass.const_expr(cfg.banked_candidates):
                        threshold = Float32(self.policy_values[row])
                    else:
                        threshold = i32_bits_to_fp32(self.policy_values[row])
                self.row_thr[g] = threshold
                if cutlass.const_expr(not _shared_row_base(cfg)):
                    self.row_addr[g] = make_warp_uniform_i64(
                        Int64(self.values.iterator.toint())
                        + (
                            Int64(row) * Int64(self.values.layout.stride[0])
                            + bank_offset
                        )
                        * Int64(8)
                    )
                self.cursors[g] = Int32(0)

            if cutlass.const_expr(cfg.can_pair_banked_appends and cfg.skip_popc):
                # The arena includes headroom for uneven bank occupancy.
                # The shortest nonempty row controls the warp's append policy.
                sparse_keys = Int64(self.capacity) * cfg.bank_append_keys_per_slot
                dense = cutlass.Boolean(False)
                for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                    row_keys = self.row_end[g] - self.row_start[g]
                    dense |= (
                        (slot + Int32(g) < self.item[1])
                        & (row_keys > 0)
                        & (Int64(row_keys) < sparse_keys)
                    )
                self.row_pair_dense[0] = Uint32(dense)

    @producer_work
    @cute.jit
    def reduce_publish(
        self,
        stage_info: StageInfo,
        *,
        acc_lanes: Int32,
        scale: Float32,
        weights,
        sub: Constexpr[int] = 0,
    ) -> None:
        self._reduce_block(stage_info, acc_lanes, scale, weights, sub, None, 0)

    @producer_work
    @cute.jit
    def reduce_publish_fragment(
        self,
        stage_info: StageInfo,
        *,
        fragment,
        scales,
        weights,
        sub: Constexpr[int] = 0,
        local: Constexpr[int] = 0,
    ) -> None:
        """Eager drain: publish block ``sub`` from block ``local`` of the stage
        fragment. ``scales`` is the load ring's block scale, or the stage's
        MMA-owned scale vector."""
        scale = scales
        if cutlass.const_expr(self.cfg.k_scale_load_role != "load"):
            scale = scales[local]
        self._reduce_block(
            stage_info,
            Int32(0),
            scale,
            weights,
            sub,
            fragment,
            local * self.cfg.eager_block_values,
        )

    @cute.jit
    def _reduce_block(
        self,
        stage_info: StageInfo,
        acc_lanes,
        scale,
        weights,
        sub: Constexpr[int],
        fragment,
        base: Constexpr[int],
    ) -> None:
        cfg = self.cfg

        relu_base = relu_kv_block_base(cfg, stage_info)
        pair_rows = cfg.bank_append_pair_rows
        if cutlass.const_expr(cfg.can_pair_banked_appends and cfg.skip_popc):
            scores = cute.make_rmem_tensor(pair_rows, Float32)

            def emit_pair(query, score):
                scores[query % pair_rows] = score
                if cutlass.const_expr(query % pair_rows == pair_rows - 1):
                    self._publish_row_pair(
                        stage_info, scores, sub, query + 1 - pair_rows
                    )

            _drain_rows(
                cfg,
                acc_lanes,
                scale,
                weights,
                emit_pair,
                fragment,
                base,
                key_slot=sub // cfg.epi_wg_kv,
                relu_block_base=relu_base,
            )
            return

        def emit(query, score):
            if cutlass.const_expr(not cfg.banked_candidates):
                score = selective_score_f32(score)
            self._publish_row_block(stage_info, score, sub, query)

        _drain_rows(
            cfg,
            acc_lanes,
            scale,
            weights,
            emit,
            fragment,
            base,
            key_slot=sub // cfg.epi_wg_kv,
            relu_block_base=relu_base,
        )

    @cute.jit
    def _row_block_key(self, stage_info: StageInfo, sub: Constexpr[int]):
        # Blocks past the item's last are padding of the final group: kv_pos
        # is beyond every row end, so they never publish.
        return (
            (
                Int32(self.cfg.blocks_per_unit)
                * (
                    Int32(stage_info.work_tile.tile_idx[1])
                    + Int32(stage_info.loop_offset)
                )
                + Int32(sub)
            )
            * Int32(self.cfg.mma_m)
            + (cute.arch.warp_idx() % WARPS_PER_WARPGROUP) * WARP_SIZE
            + cute.arch.lane_idx()
        )

    @cute.jit
    def _publish_row_pair(
        self,
        stage_info: StageInfo,
        scores,
        sub: Constexpr[int],
        first: Constexpr[int] = 0,
    ):
        kv_pos = self._row_block_key(stage_info, sub)
        pair_rows = self.cfg.bank_append_pair_rows
        hits = cute.make_rmem_tensor(pair_rows, cutlass.Boolean)
        masks = cute.make_rmem_tensor(pair_rows, Uint32)
        active_masks = self.row_pair_dense[0]
        for i in cutlass.range_constexpr(pair_rows):
            row = first + i
            score = Float32(scores[i])
            active = (kv_pos >= self.row_start[row]) & (kv_pos < self.row_end[row])
            if cutlass.const_expr(not self.cfg.contiguous_kv):
                active &= self.item[2] + Int32(row) < self.item[1]
            hit = active & (score >= self.row_thr[row])
            hits[i] = hit
            mask = Uint32(cute.arch.vote_ballot_sync(hit))
            masks[i] = mask
            active_masks |= mask
        # SASS can skip every rank/count chain and predicated store with one warp branch.
        if active_masks != Uint32(0):
            lanes = cute.arch.lanemask_lt()
            for i in cutlass.range_constexpr(pair_rows):
                row = first + i
                hit, mask, score = hits[i], masks[i], Float32(scores[i])
                cursor = self.cursors[row]
                slot = cursor + Int32(cute.arch.popc(mask & lanes))
                if cutlass.const_expr(_shared_row_base(self.cfg)):
                    row_addr = self.row_addr[0] + Int64(row) * Int64(
                        self.values.layout.stride[0]
                    ) * Int64(8)
                else:
                    row_addr = self.row_addr[row]
                _store_pair_if(
                    hit & (slot < self.seg_cap),
                    cutlass.Uint64(row_addr) + cutlass.Uint64(Uint32(slot)) * 8,
                    kv_pos,
                    fp32_to_i32_bits(score),
                )
                self.cursors[row] = cursor + Int32(cute.arch.popc(mask))

    @cute.jit
    def _publish_row_block(
        self, stage_info: StageInfo, score, sub: Constexpr[int], group: Constexpr[int]
    ) -> None:
        span = self.seg_cap
        kv_pos = self._row_block_key(stage_info, sub)
        if cutlass.const_expr(
            self.cfg.queries_per_epi_wg == 1 and self.cfg.kv_splits == 1
        ):
            active = (kv_pos >= self.row_start[group]) & (kv_pos < self.row_end[group])
        else:
            active = (
                (self.item[2] + Int32(group) < self.item[1])
                & (kv_pos >= self.row_start[group])
                & (kv_pos < self.row_end[group])
            )
        if cutlass.const_expr(_shared_row_base(self.cfg)):
            row_addr = self.row_addr[0] + Int64(group) * Int64(
                self.values.layout.stride[0]
            ) * Int64(8)
        else:
            row_addr = self.row_addr[group]
        self.cursors[group] = _publish_warp_ranked(
            row_addr,
            score,
            self.row_thr[group],
            Int32(active),
            kv_pos,
            self.cursors[group],
            span,
            self.cfg.skip_popc,
            self.cfg.banked_candidates
            and self.cfg.contiguous_kv
            and self.cfg.num_count_segments >= 4,
        )

    @producer_work
    @cute.jit
    def publish_row_count(self, stage_info: StageInfo) -> None:
        # A raw count above span is an overflow; PackedTopK flags it.
        if cutlass.const_expr(
            self.cfg.queries_per_epi_wg == 1 and self.cfg.kv_splits == 1
        ):
            if (self.item[1] != 0) & (cute.arch.lane_idx() == 0):
                segment = cute.arch.make_warp_uniform(
                    cute.arch.warp_idx() % WARPS_PER_WARPGROUP
                )
                if cutlass.const_expr(
                    self.cfg.banked_candidates and self.cfg.epi_wg_kv > 1
                ):
                    stream = (
                        cute.arch.make_warp_uniform(
                            cute.arch.warp_idx() // WARPS_PER_WARPGROUP
                        )
                        % self.cfg.epi_wg_kv
                    )
                    segment += stream * Int32(WARPS_PER_WARPGROUP)
                if cutlass.const_expr(self.cfg.banked_candidates):
                    row = self.item[0]
                    self._publish_banked_count(row, segment, self.cursors[0])
                else:
                    self.index_counts[(self.item[0], segment + 1)] = self.cursors[0]
        else:
            segment = self.item[3] * Int32(
                WARPS_PER_WARPGROUP
            ) + cute.arch.make_warp_uniform(cute.arch.warp_idx() % WARPS_PER_WARPGROUP)
            if cutlass.const_expr(
                self.cfg.banked_candidates and self.cfg.epi_wg_kv > 1
            ):
                stream = (
                    cute.arch.make_warp_uniform(
                        cute.arch.warp_idx() // WARPS_PER_WARPGROUP
                    )
                    % self.cfg.epi_wg_kv
                )
                segment += stream * Int32(WARPS_PER_WARPGROUP)
            for g in cutlass.range_constexpr(self.cfg.queries_per_epi_wg):
                nonempty = (
                    stage_info.work_tile.tile_idx[1] < stage_info.work_tile.tile_idx[2]
                )
                if (
                    nonempty
                    & (self.item[2] + Int32(g) < self.item[1])
                    & (cute.arch.lane_idx() == 0)
                ):
                    if cutlass.const_expr(self.cfg.banked_candidates):
                        row = self.item[0] + Int32(g)
                        self._publish_banked_count(row, segment, self.cursors[g])
                    else:
                        self.index_counts[(self.item[0] + Int32(g), segment + 1)] = (
                            self.cursors[g]
                        )
