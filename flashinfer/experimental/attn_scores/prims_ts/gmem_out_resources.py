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
from cutlass import Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    producer_work,
)

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.half_filter_boundary import (
    filter_boundary,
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
    _raster_stripe,
    _store_pair_if,
    _store_u64_if,
    _warp_ballot_rank,
)
from .gmem_meta_resources import packed_tile_origin
from .smem_misc_resources import AttnScoreWorkQueue
from .smem_out_resources import (
    SmemScoreTransposeResource,
    ThrowawayOutLayout,
    WarpStagingBuffers,
)
from .tmem_acc_resources import (
    _drain_rows,
    relu_kv_block_base,
)

_STORE_WARP_STRIPED_CURSORS = 4


class _InteriorKvPublish(str):
    """Schedule label for publication in a fully valid KV loop interval."""


def _peel_candidate_bounds(cfg: AttnScoreConfig) -> bool:
    return (
        cfg.next_n is None
        and cfg.contiguous_kv
        and not cfg.has_store_wg
        and not cfg.publish_pipeline
        and (
            not cfg.banked_raster or (cfg.raster_direct_publish and cfg.raster_wide_tma)
        )
        and cfg.epi_wg_kv == 1
    )


def _defer_score_round(cfg):
    return (
        cfg.rescale_q
        and _peel_candidate_bounds(cfg)
        and cfg.can_pair_banked_appends
        and cfg.skip_popc
        and cfg.queries_per_epi_wg == cfg.bank_append_pair_rows
    )


def _shared_row_base(cfg):
    # SASS: four cached row addresses are spill-free; eight spill two 64-bit addresses.
    max_cached_row_addresses = 4
    return not cfg.has_store_wg and cfg.queries_per_epi_wg > max_cached_row_addresses


@cute.jit
def _stored_score_bits(score, canonicalize_zero: Constexpr[bool] = False):
    if cutlass.const_expr(canonicalize_zero):
        # Unit-scale negative-weight XOR leaves zero sums as -0.0; adding +0.0
        # only at admitted-candidate stores keeps the drain loop unchanged while
        # matching CuTeDSL +0.0 score bits.
        score = Float32(score) + Float32(0.0)
    return fp32_to_i32_bits(score)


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
    interior: Constexpr[bool] = False,
    uniform_ballot: Constexpr[bool] = False,
    canonicalize_zero: Constexpr[bool] = False,
):
    """Append selected records at their warp ballot ranks and return the count."""
    if cutlass.const_expr(interior):
        hit = score >= threshold
    else:
        hit = (active != 0) & (score >= threshold)
    mask = cute.arch.vote_ballot_sync(hit)
    if cutlass.const_expr(uniform_ballot):
        mask = Uint32(cute.arch.make_warp_uniform(mask))
    result = cursor
    if cutlass.const_expr(not skip_popc) or mask != 0:
        if cutlass.const_expr(skip_popc):
            rank, count = _warp_ballot_rank(mask)
            if cutlass.const_expr(uniform_ballot):
                count = cute.arch.make_warp_uniform(count)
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
            _stored_score_bits(score, canonicalize_zero),
        )
        if cutlass.const_expr(not skip_popc):
            count = Int32(cute.arch.popc(mask))
            if cutlass.const_expr(uniform_ballot):
                count = cute.arch.make_warp_uniform(count)
        result = cursor + count
    return result


@cute.jit
def _load_aligned_pair_at(
    base_addr: Int64,
    index: Int32,
    elem_stride: Constexpr[int],
    dtype: Constexpr,
):
    # SASS: .align emits add-and-mask rounding. The base and element offset are
    # already 8-byte aligned in this path.
    addr = base_addr + Int64(
        cutlass.Uint64(cutlass.Uint32(index))
        * cutlass.Uint64(elem_stride * (dtype.width // 8))
    )
    ptr = cute.make_ptr(dtype, addr, cutlass.AddressSpace.gmem, assumed_align=8)
    return prims.load_ext(ptr, dtype=dtype, count=2)


@cute.jit
def _load_aligned_row_pair(tensor, row):
    return _load_aligned_pair_at(
        Int64(tensor.iterator.toint()), row, 1, tensor.element_type
    )


@dataclass(kw_only=True)
class GmemThrowawayOutResource(MemoryResource):
    """Packed candidates and per-segment counts (terminal node).

    Banked candidates use an int64 ``[rows, header + 4 * selector_kv_parts * span]`` arena.
    Each logical split owns four header words and four banks of ``span``
    packed records; one split leaves the other four headers zero. The caller
    initializes the int32 row count before K2. An overflowing bank adds its
    cursor minus 2**24 so selection sends the row to recovery.

    The generic variant reproduces the store warpgroup's per-segment append
    order: within each four-token vector the even KV block precedes the odd
    one. The query-group variant uses a math-warp ballot per KV block.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Warp-uniform banked candidate row-zero base address for split-free direct math.
    bank_base: Any = None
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
    # Warp-private score transpose for this Q stream.
    exchange: Constexpr[SmemScoreTransposeResource] = None
    # Per-row candidate counts; global publication uses pooled cursor column one.
    index_counts: Any = None
    # Physical work ordinal for the active query tile and KV split.
    item: Any = None
    # Thread-local KV position induction variable for peeled direct drains.
    kv_pos: Any = None
    # Warp-uniform slot-shifted metadata base addresses for split-free direct math.
    meta_bases: Any = None
    # Runtime split quantum in stages.
    split_work_unit: Any = None
    # Sampler thresholds and recovery policy for each query row.
    policy_values: Any = None
    # Two consecutive query pieces per CTA, followed by a sentinel.
    raster: Any = None
    # Exclusive prefix of writer capacities for each nominal query tile.
    segment_offsets: Any = None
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
    # Optional runtime uniform-head multiplier for uniform_query_weight scoring.
    uniform_weight: Any = None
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
        uniform_weight=None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.uniform_weight = uniform_weight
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
        if cfg.uses_raster_exchange:
            groups = 1
        rmem = cutlass.AddressSpace.rmem
        if cfg.global_pooled:
            self.bulk_issuer = cutlass.Array(cutlass.Boolean, 1, space=rmem)
            self.bulk_state = cutlass.Array(Int32, 5 * groups, space=rmem)
        if self._hoisted_bank():
            self.bank_base = cutlass.Array(Int64, 1, space=rmem)
            if cfg.contiguous_kv:
                self.meta_bases = cutlass.Array(Int64, 3, space=rmem)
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
        if _peel_candidate_bounds(cfg):
            self.kv_pos = cutlass.Array(
                Int32, 3 if cfg.banked_raster else 1, space=rmem
            )

    def _hoisted_bank(self) -> bool:
        return (
            not self.cfg.has_store_wg
            and self.cfg.banked_candidates
            and not self.cfg.banked_raster
            and self.cfg.kv_splits == 1
        )

    def _hoisted_slot(self) -> bool:
        return self._hoisted_bank() and self.cfg.contiguous_kv

    def _full_query_tiles(self) -> bool:
        rows = self.tile_meta.shape[0]
        return (
            self.cfg.banked_candidates
            and self.cfg.contiguous_kv
            and self.cfg.cluster_q == 1
            and isinstance(rows, int)
            and rows % self.cfg.tile_q == 0
        )

    @cute.jit
    def _warpgroup_segment(self) -> Int32:
        segment = cute.arch.make_warp_uniform(
            cute.arch.warp_idx() % WARPS_PER_WARPGROUP
        )
        if cutlass.const_expr(self.cfg.banked_candidates and self.cfg.epi_wg_kv > 1):
            stream = (
                cute.arch.make_warp_uniform(cute.arch.warp_idx() // WARPS_PER_WARPGROUP)
                % self.cfg.epi_wg_kv
            )
            segment += stream * Int32(WARPS_PER_WARPGROUP)
        return segment

    @cute.jit
    def _item_is_nonempty(self, stage_info: StageInfo):
        if cutlass.const_expr(AttnScoreWorkQueue.guarantees_nonempty_items(self.cfg)):
            return cutlass.Boolean(True)
        return stage_info.work_tile.tile_idx[1] < stage_info.work_tile.tile_idx[2]

    @cute.jit
    def _bank_row_address(self, q: Int32, row: Int32, bank_offset: Int64) -> Int64:
        if cutlass.const_expr(self._hoisted_bank()):
            stride = cutlass.Uint64(self.values.layout.stride[0])
            if cutlass.const_expr(self._hoisted_slot()):
                row = q
                stride = cutlass.Uint64(self.cfg.tile_q) * stride
            return make_warp_uniform_i64(
                self.bank_base[0]
                + Int64(
                    cutlass.Uint64(cutlass.Uint32(row)) * (stride * cutlass.Uint64(8))
                )
            )
        return make_warp_uniform_i64(
            Int64(self.values.iterator.toint())
            + (Int64(row) * Int64(self.values.layout.stride[0]) + bank_offset)
            * Int64(8)
        )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_store_state(self, stage_info: StageInfo) -> None:
        cfg = self.cfg
        if cutlass.const_expr(self._hoisted_bank()):
            # SASS: bank_offset and the 8-word header are loop-invariant per
            # warp; folding them once avoids seven per-item address ops.
            segment = self._warpgroup_segment()
            bank_offset = Int64(segment * self.seg_cap) + Int64(8)
            if cutlass.const_expr(cfg.contiguous_kv):
                slot = _epi_wg_q(cfg) * Int32(cfg.queries_per_epi_wg)
                bank_offset += Int64(slot) * Int64(self.values.layout.stride[0])
                self.meta_bases[0] = make_warp_uniform_i64(
                    (self.tile_meta.iterator + slot).toint()
                )
                self.meta_bases[1] = make_warp_uniform_i64(
                    (self.context_lens.iterator + slot).toint()
                )
                self.meta_bases[2] = make_warp_uniform_i64(
                    (self.policy_values.iterator + slot).toint()
                )
            self.bank_base[0] = make_warp_uniform_i64(
                Int64(self.values.iterator.toint()) + bank_offset * Int64(8)
            )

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
                        (pointer + 1).store(
                            _stored_score_bits(score, self.cfg.unit_scale)
                        )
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
            cutlass.Uint64(
                cutlass.Uint32(_stored_score_bits(score, self.cfg.unit_scale))
            )
            << 32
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
            ok_0,
            addr + Int64(slot_0) * Int64(8),
            base_0,
            _stored_score_bits(s0, self.cfg.unit_scale),
        )
        _store_pair_if(
            ok_1,
            addr + Int64(slot_1) * Int64(8),
            base_1,
            _stored_score_bits(s1, self.cfg.unit_scale),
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
    def _publish_segment_count(self, row, segment, cursor):
        if cutlass.const_expr(not self.cfg.banked_candidates):
            self.index_counts[(row, segment + 1)] = cursor
            return
        self.values[(row, segment)] = Int64(cursor)
        if cutlass.const_expr(self.cfg.selector_kv_parts == 1):
            self.values[(row, segment + 4)] = Int64(0)
        capacity = (
            self.item[1] if cutlass.const_expr(self.cfg.banked_raster) else self.seg_cap
        )
        overflow = cursor > capacity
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
            item_nonempty = self._item_is_nonempty(stage_info)
            if (row < q_valid) & item_nonempty:
                if cutlass.const_expr(cfg.count_segment_span == 1):
                    column = (
                        split_idx * WARP_SIZE + lane + 1
                        if cutlass.const_expr(cfg.kv_splits > 1)
                        else lane + 1
                    )
                    self.index_counts[(out_row, column)] = self.cursors[g]
                elif cutlass.const_expr(cfg.count_segment_span == WARP_SIZE):
                    if lane < _STORE_WARP_STRIPED_CURSORS:
                        column = split_idx * _STORE_WARP_STRIPED_CURSORS + lane + 1
                        self.index_counts[(out_row, column)] = self.cursors[g]
                else:
                    if lane == 0:
                        self.index_counts[(out_row, split_idx + 1)] = self.cursors[g]

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_piece(self, stage_info: StageInfo) -> None:
        cfg = self.cfg
        q = Int32(stage_info.work_tile.tile_idx[0])
        cta = cute.arch.block_idx()[0]
        # A CTA lists each query tile once, so the tile names its piece.
        piece = Int32(self.raster[(cta, 3)])
        for slot in cutlass.range_constexpr(1, self.raster.shape[1] // 4):
            if q == Int32(self.raster[(cta, 4 * slot)]):
                piece = Int32(self.raster[(cta, 4 * slot + 3)])
        # Lanes sharing a query read the same bounds but only one owns the header.
        rows = cfg.queries_per_epi_wg
        lane = cute.arch.lane_idx()
        base = q * Int32(cfg.tile_q) + _epi_wg_q(cfg) * Int32(rows)
        row = base + (lane if cutlass.const_expr(rows == WARP_SIZE) else lane % rows)
        warp = cute.arch.warp_idx() % Int32(WARPS_PER_WARPGROUP)
        segment = piece * Int32(WARPS_PER_WARPGROUP) + warp
        start = Int32(self.segment_offsets[q, segment])
        self.item[0] = base
        self.item[1] = Int32(self.segment_offsets[q, segment + 1]) - start
        self.item[3] = segment
        offset = Int64(start + Int32(cfg.num_count_segments))
        self.row_addr[0] = self._bank_row_address(q, base, offset)
        # Only the nominal last piece can clear unused headers. Earlier
        # pieces can also reach the live end after a shorter replan.
        if (self.raster[(cta + 1, 0)] != q) & (
            cutlass.const_expr(rows == WARP_SIZE) or lane < rows
        ):
            for i in cutlass.range_constexpr(1, cfg.selector_kv_parts):
                extra = segment + Int32(i * WARPS_PER_WARPGROUP)
                if extra < Int32(cfg.num_count_segments):
                    self.values[(row, extra)] = Int64(0)
        self.row_thr[0] = Float32(self.policy_values[row])
        self.row_start[0] = Int32(self.tile_meta[row])
        self.row_end[0] = Int32(self.context_lens[row])
        self.cursors[0] = Int32(0)

    @producer_work
    @cute.jit
    def publish_scores(
        self,
        stage_info: StageInfo,
        *,
        stage: Constexpr[int] = 0,
        block: Constexpr[int] = 0,
    ):
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        rows = self.cfg.queries_per_epi_wg
        lo = _raster_stripe(stage_info, warp % Int32(4), self.cfg, stage, block)
        row = lane
        group = lane & 7
        if cutlass.const_expr(rows < WARP_SIZE):
            row = lane % rows
            # Lanes sharing a row read disjoint key groups of its swizzled words.
            first_key = lane - row
            lo += first_key
            group = (row & 7) ^ (first_key >> 2)
        end = self.row_end[0]
        if cutlass.const_expr(self.exchange.packed):
            mask = self.exchange.load_packed_mask(stage_info, self.row_thr[0])
        else:
            partial = cute.make_rmem_tensor(4, Uint32)
            for r in cutlass.range_constexpr(4):
                partial[r] = Uint32(0)
            for j in cutlass.range_constexpr(0, rows, 4):
                quad = self.exchange.load_quad(stage_info, group ^ (j // 4), row)
                for r in cutlass.range_constexpr(4):
                    if quad[r] >= self.row_thr[0]:
                        partial[r] = partial[r] | Uint32(1 << (j + r))
            mask = (partial[0] | partial[1]) | (partial[2] | partial[3])
        count = cutlass.max(Int32(0), cutlass.min(Int32(rows), end - lo))
        if count < rows:
            mask = mask & ((Uint32(1) << Uint32(count)) - Uint32(1))
        first = cutlass.max(Int32(0), self.row_start[0] - lo)
        if first >= rows:
            mask = Uint32(0)
        else:
            mask = mask & (Uint32(0xFFFFFFFF) << Uint32(first))
        cursor = self.cursors[0]
        if cutlass.const_expr(rows < WARP_SIZE):
            # WARP_SIZE // rows lanes share a row, each with the next rows keys.
            # A butterfly scan gives every lane the records of the lower key
            # groups and all lanes the row total, even on a masked tail.
            total = Int32(cute.arch.popc(mask))
            for d in cutlass.range_constexpr(rows.bit_length() - 1, 5):
                other = cute.arch.shuffle_sync_bfly(total, 1 << d)
                cursor += Int32((lane >> d) & 1) * other
                total += other
            self.cursors[0] = self.cursors[0] + total
        dest = self.row_addr[0] + Int64(row) * Int64(
            self.values.layout.stride[0]
        ) * Int64(8)
        while mask != Uint32(0):
            k = Int32(cute.arch.popc((mask & (Uint32(0) - mask)) - Uint32(1)))
            score = self.exchange.load_score(stage_info, group, row, k)
            _store_pair_if(
                cursor < self.item[1],
                cutlass.Uint64(dest) + cutlass.Uint64(Uint32(cursor)) * 8,
                lo + k,
                _stored_score_bits(score, self.cfg.unit_scale),
            )
            cursor += Int32(1)
            mask = mask & (mask - Uint32(1))
        if cutlass.const_expr(rows == WARP_SIZE):
            self.cursors[0] = cursor

    @producer_work
    @cute.jit
    def publish_piece_count(self, stage_info: StageInfo) -> None:
        lane = cute.arch.lane_idx()
        rows = self.cfg.queries_per_epi_wg
        if cutlass.const_expr(rows == WARP_SIZE) or lane < rows:
            self._publish_segment_count(
                self.item[0] + lane, self.item[3], self.cursors[0]
            )

    # -- query-group math-warp publication -----------------------------------------

    def _uses_contiguous_row_pair(self) -> bool:
        cfg = self.cfg
        return (
            cfg.banked_candidates
            and cfg.contiguous_kv
            and cfg.queries_per_epi_wg == 2
            and cfg.tile_q % 2 == 0
            and self.tile_meta.stride[0] == 1
            and self.context_lens.stride[0] == 1
            and self.policy_values.stride[0] == 1
            and self.tile_meta.iterator.alignment >= 8
            and self.context_lens.iterator.alignment >= 8
            and self.policy_values.iterator.alignment >= 8
        )

    def _can_lane_pack_row_pair(self) -> bool:
        return (
            self._uses_contiguous_row_pair()
            and self._full_query_tiles()
            and self.cfg.kv_splits == 1
        )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def prefetch_row_pair(self, stage_info: StageInfo) -> None:
        """Issue aligned contiguous row-pair global loads before waiting on W."""
        if cutlass.const_expr(self._uses_contiguous_row_pair()):
            cfg = self.cfg
            q = Int32(stage_info.work_tile.tile_idx[0])
            slot = _epi_wg_q(cfg) * Int32(cfg.queries_per_epi_wg)
            if self._item_is_nonempty(stage_info):
                if cutlass.const_expr(self._can_lane_pack_row_pair()):
                    # SASS: lane 0 loads starts, lane 1 ends, lanes 2..31 thresholds.
                    # Keeping the 64-bit load lane-divergent prevents PTXAS from
                    # emitting R2UR immediately after w.wait() before w.load_weights().
                    lane = Int32(cute.arch.lane_idx())
                    base = self.meta_bases[2]
                    if lane == Int32(0):
                        base = self.meta_bases[0]
                    elif lane == Int32(1):
                        base = self.meta_bases[1]
                    pair = _load_aligned_pair_at(base, q, cfg.tile_q, Int32)
                    self.row_start[0] = pair[0]
                    self.row_start[1] = pair[1]
                else:
                    self._begin_contiguous_row_pair(slot, q)

    @cute.jit
    def _row_threshold(self, row, active):
        threshold = Float32(float("inf"))
        if active:
            if cutlass.const_expr(self.cfg.banked_candidates):
                threshold = Float32(self.policy_values[row])
            else:
                threshold = i32_bits_to_fp32(self.policy_values[row])
        return threshold

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_row(self, stage_info: StageInfo, *, weights=None) -> None:
        cfg = self.cfg
        q = Int32(stage_info.work_tile.tile_idx[0])
        if cutlass.const_expr(cfg.banked_raster):
            cta = cute.arch.block_idx()[0]
            piece = Int32(self.raster[(cta, 3)])
            for slot_i in cutlass.range_constexpr(1, self.raster.shape[1] // 4):
                if q == Int32(self.raster[(cta, 4 * slot_i)]):
                    piece = Int32(self.raster[(cta, 4 * slot_i + 3)])
            warp = cute.arch.warp_idx() % Int32(WARPS_PER_WARPGROUP)
            segment = piece * Int32(WARPS_PER_WARPGROUP) + warp
            start = Int32(self.segment_offsets[q, segment])
            span = Int32(self.segment_offsets[q, segment + 1]) - start
            slot = _epi_wg_q(cfg) * Int32(cfg.queries_per_epi_wg)
            row_base = q * Int32(cfg.tile_q) + slot
            self.item[0] = row_base
            self.item[1] = span
            self.item[2] = slot
            self.item[3] = segment
            bank_offset = Int64(start + Int32(cfg.num_count_segments))
            if (self.raster[(cta + 1, 0)] != q) & (cute.arch.lane_idx() == 0):
                for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                    for i in cutlass.range_constexpr(1, cfg.selector_kv_parts):
                        extra = segment + Int32(i * WARPS_PER_WARPGROUP)
                        if extra < Int32(cfg.num_count_segments):
                            self.values[(row_base + Int32(g), extra)] = Int64(0)
            if cutlass.const_expr(_shared_row_base(cfg)):
                self.row_addr[0] = self._bank_row_address(q, row_base, bank_offset)
            for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                row = row_base + Int32(g)
                self.row_start[g] = Int32(self.tile_meta[row])
                self.row_end[g] = Int32(self.context_lens[row])
                self.row_thr[g] = Float32(self.policy_values[row])
                if cutlass.const_expr(not _shared_row_base(cfg)):
                    if cutlass.const_expr(g == 0):
                        self.row_addr[0] = self._bank_row_address(q, row, bank_offset)
                    else:
                        self.row_addr[g] = self.row_addr[0] + (
                            Int64(self.values.layout.stride[0]) * Int64(g * 8)
                        )
                self.cursors[g] = Int32(0)
            if cutlass.const_expr(_defer_score_round(cfg)):
                for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                    self.row_thr[g] = filter_boundary(self.row_thr[g], Float16)
            if cutlass.const_expr(cfg.can_pair_banked_appends and cfg.skip_popc):
                # Raster capacity reserves private headroom per piece; scale back to
                # one piece's effective candidate budget so sparsity skips match grid-stride.
                sparse_keys = (
                    Int64(self.capacity // (2 * cfg.selector_kv_parts))
                    * cfg.bank_append_keys_per_slot
                )
                dense = cutlass.Boolean(False)
                for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                    row_keys = self.row_end[g] - self.row_start[g]
                    dense |= (row_keys > 0) & (Int64(row_keys) < sparse_keys)
                if cutlass.const_expr(_peel_candidate_bounds(cfg)):
                    self.row_pair_dense[0] = Uint32(
                        cute.arch.make_warp_uniform(Int32(dense))
                    )
                else:
                    self.row_pair_dense[0] = Uint32(dense)
            return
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
            self.row_thr[0] = self._row_threshold(row, active)
            bank_offset = Int64(0)
            if cutlass.const_expr(not cfg.banked_candidates):
                bank_offset = Int64(self._warpgroup_segment() * self.seg_cap)
            self.row_addr[0] = self._bank_row_address(q, row, bank_offset)
            self.cursors[0] = Int32(0)
            self.item[0] = row
            self.item[1] = Int32(active)
        else:
            slot = _epi_wg_q(cfg) * Int32(cfg.queries_per_epi_wg)
            rows = self.tile_meta.shape[0]
            full_query_tiles = cutlass.const_expr(self._full_query_tiles())
            hoisted_slot = cutlass.const_expr(self._hoisted_slot())
            if cutlass.const_expr(cfg.banked_candidates and cfg.contiguous_kv):
                if cutlass.const_expr(hoisted_slot and full_query_tiles):
                    # Slot is folded into bank_base and meta_bases; store q only
                    # and defer q * tile_q + slot to publish_row_count.
                    self.item[0] = q
                    self.item[1] = Int32(cfg.tile_q)
                else:
                    base = q * Int32(cfg.tile_q)
                    self.item[0] = base + slot
                    if cutlass.const_expr(full_query_tiles):
                        # When the staged row extent divides evenly by tile_q, every
                        # math warpgroup slot in every valid tile is in bounds.
                        self.item[1] = Int32(cfg.tile_q)
                    else:
                        # Math warpgroup slots stay inside the tile. Comparing with
                        # the remaining rows lets SASS omit the preceding min.
                        self.item[1] = Int32(rows) - base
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
                if self._item_is_nonempty(stage_info):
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
            bank_offset = Int64(0)
            if cutlass.const_expr(not self._hoisted_bank()):
                segment = self._warpgroup_segment()
                if cutlass.const_expr(not cfg.banked_candidates or cfg.kv_splits > 1):
                    segment += split * Int32(WARPS_PER_WARPGROUP)
                bank_offset = Int64(segment * self.seg_cap)
                if cutlass.const_expr(cfg.banked_candidates):
                    bank_offset += Int64(8)
            if cutlass.const_expr(_shared_row_base(cfg)):
                self.row_addr[0] = self._bank_row_address(q, self.item[0], bank_offset)
            pair_load = cutlass.const_expr(self._uses_contiguous_row_pair())
            for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                local_row = slot + Int32(g)
                row = (
                    q * Int32(cfg.tile_q) + slot + Int32(g)
                    if cutlass.const_expr(hoisted_slot and full_query_tiles)
                    else self.item[0] + Int32(g)
                )
                if cutlass.const_expr(not pair_load):
                    if cutlass.const_expr(cfg.banked_candidates and cfg.contiguous_kv):
                        self.row_start[g] = Int32(0)
                        self.row_end[g] = Int32(0)
                        if local_row < self.item[1]:
                            self.row_start[g] = Int32(self.tile_meta[row])
                            self.row_end[g] = Int32(self.context_lens[row])
                    else:
                        self.row_start[g] = Int32(
                            self.tile_meta[(q, Int32(4) + local_row)]
                        )
                        self.row_end[g] = Int32(
                            self.tile_meta[(q, Int32(4 + cfg.tile_q) + local_row)]
                        )
                    self.row_thr[g] = self._row_threshold(row, local_row < self.item[1])
                if cutlass.const_expr(not _shared_row_base(cfg)):
                    if cutlass.const_expr(g == 0):
                        self.row_addr[0] = self._bank_row_address(q, row, bank_offset)
                    else:
                        # SASS otherwise multiplies every row by the same stride.
                        self.row_addr[g] = self.row_addr[0] + (
                            Int64(self.values.layout.stride[0]) * Int64(g * 8)
                        )
                self.cursors[g] = Int32(0)

            if cutlass.const_expr(self._can_lane_pack_row_pair()):
                # SASS: tie broadcast lane indices to a loaded vector weight
                # FMUL so SHFL.IDX runs after LDS.128 + weight FMUL instead of
                # right after w.wait(), with no extra BRA. Uniform head
                # weights load nothing, so there is no load to tie to.
                delta = Int32(0)
                if cutlass.const_expr(
                    weights is not None and not cfg.uniform_query_weight
                ):
                    lane = Int32(cute.arch.lane_idx())
                    last = (
                        cfg.num_heads // 2 - 1 if cfg.rescale_q else cfg.num_heads - 1
                    )
                    w_bits = fp32_to_i32_bits(weights[last])
                    tagged = w_bits ^ lane
                    delta = tagged ^ cute.arch.shuffle_sync(tagged, lane)
                raw0 = self.row_start[0]
                raw1 = self.row_start[1]
                self.row_start[0] = cute.arch.shuffle_sync(raw0, delta)
                self.row_start[1] = cute.arch.shuffle_sync(raw1, delta)
                self.row_end[0] = cute.arch.shuffle_sync(raw0, delta + Int32(1))
                self.row_end[1] = cute.arch.shuffle_sync(raw1, delta + Int32(1))
                self.row_thr[0] = i32_bits_to_fp32(
                    cute.arch.shuffle_sync(raw0, delta + Int32(2))
                )
                self.row_thr[1] = i32_bits_to_fp32(
                    cute.arch.shuffle_sync(raw1, delta + Int32(2))
                )

            if cutlass.const_expr(_defer_score_round(cfg)):
                # Compare the FP32 product against the RNE preimage before the
                # uniform ballot. K3 still consumes half-rounded records.
                for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                    self.row_thr[g] = filter_boundary(self.row_thr[g], Float16)

            if cutlass.const_expr(cfg.can_pair_banked_appends and cfg.skip_popc):
                # The arena includes headroom for uneven bank occupancy.
                # The shortest nonempty row controls the warp's append policy.
                sparse_keys = Int64(self.capacity) * cfg.bank_append_keys_per_slot
                dense = cutlass.Boolean(False)
                for g in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                    row_keys = self.row_end[g] - self.row_start[g]
                    row_live = (row_keys > 0) & (Int64(row_keys) < sparse_keys)
                    if cutlass.const_expr(not full_query_tiles):
                        row_live &= slot + Int32(g) < self.item[1]
                    dense |= row_live
                if cutlass.const_expr(_peel_candidate_bounds(cfg)):
                    self.row_pair_dense[0] = Uint32(
                        cute.arch.make_warp_uniform(Int32(dense))
                    )
                else:
                    self.row_pair_dense[0] = Uint32(dense)

    @cute.jit
    def interior_kv(self):
        """Intersect live KV bounds across the warpgroup's rows for unchecked drain."""
        cfg = self.cfg
        start = Int32(self.row_start[0])
        end = Int32(self.row_end[0])
        if cutlass.const_expr(
            cfg.queries_per_epi_wg == 1 and cfg.kv_splits == 1 and not cfg.banked_raster
        ):
            if self.item[1] == Int32(0):
                start = Int32(0)
                end = Int32(0)
            return start, end
        for row in cutlass.range_constexpr(1, cfg.queries_per_epi_wg):
            start = cutlass.max(start, Int32(self.row_start[row]))
            end = cutlass.min(end, Int32(self.row_end[row]))
        if cutlass.const_expr(not (cfg.banked_candidates and cfg.contiguous_kv)):
            if self.item[2] + Int32(cfg.queries_per_epi_wg) > self.item[1]:
                end = Int32(0)
        return start, end

    @cute.jit
    def init_raster_kv_pos(self, first: Int32, live: Int32) -> None:
        if cutlass.const_expr(self.cfg.banked_raster):
            uniform = cute.arch.make_warp_uniform
            warp = uniform(cute.arch.warp_idx() % Int32(WARPS_PER_WARPGROUP))
            last = uniform(live - Int32(1))
            odd = uniform(last | Int32(1))
            stage = uniform(first)
            for _ in cutlass.range_constexpr(2):
                stage = uniform(stage * Int32(2))
                stage = uniform(stage - (((last - stage) >> Int32(31)) & odd))
            tile_kv = Int32(self.cfg.tile_kv)
            warp_off = warp * Int32(WARP_SIZE)
            self.kv_pos[0] = uniform(stage * tile_kv + warp_off)
            self.kv_pos[1] = uniform(last * tile_kv + warp_off)
            self.kv_pos[2] = uniform(odd * tile_kv)

    @cute.jit
    def init_kv_pos(self, first: Int32) -> None:
        if cutlass.const_expr(not self.cfg.banked_raster):
            self.kv_pos[0] = (
                Int32(first) * Int32(self.cfg.blocks_per_unit * self.cfg.mma_m)
                + (cute.arch.warp_idx() % WARPS_PER_WARPGROUP) * WARP_SIZE
                + cute.arch.lane_idx()
            )

    @cute.jit
    def advance_kv_pos(self, step: Constexpr[int]) -> None:
        if cutlass.const_expr(not self.cfg.banked_raster):
            self.kv_pos[0] = self.kv_pos[0] + Int32(
                step * self.cfg.blocks_per_unit * self.cfg.mma_m
            )

    @cute.jit
    def _load_row_pair_into_state(self, row) -> None:
        starts = _load_aligned_row_pair(self.tile_meta, row)
        ends = _load_aligned_row_pair(self.context_lens, row)
        thresholds = _load_aligned_row_pair(self.policy_values, row)
        for g in cutlass.range_constexpr(2):
            self.row_start[g] = starts[g]
            self.row_end[g] = ends[g]
            self.row_thr[g] = thresholds[g]

    @cute.jit
    def _begin_contiguous_row_pair(self, slot, q):
        base = q * Int32(self.cfg.tile_q)
        row = base + slot
        if cutlass.const_expr(self._full_query_tiles()):
            self._load_row_pair_into_state(row)
            return
        rows = self.tile_meta.shape[0]
        remaining = Int32(rows) - base
        for g in cutlass.range_constexpr(2):
            self.row_start[g] = Int32(0)
            self.row_end[g] = Int32(0)
            self.row_thr[g] = Float32(float("inf"))
        if slot + 1 < remaining:
            self._load_row_pair_into_state(row)
        else:
            # The tile and slot are even. With an even extent the live row
            # count is also even, so the scalar edge cannot run. SASS can
            # skip the secondary bound test and the scalar loads.
            if cutlass.const_expr(not isinstance(rows, int) or rows % 2 != 0):
                if slot < remaining:
                    self.row_start[0] = Int32(self.tile_meta[row])
                    self.row_end[0] = Int32(self.context_lens[row])
                    self.row_thr[0] = Float32(self.policy_values[row])

    @producer_work
    @cute.jit
    def publish_reduced(
        self, stage_info: StageInfo, *, scores, sub: Constexpr[int]
    ) -> None:
        if cutlass.const_expr(self.cfg.queries_per_epi_wg == 1):
            self._publish_row_block(stage_info, Float32(scores[0]), sub, 0)
        else:
            self._publish_row_pair(stage_info, scores, sub)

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
        if cutlass.const_expr(not self.cfg.uses_separate_scale_pipeline):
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
        kv_pos = self._row_block_key(stage_info, sub)
        pair_rows = cfg.bank_append_pair_rows
        if cutlass.const_expr(cfg.can_pair_banked_appends and cfg.skip_popc):
            scores = cute.make_rmem_tensor(pair_rows, Float32)

            def emit_pair(query, score):
                scores[query % pair_rows] = score
                if cutlass.const_expr(query % pair_rows == pair_rows - 1):
                    self._publish_row_pair(
                        stage_info, scores, sub, query + 1 - pair_rows, kv_pos=kv_pos
                    )

            emit = emit_pair
        else:

            def emit(query, score):
                if cutlass.const_expr(not cfg.banked_candidates):
                    score = selective_score_f32(score)
                self._publish_row_block(stage_info, score, sub, query, kv_pos=kv_pos)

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
            uniform_weight=self.uniform_weight,
            defer_round=_defer_score_round(cfg),
        )

    @cute.jit
    def _row_block_key(self, stage_info: StageInfo, sub: Constexpr[int]):
        if cutlass.const_expr(self.cfg.banked_raster):
            if cutlass.const_expr(
                _peel_candidate_bounds(self.cfg)
                and isinstance(stage_info.label, _InteriorKvPublish)
            ):
                block = sub % self.cfg.blocks_per_unit
                uniform = cute.arch.make_warp_uniform
                base = uniform(self.kv_pos[0])
                if cutlass.const_expr(block == self.cfg.blocks_per_unit - 1):
                    nxt = uniform(base + Int32(4 * self.cfg.tile_kv))
                    last_key = uniform(self.kv_pos[1])
                    odd_keys = uniform(self.kv_pos[2])
                    nxt = uniform(nxt - (((last_key - nxt) >> Int32(31)) & odd_keys))
                    self.kv_pos[0] = nxt
                if cutlass.const_expr(block == 0):
                    return base + cute.arch.lane_idx()
                return base + Int32(block * self.cfg.mma_m) + cute.arch.lane_idx()
            warp = cute.arch.make_warp_uniform(
                cute.arch.warp_idx() % Int32(WARPS_PER_WARPGROUP)
            )
            return (
                cute.arch.make_warp_uniform(
                    _raster_stripe(
                        stage_info,
                        warp,
                        self.cfg,
                        sub // self.cfg.blocks_per_unit,
                        sub % self.cfg.blocks_per_unit,
                    )
                )
                + cute.arch.lane_idx()
            )
        if cutlass.const_expr(_peel_candidate_bounds(self.cfg)):
            if cutlass.const_expr(sub == 0):
                return self.kv_pos[0]
            return self.kv_pos[0] + Int32(sub * self.cfg.mma_m)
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
    def _row_address(self, row: Constexpr[int]):
        if cutlass.const_expr(_shared_row_base(self.cfg)):
            return self.row_addr[0] + Int64(row) * Int64(
                self.values.layout.stride[0]
            ) * Int64(8)
        return self.row_addr[row]

    @cute.jit
    def _publish_row_pair(
        self,
        stage_info: StageInfo,
        scores,
        sub: Constexpr[int],
        first: Constexpr[int] = 0,
        kv_pos=None,
    ):
        if cutlass.const_expr(kv_pos is None):
            kv_pos = self._row_block_key(stage_info, sub)
        pair_rows = self.cfg.bank_append_pair_rows
        peeled = _peel_candidate_bounds(self.cfg)
        interior = peeled and isinstance(stage_info.label, _InteriorKvPublish)
        hits = cute.make_rmem_tensor(pair_rows, cutlass.Boolean)
        masks = cute.make_rmem_tensor(pair_rows, Uint32)
        active_masks = self.row_pair_dense[0]
        if cutlass.const_expr(peeled):
            active_masks = Uint32(cute.arch.make_warp_uniform(active_masks))
        for i in cutlass.range_constexpr(pair_rows):
            row = first + i
            score = Float32(scores[i])
            if cutlass.const_expr(interior):
                hit = score >= self.row_thr[row]
            else:
                active = (kv_pos >= self.row_start[row]) & (kv_pos < self.row_end[row])
                if cutlass.const_expr(not self.cfg.contiguous_kv):
                    active &= self.item[2] + Int32(row) < self.item[1]
                hit = active & (score >= self.row_thr[row])
            hits[i] = hit
            mask = Uint32(cute.arch.vote_ballot_sync(hit))
            if cutlass.const_expr(peeled):
                mask = Uint32(cute.arch.make_warp_uniform(mask))
            masks[i] = mask
            active_masks |= mask
        # SASS can skip every rank/count chain and predicated store with one warp branch.
        if active_masks != Uint32(0):
            lanes = cute.arch.lanemask_lt()
            for i in cutlass.range_constexpr(pair_rows):
                row = first + i
                hit, mask, score = hits[i], masks[i], Float32(scores[i])
                if cutlass.const_expr(peeled):
                    mask = Uint32(cute.arch.make_warp_uniform(mask))
                cursor = self.cursors[row]
                slot = cursor + Int32(cute.arch.popc(mask & lanes))
                row_addr = self._row_address(row)
                span = (
                    self.item[1]
                    if cutlass.const_expr(self.cfg.banked_raster)
                    else self.seg_cap
                )
                if cutlass.const_expr(_defer_score_round(self.cfg)):
                    score = Float32(Float16(score))
                _store_pair_if(
                    hit & (slot < span),
                    cutlass.Uint64(row_addr) + cutlass.Uint64(Uint32(slot)) * 8,
                    kv_pos,
                    _stored_score_bits(score, self.cfg.unit_scale),
                )
                count = Int32(cute.arch.popc(mask))
                if cutlass.const_expr(peeled):
                    count = cute.arch.make_warp_uniform(count)
                self.cursors[row] = cursor + count

    @cute.jit
    def _publish_row_block(
        self,
        stage_info: StageInfo,
        score,
        sub: Constexpr[int],
        group: Constexpr[int],
        kv_pos=None,
    ) -> None:
        span = (
            self.item[1] if cutlass.const_expr(self.cfg.banked_raster) else self.seg_cap
        )
        if cutlass.const_expr(kv_pos is None):
            kv_pos = self._row_block_key(stage_info, sub)
        peeled = _peel_candidate_bounds(self.cfg)
        interior = peeled and isinstance(stage_info.label, _InteriorKvPublish)
        if cutlass.const_expr(interior):
            active = cutlass.Boolean(True)
        elif cutlass.const_expr(
            (self.cfg.queries_per_epi_wg == 1 and self.cfg.kv_splits == 1)
            or (self.cfg.banked_candidates and self.cfg.contiguous_kv)
        ):
            # Out-of-bounds contiguous banked rows carry [0, 0), so the key
            # range check rejects them without keeping item[1] live in the loop.
            active = (kv_pos >= self.row_start[group]) & (kv_pos < self.row_end[group])
        else:
            active = (
                (self.item[2] + Int32(group) < self.item[1])
                & (kv_pos >= self.row_start[group])
                & (kv_pos < self.row_end[group])
            )
        row_addr = self._row_address(group)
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
            interior=interior,
            uniform_ballot=peeled,
            canonicalize_zero=self.cfg.unit_scale,
        )

    @producer_work
    @cute.jit
    def publish_row_count(self, stage_info: StageInfo) -> None:
        # A raw count above span is an overflow; PackedTopK flags it.
        if cutlass.const_expr(self.cfg.banked_raster):
            if cute.arch.lane_idx() == 0:
                for g in cutlass.range_constexpr(self.cfg.queries_per_epi_wg):
                    self._publish_segment_count(
                        self.item[0] + Int32(g), self.item[3], self.cursors[g]
                    )
            return
        if cutlass.const_expr(
            self.cfg.queries_per_epi_wg == 1 and self.cfg.kv_splits == 1
        ):
            if (self.item[1] != 0) & (cute.arch.lane_idx() == 0):
                segment = self._warpgroup_segment()
                self._publish_segment_count(self.item[0], segment, self.cursors[0])
        else:
            segment = (
                self.item[3] * Int32(WARPS_PER_WARPGROUP) + self._warpgroup_segment()
            )
            full_query_tiles = cutlass.const_expr(self._full_query_tiles())
            hoisted_slot = cutlass.const_expr(full_query_tiles and self._hoisted_slot())
            row_base = (
                self.item[0] * Int32(self.cfg.tile_q) + self.item[2]
                if cutlass.const_expr(hoisted_slot)
                else self.item[0]
            )
            for g in cutlass.range_constexpr(self.cfg.queries_per_epi_wg):
                row_ok = self._item_is_nonempty(stage_info) & (
                    cute.arch.lane_idx() == 0
                )
                if cutlass.const_expr(not full_query_tiles):
                    row_ok &= self.item[2] + Int32(g) < self.item[1]
                if row_ok:
                    self._publish_segment_count(
                        row_base + Int32(g), segment, self.cursors[g]
                    )
