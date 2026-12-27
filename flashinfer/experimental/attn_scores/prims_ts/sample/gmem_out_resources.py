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

"""Global outputs for sampled scores and thresholds."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    producer_work,
)

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.selection import (
    score_key,
)

from ..attn_score_math import selective_score_f32
from ..attn_score_utils import (
    _epi_wg_q,
)
from ..gmem_meta_resources import (
    decode_row_end,
    decode_sample_bounds,
    decode_draw_budget,
    decode_sample_count,
)
from ..tmem_acc_resources import _drain_rows
from .smem_k_resources import decode_sample_key

_SAMPLE_HISTOGRAM_WORDS = 264
_SAMPLE_UPPER_HIGH_INDEX = 258


@dataclass(kw_only=True, init=False)
class GmemSampleOutResource(MemoryResource):
    """Dense FP32 sample-plane scores of the K1 scorer, upstream of its proposal.

    Contiguous prefill (``page_size`` 0) stores every query row of a tile at its
    draw position. Paged decode stores one request row per work item and mirrors
    the first 256 draws into the proposal's upper plane. Both reduce heads
    through ``_drain_rows``; neither uses the K2 candidate publication.
    """

    # Compile-time sampler topology.
    cfg: Constexpr[Any] = None
    # Decode per-segment score extrema, or None when the proposal scans scores.
    extrema: Any = None
    # Prefill per-row candidate counts, reset before K2 publishes.
    index_counts: Any = None
    # Decode only: sample row of the active work item.
    item: Any = None
    # Upper plane: retained draws plus the proposal's high and threshold words.
    policy_values: Any = None
    # Downstream proposal node; None when a separate kernel proposes thresholds.
    proposal: Constexpr[Any] = None
    # Decode only: draw count of the active row.
    row_end: Any = None
    # Row bounds first, then the proposal's thresholds and launch operands.
    sample_parameters: Any = None
    # Assigned by the shared scorer kernel; the sample plane has no splits.
    split_work_unit: Any = None
    # Optional runtime uniform-head multiplier for uniform_query_weight scoring.
    uniform_weight: Any = None
    # Dense FP32 sample plane, one row per query.
    values: Any = None

    def __init__(
        self,
        *,
        cfg,
        values,
        index_counts,
        policy_values,
        sample_parameters,
        extrema=None,
        proposal=None,
        uniform_weight=None,
        tile_meta=None,
        context_lens=None,
        capacity=None,
        seg_cap=None,
        publish_allocation=None,
        **kwargs,
    ):
        # The sample plane needs no candidate capacity, cursors or staging.
        del tile_meta, context_lens, capacity, seg_cap, publish_allocation
        MemoryResource.__init__(self, **kwargs)
        self.uniform_weight = uniform_weight
        self.cfg, self.values, self.index_counts = cfg, values, index_counts
        self.policy_values, self.extrema = policy_values, extrema
        self.proposal = proposal
        # Each resource owns its tuple so DSL state reconstruction keeps a fixed field count.
        self.sample_parameters = tuple(list(sample_parameters))
        if cfg.page_size:
            rmem = cutlass.AddressSpace.rmem
            self.item = cutlass.Array(Int32, 1, space=rmem)
            self.row_end = cutlass.Array(Int32, 1, space=rmem)

    @cute.jit
    def initialize_empty_headers(self, q: Int32, num_units: Int32) -> None:
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_store_state(self, stage_info: StageInfo) -> None:
        if cutlass.const_expr(self.proposal is not None and self.cfg.page_size):
            self.proposal.reset_decode_rows(stage_info.context.smem_base, self)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_row(self, stage_info: StageInfo) -> None:
        if cutlass.const_expr(self.cfg.page_size):
            row = Int32(stage_info.work_tile.tile_idx[0])
            starts, ends = self.sample_parameters[:2]
            self.item[0] = row
            start, end = decode_sample_bounds(starts, ends, row, self.cfg.sample_next_n)
            self.row_end[0] = decode_sample_count(
                end - start,
                self.cfg.sample_top_k,
                self.cfg.sample_capacity,
                self.cfg.sample_limit,
            )

    @producer_work
    @cute.jit
    def publish_row_count(self, stage_info: StageInfo) -> None:
        # Standalone decode proposes after the scorer has finished.
        pass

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
        self._drain(stage_info, acc_lanes, scale, weights, sub, None, 0)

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
        """Eager drain of block ``local`` of the stage fragment into block ``sub``."""
        scale = scales
        if cutlass.const_expr(self.cfg.k_scale_load_role != "load"):
            scale = scales[local]
        self._drain(
            stage_info,
            Int32(0),
            scale,
            weights,
            sub,
            fragment,
            local * self.cfg.eager_block_values,
        )

    @cute.jit
    def _drain(
        self,
        stage_info,
        acc_lanes,
        scale,
        weights,
        sub: Constexpr[int],
        fragment,
        base: Constexpr[int],
    ):
        cfg = self.cfg
        if cutlass.const_expr(cfg.page_size):

            def emit(query, score):
                self._store_paged(stage_info, selective_score_f32(score), sub)
        else:
            first = Int32(stage_info.work_tile.tile_idx[0]) * Int32(cfg.tile_q)
            first += _epi_wg_q(cfg) * Int32(cfg.queries_per_epi_wg)
            position = (
                (
                    Int32(stage_info.work_tile.tile_idx[1])
                    + Int32(stage_info.loop_offset)
                )
                * Int32(cfg.blocks_per_unit)
                + Int32(sub)
            ) * Int32(cfg.mma_m)
            position += (cute.arch.warp_idx() % WARPS_PER_WARPGROUP) * WARP_SIZE
            position += cute.arch.lane_idx()

            def emit(query, score):
                row = first + Int32(query)
                if row < self.values.shape[0]:
                    if cutlass.const_expr(cfg.shared_sample_cols != 0):
                        plane = self.proposal.score_plane()
                        plane[(row % cfg.tile_q, position)] = Float32(score)
                    else:
                        self.values[(row, position)] = Float32(score)

        # Keep the prefill score tensor outside the staged strict ReLU branch.
        _drain_rows(
            cfg,
            acc_lanes,
            scale,
            weights,
            emit,
            fragment,
            base,
            defer_emit=not cfg.page_size,
            uniform_weight=self.uniform_weight,
        )

    @cute.jit
    def _sample_lane(self):
        return (
            cute.arch.warp_idx() % WARPS_PER_WARPGROUP
        ) * WARP_SIZE + cute.arch.lane_idx()

    @cute.jit
    def _sample_position(self, stage_info, sub: cutlass.Constexpr[int]):
        cfg = self.cfg
        if cutlass.const_expr(cfg.samples_per_stage < cfg.tile_kv):
            position = (
                Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
            ) * Int32(cfg.samples_per_stage)
        else:
            position = (
                (
                    Int32(stage_info.work_tile.tile_idx[1])
                    + Int32(stage_info.loop_offset)
                )
                * Int32(cfg.blocks_per_unit)
                + Int32(sub)
            ) * Int32(cfg.mma_m)
        position += (cute.arch.warp_idx() % WARPS_PER_WARPGROUP) * WARP_SIZE
        return position + cute.arch.lane_idx()

    @cute.jit
    def _sample_active(self, position):
        active = position < self.row_end[0]
        if cutlass.const_expr(self.cfg.samples_per_stage < self.cfg.tile_kv):
            active &= self._sample_lane() < self.cfg.samples_per_stage
        return active

    @cute.jit
    def _store_paged(self, stage_info, score, sub: cutlass.Constexpr[int]):
        position = self._sample_position(stage_info, sub)
        active = self._sample_active(position)
        if active:
            self.write_score(
                self.values,
                cute.recast_tensor(self.policy_values, Float32),
                self.item[0],
                position,
                score,
            )
        if cutlass.const_expr(self.extrema is not None):
            self.write_extrema(self.extrema, self.item[0], position, score, active)

    @staticmethod
    @cute.jit
    def write_score(
        values,
        upper,
        row,
        position,
        score,
        split_upper_index: cutlass.Constexpr[bool] = False,
    ):
        values[row, position] = Float32(score)
        if position < 256:
            if cutlass.const_expr(split_upper_index):
                upper_row = cute.make_tensor(
                    upper.iterator
                    + cutlass.Int64(row) * cutlass.Int64(upper.stride[0]),
                    cute.make_layout(upper.shape[1]),
                )
                upper_row[Int32(position)] = Float32(score)
            else:
                upper[row, position] = Float32(score)

    @staticmethod
    @cute.jit
    def write_extrema(extrema, row, position, score, active):
        minimum, maximum = Uint32(0xFFFFFFFF), Uint32(0)
        if active & (score != float("-inf")):
            minimum = score_key(score)
            maximum = minimum
        minimum = cute.arch.warp_redux_sync(minimum, "umin")
        maximum = cute.arch.warp_redux_sync(maximum, "umax")
        if cute.arch.lane_idx() == 0 and active:
            # Each active warp owns one contiguous segment of the sample tile.
            segment = position // WARP_SIZE
            extrema[row, segment, 0] = Int32(minimum)
            extrema[row, segment, 1] = Int32(maximum)

    @staticmethod
    @cute.jit
    def publish_shared_score(
        next_n: Constexpr[int],
        top_k: Constexpr[int],
        sample_limit: Constexpr[int | None],
        values,
        upper,
        row_bounds,
        common_window,
        row,
        position,
        key,
        start,
        end,
        samples,
        score,
    ):
        args = (
            next_n,
            top_k,
            sample_limit,
            values,
            upper,
            row_bounds,
            row,
            position,
            key,
            start,
            end,
            samples,
            score,
        )
        if cutlass.const_expr(common_window is not None):
            lower, limit = common_window
            if (key >= lower) & (key < limit):
                GmemSampleOutResource.write_score(
                    values, upper, row, position, score, split_upper_index=True
                )
            else:
                GmemSampleOutResource._publish_stratified_score(*args)
        else:
            GmemSampleOutResource._publish_stratified_score(*args)

    @staticmethod
    @cute.jit
    def _publish_stratified_score(
        next_n: Constexpr[int],
        top_k: Constexpr[int],
        sample_limit: Constexpr[int | None],
        values,
        upper,
        row_bounds,
        row,
        position,
        key,
        start,
        end,
        samples,
        score,
    ):
        if cutlass.const_expr(row_bounds is None):
            lower = cutlass.Int32(0)
            limit = decode_row_end(end, row % next_n, next_n)
        else:
            starts, ends = row_bounds
            lower, limit = starts[row], ends[row]
        width = limit - lower
        if (width > 0) & (key >= lower) & (key < limit):
            count = decode_draw_budget(width, top_k, values.shape[1], sample_limit)
            if end - start <= samples:
                # The short request gathered every real key. Invert the
                # reference strata to publish each row's exact draw count.
                logical = key - lower
                if position < end - start:
                    first = (logical * count + width - 1) // width
                    stop = ((logical + 1) * count + width - 1) // width
                    if width <= count:
                        for index in cutlass.range(first, stop):
                            GmemSampleOutResource.write_score(
                                values, upper, row, index, score, split_upper_index=True
                            )
                    else:
                        sample = stop - 1
                        if key == decode_sample_key(
                            sample,
                            row // next_n,
                            lower,
                            limit,
                            count,
                            1,
                        ):
                            GmemSampleOutResource.write_score(
                                values,
                                upper,
                                row,
                                sample,
                                score,
                                split_upper_index=True,
                            )
            else:
                # Counts are powers of two. A smaller row takes one draw
                # from each equally sized run in the widest row's lattice.
                shift = cute.arch.clz(cutlass.Uint32(count)) - cute.arch.clz(
                    cutlass.Uint32(samples)
                )
                mask = (cutlass.Int32(1) << shift) - 1
                if position & mask == 0:
                    GmemSampleOutResource.write_score(
                        values,
                        upper,
                        row,
                        position >> shift,
                        score,
                        split_upper_index=True,
                    )


class ThresholdOutLayout:
    """Histogram bins, four warp extrema pairs and parallel proposal scratch."""

    histogram_bins = 256
    histogram_words = histogram_bins + 2 * (128 // WARP_SIZE)
    scalar_words = 2
    retained_scores = 256
    word_bytes = Int32.width // 8

    @classmethod
    def storage_bytes(cls, rows, parallel):
        words = cls.histogram_words + (cls.scalar_words if parallel else 0)
        return rows * words * cls.word_bytes
