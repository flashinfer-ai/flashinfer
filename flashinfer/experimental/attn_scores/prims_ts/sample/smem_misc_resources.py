# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared-memory work queues for gathered attention scores."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental.task_scheduling.resources import WorkTileInfo

from ..gmem_meta_resources import (
    decode_sample_bounds,
    decode_sample_count,
    prefill_sample_count,
)
from ..smem_misc_resources import AttnScoreWorkQueue, warp_balanced_range


@dataclass(kw_only=True, init=False)
class WorkQueue(AttnScoreWorkQueue):
    """A static query-tile walk with the reference sample count per item."""

    sample_key_count: Any = None
    sample_rows: Any = None
    sample_starts: Any = None

    def __init__(self, *args, sample_parameters, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_starts = sample_parameters[0]
        self.sample_rows, self.sample_key_count = sample_parameters[7:9]

    @cute.jit
    def _num_stages(self, q):
        rows, key_count = self.sample_rows, self.sample_key_count
        stages = Int32(0)
        if (q >= 0) & (q < self.num_tiles):
            last = cutlass.min((q + Int32(1)) * Int32(self.cfg.tile_q), rows) - Int32(1)
            # The sample count follows the last row's visible length.
            width = self.context_lens[last] - self.sample_starts[last]
            if cutlass.const_expr(self.cfg.sample_common_domain):
                width = key_count
            stages = (
                prefill_sample_count(self.cfg, width) + Int32(self.cfg.tile_kv - 1)
            ) // Int32(self.cfg.tile_kv)
            if cutlass.const_expr(self.cfg.sample_limit is not None):
                # Even an empty tile owns the row and queue resets.
                stages = max(Int32(1), stages)
        return stages


@dataclass(kw_only=True, init=False)
class DecodeWorkQueue(AttnScoreWorkQueue):
    """METADATA ranges can end inside a sample row's work-unit sequence."""

    @cute.jit
    def _first_sample_item(self, cta):
        if cutlass.const_expr(self._task_local_range_end()):
            self.end_q = Int32(self.schedule_meta[(cta + 1, 0)])
            self.end_pair = Int32(self.schedule_meta[(cta + 1, 1)])
        return self._generic_item(
            Int32(self.schedule_meta[(cta, 0)]),
            Int32(self.schedule_meta[(cta, 1)]),
        )

    @cute.jit
    def _next_sample_item(self, q):
        item = WorkTileInfo((q, Int32(0), Int32(0)), cutlass.Boolean(False))
        begin = self.cursor[2]
        if (q == self.end_q) & (begin == self.end_pair):
            item = self._publish(q, begin, begin, cutlass.Boolean(False), Int32(0))
        else:
            if begin >= self._num_units(q):
                q = q + 1
                begin = Int32(0)
            item = self._generic_item(q, begin)
        return item

    @cute.jit
    def _generic_item(self, q, pair_begin):
        item = AttnScoreWorkQueue._generic_item(self, q, pair_begin)
        row, begin, end = self.cursor[0], self.cursor[1], self.cursor[2]
        if row == self.end_q:
            end = min(end, self.end_pair)
        return self._publish(row, begin, end, item.is_valid_tile)


@dataclass(kw_only=True, init=False)
class RuntimeWorkQueue(DecodeWorkQueue):
    sample_parameters: Any = None
    tile_capacity: Constexpr[int | None] = None

    def __init__(
        self,
        *args,
        sample_parameters,
        single_row_schedule=False,
        sample_rows_capacity=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sample_parameters = sample_parameters
        self.tile_capacity = 1 if single_row_schedule else sample_rows_capacity
        if single_row_schedule:
            self.num_tiles = Int32(1)

    def _task_local_range_end(self) -> bool:
        # The task walk reads its schedule after the grid wait. Resource
        # creation can then initialize the pipelines before metadata is ready.
        return (
            self.schedule_meta is None
            or self.cfg.pdl
            or super()._task_local_range_end()
        )

    @cute.jit
    def _unit_tokens(self):
        if cutlass.const_expr(self.kv_per_work_item is None):
            return self.cfg.samples_per_work_item
        return self.kv_per_work_item

    @cute.jit
    def _unit_stages(self):
        return self._unit_tokens() // self.cfg.samples_per_stage

    @cute.jit
    def resolve_inline_first_item(self):
        cfg = self.cfg
        bounds = self.sample_parameters[:2]
        row, begin, limit, count, self.end_q, self.end_pair, _ = warp_balanced_range(
            bounds,
            self.num_tiles,
            Int32(cute.arch.block_idx()[0]),
            tile_capacity=self.tile_capacity,
            num_ctas=self.schedule_ctas,
            tile_q=1,
            next_n=cfg.sample_next_n,
            work_item_tokens=self._unit_tokens(),
            min_work_item_tokens=cfg.samples_per_work_item,
            sample_top_k=cfg.sample_top_k,
            sample_limit=cfg.sample_limit,
            sample_capacity=cfg.sample_capacity,
            sample_grid_divisor=self.sample_parameters[6][1],
        )
        stages = cute.ceil_div(count, cfg.samples_per_stage)
        item = self._publish(
            row,
            begin,
            limit,
            row < self.num_tiles,
            min(limit * self._unit_stages(), stages),
        )
        return self._cache_first_item(item), count

    @cute.jit
    def _num_stages(self, q):
        result = Int32(0)
        if (q >= 0) & (q < self.num_tiles):
            starts, ends = self.sample_parameters[:2]
            start, end = decode_sample_bounds(starts, ends, q, self.cfg.sample_next_n)
            samples = decode_sample_count(
                end - start,
                self.cfg.sample_top_k,
                self.cfg.sample_capacity,
                self.cfg.sample_limit,
            )
            rows = self.cfg.samples_per_stage
            result = (samples + Int32(rows - 1)) // Int32(rows)
        return result
