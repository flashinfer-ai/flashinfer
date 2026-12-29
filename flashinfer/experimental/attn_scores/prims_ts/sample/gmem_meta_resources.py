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

"""Global metadata for gathered keys."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.experimental.task_scheduling.resources import (
    TaskLocalVariable,
    consumer_work,
)

from ..gmem_meta_resources import (
    GmemMetaResource,
    decode_item_query_coords,
    decode_sample_bounds,
    decode_sample_count,
)


@dataclass(kw_only=True, init=False)
class GmemGatheredMetaResource(GmemMetaResource):
    """The sampled load computes its own exact key coordinates, not whole pages."""

    sample_bounds_data: Any = None
    cached_bounds: cutlass.Constexpr[TaskLocalVariable] = (
        TaskLocalVariable.uninitialized()
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cached_bounds = TaskLocalVariable(
            dtype=Int32,
            default_factory=lambda: cutlass.vector.full([3], 0, Int32),
        )

    @consumer_work(returns=(cached_bounds,))
    @cute.jit
    def get_sample_bounds(self, stage_info):
        row = Int32(stage_info.work_tile.tile_idx[0])
        starts, ends = self.sample_bounds_data
        start, end = decode_sample_bounds(starts, ends, row, self.cfg.sample_next_n)
        samples = decode_sample_count(
            end - start,
            self.cfg.sample_top_k,
            self.cfg.sample_capacity,
            self.cfg.sample_limit,
        )
        return cutlass.Vector.from_elements((start, end, samples), Int32)

    @consumer_work(returns=(GmemMetaResource.query_start,))
    @cute.jit
    def item_query_start(self, stage_info):
        return decode_item_query_coords(
            self.cfg, Int32(stage_info.work_tile.tile_idx[0])
        )[0]

    @consumer_work(returns=(GmemMetaResource.page,))
    @cute.jit
    def block_page(
        self,
        stage_info,
        *,
        stream: cutlass.Constexpr[int] = 0,
        prefetched: cutlass.Constexpr[bool] = False,
    ):
        if cutlass.const_expr(self.cfg.samples_per_stage < self.cfg.tile_kv):
            first = (
                Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
            ) * Int32(self.cfg.samples_per_stage)
        else:
            first = self._block_index(stage_info, stream) * Int32(self.cfg.mma_m)
        if cutlass.const_expr(self.cfg.pages_per_block == 1):
            return first
        return cutlass.Vector.from_elements(
            tuple(
                first + Int32(i * self.cfg.page_size)
                for i in range(self.cfg.pages_per_block)
            ),
            Int32,
        )
