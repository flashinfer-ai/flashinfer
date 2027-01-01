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

"""Shared memory for gathered key scales."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32, Int64, Uint8
from cutlass.cute.arch import WARP_SIZE
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.resources import (
    PipelineConfig,
    StageInfo,
    producer_work,
)

from ..smem_sf_k_resources import SmemSfKResource
from .smem_k_resources import (
    _gather_partial_samples,
    _sample_block_start,
    cached_sample_bounds,
    sample_coordinates,
    sample_key,
    sample_page,
)


@dataclass(kw_only=True, init=False)
class SmemGatheredSfKResource(SmemSfKResource):
    """Gather original FP32 scales into an independently owned SMEM ring."""

    # Bounds retained across this query tile's sampled scale stages.
    bound_cache: Any = None
    positions: Any = None
    scales: Any = None
    sample_parameters: Constexpr[Any] = None

    def __init__(self, *, positions, scales, sample_parameters, **kwargs):
        super().__init__(**kwargs)
        self.positions, self.scales = positions, scales
        # Each resource owns its tuple so DSL state reconstruction keeps a fixed field count.
        self.sample_parameters = tuple(list(sample_parameters))
        self.bound_cache = (
            cutlass.Array(Int32, 2, space=cutlass.AddressSpace.rmem)
            if self.cfg.sample_fixed == 0 or self.cfg.sample_fixed > self.cfg.tile_kv
            else None
        )

    @cute.jit
    def load_scale(self, stage_info: StageInfo, *, page, block: Constexpr[int] = 0):
        # The key acquire orders the exact draw positions before the MMA warp
        # reads them. Each lane's copies count toward the accumulator's full
        # barrier, so math cannot read a scale before it lands.
        lane = cute.arch.lane_idx()
        group = Int32(stage_info.work_tile.tile_idx[0])
        stage = self._stage(stage_info, Float32, block)
        for quarter in cutlass.range_constexpr(self.cfg.tile_kv // WARP_SIZE):
            row = Int32(quarter * WARP_SIZE) + lane
            physical = self.positions[group, page + row]
            if cutlass.const_expr(self.cfg.sample_limit is not None):
                # Capped draws publish -1 past the row's count. Copy key 0's
                # scale there; the proposal masks those draws.
                physical = cutlass.max(physical, Int32(0))
            prims.cp_async_shared_global(
                stage.data_ptr(row), self.scales.iterator + physical, 4, "ca"
            )
        prims.cp_async_mbarrier_arrive(stage_info.barrier, noinc=True)

    @producer_work
    @cute.jit
    def load(self, stage_info: StageInfo, *, page, block: Constexpr[int] = 0):
        lane = cute.arch.lane_idx()
        group = Int32(stage_info.work_tile.tile_idx[0])
        first = page
        starts, ends = self.sample_parameters[:2]
        rows, key_count = self.sample_parameters[7:9]
        lower, upper = cached_sample_bounds(
            self.cfg, self.bound_cache, first, starts, ends, rows, key_count, group
        )
        stage = self._stage(stage_info, Float32, block)
        for quarter in cutlass.range_constexpr(4):
            row = Int32(quarter * WARP_SIZE) + lane
            physical = sample_key(
                self.cfg, first + row, group, lower, upper, starts, ends, rows
            )
            prims.cp_async_shared_global(
                stage.data_ptr(row), self.scales.iterator + physical, 4, "ca"
            )
        # Add one asynchronous completion arrival without consuming the
        # producer's normal full-barrier arrival at commit.
        prims.cp_async_mbarrier_arrive(stage_info.barrier)


@dataclass(kw_only=True, init=False)
class SmemPagedGatheredSfKResource(SmemSfKResource):
    """The load role gathers scales; math retains the slot through its acquire read."""

    block_table: Any = None
    tile_meta: Any = None

    def __init__(self, *args, block_table, tile_meta, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_table = block_table
        self.tile_meta = tile_meta

    @producer_work
    @cute.jit
    def load(self, stage_info, *, page, block: cutlass.Constexpr[int] = 0):
        first = _sample_block_start(page, self.cfg.pages_per_block)
        if cutlass.const_expr(self.cfg.samples_per_stage < self.cfg.tile_kv):
            _gather_partial_samples(self, stage_info, block, first, None, scale=True)
        else:
            gather_sample_scales(self, stage_info, block, first)

    @producer_work
    @cute.jit
    def load_sample_scales(
        self, stage_info, *, page, bounds, block: cutlass.Constexpr[int] = 0
    ):
        first = _sample_block_start(page, self.cfg.pages_per_block)
        if cutlass.const_expr(self.cfg.samples_per_stage < self.cfg.tile_kv):
            _gather_partial_samples(self, stage_info, block, first, bounds, scale=True)
        else:
            gather_sample_scales(self, stage_info, block, first, bounds)


def sample_scale_pipeline(cfg, vmnk, producer, consumer):
    return PipelineConfig.create_async_async_pipeline_cfg(
        num_stages=cfg.scale_stages_per_bank,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, WARP_SIZE),
        consumer_group=pipeline.CooperativeGroup(
            pipeline.Agent.Thread, consumer.size * WARP_SIZE
        ),
        producer_op=pipeline.PipelineOp.AsyncLoad,
        cta_layout_vmnk=vmnk,
    )


@cute.jit
def gather_sample_scales(
    self, stage_info, block: cutlass.Constexpr[int] = 0, first_key=None, bounds=None
):
    row, first, start, end, samples = sample_coordinates(
        self.cfg, stage_info, self.tile_meta, block, bounds
    )
    if cutlass.const_expr(first_key is not None):
        first = first_key
    request = row // Int32(self.cfg.sample_next_n)
    lane = cute.arch.lane_idx()
    copy = cute.make_copy_atom(cpasync.CopyG2SOp(), Uint8, num_bits_per_copy=32)
    source = cute.make_tensor(
        self.kv_pool.iterator, cute.make_layout(cute.size(self.kv_pool.shape))
    )
    shared = self._stage(stage_info, block=block)
    for part in cutlass.range_constexpr(self.cfg.mma_m // WARP_SIZE):
        key_row = Int32(part * WARP_SIZE) + lane
        physical, local = sample_page(
            self.cfg,
            first + key_row,
            row,
            start,
            end,
            samples,
            self.block_table,
            request,
        )
        offset = (
            Int64(physical) * self.kv_pool.layout.stride[0]
            + self.cfg.page_size * self.cfg.head_dim
            + Int64(local * 4)
        )
        src = cute.make_tensor(
            (source.iterator + offset).align(min_align=4), cute.make_layout(4)
        )
        dst = cute.make_tensor(
            cute.make_ptr(
                Uint8,
                shared.data_ptr() + key_row * Int32(4),
                cutlass.AddressSpace.smem,
                assumed_align=4,
            ),
            cute.make_layout(4),
        )
        cute.copy(copy, src, dst)


@cute.jit
def scale_index(page, offset, page_bytes, page_size: Constexpr[int]):
    stride = page_bytes // (cutlass.Float32.width // 8)
    return cutlass.Int64(page) * stride + (stride - page_size) + offset


@cute.jit
def scale_slot(scales, tile, lookahead: Constexpr[int]):
    # Each row drains its outstanding groups before reusing the slots.
    return scales[None, tile % (lookahead + 1)]
