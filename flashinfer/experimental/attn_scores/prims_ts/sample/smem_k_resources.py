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

"""Shared memory for gathered keys."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Int32, Int64, Uint8
from cutlass.cute.arch import WARP_SIZE
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.memory import SmemAllocation
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    PipelineConfig,
    StageInfo,
    WorkAttr,
    consumer_work,
    producer_work,
)

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.policy_q4_128 import (
    runtime_samples as individual_samples,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_count_policy import (
    stratified_sample_key,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.policy_qwen import (
    sample_hash_u32,
)

from ..gmem_meta_resources import (
    decode_sample_bounds,
    decode_sample_count,
    prefill_sample_count,
)
from ..attn_score_utils import smem_tensor
from ..smem_k_resources import SmemKResource
from flashinfer.experimental.attn_scores.prims_ts.attn_score_config import (
    TacticRejected,
)


def make_sample_gather4(keys, coordinates, head_dim):
    data = cute.make_tensor(
        keys.iterator,
        cute.make_layout(
            (head_dim, cute.size(keys.shape) // head_dim), stride=(1, head_dim)
        ),
    )
    # The placeholder describes the layout of the row coordinates each copy supplies.
    indices = cute.make_tensor(
        coordinates.iterator,
        cute.make_layout((head_dim, 4), stride=(0, 1)),
    )
    layout = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3),
        0,
        cute.make_layout((head_dim, 1), stride=(1, head_dim)),
    )
    return cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensor2DGather4G2SOp(),
        data,
        layout,
        (head_dim, 1),
        gmem_coord_tensor=indices,
    )


@cute.jit
def gather_sample_warp(
    atom,
    tensor,
    physical,
    shared_ptr,
    barrier,
    warp,
    head_dim: Constexpr,
    rows_per_warp: Constexpr = WARP_SIZE,
):
    for gather in cutlass.range(rows_per_warp // 4, unroll=1):
        indices = cute.make_rmem_tensor((4,), Int32)
        for i in cutlass.range_constexpr(4):
            indices[i] = cute.arch.shuffle_sync(physical, gather * 4 + i)
        layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((head_dim, 4), stride=(1, head_dim)),
        )
        pointer = cute.make_ptr(
            Uint8,
            shared_ptr + (warp * Int32(rows_per_warp) + gather * Int32(4)) * head_dim,
            cutlass.AddressSpace.smem,
            assumed_align=128,
        )
        destination = cute.make_tensor(pointer, layout)
        cute.copy_atom_call(
            atom.with_(tma_bar_ptr=barrier),
            [tensor[None, 0], indices],
            cute.group_modes(destination, 0, 2),
        )


@dataclass(kw_only=True, init=False)
class SmemGatheredKResource(SmemKResource):
    """Gather exact sample rows directly into the FP8 UMMA operand ring."""

    # Bounds retained across this query tile's sampled KV stages.
    bound_cache: Any = None
    # TMA gather atom and its global coordinate tensor.
    gather_atom: Any = None
    gather_tensor: Any = None
    # Ordered positions and proposal parameters shared with the math role.
    positions: Any = None
    sample_parameters: Constexpr[Any] = None

    def __init__(
        self, *, positions, sample_parameters, gather_atom, gather_tensor, **kwargs
    ):
        super().__init__(**kwargs)
        self.positions = positions
        self.gather_atom, self.gather_tensor = gather_atom, gather_tensor
        # Each resource owns its tuple so DSL state reconstruction keeps a fixed field count.
        self.sample_parameters = tuple(list(sample_parameters))
        self.bound_cache = (
            cutlass.Array(Int32, 2, space=cutlass.AddressSpace.rmem)
            if self.cfg.sample_fixed == 0 or self.cfg.sample_fixed > self.cfg.tile_kv
            else None
        )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def prepare_prefetch(self, stage_info: StageInfo):
        if cutlass.const_expr(self.bound_cache is not None):
            starts, ends = self.sample_parameters[:2]
            rows, keys = self.sample_parameters[7:9]
            group = Int32(stage_info.work_tile.tile_idx[0])
            lower, upper = sample_bounds(self.cfg, starts, ends, rows, keys, group)
            self.bound_cache[0], self.bound_cache[1] = lower, upper

    @producer_work
    @cute.jit
    def load_kv(
        self,
        stage_info: StageInfo,
        *,
        page,
        block: Constexpr[int] = 0,
    ):
        lane = cute.arch.lane_idx()
        group = Int32(stage_info.work_tile.tile_idx[0])
        first = page
        starts, ends = self.sample_parameters[:2]
        rows, key_count = self.sample_parameters[7:9]
        if cutlass.const_expr(self.bound_cache is None):
            lower, upper = sample_bounds(self.cfg, starts, ends, rows, key_count, group)
        else:
            lower, upper = self.bound_cache[0], self.bound_cache[1]
        warp = (
            cute.arch.thread_idx()[0]
            // Int32(WARP_SIZE)
            % Int32(self.cfg.sample_copy_warps)
        )
        position = first + warp * Int32(WARP_SIZE) + lane
        physical = sample_key(
            self.cfg, position, group, lower, upper, starts, ends, rows
        )
        if cutlass.const_expr(self.cfg.sample_limit is not None):
            last = min((group + 1) * self.cfg.tile_q, rows) - 1
            width = upper if self.cfg.sample_common_domain else upper - starts[last]
            published = physical
            if position >= prefill_sample_count(self.cfg, width):
                published = Int32(-1)
            self.positions[group, position] = published
        else:
            self.positions[group, position] = physical
        shared = self._stage(stage_info)
        gather_sample_warp(
            self.gather_atom,
            self.gather_tensor,
            physical,
            shared.data_ptr(),
            cute.make_ptr(
                Int64,
                stage_info.barrier.data_ptr(),
                cutlass.AddressSpace.smem,
                assumed_align=8,
            ),
            warp,
            self.cfg.head_dim,
        )

    @producer_work
    @cute.jit
    def arm_sample_keys(self, stage_info: StageInfo):
        # Normal release arrivals publish positions; complete-tx covers K bytes.
        prims.mbarrier_expect_tx(
            stage_info.barrier,
            self.cfg.tile_kv
            * self.cfg.head_dim
            // (self.cfg.sample_copy_warps * WARP_SIZE),
        )

    @consumer_work(returns=(SmemKResource.desc,))
    @cute.jit
    def mma_desc(self, stage_info: StageInfo, *, block: Constexpr[int] = 0):
        return Int64(
            prims.Tcgen05SmemDesc.build(
                self._box(stage_info, block * self.cfg.pages_per_block),
                leading_byte_offset=16,
                stride_byte_offset=1024,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )
        )


@cute.jit
def cached_sample_bounds(cfg: Constexpr, cache, first, starts, ends, rows, keys, group):
    if cutlass.const_expr(cache is None):
        return sample_bounds(cfg, starts, ends, rows, keys, group)
    lower, upper = Int32(0), Int32(0)
    if first == 0:
        lower, upper = sample_bounds(cfg, starts, ends, rows, keys, group)
    else:
        lower, upper = cache[0], cache[1]
    # Carry register updates outside the dynamic first-stage branch.
    cache[0], cache[1] = lower, upper
    return lower, upper


@cute.jit
def sample_bounds(cfg: Constexpr, starts, ends, rows, key_count, group):
    first = group * Int32(cfg.tile_q)
    last = cutlass.min(first + Int32(cfg.tile_q - 1), rows - 1)
    lower = starts[first]
    for query in cutlass.range_constexpr(1, cfg.tile_q):
        lower = cutlass.min(lower, starts[cutlass.min(first + Int32(query), rows - 1)])
    upper = ends[last]
    if cutlass.const_expr(cfg.sample_common_domain):
        lower, upper = Int32(0), key_count
    return lower, upper


@cute.jit
def sample_key(cfg: Constexpr, position, group, lower, upper, starts, ends, rows):
    """Return the cutedsl sampler's key for one sample position of a query tile.

    Keys are stratified over the tile's ``[lower, upper)``. As in
    ``sampler_upper_fp8``, the sample count follows the visible length of the
    tile's last row, and every branch draws through ``stratified_sample_key``.
    """
    last = cutlass.min(group * Int32(cfg.tile_q) + Int32(cfg.tile_q - 1), rows - 1)
    width = upper - Int32(starts[last])
    if cutlass.const_expr(cfg.sample_common_domain):
        width = upper
    if cutlass.const_expr(cfg.sample_dsv4 or cfg.sample_shape_keys):
        key = stratified_sample_key(
            position,
            Int32(0) if cfg.sample_common_domain else group,
            lower,
            upper,
            max(Int32(1), prefill_sample_count(cfg, width))
            if cutlass.const_expr(cfg.sample_limit is not None)
            else prefill_sample_count(cfg, width) // Int32(128) * Int32(128),
            cfg.sample_fixed,
        )
    else:
        # Short TopK-2048 rows share one stratum offset across query tiles.
        seed = group
        if cutlass.const_expr(cfg.sample_top_k == 2048):
            if width <= Int32(8 * 2048):
                seed = Int32(0)
        key = stratified_sample_key(
            position,
            seed,
            lower,
            upper,
            max(Int32(1), prefill_sample_count(cfg, width))
            if cutlass.const_expr(cfg.sample_limit is not None)
            else individual_samples(width, cfg.sample_top_k),
        )
    return key


@cute.jit
def decode_sample_key(position, row, start, end, samples, capacity: Constexpr):
    """Return a decode row's key for one draw: a hashed key within its stratum.

    Draw ``position`` of ``samples`` owns an equal share of ``[start, end)``.
    """
    width = max(1, end - start)
    # A power-of-two plane keeps the clipped sample count eligible for shifts.
    if cutlass.const_expr(capacity & (capacity - 1) == 0):
        shift = 31 - Int32(cute.arch.clz(cutlass.Uint32(samples)))
        begin = Int32((Int64(position) * width) >> shift)
        finish = Int32((Int64(position + 1) * width) >> shift)
    else:
        begin = Int32(Int64(position) * width // samples)
        finish = Int32(Int64(position + 1) * width // samples)
    hashed = sample_hash_u32(position, row)
    offset = Int32(
        (cutlass.Uint64(hashed) * cutlass.Uint64(max(1, finish - begin))) >> 32
    )
    return min(end - 1, start + begin + offset)


@cute.jit
def sample_coordinates(
    cfg: cutlass.Constexpr, stage_info, metadata, block: cutlass.Constexpr, bounds=None
):
    row = Int32(stage_info.work_tile.tile_idx[0])
    first = (
        Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
    ) * Int32(cfg.samples_per_stage) + Int32(block * cfg.mma_m)
    if cutlass.const_expr(bounds is not None):
        start, end, samples = bounds[0], bounds[1], bounds[2]
    elif cutlass.const_expr(isinstance(metadata, tuple)):
        start, end = decode_sample_bounds(
            metadata[0], metadata[1], row, cfg.sample_next_n
        )
        samples = decode_sample_count(
            end - start, cfg.sample_top_k, cfg.sample_capacity, cfg.sample_limit
        )
    else:
        start, end, samples = (
            Int32(metadata[row, 3]),
            Int32(metadata[row, 4]),
            Int32(metadata[row, 5]),
        )
    return row, first, start, end, samples


@cute.jit
def sample_page(
    cfg: cutlass.Constexpr,
    position,
    row,
    start,
    end,
    samples,
    table,
    request,
):
    # Paged capacities are powers of two, including when their width is dynamic.
    return SmemPagedGatheredKResource.locate(
        cfg.page_size, position, row, start, end, samples, table, 1, request
    )


@cute.jit
def _sample_block_start(page, pages_per_block: cutlass.Constexpr[int]):
    if cutlass.const_expr(pages_per_block == 1):
        return page
    return page[0]


@dataclass(kw_only=True, init=False)
class SmemPagedGatheredKResource(SmemKResource):
    """Gather sampled paged keys into the SW128 UMMA operand stage or key ring."""

    coordinates: Any = None
    operands: Any = None
    owner: Constexpr[Any] = None
    participants: Any = None
    # Max_ctas ring only: staged FP32 key scales, one column per lookahead slot.
    scale_alloc: Constexpr[Any] = None
    shared_scales: Any = None

    block_table: Any = None
    gather: Any = None
    tile_meta: Any = None

    @staticmethod
    @cute.jit
    def locate(
        page_size: cutlass.Constexpr[int],
        position,
        row,
        start,
        end,
        samples,
        table,
        capacity: cutlass.Constexpr,
        request,
    ):
        key = decode_sample_key(position, row, start, end, samples, capacity)
        return table[request, key // Int32(page_size)], key % Int32(page_size)

    @staticmethod
    def ring_config(stages, copy_threads, consumer, vmnk, completion, barrier_ptr=None):
        # cp.async.mbarrier.arrive.noinc contributes one arrival per producer thread.
        return PipelineConfig.create_async_umma_pipeline_cfg(
            num_stages=stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, copy_threads
            ),
            consumer_group=consumer,
            producer_op=(
                pipeline.PipelineOp.AsyncLoad
                if completion == "mbarrier"
                else pipeline.PipelineOp.AsyncThread
            ),
            cta_layout_vmnk=vmnk,
            barrier_ptr=barrier_ptr,
        )

    def __init__(self, *args, block_table, tile_meta, gather=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_table = block_table
        self.gather = gather
        self.tile_meta = tile_meta

    @classmethod
    def sample_ring(cls, *, layout, pipeline_config, scale_rows=0, scale_slots=1):
        """The max_ctas key ring: its swizzled SMEM stages and its UMMA pipeline."""
        ring = cls.__new__(cls)
        MemoryResource.__init__(
            ring, name="sample_keys", pipeline_config=pipeline_config
        )
        ring.desc = None
        ring._alloc = SmemAllocation(
            "sample_keys_ring",
            size_bytes=cute.cosize(layout.outer) * cutlass.Float8E4M3FN.width // 8,
            alignment=128,
        )
        ring.scale_alloc = (
            SmemAllocation(
                "sample_keys_scales",
                dtype=cutlass.Float32,
                count=scale_rows * scale_slots,
                alignment=16,
            )
            if scale_rows
            else None
        )
        return ring

    def get_smem_requirements(self):
        return [
            allocation
            for allocation in (self._alloc, self.scale_alloc)
            if allocation is not None
        ]

    def ring_operand(self, block, layout):
        """The key ring as the swizzled FP8 UMMA operand."""
        return smem_tensor(
            block, self._alloc, cutlass.Float8E4M3FN, layout.outer, layout.inner
        )

    def staged_scales(self, block, rows, slots):
        """Staged key scales; None when the ring stages none."""
        if self.scale_alloc is None:
            return None
        return smem_tensor(
            block, self.scale_alloc, cutlass.Float32, cute.make_layout((rows, slots))
        )

    @classmethod
    def from_ring(cls, *, coordinates, operands, owner, participants, shared_scales):
        ring = cls.__new__(cls)
        MemoryResource.__init__(ring, name="gathered_keys")
        ring.desc = None
        ring.coordinates = coordinates
        ring.operands = operands
        ring.owner = owner
        ring.participants = participants
        ring.shared_scales = shared_scales
        return ring

    @cute.jit
    def gather_tma_keys(self, stage_info, first_key, bounds, block: cutlass.Constexpr):
        cfg = self.cfg
        row, _, start, end, samples = sample_coordinates(
            cfg, stage_info, self.tile_meta, block, bounds
        )
        warp = cute.arch.thread_idx()[0] // WARP_SIZE % cfg.sample_copy_warps
        lane = cute.arch.lane_idx()
        rows_per_warp = cfg.mma_m // cfg.sample_copy_warps
        if cutlass.const_expr(
            rows_per_warp <= 0 or rows_per_warp > WARP_SIZE or rows_per_warp % 4 != 0
        ):
            raise TacticRejected(
                "TMA gather4 requires 4 to 32 rows per warp in groups of 4"
            )
        key_row = warp * rows_per_warp + lane
        # An out-of-range tensor row zero-fills the unused MMA rows.
        physical = Int32(-1)
        if (lane < rows_per_warp) & (key_row < cfg.samples_per_stage):
            page, offset = sample_page(
                cfg,
                first_key + key_row,
                row,
                start,
                end,
                samples,
                self.block_table,
                row // Int32(cfg.sample_next_n),
            )
            page_rows = cfg.page_size * (cfg.head_dim + 4) // cfg.head_dim
            physical = page * page_rows + offset
        if lane == 0:
            prims.mbarrier_expect_tx(stage_info.barrier, rows_per_warp * cfg.head_dim)
        gather_sample_warp(
            *self.gather,
            physical,
            self._stage(stage_info).data_ptr() + block * cfg.mma_m * cfg.head_dim,
            cute.make_ptr(
                Int64,
                stage_info.barrier.data_ptr(),
                cutlass.AddressSpace.smem,
                assumed_align=8,
            ),
            warp,
            cfg.head_dim,
            rows_per_warp,
        )

    @producer_work
    @cute.jit
    def load_kv(self, stage_info, *, page, block: cutlass.Constexpr[int] = 0):
        first = _sample_block_start(page, self.cfg.pages_per_block)
        if cutlass.const_expr(self.cfg.sample_gather_completion == "tma"):
            self.gather_tma_keys(stage_info, first, None, block)
        elif cutlass.const_expr(self.cfg.samples_per_stage < self.cfg.tile_kv):
            _gather_partial_samples(self, stage_info, block, first, None, scale=False)
        else:
            gather_sample_keys(self, stage_info, block, first)

    @producer_work
    @cute.jit
    def load_sample_keys(
        self, stage_info, *, page, bounds, block: cutlass.Constexpr[int] = 0
    ):
        first = _sample_block_start(page, self.cfg.pages_per_block)
        if cutlass.const_expr(self.cfg.sample_gather_completion == "tma"):
            self.gather_tma_keys(stage_info, first, bounds, block)
        elif cutlass.const_expr(self.cfg.samples_per_stage < self.cfg.tile_kv):
            _gather_partial_samples(self, stage_info, block, first, bounds, scale=False)
        else:
            gather_sample_keys(self, stage_info, block, first, bounds)

    @producer_work
    @cute.jit
    def finish_sample_keys(self, stage_info):
        if cutlass.const_expr(
            self.cfg.sample_gather_completion != "tma"
            and self.cfg.samples_per_stage < self.cfg.tile_kv
        ):
            # Pad stores use the generic proxy. The MMA reads through the async proxy.
            cute.arch.fence_view_async_shared()
        if cutlass.const_expr(self.cfg.sample_gather_completion == "wait_group"):
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
            cute.arch.fence_view_async_shared()

    @consumer_work(returns=(SmemKResource.desc,))
    @cute.jit
    def mma_desc(self, stage_info, *, block: cutlass.Constexpr[int] = 0):
        if cutlass.const_expr(
            self.cfg.sample_gather_completion == "mbarrier" and block == 0
        ):
            # PTX 9.7.10.28.3.1 places cp.async in the generic proxy;
            # 9.7.18.6.5 requires a proxy fence before tcgen05 shared reads.
            # The preceding full-barrier wait makes every writer's bytes visible.
            cute.arch.fence_view_async_shared()
        return SmemKResource.mma_desc(self, stage_info, block=block)

    @cute.jit
    def locate_ring(self, position, row, start, end, samples, table, request):
        if cutlass.const_expr(self.owner.cfg.request_aligned):
            key = self.owner.request_draw(position, request, start, end, samples)
            return (
                table[request, key // self.owner.page_size],
                key % self.owner.page_size,
            )
        return self.owner.key_resource.locate(
            self.owner.page_size,
            position,
            row,
            start,
            end,
            samples,
            table,
            1,
            request,
        )

    @cute.jit
    def gather_tile(self, tile, index, coordinates):
        thread, row, start, end, samples, request, _, _, _ = coordinates
        shared_key, flat_pages = (
            self.operands[1],
            self.operands[5],
        )
        block_table, page_bytes = self.operands[10:12]
        copy = self.operands[-1]
        if thread < self.owner.cfg.gather_warps * WARP_SIZE:
            for part in cutlass.range_constexpr(
                128
                * (128 // self.owner.cfg.gather_bytes)
                // (self.owner.cfg.gather_warps * WARP_SIZE)
            ):
                ordinal = part * (self.owner.cfg.gather_warps * WARP_SIZE) + thread
                local_key = ordinal // (128 // self.owner.cfg.gather_bytes)
                chunk = ordinal % (128 // self.owner.cfg.gather_bytes)
                byte = chunk * self.owner.cfg.gather_bytes
                page, key_offset = self.locate_ring(
                    tile * 128 + local_key,
                    row,
                    start,
                    end,
                    samples,
                    block_table,
                    request,
                )
                offset = cutlass.Int64(page) * page_bytes
                offset += key_offset * 128 + byte
                src = cute.make_tensor(
                    (flat_pages.iterator + offset).align(
                        min_align=self.owner.cfg.gather_bytes
                    ),
                    cute.make_layout(self.owner.cfg.gather_bytes),
                )
                dst = cute.local_tile(
                    cute.slice_(shared_key, ((local_key, None), 0, byte // 32, index)),
                    (self.owner.cfg.gather_bytes,),
                    ((byte % 32) // self.owner.cfg.gather_bytes,),
                )
                cute.copy(copy, src, dst)
        if cutlass.const_expr(self.owner.cfg.gather_completion == "wait_group"):
            cute.arch.cp_async_commit_group()

    @cute.jit
    def gather_tma_tile(self, tile, state, coordinates):
        thread, row, start, end, samples, request, _, _, _ = coordinates
        shared, table = self.operands[1], self.operands[10]
        atom, tensor = self.operands[-1]
        key_pipeline, _ = self.participants
        warp, lane = thread // WARP_SIZE, cute.arch.lane_idx()
        page, offset = self.locate_ring(
            tile * 128 + thread,
            row,
            start,
            end,
            samples,
            table,
            request,
        )
        if cutlass.const_expr(self.shared_scales is not None):
            pointer = self.operands[6].iterator + self.owner.scale_index(
                page, offset, self.operands[11], self.owner.page_size
            )
            source = cute.make_tensor(pointer, cute.make_layout(1))
            target = cute.local_tile(
                self.owner.scale_slot(
                    self.shared_scales, tile, self.owner.cfg.gather_lookahead
                ),
                (1,),
                (thread,),
            )
            copy = cute.make_copy_atom(
                cpasync.CopyG2SOp(),
                cutlass.Float32,
                num_bits_per_copy=cutlass.Float32.width,
            )
            cute.copy(copy, source, target)
            cute.arch.cp_async_commit_group()
        # The descriptor views each FP8 page as key-width rows.
        page_rows = self.operands[11] // self.owner.tile[2]
        physical = page * page_rows + offset
        barrier = key_pipeline.producer_get_barrier(state)
        if lane == 0:
            prims.mbarrier_expect_tx(barrier, WARP_SIZE * 128)
        gather_sample_warp(
            atom,
            tensor,
            physical,
            shared[None, None, None, state.index].iterator.toint(),
            barrier,
            warp,
            128,
        )
        if lane == 0:
            key_pipeline.producer_commit(state)

    @cute.jit
    def prefetch_tile(self, tile, state, coordinates):
        key_pipeline, _ = self.participants
        key_pipeline.producer_acquire(state)
        if cutlass.const_expr(self.owner.cfg.tma_gather):
            self.gather_tma_tile(tile, state, coordinates)
        else:
            self.gather_tile(tile, state.index, coordinates)
            if cutlass.const_expr(self.owner.cfg.gather_completion == "mbarrier"):
                # The full barrier follows the future slot's copies independently
                # of when the math warpgroup drains the current accumulator.
                prims.cp_async_mbarrier_arrive(
                    key_pipeline.producer_get_barrier(state), noinc=True
                )


def sample_key_pipeline(cfg, vmnk, producer, consumer):
    return SmemPagedGatheredKResource.ring_config(
        cfg.num_kv_ring_stages // cfg.kv_banks,
        cfg.sample_copy_warps * WARP_SIZE,
        consumer,
        vmnk,
        cfg.sample_gather_completion,
    )


@cute.jit
def _gather_partial_samples(
    self, stage_info, block, first_key, bounds, *, scale: cutlass.Constexpr[bool]
):
    cfg = self.cfg
    row, first, start, end, samples = sample_coordinates(
        cfg, stage_info, self.tile_meta, block, bounds
    )
    if cutlass.const_expr(first_key is not None):
        first = first_key
    request = row // Int32(cfg.sample_next_n)
    source = cute.make_tensor(
        self.kv_pool.iterator, cute.make_layout(cute.size(self.kv_pool.shape))
    )
    if cutlass.const_expr(scale):
        size = 4
        rows_per_group = WARP_SIZE
        lane = cute.arch.lane_idx()
        shared = self._stage(stage_info, block=block)
    else:
        size = 16
        rows_per_group = cfg.sample_copy_warps * WARP_SIZE // 8
        thread = cute.arch.thread_idx()[0] % Int32(cfg.sample_copy_warps * WARP_SIZE)
        lane, chunk = thread // Int32(8), thread % Int32(8)
        shared = self._stage(stage_info)
    copy = cute.make_copy_atom(cpasync.CopyG2SOp(), Uint8, num_bits_per_copy=size * 8)
    for part in cutlass.range_constexpr(cfg.mma_m // rows_per_group):
        key_row = Int32(part * rows_per_group) + lane
        if cutlass.const_expr(scale):
            destination = key_row * Int32(4)
        else:
            destination = key_row * cfg.head_dim + (
                chunk ^ (key_row % Int32(8))
            ) * Int32(16)
        dst = cute.make_tensor(
            cute.make_ptr(
                Uint8,
                shared.data_ptr() + destination,
                cutlass.AddressSpace.smem,
                assumed_align=size,
            ),
            cute.make_layout(size),
        )
        if key_row < cfg.samples_per_stage:
            physical, local = sample_page(
                cfg,
                first + key_row,
                row,
                start,
                end,
                samples,
                self.block_table,
                request,
            )
            offset = Int64(physical) * self.kv_pool.layout.stride[0]
            if cutlass.const_expr(scale):
                offset += cfg.page_size * cfg.head_dim + Int64(local * 4)
            else:
                offset += Int64(local) * cfg.head_dim + Int64(chunk * 16)
            src = cute.make_tensor(
                (source.iterator + offset).align(min_align=size), cute.make_layout(size)
            )
            cute.copy(copy, src, dst)
        else:
            zero = cute.make_rmem_tensor((size,), Uint8)
            zero.fill(0)
            cute.autovec_copy(zero, dst)


@cute.jit
def gather_sample_keys(
    self, stage_info, block: cutlass.Constexpr[int] = 0, first_key=None, bounds=None
):
    row, first, start, end, samples = sample_coordinates(
        self.cfg, stage_info, self.tile_meta, block, bounds
    )
    if cutlass.const_expr(first_key is not None):
        first = first_key
    request = row // Int32(self.cfg.sample_next_n)
    thread = cute.arch.thread_idx()[0] % Int32(self.cfg.sample_copy_warps * WARP_SIZE)
    copy = cute.make_copy_atom(cpasync.CopyG2SOp(), Uint8, num_bits_per_copy=128)
    source = cute.make_tensor(
        self.kv_pool.iterator, cute.make_layout(cute.size(self.kv_pool.shape))
    )
    shared = self._stage(stage_info)
    for part in cutlass.range_constexpr(
        self.cfg.mma_m // (self.cfg.sample_copy_warps * WARP_SIZE // 8)
    ):
        key_row = Int32(
            part * (self.cfg.sample_copy_warps * WARP_SIZE // 8)
        ) + thread // Int32(8)
        chunk = thread % Int32(8)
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
            + Int64(local) * self.cfg.head_dim
            + Int64(chunk * 16)
        )
        src = cute.make_tensor(
            (source.iterator + offset).align(min_align=16), cute.make_layout(16)
        )
        # SW128 maps each 16-byte chunk by XOR with the key row's low three bits.
        destination = (
            Int32(block * self.cfg.mma_m * self.cfg.head_dim)
            + key_row * self.cfg.head_dim
            + (chunk ^ (key_row % Int32(8))) * Int32(16)
        )
        dst = cute.make_tensor(
            cute.make_ptr(
                Uint8,
                shared.data_ptr() + destination,
                cutlass.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout(16),
        )
        cute.copy(copy, src, dst)


@cute.jit
def ring_state(count, stages: cutlass.Constexpr, producer: cutlass.Constexpr):
    # Separate row tasks share one ring; derive its phase from CTA-wide progress.
    phase = (count // stages) & 1
    if cutlass.const_expr(producer):
        phase = phase ^ 1
    return pipeline.PipelineState(stages, cutlass.Int32(0), count % stages, phase)
