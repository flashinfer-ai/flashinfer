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

"""Tensor memory accumulators for gathered self.keys."""

from dataclasses import dataclass
from typing import Any, ClassVar

import cutlass
import cutlass.cute as cute
from cutlass.cute.arch import WARPS_PER_WARPGROUP
from cutlass.cute.nvgpu import tcgen05
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.resources import (
    StageInfo,
    WorkAttr,
    consumer_work,
)

from ...kernels.selective_topk.prefill.native_lowp_math import (
    fp16_drain_finish,
    fp16_drain_packed_pair,
    native_add,
    native_fp8_pack,
    native_pack,
)
from ..tmem_acc_resources import TmemAccResource, _uniform_weight_scale
from .gmem_out_resources import GmemSampleOutResource
from .smem_k_resources import ring_state
from .smem_sf_k_resources import scale_index, scale_slot


@dataclass(kw_only=True)
class TmemSampleAccResource(TmemAccResource):
    """The same gather warps own cp.async completion and accumulator drain."""

    # The sampler allocates its rings before these tasks are built.
    lanes: ClassVar = None
    scale: ClassVar = None
    fragment: ClassVar = None
    stage_scales: ClassVar = None

    # Per-row sample bounds (starts, ends) the row spans are derived from.
    bounds: Any = None
    extrema: Any = None
    # CTA-level key-ring view; each row passes its coordinates explicitly.
    keys: Any = None
    # Query staging copy atom shared by every row.
    query_copy: cutlass.Constexpr[Any] = None
    # The kernel staged the first row's query before its PDL acquire.
    query_prefetched: cutlass.Constexpr[bool] = False
    # (query, weights, shared query, shared weights) restaged per row.
    query_stage: Any = None
    row_bounds: Any = None
    # (first row, row count, span) of the CTA's rows; span is the KV split.
    rows: Any = None
    # Row-aligned CTAs: the one row's span, derived before the role split.
    single_row_span: Any = None
    sample_limit: Any = None
    top_k: Any = None

    # The preallocated rings have their own task schedules.
    read_scale: ClassVar = None
    acc_lanes: ClassVar = None
    drain_direct: ClassVar = None
    drain_scores: ClassVar = None
    load_stage: ClassVar = None

    def get_smem_requirements(self):
        return []

    def get_tmem_requirements(self):
        # The ring owner declares the accumulator columns; per-row views declare none.
        return [] if self._alloc is None else [self._alloc]

    @cute.jit
    def publish_shared_score(
        self, common_window, row, position, key, start, end, samples, score
    ):
        GmemSampleOutResource.publish_shared_score(
            self.keys.owner.next_n,
            self.top_k,
            self.sample_limit,
            self.keys.operands[8],
            self.keys.operands[9],
            self.row_bounds,
            common_window,
            row,
            position,
            key,
            start,
            end,
            samples,
            score,
        )

    @cute.jit
    def _key_scale(self, scale):
        cfg = self.keys.owner.cfg
        if cutlass.const_expr(cfg.fp16_rescale is not None):
            return scale
        if cutlass.const_expr(cfg.uniform_query_weight):
            return scale * _uniform_weight_scale(cfg, self.query_stage[1])
        return scale

    @cute.jit
    def _reduce_score(self, registers, weights, scale):
        cfg = self.keys.owner.cfg
        if cutlass.const_expr(cfg.fp16_rescale is not None):
            if cutlass.const_expr(not cfg.fp16_rescale):
                assert cfg.heads == 4, "unit-scale FP16 sampler drain assumes H4"
            # Match K2's four FP16 chains and balanced half reduction.
            w = (
                self.query_stage[1]
                if cutlass.const_expr(cfg.uniform_query_weight)
                else None
            )
            acc = cute.make_rmem_tensor((2,), cutlass.Uint32)
            acc.fill(0)
            # The TMEM copy already packed adjacent heads; keep those bits.
            packed = cute.make_tensor(
                cute.recast_ptr(registers.iterator, dtype=cutlass.Uint32),
                cute.make_layout(cfg.heads // 2),
            )
            if cutlass.const_expr(cfg.uniform_query_weight):
                if cutlass.const_expr(cfg.fp16_rescale):
                    uniform = native_fp8_pack(cutlass.Float16, w, w)
                else:
                    mag = abs(cutlass.Float32(w))
                    uniform = native_pack(cutlass.Float16, mag, mag)
            for h in cutlass.range_constexpr(0, cfg.heads, 4):
                for p in cutlass.range_constexpr(2):
                    j = h // 2 + p
                    weight = (
                        uniform
                        if cutlass.const_expr(
                            cfg.uniform_query_weight or not cfg.fp16_rescale
                        )
                        else weights[j, 0]
                    )
                    acc[p] = fp16_drain_packed_pair(
                        packed[j], weight, acc[p], cfg.fp16_rescale, cfg.heads
                    )
            score = fp16_drain_finish(
                native_add(cutlass.Float16, acc[0], acc[1]), scale, w, cfg.fp16_rescale
            )
        else:
            score = (
                TmemAccResource.reduce_sample_fragment(cfg, registers, weights) * scale
            )
        # Proposal ranks NaNs after finite scores, matching the reference.
        if score != score:
            score = cutlass.Float32(float("-inf"))
        return score

    @cute.jit
    def drain_shared_scores(self, coords, common_window, count, position):
        owner = self.keys.owner
        _, first, start, end, samples, request, _, _, _ = coords
        accumulator = self.keys.operands[4]
        scale_pages, shared_weights, _ = self.keys.operands[6:9]
        block_table, page_bytes = self.keys.operands[10:12]
        resident, tmem_copy, thread_copy, registers = self.keys.operands[13:17]
        _, acc_pipeline = self.keys.participants
        key = owner.request_draw(position, request, start, end, samples)
        page = block_table[request, key // owner.page_size]
        scale = scale_pages[
            scale_index(
                page,
                key % owner.page_size,
                page_bytes,
                owner.page_size,
            )
        ]
        scale = self._key_scale(scale)
        for group in cutlass.range_constexpr(owner.query_groups):
            full = ring_state(
                count * owner.query_groups + group,
                owner.stages,
                False,
            )
            acc_pipeline.consumer_wait(full)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            first_offset, last_offset = owner.cfg.query_group_publish_offsets(group)
            for offset in cutlass.range_constexpr(first_offset, last_offset):
                local = group * owner.cfg.query_group_stride + offset
                fragment = cute.make_tensor(
                    accumulator[None, None, None, full.index].iterator
                    + offset * owner.drain_columns * (32 // owner.acc_dtype.width),
                    resident,
                )
                cute.copy(tmem_copy, thread_copy.partition_S(fragment), registers)
                cute.arch.fence_view_async_tmem_load()
                weights = None
                if cutlass.const_expr(not owner.cfg.uniform_query_weight):
                    divisor = (
                        2 if cutlass.const_expr(owner.cfg.fp16_rescale is True) else 1
                    )
                    weights = cute.make_tensor(
                        shared_weights.iterator
                        + local * (owner.drain_columns // divisor),
                        cute.make_layout((owner.heads // divisor, 1)),
                    )
                score = self._reduce_score(registers, weights, scale)
                self.publish_shared_score(
                    common_window,
                    first + local,
                    position,
                    key,
                    start,
                    end,
                    samples,
                    score,
                )
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            acc_pipeline.consumer_release(full)

    @cute.jit
    def _gather_row(self, coords, common_window):
        owner = self.keys.owner
        (
            thread,
            row,
            start,
            end,
            samples,
            request,
            tile_begin,
            tile_end,
            completed_tiles,
        ) = coords
        shared_key = self.keys.operands[1]
        accumulator, flat_pages, scale_pages, shared_weights = self.keys.operands[4:8]
        values, upper, block_table, page_bytes = self.keys.operands[8:12]
        resident, tmem_copy, thread_copy, registers, copy = self.keys.operands[13:]
        key_pipeline, acc_pipeline = self.keys.participants
        if cutlass.const_expr(owner.cfg.gather_lookahead > 0):
            for ordinal in cutlass.range(
                min(tile_end - tile_begin, owner.cfg.gather_lookahead)
            ):
                state = ring_state(
                    completed_tiles + ordinal, owner._score_key_stages, True
                )
                self.keys.prefetch_tile(tile_begin + ordinal, state, coords)
        for tile in cutlass.range(tile_begin, tile_end):
            count = completed_tiles + tile - tile_begin
            empty = ring_state(count, owner._score_key_stages, True)
            if cutlass.const_expr(
                owner.cfg.tma_gather and owner.cfg.gather_lookahead == 0
            ):
                self.keys.prefetch_tile(tile, empty, coords)
            elif cutlass.const_expr(owner.cfg.gather_lookahead == 0):
                key_pipeline.producer_acquire(empty)
                if cutlass.const_expr(
                    owner.cfg.gather_warps == WARPS_PER_WARPGROUP
                    and owner.cfg.gather_bytes == 16
                    and owner.cfg.gather_completion == "wait_group"
                ):
                    for part in cutlass.range_constexpr(8):
                        position = tile * 128 + part * 16 + thread // 8
                        local_key, chunk = part * 16 + thread // 8, thread % 8
                        page, key_offset = self.keys.locate_ring(
                            position,
                            row,
                            start,
                            end,
                            samples,
                            block_table,
                            request,
                        )
                        offset = cutlass.Int64(page) * page_bytes
                        offset += key_offset * 128 + chunk * 16
                        src = cute.make_tensor(
                            (flat_pages.iterator + offset).align(min_align=16),
                            cute.make_layout(16),
                        )
                        dst = cute.local_tile(
                            cute.slice_(
                                shared_key,
                                ((local_key, None), 0, chunk // 2, empty.index),
                            ),
                            (16,),
                            (chunk % 2,),
                        )
                        cute.copy(copy, src, dst)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                else:
                    self.keys.gather_tile(tile, empty.index, coords)
                    if cutlass.const_expr(owner.cfg.gather_completion == "wait_group"):
                        cute.arch.cp_async_wait_group(0)
            else:
                next_tile = tile + owner.cfg.gather_lookahead
                if next_tile < tile_end:
                    upcoming = ring_state(
                        count + owner.cfg.gather_lookahead,
                        owner._score_key_stages,
                        True,
                    )
                    self.keys.prefetch_tile(next_tile, upcoming, coords)
                    if cutlass.const_expr(
                        not owner.cfg.tma_gather
                        and owner.cfg.gather_completion == "wait_group"
                    ):
                        cute.arch.cp_async_wait_group(owner.cfg.gather_lookahead)
                else:
                    if cutlass.const_expr(
                        not owner.cfg.tma_gather
                        and owner.cfg.gather_completion == "wait_group"
                    ):
                        for pending in cutlass.range_constexpr(
                            1, owner.cfg.gather_lookahead + 1
                        ):
                            if tile_end - tile == pending:
                                cute.arch.cp_async_wait_group(pending - 1)
            if cutlass.const_expr(not owner.cfg.tma_gather):
                if cutlass.const_expr(owner.cfg.gather_completion == "mbarrier"):
                    if cutlass.const_expr(owner.cfg.gather_lookahead == 0):
                        # Every ingress thread contributes one completion arrival.
                        prims.cp_async_mbarrier_arrive(
                            key_pipeline.producer_get_barrier(empty), noinc=True
                        )
                else:
                    # These writers publish generic-proxy copies to UMMA's proxy.
                    cute.arch.fence_view_async_shared()
                    key_pipeline.producer_commit(empty)
            if cutlass.const_expr(owner.cfg.request_aligned):
                self.drain_shared_scores(
                    coords, common_window, count, tile * 128 + thread
                )
            else:
                full = ring_state(count, owner.stages, False)
                acc_pipeline.consumer_wait(full)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                cute.copy(
                    tmem_copy,
                    thread_copy.partition_S(
                        cute.make_tensor(
                            accumulator[None, None, None, full.index].iterator,
                            resident,
                        )
                    ),
                    registers,
                )
                cute.arch.fence_view_async_tmem_load()
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                acc_pipeline.consumer_release(full)
                position = tile * 128 + thread
                if cutlass.const_expr(self.keys.shared_scales is not None):
                    # The same lane issued this scale copy. Its newest group
                    # can stay in flight while the current tile drains.
                    if tile + owner.cfg.gather_lookahead < tile_end:
                        cute.arch.cp_async_wait_group(owner.cfg.gather_lookahead)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    scale = scale_slot(
                        self.keys.shared_scales,
                        tile,
                        owner.cfg.gather_lookahead,
                    )[thread]
                else:
                    page, key_offset = self.keys.locate_ring(
                        position,
                        row,
                        start,
                        end,
                        samples,
                        block_table,
                        request,
                    )
                    scale = scale_pages[
                        scale_index(
                            page,
                            key_offset,
                            page_bytes,
                            owner.page_size,
                        )
                    ]
                score = self._reduce_score(
                    registers, shared_weights, self._key_scale(scale)
                )
                GmemSampleOutResource.write_score(
                    values, upper, row, position, score, split_upper_index=True
                )
                if cutlass.const_expr(self.extrema is not None):
                    GmemSampleOutResource.write_extrema(
                        self.extrema, row, position, score, cutlass.Boolean(True)
                    )

    @cute.jit
    def _issue_row(self, coords):
        owner = self.keys.owner
        tile_begin, tile_end, completed_tiles = coords[6:]
        mma, _, fragment_key, fragment_query, accumulator = self.keys.operands[:5]
        key_pipeline, acc_pipeline = self.keys.participants
        for ordinal in cutlass.range(tile_end - tile_begin):
            count = completed_tiles + ordinal
            full = ring_state(count, owner._score_key_stages, False)
            for group in cutlass.range_constexpr(owner.query_groups):
                empty = ring_state(
                    count * owner.query_groups + group,
                    owner.stages,
                    True,
                )
                acc_pipeline.producer_acquire(empty)
                if cutlass.const_expr(group == 0):
                    key_pipeline.consumer_wait(full)
                    if cutlass.const_expr(
                        owner.cfg.gather_completion == "mbarrier"
                        and not owner.cfg.tma_gather
                    ):
                        # PTX 9.7.10.28.3.1 places cp.async in the generic proxy;
                        # 9.7.18.6.5 requires a proxy fence before tcgen05 shared reads.
                        # The preceding full-barrier wait makes every writer's bytes visible.
                        cute.arch.fence_view_async_shared()
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                partial = accumulator[None, None, None, empty.index]
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for depth in cutlass.range(
                    cute.size(fragment_key, mode=[2]),
                    unroll_full=True,
                ):
                    cute.gemm(
                        mma,
                        partial,
                        fragment_key[None, None, depth, full.index],
                        fragment_query[None, None, depth, group],
                        partial,
                    )
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                if cutlass.const_expr(group == owner.query_groups - 1):
                    key_pipeline.consumer_release(full)
                acc_pipeline.producer_commit(empty)

    @cute.jit
    def _row(self, ordinal, completed_tiles, gather: cutlass.Constexpr[bool]):
        """The row's coordinates; its query is staged by the gather warps."""
        owner = self.keys.owner
        thread = self.keys.coordinates[0]
        first_row, _, span = self.rows
        if cutlass.const_expr(owner.cfg.row_aligned):
            row_span = self.single_row_span
        else:
            starts, ends = self.bounds
            row_span = owner.row_span(
                starts, ends, self.keys.operands[8], first_row + ordinal, span
            )
        row, start, end, _, samples, request, tile_begin, tile_end = row_span
        owner.stage_row_query(
            thread,
            row,
            ordinal,
            *self.query_stage,
            self.query_copy,
            self.query_prefetched,
            gather,
        )
        coords = (
            thread,
            row,
            start,
            end,
            samples,
            request,
            tile_begin,
            tile_end,
            completed_tiles,
        )
        return coords, tile_end - tile_begin

    @cute.jit
    def _gather_one_row(self, ordinal, completed_tiles):
        """One row of the gather warps; returns the sample tiles it consumed."""
        owner = self.keys.owner
        coords, tiles = self._row(ordinal, completed_tiles, True)
        _, row, start, end, samples = coords[:5]
        common_window = None
        if cutlass.const_expr(owner.cfg.shared_sample_bounds):
            starts, ends = self.bounds
            common_window = owner._common_sample_window(
                starts, ends, row, start, end, samples, self.keys.operands[8].shape[1]
            )
        self._gather_row(coords, common_window)
        owner.finish_row()
        return tiles

    @cute.jit
    def _issue_one_row(self, ordinal, completed_tiles):
        """One row of the MMA warp; returns the sample tiles it consumed."""
        coords, tiles = self._row(ordinal, completed_tiles, False)
        self._issue_row(coords)
        self.keys.owner.finish_row()
        return tiles

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def gather_score(self, stage_info: StageInfo):
        """Gather, score and drain every row of the CTA, one row at a time."""
        del stage_info
        row_count = self.rows[1]
        completed_tiles = cutlass.Int32(0)
        # Each row's Python objects stay inside its call, so the runtime loop
        # carries only the ring position.
        for ordinal in cutlass.range(
            row_count, unroll_full=self.keys.owner.cfg.row_aligned
        ):
            completed_tiles += self._gather_one_row(ordinal, completed_tiles)

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def issue_mma(self, stage_info: StageInfo):
        """Issue every row's MMAs; the per-row barriers match the gather warps'."""
        del stage_info
        row_count = self.rows[1]
        completed_tiles = cutlass.Int32(0)
        for ordinal in cutlass.range(
            row_count, unroll_full=self.keys.owner.cfg.row_aligned
        ):
            completed_tiles += self._issue_one_row(ordinal, completed_tiles)
