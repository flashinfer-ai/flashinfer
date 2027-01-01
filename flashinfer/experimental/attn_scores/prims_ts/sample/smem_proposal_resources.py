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

"""Shared-memory scratch and steps of the per-row threshold proposal."""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.memory import SmemAllocation, SmemAllocator
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    consumer_work,
    producer_work,
)

from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import (
    sampler_upper_fp8 as sample_reference,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.proposal_parallel import (
    propose,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_policy import (
    proposal_rank,
)
from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.sample_rank_margin import (
    shape_margin_rank,
)

from ..attn_score_kernel import _ProductionTaskManager
from ..gmem_meta_resources import (
    decode_sample_bounds,
    decode_sample_count,
    prefill_sample_count,
)
from .attn_score_tasks import proposal_tasks
from .gmem_out_resources import _SAMPLE_UPPER_HIGH_INDEX, ThresholdOutLayout


@dataclass(kw_only=True, init=False)
class SmemProposalResource(MemoryResource):
    """Histogram and scalar scratch of the per-row threshold proposal.

    The proposal reads the finished sample plane and writes each row's
    threshold and upper-plane words. A standalone proposal kernel runs ``body``
    as this resource's consumer work. Inside a scorer the resource is the score
    plane's downstream node. Prefill proposes every query row of a finished tile
    from its own scratch slot. Decode queues rows whose draws completed and
    proposes them after the persistent loop.
    """

    # Owner of the optional fixed-draw score plane.
    _allocator: Constexpr[SmemAllocator] = None
    # Runtime operands of ``body``, ahead of the scratch tensors.
    arguments: Any = None
    # Standalone proposal step; called as body(*arguments, histogram, scalars).
    body: Constexpr[Any] = None
    # Int32 histogram bins plus per-warp extrema, one slot per proposed row.
    histogram: Constexpr[Any] = None
    # Words in one histogram slot.
    histogram_words: Constexpr[int] = 0
    # Named barrier that joins a tile's score writers before the proposal.
    join_barrier: Constexpr[int] = 0
    # Decode rows whose draws completed in this CTA, after a count word.
    pending: Constexpr[Any] = None
    # Proposal barrier; prefill parallel proposals use one per slot from here.
    proposal_barrier: Constexpr[int] = 0
    # Int32 scalar words, one slot per proposed row; None without scalars.
    scalars: Constexpr[Any] = None
    # Words in one scalar slot.
    scalar_words: Constexpr[int] = 0
    # FP32 scores per query kept until the warp proposal consumes the tile.
    score_cols: Constexpr[int] = 0
    # Private fixed-draw plane; each math warpgroup owns disjoint rows.
    scores: Constexpr[Any] = None
    # Rows proposed concurrently, each with its own histogram and scalar slot.
    slots: Constexpr[int] = 1

    def __init__(
        self,
        *,
        name,
        histogram_words,
        scalar_words=2,
        score_cols=0,
        slots=1,
        pending_rows=0,
        join_barrier=0,
        proposal_barrier=0,
        body=None,
        arguments=(),
    ):
        MemoryResource.__init__(self, name=name)
        self.body = body
        # Each resource owns its tuple so DSL state reconstruction keeps a fixed field count.
        self.arguments = tuple(list(arguments))
        self.histogram_words, self.scalar_words = histogram_words, scalar_words
        self.slots = slots
        self.join_barrier, self.proposal_barrier = join_barrier, proposal_barrier
        self.histogram = SmemAllocation(
            name + "_histogram",
            dtype=Int32,
            count=slots * histogram_words,
            alignment=16,
        )
        self.score_cols = score_cols
        self.scores = (
            SmemAllocation(
                name + "_scores", dtype=Float32, count=slots * score_cols, alignment=16
            )
            if score_cols
            else None
        )
        self.scalars = (
            SmemAllocation(
                name + "_scalars", dtype=Int32, count=slots * scalar_words, alignment=16
            )
            if scalar_words
            else None
        )
        self.pending = (
            SmemAllocation(
                name + "_pending", dtype=Int32, count=pending_rows + 1, alignment=16
            )
            if pending_rows
            else None
        )

    def bind(self, allocator: SmemAllocator) -> None:
        self._allocator = allocator
        allocator.add_resource(self)

    def get_smem_requirements(self):
        return [
            allocation
            for allocation in (self.histogram, self.scalars, self.pending, self.scores)
            if allocation is not None
        ]

    @cute.jit
    def _words(
        self,
        smem_base,
        allocation,
        first,
        count: cutlass.Constexpr[int],
        alignment: cutlass.Constexpr[int],
    ):
        pointer = cute.make_ptr(
            Int32,
            Int32(smem_base.data_ptr().toint())
            + Int32(allocation.offset)
            + first * Int32(Int32.width // 8),
            cutlass.AddressSpace.smem,
            assumed_align=alignment,
        )
        return cute.make_tensor(pointer, cute.make_layout(count))

    @cute.jit
    def score_plane(self):
        storage = self._allocator.get(self.scores)
        pointer = cute.make_ptr(
            Float32,
            storage.data_ptr(),
            cutlass.AddressSpace.smem,
            assumed_align=16,
        )
        return cute.make_tensor(
            pointer,
            cute.make_layout(
                (self.slots, self.score_cols), stride=(self.score_cols, 1)
            ),
        )

    @cute.jit
    def histogram_slot(self, smem_base, slot=0):
        return self._words(
            smem_base,
            self.histogram,
            Int32(slot) * Int32(self.histogram_words),
            self.histogram_words,
            16,
        )

    @cute.jit
    def scalars_slot(self, smem_base, slot=0):
        # Two-word slots after the first are only 8-byte aligned.
        alignment = 16 if self.slots == 1 or self.scalar_words % 4 == 0 else 8
        return self._words(
            smem_base,
            self.scalars,
            Int32(slot) * Int32(self.scalar_words),
            self.scalar_words,
            alignment,
        )

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def propose(self, stage_info: StageInfo):
        smem_base = stage_info.context.smem_base
        scalars = None
        if cutlass.const_expr(self.scalars is not None):
            scalars = self.scalars_slot(smem_base)
        self.body(*self.arguments, self.histogram_slot(smem_base), scalars)

    @producer_work
    @cute.jit
    def finish_tile(self, stage_info: StageInfo, *, output: Constexpr[Any]) -> None:
        if cutlass.const_expr(output.cfg.page_size):
            self.finish_decode_item(stage_info, output)
        else:
            self.finish_prefill_tile(stage_info, output)

    @cute.jit
    def _retain_fixed_draw(
        self, scores, upper, positions, tile, row, slot, lane, lower, limit
    ):
        # SASS: issue independent position LDGs before masking, rather than
        # waiting on each draw. Each lane retains its own scores before sync.
        drawn = cute.make_rmem_tensor(self.score_cols // WARP_SIZE, Int32)
        for j in cutlass.range_constexpr(self.score_cols // WARP_SIZE):
            drawn[j] = positions[tile, lane + Int32(j * WARP_SIZE)]
        for offset in cutlass.range_constexpr(
            0, ThresholdOutLayout.retained_scores, WARP_SIZE
        ):
            pos = lane + offset
            value = Float32(float("-inf"))
            if cutlass.const_expr(offset < self.score_cols):
                physical = drawn[offset // WARP_SIZE]
                if (physical >= lower) & (physical < limit):
                    value = scores[slot, pos]
                scores[slot, pos] = value
            upper[row, pos] = value

    @cute.jit
    def finish_prefill_tile(self, stage_info, out):
        """Mask, retain and propose every query row of a finished prefill tile."""
        cfg = out.cfg
        smem_base = stage_info.context.smem_base
        # NCU: a global score round trip stalls the proposal on long scoreboards.
        if cutlass.const_expr(self.score_cols != 0):
            scores = self.score_plane()
        else:
            scores = out.values
        (
            starts,
            ends,
            thresholds,
            upper,
            queue,
            positions,
            weights,
            rows,
            key_count,
        ) = out.sample_parameters
        tile = Int32(stage_info.work_tile.tile_idx[0])
        first = tile * Int32(cfg.tile_q)
        last = cutlass.min(first + Int32(cfg.tile_q), rows) - Int32(1)
        # The sample count follows the last row's visible length.
        width = ends[last] - starts[last]
        if cutlass.const_expr(cfg.sample_common_domain):
            width = key_count
        samples = prefill_sample_count(cfg, width)
        tid = cute.arch.thread_idx()[0]
        group, local_thread = tid // Int32(128), tid % Int32(128)
        # Each math warpgroup writes and proposes its own query rows.
        # Its four score-writing warps are the only participants in this join.
        prims.barrier_cta_sync(
            barrier_id=Int32(self.join_barrier) + group, thread_count=128
        )
        lanes_per_row = 128 if cfg.sample_parallel_proposal else WARP_SIZE
        concurrent_rows = 128 // lanes_per_row
        for iteration in cutlass.range_constexpr(
            (cfg.queries_per_epi_wg + concurrent_rows - 1) // concurrent_rows
        ):
            group_slot = local_thread // Int32(lanes_per_row) + Int32(
                iteration * concurrent_rows
            )
            slot = group * Int32(cfg.queries_per_epi_wg) + group_slot
            row = first + slot
            score_row = slot if cutlass.const_expr(self.score_cols != 0) else row
            lane = local_thread % Int32(lanes_per_row)
            if (group_slot < cfg.queries_per_epi_wg) & (row < rows):
                if cutlass.const_expr(self.score_cols != 0):
                    lower, limit = starts[row], ends[row]
                    self._retain_fixed_draw(
                        scores, upper, positions, tile, row, slot, lane, lower, limit
                    )
                else:
                    for pos in cutlass.range(lane, samples, lanes_per_row):
                        # The KV producer publishes these positions before the
                        # accumulator completion and this math-role join.
                        physical = positions[tile, pos]
                        if (physical < starts[row]) | (physical >= ends[row]):
                            scores[score_row, pos] = Float32(float("-inf"))
                if lane == 0:
                    out.index_counts[row] = 0
                    if row == 0:
                        queue[0] = 0
                        queue[queue.shape[0] - 1] = 0
                if cutlass.const_expr(self.score_cols == 0):
                    for pos in cutlass.range(
                        lane, ThresholdOutLayout.retained_scores, lanes_per_row
                    ):
                        value = Float32(float("-inf"))
                        if pos < samples:
                            value = scores[score_row, pos]
                        upper[row, pos] = value
                if cutlass.const_expr(
                    cfg.math_mode == "relu_fast" and not cfg.uniform_query_weight
                ):
                    for head in cutlass.range(lane, cfg.num_heads, lanes_per_row):
                        thresholds[
                            (rows + WARP_SIZE - 1) // WARP_SIZE * WARP_SIZE
                            + row * cfg.num_heads
                            + head
                        ] = weights[row * cfg.num_heads + head] * Float32(0.5)
                if cutlass.const_expr(self.score_cols != 0):
                    width = cutlass.max(1, limit - lower)
                else:
                    width = cutlass.max(1, ends[row] - starts[row])
                if cutlass.const_expr(cfg.sample_common_domain):
                    width = cutlass.max(1, key_count)
                rank = sample_reference.model_proposal_rank(
                    width,
                    samples,
                    cfg.sample_top_k,
                    cfg.sample_sigma,
                    cfg.num_heads,
                    dsv4=cfg.sample_dsv4,
                )
                if cutlass.const_expr(cfg.sample_rank_sigma > 0):
                    rank = shape_margin_rank(
                        width, samples, cfg.sample_top_k, cfg.sample_rank_sigma
                    )
                high_rank = cutlass.min(
                    samples, cutlass.max(1, cfg.sample_top_k * samples // (2 * width))
                )
                if high_rank < 8:
                    high_rank = Int32(1)
                if cutlass.const_expr(cfg.sample_parallel_proposal):
                    barrier = Int32(self.proposal_barrier) + slot
                    prims.barrier_cta_sync(barrier_id=barrier, thread_count=128)
                    sample_reference.propose_parallel(
                        row,
                        lane,
                        out.values,
                        self.histogram_slot(smem_base, slot),
                        self.scalars_slot(smem_base, slot),
                        thresholds,
                        samples,
                        rank,
                        barrier,
                        high_rank,
                        upper,
                        ignore_padding=cfg.sample_dsv4,
                        extend_high=cfg.sample_dsv4,
                        narrow_range=samples * cfg.sample_top_k >= 6 * width,
                    )
                else:
                    cute.arch.sync_warp()
                    sample_reference.propose_warp(
                        row,
                        lane,
                        scores,
                        self.histogram_slot(smem_base, slot),
                        thresholds,
                        samples,
                        rank,
                        high_rank,
                        upper,
                        extend_short=cfg.sample_extend_short,
                        score_row=score_row,
                        # NCU: a uniform finite-span branch avoids repeated
                        # key conversions on the shared single-tile draw.
                        separate_span_loops=self.score_cols != 0,
                    )
        if cutlass.const_expr(self.score_cols != 0):
            # The next tile's writers include warps that did not propose a row.
            prims.barrier_cta_sync(
                barrier_id=Int32(self.join_barrier) + group, thread_count=128
            )

    @cute.jit
    def _pending_rows(self, smem_base):
        return self._words(smem_base, self.pending, Int32(0), self.pending.count, 16)

    @cute.jit
    def reset_decode_rows(self, smem_base, out):
        """Empty the pending list and publish the threshold of every empty row."""
        starts, ends, thresholds, upper, _, _ = out.sample_parameters
        if cute.arch.thread_idx()[0] == 0:
            pending = self._pending_rows(smem_base)
            pending[0] = Int32(0)
            for row in cutlass.range(
                cute.arch.block_idx()[0], ends.shape[0], cute.arch.grid_dim()[0]
            ):
                start, end = decode_sample_bounds(
                    starts, ends, row, out.cfg.sample_next_n
                )
                if end <= start:
                    thresholds[row] = Float32(float("-inf"))
                    upper[row, _SAMPLE_UPPER_HIGH_INDEX] = Float32(float("nan"))

    @cute.jit
    def finish_decode_item(self, stage_info, out):
        """Count the item's draws and queue the row once all of them are stored."""
        _, _, _, _, _, completed = out.sample_parameters
        smem_base = stage_info.context.smem_base
        row = out.item[0]
        samples = out.row_end[0]
        tid = cute.arch.thread_idx()[0]
        scalars = self.scalars_slot(smem_base)
        # Every writer releases its global score stores before the row join.
        cute.arch.fence_acq_rel_gpu()
        prims.barrier_cta_sync(
            barrier_id=self.join_barrier,
            thread_count=WARPS_PER_WARPGROUP * WARP_SIZE,
        )
        if tid == 0:
            begin = Int32(stage_info.work_tile.tile_idx[1]) * Int32(
                out.cfg.samples_per_stage
            )
            end = min(
                Int32(stage_info.work_tile.tile_idx[2])
                * Int32(out.cfg.samples_per_stage),
                samples,
            )
            added = max(Int32(0), end - begin)
            previous = cute.arch.atomic_add(
                (completed.iterator + row).llvm_ptr,
                added,
                sem="acq_rel",
                scope="gpu",
            )
            scalars[2] = Int32(previous + added == samples)
        prims.barrier_cta_sync(
            barrier_id=self.join_barrier,
            thread_count=WARPS_PER_WARPGROUP * WARP_SIZE,
        )
        if scalars[2] != 0:
            if tid == 0:
                pending = self._pending_rows(smem_base)
                count = Int32(pending[0])
                pending[count + 1] = row
                pending[0] = count + 1
        prims.barrier_cta_sync(
            barrier_id=self.join_barrier,
            thread_count=WARPS_PER_WARPGROUP * WARP_SIZE,
        )

    @cute.jit
    def propose_pending(self, smem_base, out):
        """Propose every queued decode row; the first math warpgroup calls this."""
        starts, ends, thresholds, upper, _, completed = out.sample_parameters
        histogram = self.histogram_slot(smem_base)
        scalars = self.scalars_slot(smem_base)
        rows = self._pending_rows(smem_base)
        tid = cute.arch.thread_idx()[0]
        top_k = out.cfg.sample_top_k
        for entry in cutlass.range(Int32(rows[0])):
            row = Int32(rows[entry + 1])
            start, end = decode_sample_bounds(starts, ends, row, out.cfg.sample_next_n)
            width = end - start
            samples = decode_sample_count(
                width,
                out.cfg.sample_top_k,
                out.cfg.sample_capacity,
                out.cfg.sample_limit,
            )
            rank = proposal_rank(width, samples, top_k, 6.0, out.cfg.sample_rank_sigma)
            propose(
                row,
                tid,
                out.values,
                histogram,
                scalars,
                thresholds,
                samples,
                rank,
                self.proposal_barrier,
                Int32(1),
                upper,
            )
            if tid == 0:
                completed[row] = Int32(0)


def run_row_proposal(resource, *, warps):
    """Run ``resource``'s proposal on the first ``warps`` warps of a block with no other SMEM."""
    allocator = SmemAllocator()
    allocator.add_resource(resource)
    allocator.compute_layout()
    manager = _ProductionTaskManager(
        tasks=proposal_tasks(resource, num_warps=warps),
        resource_dependency_graph={resource: []},
        smem_allocator=allocator,
        verbose=False,
    )
    manager.setup_resources_and_tasks()
    manager.run()
